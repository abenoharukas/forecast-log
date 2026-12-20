#!/usr/bin/env python3
"""[DEPRECATED — Historical Trial #01 (V1), Archived Only; DO NOT USE FOR PRODUCTION]
Replaced by `scripts/ml_train_v6_kronos.py` (`V6.2`, `src/forecast_log/highfreq.py`).
Eliminated because full-sample black-box training across all trading days drowned in daily random-walk
noise (60.2%-62.8% top-10% OOS precision, underperforming the 68% 9-switch domain baseline). See README.md.

Original docstring:
GPU-accelerated Purged Expanding Walk-Forward Ensemble for SSEC, QQQ, and SPY.

Models trained per expanding fold (2015..2026 OOS):
  1. CrossAssetTransformer (PyTorch GPU, Multi-Task: 5d/3d/1d dir + 5d/3d return + 5d vol)
  2. PatchTCNBiGRU (PyTorch GPU, Multi-Scale Causal TCN + BiGRU Attention, Multi-Task)
  3. XGBoost GPU (CUDA hist, pooled + market-aware regularized GBDT)
  4. CatBoost GPU + LightGBM (diverse tree ensembles)

Zero lookahead leakage:
  - All bar features at day T use strictly closed bars with bar.date < T.
  - All news features at day T use strictly as_of < T.
  - All scalers and BGE-embedding PCA projections are fit ONLY on date < fold_year.
  - 5-trading-day purge between train and validation/test splits.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
import json
import math
from pathlib import Path
import sqlite3
import time

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import RobustScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb


MARKETS = (
    ("ssec", "000001.SS"),
    ("qqq", "QQQ"),
    ("spy", "SPY"),
)

ALL_SYMBOLS = (
    "000001.SS", "510300.SS", "510050.SS", "510500.SS", "159919.SZ",
    "ASHR", "FXI", "CNY=X",
    "SPY", "QQQ", "^NDX", "RSP",
    "HYG", "TLT", "SHY", "^TNX", "^FVX",
    "^VIX", "^VIX3M", "^VIX9D", "^VVIX", "^VXN", "^SKEW",
    "DX-Y.NYB", "USO", "DBC", "GC=F",
    "SH", "SDS", "PSQ", "QID",
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def norm_ssec_vol(vol: float | None) -> float:
    if vol is None or not np.isfinite(vol) or vol <= 0:
        return np.nan
    v = float(vol)
    return v / 10000.0 if v > 50_000_000.0 else v


def load_bars(db_path: Path) -> dict[str, pd.DataFrame]:
    conn = sqlite3.connect(str(db_path))
    df = pd.read_sql_query(
        "SELECT symbol, date, open, high, low, close, volume, is_closed "
        "FROM bars WHERE is_closed = 1 AND close > 0 ORDER BY symbol, date",
        conn,
    )
    conn.close()
    out: dict[str, pd.DataFrame] = {}
    for sym, grp in df.groupby("symbol", sort=False):
        g = grp.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
        if sym == "000001.SS":
            g["volume"] = g["volume"].map(norm_ssec_vol)
        else:
            g["volume"] = pd.to_numeric(g["volume"], errors="coerce")
            g.loc[g["volume"] <= 0, "volume"] = np.nan
        out[sym] = g
    return out


def load_existing_signals(db_path: Path) -> pd.DataFrame:
    conn = sqlite3.connect(str(db_path))
    df = pd.read_sql_query(
        "SELECT market, date, entry, close3, close5, hit3, outcome, flag, sell_flag, score "
        "FROM signals ORDER BY market, date",
        conn,
    )
    conn.close()
    return df


def compute_symbol_indicators(g: pd.DataFrame) -> pd.DataFrame:
    c = g["close"].to_numpy(dtype=np.float64)
    o = g["open"].to_numpy(dtype=np.float64)
    h = g["high"].to_numpy(dtype=np.float64)
    l = g["low"].to_numpy(dtype=np.float64)
    v = g["volume"].to_numpy(dtype=np.float64)
    n = len(c)

    log_c = np.log(c)
    ret1 = np.full(n, np.nan)
    ret1[1:] = log_c[1:] - log_c[:-1]

    # Rolling std of 1d log returns (ddof=0)
    def roll_std(arr: np.ndarray, w: int) -> np.ndarray:
        res = np.full(n, np.nan)
        for i in range(w - 1, n):
            win = arr[i - w + 1 : i + 1]
            if np.all(np.isfinite(win)):
                res[i] = float(np.std(win))
        return res

    sig5 = roll_std(ret1, 5)
    sig20 = roll_std(ret1, 20)
    sig60 = roll_std(ret1, 60)

    def ret_k(k: int) -> np.ndarray:
        r = np.full(n, np.nan)
        r[k:] = log_c[k:] - log_c[:-k]
        return r

    r3 = ret_k(3)
    r5 = ret_k(5)
    r10 = ret_k(10)
    r20 = ret_k(20)
    r60 = ret_k(60)
    r120 = ret_k(120)
    r252 = ret_k(252)

    # Dimensionless stretch S_k = r_k / (sqrt(k) * sig20)
    s5 = np.where(sig20 > 1e-8, r5 / (math.sqrt(5.0) * sig20), np.nan)
    s10 = np.where(sig20 > 1e-8, r10 / (math.sqrt(10.0) * sig20), np.nan)
    s20 = np.where(sig20 > 1e-8, r20 / (math.sqrt(20.0) * sig20), np.nan)

    # Volume Z20, Z60
    log_v = np.where(v > 0, np.log(v), np.nan)
    vol_z20 = np.full(n, np.nan)
    vol_z60 = np.full(n, np.nan)
    for i in range(19, n):
        win = log_v[i - 19 : i + 1]
        if np.all(np.isfinite(win)):
            sd = float(np.std(win))
            if sd > 1e-8:
                vol_z20[i] = (win[-1] - float(np.mean(win))) / sd
    for i in range(59, n):
        win = log_v[i - 59 : i + 1]
        if np.all(np.isfinite(win)):
            sd = float(np.std(win))
            if sd > 1e-8:
                vol_z60[i] = (win[-1] - float(np.mean(win))) / sd

    # Candle internals & Parkinson range vol
    with np.errstate(divide="ignore", invalid="ignore"):
        intraday = np.where((o > 0) & (c > 0), np.log(c / o), np.nan)
        hl_range = np.where((h > 0) & (l > 0) & (h >= l), np.log(h / l), np.nan)
        close_loc = np.where((h > l), (c - l) / (h - l), 0.5)
        ov_gap = np.full(n, np.nan)
        ov_gap[1:] = np.where((o[1:] > 0) & (c[:-1] > 0), np.log(o[1:] / c[:-1]), np.nan)

    # RSI-14
    rsi14 = np.full(n, np.nan)
    gains = np.where(ret1 > 0, ret1, 0.0)
    losses = np.where(ret1 < 0, -ret1, 0.0)
    for i in range(14, n):
        g_m = float(np.mean(gains[i - 13 : i + 1]))
        l_m = float(np.mean(losses[i - 13 : i + 1]))
        if g_m + l_m > 1e-12:
            rsi14[i] = g_m / (g_m + l_m) - 0.5

    # Drawdown from 60d/252d high & distance to MAs
    dd60 = np.full(n, np.nan)
    dd252 = np.full(n, np.nan)
    ma20 = np.full(n, np.nan)
    ma60 = np.full(n, np.nan)
    ma252 = np.full(n, np.nan)
    for i in range(19, n):
        ma20[i] = log_c[i] - float(np.mean(log_c[i - 19 : i + 1]))
    for i in range(59, n):
        dd60[i] = log_c[i] - float(np.max(log_c[i - 59 : i + 1]))
        ma60[i] = log_c[i] - float(np.mean(log_c[i - 59 : i + 1]))
    for i in range(251, n):
        dd252[i] = log_c[i] - float(np.max(log_c[i - 251 : i + 1]))
        ma252[i] = log_c[i] - float(np.mean(log_c[i - 251 : i + 1]))

    return pd.DataFrame(
        {
            "date": g["date"].values,
            "close": c,
            "open": o,
            "ret1": ret1,
            "ret3": r3,
            "ret5": r5,
            "ret10": r10,
            "ret20": r20,
            "ret60": r60,
            "ret120": r120,
            "ret252": r252,
            "sig5": sig5,
            "sig20": sig20,
            "sig60": sig60,
            "vol_ratio_5_20": np.where(sig20 > 1e-8, sig5 / sig20, np.nan),
            "vol_ratio_20_60": np.where(sig60 > 1e-8, sig20 / sig60, np.nan),
            "s5": s5,
            "s10": s10,
            "s20": s20,
            "vol_z20": vol_z20,
            "vol_z60": vol_z60,
            "s5_vol_z20": s5 * vol_z20,
            "intraday": intraday,
            "hl_range": hl_range,
            "close_loc": close_loc,
            "ov_gap": ov_gap,
            "rsi14": rsi14,
            "dd60": dd60,
            "dd252": dd252,
            "ma20": ma20,
            "ma60": ma60,
            "ma252": ma252,
        }
    )


def expanding_z_arr(values: np.ndarray, min_periods: int = 60) -> np.ndarray:
    out = np.full(len(values), np.nan)
    valid = []
    for i, val in enumerate(values):
        if np.isfinite(val):
            valid.append(float(val))
            if len(valid) >= min_periods:
                arr = np.asarray(valid, dtype=np.float64)
                sd = float(np.std(arr))
                if sd > 1e-12:
                    out[i] = (float(val) - float(np.mean(arr))) / sd
    return out


def compute_cross_asset_daily(bars: dict[str, pd.DataFrame], events_path: Path, news_path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Build daily US-calendar-aligned cross-asset + China-ETF + news feature table.

    Every row at date D only depends on bars with bar.date <= D and news with as_of <= D.
    Later when aligning to any target market trading day T, we query strictly D < T!
    """
    # Master calendar = union of SPY and 000001.SS closed trading dates so every bar.date < T lookup finds latest closed snapshot
    all_dates = sorted(set(bars["SPY"]["date"]).union(set(bars["000001.SS"]["date"])))
    base = pd.DataFrame({"date": all_dates})

    def ffill_col(sym: str, col: str = "close") -> np.ndarray:
        df = bars[sym][["date", col]].rename(columns={col: "val"})
        m = base.merge(df, on="date", how="left")["val"].ffill().to_numpy(dtype=np.float64)
        return m

    def ffill_dollar_vol(sym: str) -> np.ndarray:
        df = bars[sym].copy()
        df["dv"] = df["close"] * df["volume"]
        m = base.merge(df[["date", "dv"]], on="date", how="left")["dv"].ffill().to_numpy(dtype=np.float64)
        return m

    tnx = ffill_col("^TNX")
    fvx = ffill_col("^FVX")
    dxy = ffill_col("DX-Y.NYB")
    hyg = ffill_col("HYG")
    tlt = ffill_col("TLT")
    shy = ffill_col("SHY")
    vix = ffill_col("^VIX")
    vix3m = ffill_col("^VIX3M")
    vix9d = ffill_col("^VIX9D")
    vvix = ffill_col("^VVIX")
    vxn = ffill_col("^VXN")
    skew = ffill_col("^SKEW")
    uso = ffill_col("USO")
    dbc = ffill_col("DBC")
    gold = ffill_col("GC=F")
    rsp = ffill_col("RSP")
    spy = ffill_col("SPY")
    qqq = ffill_col("QQQ")
    fxi = ffill_col("FXI")
    ashr = ffill_col("ASHR")
    cny = ffill_col("CNY=X")

    n = len(all_dates)

    def safe_diff(arr: np.ndarray, k: int) -> np.ndarray:
        out = np.full(n, np.nan)
        out[k:] = arr[k:] - arr[:-k]
        return out

    def safe_logret(arr: np.ndarray, k: int) -> np.ndarray:
        out = np.full(n, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            l = np.where(arr > 0, np.log(arr), np.nan)
        out[k:] = l[k:] - l[:-k]
        return out

    def roll_z(arr: np.ndarray, w: int = 20, log_scale: bool = False) -> np.ndarray:
        src = np.where(arr > 0, np.log(arr), np.nan) if log_scale else arr
        out = np.full(n, np.nan)
        for i in range(w - 1, n):
            win = src[i - w + 1 : i + 1]
            if np.all(np.isfinite(win)):
                sd = float(np.std(win))
                if sd > 1e-10:
                    out[i] = (win[-1] - float(np.mean(win))) / sd
        return out

    # VIX 252d median offset
    vix_offset = np.full(n, np.nan)
    for i in range(252, n):
        win = vix[i - 251 : i + 1]
        if np.all(np.isfinite(win)) and np.median(win) > 0:
            vix_offset[i] = math.log(vix[i] / float(np.median(win)))

    # 5-factor expanding composite (exact cross.py formula)
    f1 = -expanding_z_arr(safe_diff(tnx, 20), 60)
    f2 = -expanding_z_arr(safe_diff(tnx, 5), 60)
    f3 = -expanding_z_arr(safe_logret(dxy, 20), 60)
    f4 = expanding_z_arr(safe_logret(hyg / np.where(tlt > 0, tlt, np.nan), 20), 60)
    f5 = expanding_z_arr(vix_offset, 60)
    stacked = np.column_stack([f1, f2, f3, f4, f5])
    comp5 = np.where(np.isnan(stacked).any(axis=1), np.nan, stacked.mean(axis=1))

    # Expanding percentile rank of comp5 (strictly causal)
    comp5_pct = np.full(n, np.nan)
    hist_c = []
    for i, val in enumerate(comp5):
        if np.isfinite(val):
            hist_c.append(float(val))
            if len(hist_c) >= 120:
                comp5_pct[i] = float(np.mean(np.asarray(hist_c) <= val))

    # Inverse ETF short positioning Z20 (US, SPY, QQQ)
    dv_sh = ffill_dollar_vol("SH")
    dv_sds = ffill_dollar_vol("SDS")
    dv_psq = ffill_dollar_vol("PSQ")
    dv_qid = ffill_dollar_vol("QID")
    dv_spy = ffill_dollar_vol("SPY")
    dv_qqq = ffill_dollar_vol("QQQ")
    short_ratio_us = (dv_sh + 2.0 * dv_sds + dv_psq + 2.0 * dv_qid) / np.where((dv_spy + dv_qqq) > 0, dv_spy + dv_qqq, np.nan)
    short_ratio_spy = (dv_sh + 2.0 * dv_sds) / np.where(dv_spy > 0, dv_spy, np.nan)
    short_ratio_qqq = (dv_psq + 2.0 * dv_qid) / np.where(dv_qqq > 0, dv_qqq, np.nan)

    # National Team China broad ETF Z20 (on SSEC closed days)
    ssec_df = bars["000001.SS"][["date", "close", "volume"]].copy()
    ssec_df["ssec_dv"] = ssec_df["close"] * ssec_df["volume"]
    huijin_z_cols = []
    for sym in ("510300.SS", "510050.SS", "510500.SS", "159919.SZ"):
        edf = bars[sym][["date", "close", "volume"]].copy()
        edf["etf_dv"] = edf["close"] * edf["volume"]
        m = ssec_df.merge(edf[["date", "etf_dv"]], on="date", how="inner")
        m["ratio"] = np.log(m["etf_dv"] / np.where(m["ssec_dv"] > 0, m["ssec_dv"], np.nan))
        vals = m["ratio"].to_numpy(dtype=np.float64)
        z = np.full(len(vals), np.nan)
        for i in range(19, len(vals)):
            win = vals[i - 19 : i + 1]
            if np.all(np.isfinite(win)):
                sd = float(np.std(win))
                if sd > 1e-10:
                    z[i] = (win[-1] - float(np.mean(win))) / sd
        z_df = pd.DataFrame({"date": m["date"].values, sym: z})
        base = base.merge(z_df, on="date", how="left")
        base[sym] = base[sym].ffill()
        huijin_z_cols.append(sym)
    h_mat = base[huijin_z_cols].to_numpy(dtype=np.float64)
    huijin_active = np.sum(np.isfinite(h_mat), axis=1).astype(np.float64)
    huijin_mean_z20 = np.full(len(base), np.nan, dtype=np.float64)
    huijin_max_z20 = np.full(len(base), np.nan, dtype=np.float64)
    has_h = huijin_active > 0
    if has_h.any():
        huijin_mean_z20[has_h] = np.nanmean(h_mat[has_h], axis=1)
        huijin_max_z20[has_h] = np.nanmax(h_mat[has_h], axis=1)

    # Macro calendar features
    cal = json.loads(events_path.read_text())["calendar"]

    def days_to_event(event_dates: list[str]) -> tuple[np.ndarray, np.ndarray]:
        ev_ord = sorted(pd.Timestamp(d).toordinal() for d in event_dates)
        d_to = np.full(n, 30.0)
        d_since = np.full(n, 30.0)
        for i, d_str in enumerate(all_dates):
            cur = pd.Timestamp(d_str).toordinal()
            pos = bisect_left(ev_ord, cur)
            if pos < len(ev_ord):
                d_to[i] = min(30.0, float(ev_ord[pos] - cur))
            if pos > 0:
                d_since[i] = min(30.0, float(cur - ev_ord[pos - 1]))
        return d_to, d_since

    to_cpi, since_cpi = days_to_event(cal["cpi"])
    to_nfp, since_nfp = days_to_event(cal["nfp"])
    to_fomc, since_fomc = days_to_event(cal["fomc"])

    hyg_tlt = hyg / np.where(tlt > 0, tlt, np.nan)
    tlt_shy = tlt / np.where(shy > 0, shy, np.nan)
    rsp_spy = rsp / np.where(spy > 0, spy, np.nan)
    qqq_spy = qqq / np.where(spy > 0, spy, np.nan)

    feat_df = pd.DataFrame(
        {
            "date": all_dates,
            "comp5": comp5,
            "comp5_pct": comp5_pct,
            "tnx_lvl": tnx,
            "tnx_d1": safe_diff(tnx, 1),
            "tnx_d5": safe_diff(tnx, 5),
            "tnx_d20": safe_diff(tnx, 20),
            "tnx_d60": safe_diff(tnx, 60),
            "fvx_d5": safe_diff(fvx, 5),
            "curve_10_5": tnx - fvx,
            "curve_d20": safe_diff(tnx - fvx, 20),
            "dxy_r1": safe_logret(dxy, 1),
            "dxy_r5": safe_logret(dxy, 5),
            "dxy_r20": safe_logret(dxy, 20),
            "hyg_tlt_r5": safe_logret(hyg_tlt, 5),
            "hyg_tlt_r20": safe_logret(hyg_tlt, 20),
            "tlt_shy_r5": safe_logret(tlt_shy, 5),
            "tlt_shy_r20": safe_logret(tlt_shy, 20),
            "vix_lvl": np.log(np.where(vix > 0, vix, np.nan)),
            "vix_offset": vix_offset,
            "vix_d5": safe_logret(vix, 5),
            "vix_term": np.log(np.where((vix > 0) & (vix3m > 0), vix / vix3m, np.nan)),
            "vix_short_term": np.log(np.where((vix9d > 0) & (vix > 0), vix9d / vix, np.nan)),
            "vxn_vix": np.log(np.where((vxn > 0) & (vix > 0), vxn / vix, np.nan)),
            "vvix_z20": roll_z(vvix, 20, log_scale=True),
            "skew_lvl": skew,
            "skew_z20": roll_z(skew, 20, log_scale=False),
            "uso_r5": safe_logret(uso, 5),
            "uso_r20": safe_logret(uso, 20),
            "dbc_r20": safe_logret(dbc, 20),
            "gold_r5": safe_logret(gold, 5),
            "gold_r20": safe_logret(gold, 20),
            "rsp_spy_r5": safe_logret(rsp_spy, 5),
            "rsp_spy_r20": safe_logret(rsp_spy, 20),
            "qqq_spy_r5": safe_logret(qqq_spy, 5),
            "qqq_spy_r20": safe_logret(qqq_spy, 20),
            "fxi_r1": safe_logret(fxi, 1),
            "fxi_r5": safe_logret(fxi, 5),
            "fxi_r20": safe_logret(fxi, 20),
            "ashr_r1": safe_logret(ashr, 1),
            "ashr_r5": safe_logret(ashr, 5),
            "cny_r1": safe_logret(cny, 1),
            "cny_r5": safe_logret(cny, 5),
            "cny_r20": safe_logret(cny, 20),
            "short_z20_us": roll_z(short_ratio_us, 20, log_scale=True),
            "short_z20_spy": roll_z(short_ratio_spy, 20, log_scale=True),
            "short_z20_qqq": roll_z(short_ratio_qqq, 20, log_scale=True),
            "huijin_mean_z20": huijin_mean_z20,
            "huijin_max_z20": huijin_max_z20,
            "huijin_active": huijin_active,
            "to_cpi": to_cpi,
            "since_cpi": since_cpi,
            "to_nfp": to_nfp,
            "since_nfp": since_nfp,
            "to_fomc": to_fomc,
            "since_fomc": since_fomc,
            "spy_r1": safe_logret(spy, 1),
            "spy_r5": safe_logret(spy, 5),
            "qqq_r1": safe_logret(qqq, 1),
            "qqq_r5": safe_logret(qqq, 5),
        }
    )

    # Merge daily FinBERT + BGE news features (forward-filled only for weekend/holiday news alignment? Better: rolling 3d/5d mean on calendar!)
    news_df = pd.read_parquet(news_path).rename(columns={"as_of": "date"})
    bge_cols = [c for c in news_df.columns if c.startswith("bge_")]
    fin_cols = ["news_count", "fin_pos_mean", "fin_neg_mean", "fin_sent_mean", "fin_sent_std", "fin_neg_max", "fin_pos_max"]
    merged = feat_df.merge(news_df[["date", *fin_cols, *bge_cols]], on="date", how="left")
    for col in fin_cols:
        merged[col] = merged[col].ffill(limit=3).fillna(0.0)
    merged["fin_sent_ema5"] = merged["fin_sent_mean"].ewm(span=5, adjust=False).mean()
    merged["fin_sent_ema20"] = merged["fin_sent_mean"].ewm(span=20, adjust=False).mean()
    merged["fin_neg_ema5"] = merged["fin_neg_mean"].ewm(span=5, adjust=False).mean()
    for col in bge_cols:
        merged[col] = merged[col].ffill(limit=3).fillna(0.0)

    return merged, bge_cols


def build_market_dataset(
    market_key: str,
    symbol: str,
    bars: dict[str, pd.DataFrame],
    cross_df: pd.DataFrame,
    bge_cols: list[str],
    seq_len: int = 60,
    next_virt_date: str = "2026-12-07",
) -> dict:
    """Construct strict T-1 pre-open features + 60-day sequence indices for a target market."""
    sym_df = bars[symbol]
    ind_df = compute_symbol_indicators(sym_df)
    # Append virtual next-open slot so final closed bar feeds tomorrow's pre-open forecast
    virt_row = {c: np.nan for c in ind_df.columns}
    virt_row["date"] = next_virt_date
    ind_df = pd.concat([ind_df, pd.DataFrame([virt_row])], ignore_index=True)
    dates = ind_df["date"].tolist()
    opens = ind_df["open"].to_numpy(dtype=np.float64)
    closes = ind_df["close"].to_numpy(dtype=np.float64)
    n = len(dates)

    # Strict T-1 alignment from ind_df (row i uses ind_df row i-1!)
    ind_cols = [c for c in ind_df.columns if c not in ("date", "close", "open")]
    ind_mat = ind_df[ind_cols].to_numpy(dtype=np.float32)
    t_minus_1_ind = np.full_like(ind_mat, np.nan)
    t_minus_1_ind[1:] = ind_mat[:-1]

    # Strict D < T alignment from cross_df!
    cross_dates = cross_df["date"].tolist()
    cross_num_cols = [c for c in cross_df.columns if c != "date" and c not in bge_cols]
    cross_mat = cross_df[cross_num_cols].to_numpy(dtype=np.float32)
    bge_mat = cross_df[bge_cols].to_numpy(dtype=np.float32)

    aligned_cross = np.full((n, cross_mat.shape[1]), np.nan, dtype=np.float32)
    aligned_bge = np.zeros((n, bge_mat.shape[1]), dtype=np.float32)
    aligned_cross_dates = []
    for i, d_str in enumerate(dates):
        idx = bisect_left(cross_dates, d_str) - 1
        if idx >= 0:
            aligned_cross[i] = cross_mat[idx]
            aligned_bge[i] = bge_mat[idx]
            aligned_cross_dates.append(cross_dates[idx])
        else:
            aligned_cross_dates.append("")

    # Targets: entry = Open[T], close3 = Close[T+2], close5 = Close[T+4], close1 = Close[T]
    y_5d = np.full(n, np.nan, dtype=np.float32)
    y_3d = np.full(n, np.nan, dtype=np.float32)
    y_1d = np.full(n, np.nan, dtype=np.float32)
    ret_5d = np.full(n, np.nan, dtype=np.float32)
    ret_3d = np.full(n, np.nan, dtype=np.float32)
    vol_5d = np.full(n, np.nan, dtype=np.float32)
    target_date = [""] * n

    for i in range(n):
        if not np.isfinite(opens[i]) or opens[i] <= 0:
            continue
        if np.isfinite(closes[i]) and closes[i] > 0:
            y_1d[i] = float(closes[i] > opens[i])
        if i + 2 < n and np.isfinite(closes[i + 2]):
            r3 = math.log(closes[i + 2] / opens[i])
            ret_3d[i] = r3
            y_3d[i] = float(closes[i + 2] > opens[i])
        if i + 4 < n and np.isfinite(closes[i + 4]):
            r5 = math.log(closes[i + 4] / opens[i])
            ret_5d[i] = r5
            y_5d[i] = float(closes[i + 4] > opens[i])
            target_date[i] = dates[i + 4]
            if i >= 1:
                win_r = np.diff(np.log(closes[i - 1 : i + 5]))
                if np.all(np.isfinite(win_r)):
                    vol_5d[i] = float(np.std(win_r))

    # Day of week & month seasonality (known before T opens)
    ts_dates = pd.to_datetime(dates)
    dow = ts_dates.dayofweek.to_numpy(dtype=np.float32) / 4.0
    doy_sin = np.sin(2.0 * np.pi * ts_dates.dayofyear.to_numpy(dtype=np.float32) / 365.25)
    doy_cos = np.cos(2.0 * np.pi * ts_dates.dayofyear.to_numpy(dtype=np.float32) / 365.25)
    cal_extra = np.column_stack([dow, doy_sin, doy_cos]).astype(np.float32)

    tab_cols = [f"tgt_{c}" for c in ind_cols] + cross_num_cols + ["dow", "doy_sin", "doy_cos"]
    X_tab = np.concatenate([t_minus_1_ind, aligned_cross, cal_extra], axis=1).astype(np.float32)

    # Sequence features per day (compact stationary channels across target + cross-asset)
    seq_picks = [
        "tgt_ret1", "tgt_intraday", "tgt_hl_range", "tgt_vol_z20", "tgt_s5",
        "spy_r1", "qqq_r1", "tnx_d1", "dxy_r1", "hyg_tlt_r5", "tlt_shy_r5",
        "vix_lvl", "vix_term", "vxn_vix", "skew_z20",
        "uso_r5", "gold_r5", "fxi_r1", "ashr_r1", "cny_r1",
        "short_z20_us", "huijin_mean_z20", "fin_sent_mean", "fin_neg_mean",
    ]
    seq_idx = [tab_cols.index(c) for c in seq_picks]
    seq_raw = X_tab[:, seq_idx]  # [n, C_seq]

    # Build sliding sequences ending at row i (which already holds T-1 values!)
    seqs = np.zeros((n, seq_len, len(seq_picks)), dtype=np.float32)
    for i in range(seq_len - 1, n):
        seqs[i] = np.nan_to_num(seq_raw[i - seq_len + 1 : i + 1], nan=0.0)

    return {
        "market": market_key,
        "dates": np.array(dates),
        "target_dates": np.array(target_date),
        "opens": opens,
        "closes": closes,
        "X_tab": X_tab,
        "tab_cols": tab_cols,
        "bge": aligned_bge,
        "seqs": seqs,
        "seq_cols": seq_picks,
        "y_5d": y_5d,
        "y_3d": y_3d,
        "y_1d": y_1d,
        "ret_5d": ret_5d,
        "ret_3d": ret_3d,
        "vol_5d": vol_5d,
    }


class GatedResidualNetwork(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.gate = nn.Linear(hidden_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.fc1(x)))
        out = self.fc2(h) * torch.sigmoid(self.gate(h))
        return self.norm(self.proj(x) + self.drop(out))


class CrossAssetTransformer(nn.Module):
    def __init__(self, seq_dim: int, tab_dim: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 3, dropout: float = 0.30):
        super().__init__()
        self.mkt_emb = nn.Embedding(3, d_model)
        self.seq_in = nn.Sequential(nn.Linear(seq_dim, d_model), nn.LayerNorm(d_model))
        self.pos_emb = nn.Parameter(torch.randn(1, 60, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.attn_pool = nn.Linear(d_model, 1)
        self.tab_grn = GatedResidualNetwork(tab_dim, d_model, d_model, dropout=dropout)
        self.fuse = GatedResidualNetwork(d_model * 4, d_model * 2, d_model, dropout=dropout)

        # Multi-task heads: [logit_5d, logit_3d, logit_1d, ret_5d, ret_3d, vol_5d]
        self.head_shared = nn.Linear(d_model, 6)
        self.head_mkt = nn.ModuleList([nn.Linear(d_model, 6) for _ in range(3)])

    def forward(self, seq: torch.Tensor, tab: torch.Tensor, mkt_id: torch.Tensor) -> torch.Tensor:
        b = seq.size(0)
        m_emb = self.mkt_emb(mkt_id)
        h = self.seq_in(seq) + self.pos_emb[:, : seq.size(1), :] + m_emb.unsqueeze(1)
        # Causal mask so position t only attends <= t
        t_len = seq.size(1)
        mask = torch.triu(torch.ones(t_len, t_len, device=seq.device, dtype=torch.bool), diagonal=1)
        z = self.encoder(h, mask=mask)
        w = torch.softmax(self.attn_pool(z), dim=1)
        z_pool = (z * w).sum(dim=1)
        z_last = z[:, -1, :]
        t_repr = self.tab_grn(tab)
        fused = self.fuse(torch.cat([z_pool, z_last, t_repr, m_emb], dim=-1))
        out = self.head_shared(fused)
        # Add market-specific residual calibration head
        mkt_out = torch.zeros_like(out)
        for m in range(3):
            sel = mkt_id == m
            if sel.any():
                mkt_out[sel] = self.head_mkt[m](fused[sel])
        return out + 0.5 * mkt_out


class PatchTCNBiGRU(nn.Module):
    def __init__(self, seq_dim: int, tab_dim: int, d_model: int = 128, dropout: float = 0.30):
        super().__init__()
        self.mkt_emb = nn.Embedding(3, d_model)
        self.conv3 = nn.Conv1d(seq_dim, d_model // 2, kernel_size=3, padding=2, dilation=1)
        self.conv5 = nn.Conv1d(seq_dim, d_model // 2, kernel_size=3, padding=4, dilation=2)
        self.conv10 = nn.Conv1d(seq_dim, d_model // 2, kernel_size=3, padding=8, dilation=4)
        self.proj_conv = nn.Sequential(nn.GELU(), nn.Dropout(dropout), nn.Linear((d_model // 2) * 3, d_model), nn.LayerNorm(d_model))
        self.gru = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, dropout=dropout, bidirectional=True)
        self.attn = nn.Linear(d_model, 1)
        self.tab_grn = GatedResidualNetwork(tab_dim, d_model, d_model, dropout=dropout)
        self.fuse = GatedResidualNetwork(d_model * 4, d_model * 2, d_model, dropout=dropout)
        self.head_shared = nn.Linear(d_model, 6)
        self.head_mkt = nn.ModuleList([nn.Linear(d_model, 6) for _ in range(3)])

    def forward(self, seq: torch.Tensor, tab: torch.Tensor, mkt_id: torch.Tensor) -> torch.Tensor:
        x_c = seq.transpose(1, 2)
        t_len = seq.size(1)
        c3 = self.conv3(x_c)[:, :, :t_len]
        c5 = self.conv5(x_c)[:, :, :t_len]
        c10 = self.conv10(x_c)[:, :, :t_len]
        c_cat = torch.cat([c3, c5, c10], dim=1).transpose(1, 2)
        h = self.proj_conv(c_cat)
        g_out, _ = self.gru(h)
        w = torch.softmax(self.attn(g_out), dim=1)
        g_pool = (g_out * w).sum(dim=1)
        g_last = g_out[:, -1, :]
        m_emb = self.mkt_emb(mkt_id)
        t_repr = self.tab_grn(tab)
        fused = self.fuse(torch.cat([g_pool, g_last, t_repr, m_emb], dim=-1))
        out = self.head_shared(fused)
        mkt_out = torch.zeros_like(out)
        for m in range(3):
            sel = mkt_id == m
            if sel.any():
                mkt_out[sel] = self.head_mkt[m](fused[sel])
        return out + 0.5 * mkt_out


def multitask_loss(pred: torch.Tensor, y5: torch.Tensor, y3: torch.Tensor, y1: torch.Tensor, r5: torch.Tensor, r3: torch.Tensor, v5: torch.Tensor) -> torch.Tensor:
    bce = nn.BCEWithLogitsLoss()
    huber = nn.SmoothL1Loss(beta=0.02)
    # Light label smoothing (0.03) prevents overconfident logits on noisy financial labels
    y5_s = y5 * 0.94 + 0.03
    y3_s = y3 * 0.94 + 0.03
    y1_s = y1 * 0.94 + 0.03
    loss = bce(pred[:, 0], y5_s) + 0.45 * bce(pred[:, 1], y3_s) + 0.25 * bce(pred[:, 2], y1_s)
    loss = loss + 3.0 * huber(pred[:, 3], r5 * 10.0) + 1.5 * huber(pred[:, 4], r3 * 10.0) + 1.0 * huber(pred[:, 5], v5 * 20.0)
    return loss


def train_torch_model(
    model_cls,
    seq_tr: np.ndarray, tab_tr: np.ndarray, mkt_tr: np.ndarray, targets_tr: tuple[np.ndarray, ...],
    seq_va: np.ndarray, tab_va: np.ndarray, mkt_va: np.ndarray, y5_va: np.ndarray,
    seq_te: np.ndarray, tab_te: np.ndarray, mkt_te: np.ndarray,
    device: str,
    seeds: tuple[int, ...] = (11, 29, 47),
    epochs: int = 28,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Train multi-seed deep model with early stopping on purged validation AUC/Brier."""
    va_probs_all = []
    te_probs_all = []
    states = []

    ds_tr = TensorDataset(
        torch.from_numpy(seq_tr),
        torch.from_numpy(tab_tr),
        torch.from_numpy(mkt_tr),
        *(torch.from_numpy(t) for t in targets_tr),
    )
    seq_va_t = torch.from_numpy(seq_va).to(device)
    tab_va_t = torch.from_numpy(tab_va).to(device)
    mkt_va_t = torch.from_numpy(mkt_va).to(device)
    seq_te_t = torch.from_numpy(seq_te).to(device)
    tab_te_t = torch.from_numpy(tab_te).to(device)
    mkt_te_t = torch.from_numpy(mkt_te).to(device)

    for seed in seeds:
        set_seed(seed)
        loader = DataLoader(ds_tr, batch_size=256, shuffle=True, drop_last=False)
        model = model_cls(seq_tr.shape[2], tab_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_score = -1e9
        best_state = None
        best_va_p = None
        for ep in range(epochs):
            model.train()
            for batch in loader:
                bs, bt, bm, by5, by3, by1, br5, br3, bv5 = [x.to(device) for x in batch]
                # Mild Gaussian jitter regularization
                bs = bs + 0.04 * torch.randn_like(bs)
                bt = bt + 0.04 * torch.randn_like(bt)
                opt.zero_grad()
                out = model(bs, bt, bm)
                loss = multitask_loss(out, by5, by3, by1, br5, br3, bv5)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.inference_mode():
                va_out = model(seq_va_t, tab_va_t, mkt_va_t)
                va_p = torch.sigmoid(va_out[:, 0]).cpu().numpy()
                va_p3 = torch.sigmoid(va_out[:, 1]).cpu().numpy()
            auc = roc_auc_score(y5_va, va_p) if len(np.unique(y5_va)) > 1 else 0.5
            brier = brier_score_loss(y5_va, va_p)
            score = auc - 0.5 * brier
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                best_va_p = np.column_stack([va_p, va_p3])

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        with torch.inference_mode():
            te_out = model(seq_te_t, tab_te_t, mkt_te_t)
            te_p = torch.sigmoid(te_out[:, 0]).cpu().numpy()
            te_p3 = torch.sigmoid(te_out[:, 1]).cpu().numpy()
        va_probs_all.append(best_va_p)
        te_probs_all.append(np.column_stack([te_p, te_p3]))
        states.append(best_state)

    return np.mean(va_probs_all, axis=0), np.mean(te_probs_all, axis=0), states


def fit_gbdt_suite(
    X_tr: np.ndarray, y5_tr: np.ndarray, y3_tr: np.ndarray, mkt_tr: np.ndarray,
    X_va: np.ndarray, y5_va: np.ndarray, y3_va: np.ndarray, mkt_va: np.ndarray,
    X_te: np.ndarray, mkt_te: np.ndarray,
    use_gpu: bool,
    save_models_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train pooled + market-id XGBoost GPU, CatBoost GPU, and LightGBM."""
    X_tr_m = np.column_stack([X_tr, mkt_tr])
    X_va_m = np.column_stack([X_va, mkt_va])
    X_te_m = np.column_stack([X_te, mkt_te])

    xgb_va, xgb_te = [], []
    cb_va, cb_te = [], []
    lgb_va, lgb_te = [], []
    saved = {"xgb": [], "cb": [], "lgb": []}

    for seed in (42, 101):
        # XGBoost GPU (5d & 3d)
        for y_t, y_v in ((y5_tr, y5_va), (y3_tr, y3_va)):
            xm = xgb.XGBClassifier(
                n_estimators=800,
                learning_rate=0.02,
                max_depth=3,
                min_child_weight=45,
                subsample=0.70,
                colsample_bytree=0.45,
                reg_alpha=4.0,
                reg_lambda=25.0,
                tree_method="hist",
                device="cuda" if use_gpu else "cpu",
                eval_metric="logloss",
                early_stopping_rounds=50,
                random_state=seed,
            )
            xm.fit(X_tr_m, y_t, eval_set=[(X_va_m, y_v)], verbose=False)
            xgb_va.append(xm.predict_proba(X_va_m)[:, 1])
            xgb_te.append(xm.predict_proba(X_te_m)[:, 1])
            if save_models_path is not None:
                saved["xgb"].append(xm)

        # CatBoost GPU (5d & 3d)
        for y_t, y_v in ((y5_tr, y5_va), (y3_tr, y3_va)):
            cm = cb.CatBoostClassifier(
                iterations=1000,
                learning_rate=0.025,
                depth=4,
                l2_leaf_reg=25.0,
                task_type="GPU" if use_gpu else "CPU",
                random_seed=seed,
                verbose=False,
            )
            cm.fit(X_tr_m, y_t, eval_set=(X_va_m, y_v), early_stopping_rounds=60, verbose=False)
            cb_va.append(cm.predict_proba(X_va_m)[:, 1])
            cb_te.append(cm.predict_proba(X_te_m)[:, 1])
            if save_models_path is not None:
                saved["cb"].append(cm)

        # LightGBM (5d & 3d)
        for y_t, y_v in ((y5_tr, y5_va), (y3_tr, y3_va)):
            lm = lgb.LGBMClassifier(
                n_estimators=800,
                learning_rate=0.02,
                num_leaves=11,
                max_depth=4,
                min_child_samples=50,
                subsample=0.7,
                subsample_freq=1,
                colsample_bytree=0.45,
                reg_alpha=4.0,
                reg_lambda=25.0,
                random_state=seed,
                n_jobs=4,
                verbose=-1,
            )
            lm.fit(X_tr_m, y_t, eval_set=[(X_va_m, y_v)], callbacks=[lgb.early_stopping(50, verbose=False)])
            lgb_va.append(lm.predict_proba(X_va_m)[:, 1])
            lgb_te.append(lm.predict_proba(X_te_m)[:, 1])
            if save_models_path is not None:
                saved["lgb"].append(lm)

    if save_models_path is not None:
        import pickle
        with open(save_models_path, "wb") as f:
            pickle.dump(saved, f)

    # Average seeds separately for 5d (even indices 0,2) and 3d (odd indices 1,3)
    def split_5_3(lst):
        p5 = np.mean(lst[0::2], axis=0)
        p3 = np.mean(lst[1::2], axis=0)
        return np.column_stack([p5, p3])

    va_gbdt = np.hstack([split_5_3(xgb_va), split_5_3(cb_va), split_5_3(lgb_va)])
    te_gbdt = np.hstack([split_5_3(xgb_te), split_5_3(cb_te), split_5_3(lgb_te)])
    return va_gbdt[:, [0, 2, 4]], te_gbdt[:, [0, 2, 4]], va_gbdt[:, [1, 3, 5]], te_gbdt[:, [1, 3, 5]]


def evaluate_market(df: pd.DataFrame, existing_df: pd.DataFrame, market_key: str) -> dict:
    sub = df[(df["market"] == market_key) & df["y_5d"].notna()].copy()
    ex = existing_df[existing_df["market"] == market_key][["date", "flag", "sell_flag", "score"]].copy()
    m = sub.merge(ex, on="date", how="left")
    m["flag"] = m["flag"].fillna(0).astype(int)
    m["sell_flag"] = m["sell_flag"].fillna(0).astype(int)

    def summarize(sub_df: pd.DataFrame, label: str) -> dict:
        y = sub_df["y_5d"].to_numpy(dtype=int)
        p = sub_df["p_ens_5d"].to_numpy(dtype=float)
        r5 = sub_df["ret_5d"].to_numpy(dtype=float)
        # Convert log return to simple % return
        sr5 = (np.exp(r5) - 1.0) * 100.0
        auc = float(roc_auc_score(y, p))
        brier = float(brier_score_loss(y, p))
        ll = float(log_loss(y, np.clip(p, 1e-5, 1 - 1e-5)))
        base_rate = float(np.mean(y))
        base_ret = float(np.mean(sr5))

        # Top-quantile BUY precision and Bottom-quantile SELL precision
        buy_tiers = {}
        for pct in (10, 15, 20, 25):
            thr = float(np.quantile(p, 1.0 - pct / 100.0))
            sel = p >= thr
            buy_tiers[f"top_{pct}pct"] = {
                "n": int(sel.sum()),
                "hit": round(float(np.mean(y[sel])) * 100, 2),
                "avg_ret5_pct": round(float(np.mean(sr5[sel])), 3),
            }

        sell_tiers = {}
        for pct in (5, 10, 15):
            thr = float(np.quantile(p, pct / 100.0))
            sel = p <= thr
            sell_tiers[f"bot_{pct}pct"] = {
                "n": int(sel.sum()),
                "sell_hit": round(float(np.mean(1 - y[sel])) * 100, 2),
                "avg_short_ret5_pct": round(float(np.mean(-sr5[sel])), 3),
            }

        # Matched call count to existing forecast-log BUY & SELL signals
        ex_buy = sub_df["flag"] == 1
        ex_sell = sub_df["sell_flag"] == 1
        n_ex_buy = int(ex_buy.sum())
        n_ex_sell = int(ex_sell.sum())
        matched_buy = {}
        if n_ex_buy > 0:
            top_idx = np.argsort(p)[::-1][:n_ex_buy]
            matched_buy = {
                "existing_n": n_ex_buy,
                "existing_hit": round(float(np.mean(y[ex_buy])) * 100, 2),
                "existing_avg_ret5_pct": round(float(np.mean(sr5[ex_buy])), 3),
                "ml_matched_hit": round(float(np.mean(y[top_idx])) * 100, 2),
                "ml_matched_avg_ret5_pct": round(float(np.mean(sr5[top_idx])), 3),
                "resonance_n": int((ex_buy & (p >= np.median(p))).sum()),
                "resonance_hit": round(float(np.mean(y[ex_buy & (p >= np.median(p))])) * 100, 2) if (ex_buy & (p >= np.median(p))).any() else None,
            }
        matched_sell = {}
        if n_ex_sell > 0:
            bot_idx = np.argsort(p)[:n_ex_sell]
            matched_sell = {
                "existing_n": n_ex_sell,
                "existing_sell_hit": round(float(np.mean(1 - y[ex_sell])) * 100, 2),
                "ml_matched_sell_hit": round(float(np.mean(1 - y[bot_idx])) * 100, 2),
                "ml_matched_short_ret5_pct": round(float(np.mean(-sr5[bot_idx])), 3),
            }

        # Individual model AUCs
        model_aucs = {}
        for col in ("p_trans_5d", "p_tcn_5d", "p_xgb_5d", "p_cb_5d", "p_lgb_5d", "p_ens_5d"):
            model_aucs[col] = {
                "auc": round(float(roc_auc_score(y, sub_df[col])), 4),
                "brier": round(float(brier_score_loss(y, sub_df[col])), 4),
            }

        return {
            "period": label,
            "n_days": len(sub_df),
            "base_rate_pct": round(base_rate * 100, 2),
            "base_avg_ret5_pct": round(base_ret, 3),
            "ensemble_auc": round(auc, 4),
            "ensemble_brier": round(brier, 4),
            "ensemble_logloss": round(ll, 4),
            "model_breakdown": model_aucs,
            "buy_tiers": buy_tiers,
            "sell_tiers": sell_tiers,
            "vs_existing_buy": matched_buy,
            "vs_existing_sell": matched_sell,
        }

    return {
        "2015_2026": summarize(m[m["date"] >= "2015-01-01"], "2015-2026 OOS"),
        "2020_2026": summarize(m[m["date"] >= "2020-01-01"], "2020-2026 OOS"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=Path("/content/forecast_ml/data/forecast.db"))
    parser.add_argument("--events", type=Path, default=Path("/content/forecast_ml/data/events.json"))
    parser.add_argument("--news", type=Path, default=Path("/content/forecast_ml/artifacts/daily_news_feats.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/forecast_ml/artifacts"))
    args = parser.parse_args()

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_gpu = device == "cuda"
    print(f"Training on device={device}", flush=True)

    bars = load_bars(args.db)
    existing_sig = load_existing_signals(args.db)
    cross_df, bge_cols = compute_cross_asset_daily(bars, args.events, args.news)

    datasets = {}
    for m_idx, (m_key, sym) in enumerate(MARKETS):
        d = build_market_dataset(m_key, sym, bars, cross_df, bge_cols, seq_len=60)
        d["mkt_id"] = np.full(len(d["dates"]), m_idx, dtype=np.int64)
        datasets[m_key] = d
        print(f"Built {m_key} ({sym}): {len(d['dates'])} total rows, {int(np.isfinite(d['y_5d']).sum())} resolved", flush=True)

    # Concatenate pooled arrays for walk-forward training
    def concat_fields(field: str):
        return np.concatenate([datasets[k][field] for k, _ in MARKETS], axis=0)

    all_dates = concat_fields("dates")
    all_tdates = concat_fields("target_dates")
    all_mkt_names = np.concatenate([np.full(len(datasets[k]["dates"]), k) for k, _ in MARKETS])
    all_mkt_id = concat_fields("mkt_id")
    all_X_tab = concat_fields("X_tab")
    all_bge = concat_fields("bge")
    all_seqs = concat_fields("seqs")
    all_y5 = concat_fields("y_5d")
    all_y3 = concat_fields("y_3d")
    all_y1 = concat_fields("y_1d")
    all_r5 = concat_fields("ret_5d")
    all_r3 = concat_fields("ret_3d")
    all_v5 = concat_fields("vol_5d")

    valid_mask = (
        (all_dates >= "2008-06-01")
        & np.isfinite(all_y5)
        & np.isfinite(all_y3)
        & np.isfinite(all_y1)
        & np.isfinite(all_r5)
        & np.isfinite(all_r3)
        & np.isfinite(all_v5)
    )

    oos_records = []
    hist_va_X = []
    hist_va_y = []

    for year in range(2015, 2027):
        split_start = f"{year}-01-01"
        split_end = f"{year + 1}-01-01"
        val_start = f"{year - 1}-01-01"

        # Purged train (< val_start with target < val_start), purged val ([val_start, split_start) with target < split_start)
        tr_idx = np.where(valid_mask & (all_dates < val_start) & (all_tdates < val_start))[0]
        va_idx = np.where(valid_mask & (all_dates >= val_start) & (all_dates < split_start) & (all_tdates < split_start))[0]
        te_idx = np.where(valid_mask & (all_dates >= split_start) & (all_dates < split_end))[0]
        if len(te_idx) == 0:
            continue

        # Fit PCA(12) on BGE news embeddings strictly on tr_idx (zero leakage!)
        pca = PCA(n_components=12, random_state=42)
        bge_tr = pca.fit_transform(all_bge[tr_idx])
        bge_va = pca.transform(all_bge[va_idx])
        bge_te = pca.transform(all_bge[te_idx])

        # GBDT uses raw tabular + PCA news (tree models preserve NaNs!)
        X_tr_raw = np.hstack([all_X_tab[tr_idx], bge_tr]).astype(np.float32)
        X_va_raw = np.hstack([all_X_tab[va_idx], bge_va]).astype(np.float32)
        X_te_raw = np.hstack([all_X_tab[te_idx], bge_te]).astype(np.float32)

        # Neural nets use RobustScaler + clip[-6, 6] + zero-impute NaNs, fit ONLY on tr_idx!
        med = np.nanmedian(X_tr_raw, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        def impute(arr):
            out = arr.copy()
            inds = np.where(~np.isfinite(out))
            out[inds] = np.take(med, inds[1])
            return out

        scaler = RobustScaler()
        X_tr_nn = np.clip(scaler.fit_transform(impute(X_tr_raw)), -6.0, 6.0).astype(np.float32)
        X_va_nn = np.clip(scaler.transform(impute(X_va_raw)), -6.0, 6.0).astype(np.float32)
        X_te_nn = np.clip(scaler.transform(impute(X_te_raw)), -6.0, 6.0).astype(np.float32)

        # Also clip sequence inputs gently
        S_tr = np.clip(all_seqs[tr_idx], -8.0, 8.0)
        S_va = np.clip(all_seqs[va_idx], -8.0, 8.0)
        S_te = np.clip(all_seqs[te_idx], -8.0, 8.0)

        targets_tr = (all_y5[tr_idx], all_y3[tr_idx], all_y1[tr_idx], all_r5[tr_idx], all_r3[tr_idx], all_v5[tr_idx])

        va_trans, te_trans, _ = train_torch_model(
            CrossAssetTransformer,
            S_tr, X_tr_nn, all_mkt_id[tr_idx], targets_tr,
            S_va, X_va_nn, all_mkt_id[va_idx], all_y5[va_idx],
            S_te, X_te_nn, all_mkt_id[te_idx],
            device=device,
        )
        va_tcn, te_tcn, _ = train_torch_model(
            PatchTCNBiGRU,
            S_tr, X_tr_nn, all_mkt_id[tr_idx], targets_tr,
            S_va, X_va_nn, all_mkt_id[va_idx], all_y5[va_idx],
            S_te, X_te_nn, all_mkt_id[te_idx],
            device=device,
        )
        va_gbdt5, te_gbdt5, va_gbdt3, te_gbdt3 = fit_gbdt_suite(
            X_tr_raw, all_y5[tr_idx], all_y3[tr_idx], all_mkt_id[tr_idx],
            X_va_raw, all_y5[va_idx], all_y3[va_idx], all_mkt_id[va_idx],
            X_te_raw, all_mkt_id[te_idx],
            use_gpu=use_gpu,
        )

        # Stack predictions for 5d: [trans, tcn, xgb, cb, lgb]
        va_stack = np.column_stack([va_trans[:, 0], va_tcn[:, 0], va_gbdt5])
        te_stack = np.column_stack([te_trans[:, 0], te_tcn[:, 0], te_gbdt5])
        hist_va_X.append(va_stack)
        hist_va_y.append(all_y5[va_idx])

        # Causal meta-calibration fit ONLY on accumulated past validation folds (<= year-1)!
        meta_X = np.vstack(hist_va_X)
        meta_y = np.concatenate(hist_va_y)
        meta = LogisticRegression(C=0.5, penalty="l2")
        meta.fit(meta_X, meta_y)
        # Blend regularized logistic stack + equal-weight rank-safe mean
        p_meta = meta.predict_proba(te_stack)[:, 1]
        p_mean = te_stack.mean(axis=1)
        p_ens_5d = 0.55 * p_mean + 0.45 * p_meta
        p_ens_3d = 0.5 * (0.5 * (te_trans[:, 1] + te_tcn[:, 1]) + te_gbdt3.mean(axis=1))

        te_auc = roc_auc_score(all_y5[te_idx], p_ens_5d)
        print(f"Fold {year} OOS: n={len(te_idx)} AUC={te_auc:.4f} (Trans={roc_auc_score(all_y5[te_idx], te_trans[:,0]):.4f}, TCN={roc_auc_score(all_y5[te_idx], te_tcn[:,0]):.4f}, XGB={roc_auc_score(all_y5[te_idx], te_gbdt5[:,0]):.4f}, CB={roc_auc_score(all_y5[te_idx], te_gbdt5[:,1]):.4f}, LGB={roc_auc_score(all_y5[te_idx], te_gbdt5[:,2]):.4f})", flush=True)

        for j, idx in enumerate(te_idx):
            oos_records.append(
                {
                    "market": all_mkt_names[idx],
                    "date": all_dates[idx],
                    "target_date": all_tdates[idx],
                    "y_5d": int(all_y5[idx]),
                    "y_3d": int(all_y3[idx]),
                    "ret_5d": float(all_r5[idx]),
                    "ret_3d": float(all_r3[idx]),
                    "p_trans_5d": float(te_trans[j, 0]),
                    "p_tcn_5d": float(te_tcn[j, 0]),
                    "p_xgb_5d": float(te_gbdt5[j, 0]),
                    "p_cb_5d": float(te_gbdt5[j, 1]),
                    "p_lgb_5d": float(te_gbdt5[j, 2]),
                    "p_ens_5d": float(p_ens_5d[j]),
                    "p_ens_3d": float(p_ens_3d[j]),
                }
            )

    oos_df = pd.DataFrame(oos_records).sort_values(["market", "date"]).reset_index(drop=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    oos_df.to_parquet(args.out_dir / "ml_oos_predictions.parquet", index=False)

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0) if use_gpu else "cpu",
        "elapsed_sec": round(time.time() - t0, 1),
        "markets": {
            m_key: evaluate_market(oos_df, existing_sig, m_key)
            for m_key, _ in MARKETS
        },
    }

    # Final full-data production model (train <= last resolved date, validate on 2025, score latest unresolved days!)
    tr_full = np.where(valid_mask & (all_dates < "2025-07-01") & (all_tdates < "2025-07-01"))[0]
    va_full = np.where(valid_mask & (all_dates >= "2025-07-01"))[0]
    latest_idx = []
    for m_key, _ in MARKETS:
        d = datasets[m_key]
        offset = sum(len(datasets[k]["dates"]) for k, _ in MARKETS if k < m_key) if False else 0
    # Compute exact start offsets cleanly
    offsets = {}
    cur_off = 0
    for m_key, _ in MARKETS:
        offsets[m_key] = cur_off
        cur_off += len(datasets[m_key]["dates"])
    for m_key, _ in MARKETS:
        n_m = len(datasets[m_key]["dates"])
        for j in range(max(0, n_m - 5), n_m):
            latest_idx.append(offsets[m_key] + j)
    latest_idx = np.array(latest_idx, dtype=np.int64)

    pca_f = PCA(n_components=12, random_state=42)
    bge_tr_f = pca_f.fit_transform(all_bge[tr_full])
    bge_va_f = pca_f.transform(all_bge[va_full])
    bge_lt_f = pca_f.transform(all_bge[latest_idx])

    X_tr_f = np.hstack([all_X_tab[tr_full], bge_tr_f]).astype(np.float32)
    X_va_f = np.hstack([all_X_tab[va_full], bge_va_f]).astype(np.float32)
    X_lt_f = np.hstack([all_X_tab[latest_idx], bge_lt_f]).astype(np.float32)

    med_f = np.nanmedian(X_tr_f, axis=0)
    med_f = np.where(np.isfinite(med_f), med_f, 0.0)
    def impute_f(arr):
        out = arr.copy()
        inds = np.where(~np.isfinite(out))
        out[inds] = np.take(med_f, inds[1])
        return out
    scaler_f = RobustScaler()
    X_tr_f_nn = np.clip(scaler_f.fit_transform(impute_f(X_tr_f)), -6.0, 6.0).astype(np.float32)
    X_va_f_nn = np.clip(scaler_f.transform(impute_f(X_va_f)), -6.0, 6.0).astype(np.float32)
    X_lt_f_nn = np.clip(scaler_f.transform(impute_f(X_lt_f)), -6.0, 6.0).astype(np.float32)

    S_tr_f = np.clip(all_seqs[tr_full], -8.0, 8.0)
    S_va_f = np.clip(all_seqs[va_full], -8.0, 8.0)
    S_lt_f = np.clip(all_seqs[latest_idx], -8.0, 8.0)
    targets_f = (all_y5[tr_full], all_y3[tr_full], all_y1[tr_full], all_r5[tr_full], all_r3[tr_full], all_v5[tr_full])

    va_tr_f, lt_tr_f, trans_states = train_torch_model(
        CrossAssetTransformer,
        S_tr_f, X_tr_f_nn, all_mkt_id[tr_full], targets_f,
        S_va_f, X_va_f_nn, all_mkt_id[va_full], all_y5[va_full],
        S_lt_f, X_lt_f_nn, all_mkt_id[latest_idx],
        device=device,
    )
    va_tcn_f, lt_tcn_f, tcn_states = train_torch_model(
        PatchTCNBiGRU,
        S_tr_f, X_tr_f_nn, all_mkt_id[tr_full], targets_f,
        S_va_f, X_va_f_nn, all_mkt_id[va_full], all_y5[va_full],
        S_lt_f, X_lt_f_nn, all_mkt_id[latest_idx],
        device=device,
    )
    va_g5_f, lt_g5_f, va_g3_f, lt_g3_f = fit_gbdt_suite(
        X_tr_f, all_y5[tr_full], all_y3[tr_full], all_mkt_id[tr_full],
        X_va_f, all_y5[va_full], all_y3[va_full], all_mkt_id[va_full],
        X_lt_f, all_mkt_id[latest_idx],
        use_gpu=use_gpu,
        save_models_path=args.out_dir / "ml_gbdt_models.pkl",
    )

    lt_stack = np.column_stack([lt_tr_f[:, 0], lt_tcn_f[:, 0], lt_g5_f])
    meta_f = LogisticRegression(C=0.5, penalty="l2")
    meta_f.fit(np.vstack([*hist_va_X, np.column_stack([va_tr_f[:, 0], va_tcn_f[:, 0], va_g5_f])]),
               np.concatenate([*hist_va_y, all_y5[va_full]]))
    lt_ens_5d = 0.55 * lt_stack.mean(axis=1) + 0.45 * meta_f.predict_proba(lt_stack)[:, 1]
    lt_ens_3d = 0.5 * (0.5 * (lt_tr_f[:, 1] + lt_tcn_f[:, 1]) + lt_g3_f.mean(axis=1))

    latest_preds = []
    for k, idx in enumerate(latest_idx):
        latest_preds.append(
            {
                "market": all_mkt_names[idx],
                "date": all_dates[idx],
                "p_ens_5d": round(float(lt_ens_5d[k]), 4),
                "p_ens_3d": round(float(lt_ens_3d[k]), 4),
                "p_trans_5d": round(float(lt_tr_f[k, 0]), 4),
                "p_tcn_5d": round(float(lt_tcn_f[k, 0]), 4),
                "p_xgb_5d": round(float(lt_g5_f[k, 0]), 4),
                "p_cb_5d": round(float(lt_g5_f[k, 1]), 4),
                "p_lgb_5d": round(float(lt_g5_f[k, 2]), 4),
                "actual_y_5d": int(all_y5[idx]) if np.isfinite(all_y5[idx]) else None,
            }
        )
    report["latest_signals"] = latest_preds

    # Save neural checkpoints + preprocessors
    torch.save(
        {
            "trans_states": trans_states,
            "tcn_states": tcn_states,
            "seq_dim": S_tr_f.shape[2],
            "tab_dim": X_tr_f_nn.shape[1],
            "pca_components": pca_f.components_,
            "pca_mean": pca_f.mean_,
            "scaler_center": scaler_f.center_,
            "scaler_scale": scaler_f.scale_,
            "impute_med": med_f,
            "meta_coef": meta_f.coef_,
            "meta_intercept": meta_f.intercept_,
            "tab_cols": datasets["ssec"]["tab_cols"],
            "seq_cols": datasets["ssec"]["seq_cols"],
        },
        args.out_dir / "ml_ensemble_bundle.pt",
    )

    (args.out_dir / "ml_benchmark_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
