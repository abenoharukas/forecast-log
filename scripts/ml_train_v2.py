#!/usr/bin/env python3
"""[DEPRECATED — Historical Trial #02 (V2), Archived Only; DO NOT USE FOR PRODUCTION]
Replaced by `scripts/ml_train_v6_kronos.py` (`V6.2`) + `scripts/ml_train_v4_sniper.py` (`V4`).
Its 100% stationarity and Purged Walk-Forward framework were adopted, while its 80-column wide table
was pruned and superseded by V3–V6.2 pure-NumPy two-stage meta-ensembles. See README.md.

Original docstring:
V2 Specialist Stationary Purged-CV Quant-Deep Ensemble on GPU (SSEC, QQQ, SPY).

Key upgrades over V1:
  1. 100% Stationary features: replaces all raw levels (TNX, VIX, SKEW, CNY) with
     trailing 252-day & expanding Z-scores + domain interaction features.
  2. Market-Specialist models per target (ssec, qqq, spy) so A-share policy/ETF/FX
     mean-reversion dynamics never collide with US tech/macro momentum dynamics.
  3. 5-Fold Purged Time-Blocked CV inside every walk-forward step (date < Y):
     - Uses 100% of historical data right up to T-5 days before year Y (no wasted year!)
     - Magnitude/Sharpe-weighted loss (weights big 5d moves higher than 0.05% noise)
     - Produces full causal OOF predictions per market to fit non-negative meta-weights
       and strictly causal ex-ante quantile thresholds (zero threshold leakage!).
  4. Dual operational modes:
     - Pre-Open (strictly bar.date < T, usable the night before / next session)
     - At-Open 09:30 (adds normalized T open gap ln(Open[T]/Close[T-1])/sigma_20,
       matching forecast-log's exact 09:30 entry + gap_veto information set).
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
import json
import math
from pathlib import Path
import pickle
import sqlite3
import time
import warnings

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb

warnings.filterwarnings("ignore")

MARKETS = (
    ("ssec", "000001.SS"),
    ("qqq", "QQQ"),
    ("spy", "SPY"),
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


def roll_zscore(arr: np.ndarray, w: int = 252, min_p: int = 40) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan)
    for i in range(min_p - 1, n):
        lo = max(0, i - w + 1)
        win = arr[lo : i + 1]
        fin = win[np.isfinite(win)]
        if len(fin) >= min_p and np.isfinite(arr[i]):
            sd = float(np.std(fin))
            if sd > 1e-10:
                out[i] = (float(arr[i]) - float(np.mean(fin))) / sd
    return out


def expanding_z_arr(values: np.ndarray, min_periods: int = 120) -> np.ndarray:
    out = np.full(len(values), np.nan)
    s_sum = 0.0
    s_sq = 0.0
    cnt = 0
    for i, val in enumerate(values):
        if np.isfinite(val):
            v = float(val)
            s_sum += v
            s_sq += v * v
            cnt += 1
            if cnt >= min_periods:
                mean = s_sum / cnt
                var = max(0.0, s_sq / cnt - mean * mean)
                sd = math.sqrt(var)
                if sd > 1e-12:
                    out[i] = (v - mean) / sd
    return out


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

    r2, r3, r5, r10, r20, r60, r120, r252 = (ret_k(k) for k in (2, 3, 5, 10, 20, 60, 120, 252))

    s3 = np.where(sig20 > 1e-8, r3 / (math.sqrt(3.0) * sig20), np.nan)
    s5 = np.where(sig20 > 1e-8, r5 / (math.sqrt(5.0) * sig20), np.nan)
    s10 = np.where(sig20 > 1e-8, r10 / (math.sqrt(10.0) * sig20), np.nan)
    s20 = np.where(sig20 > 1e-8, r20 / (math.sqrt(20.0) * sig20), np.nan)

    log_v = np.where(v > 0, np.log(v), np.nan)
    vol_z20 = roll_zscore(log_v, 20, 20)
    vol_z60 = roll_zscore(log_v, 60, 30)

    with np.errstate(divide="ignore", invalid="ignore"):
        intraday = np.where((o > 0) & (c > 0) & (sig20 > 1e-8), np.log(c / o) / sig20, np.nan)
        hl_range = np.where((h > 0) & (l > 0) & (h >= l) & (sig20 > 1e-8), np.log(h / l) / sig20, np.nan)
        close_loc = np.where((h > l), (c - l) / (h - l) - 0.5, 0.0)

    rsi14 = np.full(n, np.nan)
    gains = np.where(ret1 > 0, ret1, 0.0)
    losses = np.where(ret1 < 0, -ret1, 0.0)
    for i in range(14, n):
        gm = float(np.mean(gains[i - 13 : i + 1]))
        lm = float(np.mean(losses[i - 13 : i + 1]))
        if gm + lm > 1e-12:
            rsi14[i] = gm / (gm + lm) - 0.5

    dd60 = np.full(n, np.nan)
    dd252 = np.full(n, np.nan)
    ma20_z = np.full(n, np.nan)
    ma60_z = np.full(n, np.nan)
    for i in range(20, n):
        if np.isfinite(sig20[i]) and sig20[i] > 1e-8:
            ma20_z[i] = (log_c[i] - float(np.mean(log_c[i - 19 : i + 1]))) / (math.sqrt(20.0) * sig20[i])
    for i in range(59, n):
        if np.isfinite(sig20[i]) and sig20[i] > 1e-8:
            dd60[i] = (log_c[i] - float(np.max(log_c[i - 59 : i + 1]))) / (math.sqrt(20.0) * sig20[i])
            ma60_z[i] = (log_c[i] - float(np.mean(log_c[i - 59 : i + 1]))) / (math.sqrt(60.0) * sig20[i])
    for i in range(251, n):
        if np.isfinite(sig60[i]) and sig60[i] > 1e-8:
            dd252[i] = (log_c[i] - float(np.max(log_c[i - 251 : i + 1]))) / (math.sqrt(60.0) * sig60[i])

    # Explicit domain interaction indicators (stationary!)
    stretch_weak_vol = np.where((s5 >= 1.25) & (vol_z20 < 0.8), s5 - 1.0, 0.0)
    oversold_pit = np.where(s5 <= -1.25, -s5 - 1.0, 0.0)

    return pd.DataFrame(
        {
            "date": g["date"].values,
            "close": c,
            "open": o,
            "sig20_raw": sig20,
            "ret1_z": np.where(sig20 > 1e-8, ret1 / sig20, np.nan),
            "ret2_z": np.where(sig20 > 1e-8, r2 / (math.sqrt(2.0) * sig20), np.nan),
            "s3": s3,
            "s5": s5,
            "s10": s10,
            "s20": s20,
            "ret60": r60,
            "ret120": r120,
            "ret252": r252,
            "sig20_z252": roll_zscore(np.where(sig20 > 0, np.log(sig20), np.nan), 252, 40),
            "vol_ratio_5_20": np.where(sig20 > 1e-8, sig5 / sig20, np.nan),
            "vol_ratio_20_60": np.where(sig60 > 1e-8, sig20 / sig60, np.nan),
            "vol_z20": vol_z20,
            "vol_z60": vol_z60,
            "s5_vol_z20": s5 * vol_z20,
            "stretch_weak_vol": stretch_weak_vol,
            "oversold_pit": oversold_pit,
            "intraday": intraday,
            "hl_range": hl_range,
            "close_loc": close_loc,
            "rsi14": rsi14,
            "dd60": dd60,
            "dd252": dd252,
            "ma20_z": ma20_z,
            "ma60_z": ma60_z,
        }
    )


def compute_cross_asset_daily(bars: dict[str, pd.DataFrame], events_path: Path, news_path: Path) -> tuple[pd.DataFrame, list[str]]:
    all_dates = sorted(set(bars["SPY"]["date"]).union(set(bars["000001.SS"]["date"])))
    base = pd.DataFrame({"date": all_dates})
    n = len(all_dates)

    def ffill_col(sym: str, col: str = "close") -> np.ndarray:
        df = bars[sym][["date", col]].rename(columns={col: "val"})
        return base.merge(df, on="date", how="left")["val"].ffill().to_numpy(dtype=np.float64)

    def ffill_dv(sym: str) -> np.ndarray:
        df = bars[sym].copy()
        df["dv"] = df["close"] * df["volume"]
        return base.merge(df[["date", "dv"]], on="date", how="left")["dv"].ffill().to_numpy(dtype=np.float64)

    tnx, fvx, dxy = ffill_col("^TNX"), ffill_col("^FVX"), ffill_col("DX-Y.NYB")
    hyg, tlt, shy = ffill_col("HYG"), ffill_col("TLT"), ffill_col("SHY")
    vix, vix3m, vix9d, vvix, vxn, skew = (
        ffill_col("^VIX"), ffill_col("^VIX3M"), ffill_col("^VIX9D"),
        ffill_col("^VVIX"), ffill_col("^VXN"), ffill_col("^SKEW"),
    )
    uso, dbc, gold = ffill_col("USO"), ffill_col("DBC"), ffill_col("GC=F")
    rsp, spy, qqq = ffill_col("RSP"), ffill_col("SPY"), ffill_col("QQQ")
    fxi, ashr, cny = ffill_col("FXI"), ffill_col("ASHR"), ffill_col("CNY=X")

    def sdiff(arr: np.ndarray, k: int) -> np.ndarray:
        out = np.full(n, np.nan)
        out[k:] = arr[k:] - arr[:-k]
        return out

    def slret(arr: np.ndarray, k: int) -> np.ndarray:
        out = np.full(n, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            l = np.where(arr > 0, np.log(arr), np.nan)
        out[k:] = l[k:] - l[:-k]
        return out

    vix_offset = np.full(n, np.nan)
    for i in range(252, n):
        win = vix[i - 251 : i + 1]
        if np.all(np.isfinite(win)) and np.median(win) > 0:
            vix_offset[i] = math.log(vix[i] / float(np.median(win)))

    f1 = -expanding_z_arr(sdiff(tnx, 20), 120)
    f2 = -expanding_z_arr(sdiff(tnx, 5), 120)
    f3 = -expanding_z_arr(slret(dxy, 20), 120)
    f4 = expanding_z_arr(slret(hyg / np.where(tlt > 0, tlt, np.nan), 20), 120)
    f5 = expanding_z_arr(vix_offset, 120)
    stacked = np.column_stack([f1, f2, f3, f4, f5])
    comp5 = np.where(np.isnan(stacked).any(axis=1), np.nan, stacked.mean(axis=1))

    comp5_pct = np.full(n, np.nan)
    hist_c = []
    for i, val in enumerate(comp5):
        if np.isfinite(val):
            hist_c.append(float(val))
            if len(hist_c) >= 120:
                comp5_pct[i] = float(np.mean(np.asarray(hist_c) <= val))

    dv_sh, dv_sds, dv_psq, dv_qid = ffill_dv("SH"), ffill_dv("SDS"), ffill_dv("PSQ"), ffill_dv("QID")
    dv_spy, dv_qqq = ffill_dv("SPY"), ffill_dv("QQQ")
    sr_us = (dv_sh + 2.0 * dv_sds + dv_psq + 2.0 * dv_qid) / np.where((dv_spy + dv_qqq) > 0, dv_spy + dv_qqq, np.nan)
    sr_spy = (dv_sh + 2.0 * dv_sds) / np.where(dv_spy > 0, dv_spy, np.nan)
    sr_qqq = (dv_psq + 2.0 * dv_qid) / np.where(dv_qqq > 0, dv_qqq, np.nan)

    ssec_df = bars["000001.SS"][["date", "close", "volume"]].copy()
    ssec_df["ssec_dv"] = ssec_df["close"] * ssec_df["volume"]
    huijin_cols = []
    for sym in ("510300.SS", "510050.SS", "510500.SS", "159919.SZ"):
        edf = bars[sym][["date", "close", "volume"]].copy()
        edf["etf_dv"] = edf["close"] * edf["volume"]
        m = ssec_df.merge(edf[["date", "etf_dv"]], on="date", how="inner")
        m["ratio"] = np.log(m["etf_dv"] / np.where(m["ssec_dv"] > 0, m["ssec_dv"], np.nan))
        z = roll_zscore(m["ratio"].to_numpy(dtype=np.float64), 20, 20)
        base = base.merge(pd.DataFrame({"date": m["date"].values, sym: z}), on="date", how="left")
        base[sym] = base[sym].ffill()
        huijin_cols.append(sym)
    h_mat = base[huijin_cols].to_numpy(dtype=np.float64)
    h_act = np.sum(np.isfinite(h_mat), axis=1).astype(np.float64)
    h_mean = np.full(n, 0.0)
    h_max = np.full(n, 0.0)
    has_h = h_act > 0
    h_mean[has_h] = np.nanmean(h_mat[has_h], axis=1)
    h_max[has_h] = np.nanmax(h_mat[has_h], axis=1)

    cal = json.loads(events_path.read_text())["calendar"]
    def ev_prox(ev_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
        ords = sorted(pd.Timestamp(d).toordinal() for d in ev_list)
        dto = np.full(n, 30.0)
        dsi = np.full(n, 30.0)
        for i, d_str in enumerate(all_dates):
            cur = pd.Timestamp(d_str).toordinal()
            p = bisect_left(ords, cur)
            if p < len(ords):
                dto[i] = min(30.0, float(ords[p] - cur))
            if p > 0:
                dsi[i] = min(30.0, float(cur - ords[p - 1]))
        return dto, dsi

    to_cpi, _ = ev_prox(cal["cpi"])
    to_nfp, _ = ev_prox(cal["nfp"])
    to_fomc, _ = ev_prox(cal["fomc"])

    hyg_tlt = hyg / np.where(tlt > 0, tlt, np.nan)
    tlt_shy = tlt / np.where(shy > 0, shy, np.nan)
    rsp_spy = rsp / np.where(spy > 0, spy, np.nan)
    qqq_spy = qqq / np.where(spy > 0, spy, np.nan)

    # Strictly stationary z-scores instead of raw levels!
    tnx_d5 = sdiff(tnx, 5)
    uso_r20 = slret(uso, 20)
    short_z20_us = roll_zscore( np.where(sr_us > 0, np.log(sr_us), np.nan), 20, 20)

    feat_df = pd.DataFrame(
        {
            "date": all_dates,
            "comp5": comp5,
            "comp5_pct": comp5_pct,
            "f1_tnx20": f1,
            "f2_tnx5": f2,
            "f3_dxy20": f3,
            "f4_hygtlt20": f4,
            "f5_vix_off": f5,
            "tnx_z252": roll_zscore(tnx, 252, 40),
            "tnx_d1": sdiff(tnx, 1),
            "tnx_d5": tnx_d5,
            "tnx_d20": sdiff(tnx, 20),
            "tnx_surge_veto": (tnx_d5 >= 0.15).astype(np.float64),
            "curve_z252": roll_zscore(tnx - fvx, 252, 40),
            "curve_d20": sdiff(tnx - fvx, 20),
            "dxy_r5": slret(dxy, 5),
            "dxy_r20": slret(dxy, 20),
            "hyg_tlt_r5": slret(hyg_tlt, 5),
            "hyg_tlt_r20": slret(hyg_tlt, 20),
            "tlt_shy_r5": slret(tlt_shy, 5),
            "tlt_shy_r20": slret(tlt_shy, 20),
            "vix_z252": roll_zscore(np.where(vix > 0, np.log(vix), np.nan), 252, 40),
            "vix_offset": vix_offset,
            "vix_d5": slret(vix, 5),
            "vix_term": np.log(np.where((vix > 0) & (vix3m > 0), vix / vix3m, np.nan)),
            "vix_short_term": np.log(np.where((vix9d > 0) & (vix > 0), vix9d / vix, np.nan)),
            "vxn_vix": np.log(np.where((vxn > 0) & (vix > 0), vxn / vix, np.nan)),
            "vvix_z20": roll_zscore(np.where(vvix > 0, np.log(vvix), np.nan), 20, 20),
            "skew_z252": roll_zscore(skew, 252, 40),
            "skew_tail_veto": (skew >= 145.0).astype(np.float64),
            "uso_r5": slret(uso, 5),
            "uso_r20": uso_r20,
            "oil_surge_veto": (uso_r20 >= math.log(1.12)).astype(np.float64),
            "dbc_r20": slret(dbc, 20),
            "gold_r5": slret(gold, 5),
            "gold_r20": slret(gold, 20),
            "rsp_spy_r5": slret(rsp_spy, 5),
            "rsp_spy_r20": slret(rsp_spy, 20),
            "qqq_spy_r5": slret(qqq_spy, 5),
            "qqq_spy_r20": slret(qqq_spy, 20),
            "fxi_r1": slret(fxi, 1),
            "fxi_r5": slret(fxi, 5),
            "fxi_r20": slret(fxi, 20),
            "ashr_r1": slret(ashr, 1),
            "ashr_r5": slret(ashr, 5),
            "cny_r1": slret(cny, 1),
            "cny_r5": slret(cny, 5),
            "cny_r20": slret(cny, 20),
            "cny_z252": roll_zscore(cny, 252, 40),
            "short_z20_us": short_z20_us,
            "short_z20_spy": roll_zscore(np.where(sr_spy > 0, np.log(sr_spy), np.nan), 20, 20),
            "short_z20_qqq": roll_zscore(np.where(sr_qqq > 0, np.log(sr_qqq), np.nan), 20, 20),
            "huijin_mean_z20": h_mean,
            "huijin_max_z20": h_max,
            "huijin_buy_trig": ((h_act >= 3) & (h_mean >= 1.5)).astype(np.float64),
            "cal_cpi_win": ((to_cpi <= 3.0) & (comp5_pct >= 0.5)).astype(np.float64),
            "cal_nfp_win": ((to_nfp >= 3.0) & (to_nfp <= 7.0) & (comp5_pct >= 0.5)).astype(np.float64),
            "is_fomc_eve": (to_fomc <= 1.0).astype(np.float64),
            "spy_r1": slret(spy, 1),
            "spy_r5": slret(spy, 5),
            "qqq_r1": slret(qqq, 1),
            "qqq_r5": slret(qqq, 5),
        }
    )

    news_df = pd.read_parquet(news_path).rename(columns={"as_of": "date"})
    bge_cols = [c for c in news_df.columns if c.startswith("bge_")]
    fin_cols = ["fin_pos_mean", "fin_neg_mean", "fin_sent_mean", "fin_sent_std", "fin_neg_max"]
    merged = feat_df.merge(news_df[["date", *fin_cols, *bge_cols]], on="date", how="left")
    for col in fin_cols:
        merged[col] = merged[col].ffill(limit=3).fillna(0.0)
    merged["fin_sent_z60"] = roll_zscore(merged["fin_sent_mean"].to_numpy(dtype=np.float64), 60, 20)
    merged["fin_neg_z60"] = roll_zscore(merged["fin_neg_mean"].to_numpy(dtype=np.float64), 60, 20)
    for col in bge_cols:
        merged[col] = merged[col].ffill(limit=3).fillna(0.0)

    return merged, bge_cols


def build_market_dataset(
    market_key: str,
    symbol: str,
    bars: dict[str, pd.DataFrame],
    cross_df: pd.DataFrame,
    bge_cols: list[str],
    seq_len: int = 45,
    next_virt_date: str = "2026-12-07",
) -> dict:
    sym_df = bars[symbol]
    ind_df = compute_symbol_indicators(sym_df)
    virt_row = {c: np.nan for c in ind_df.columns}
    virt_row["date"] = next_virt_date
    ind_df = pd.concat([ind_df, pd.DataFrame([virt_row])], ignore_index=True)

    dates = ind_df["date"].tolist()
    opens = ind_df["open"].to_numpy(dtype=np.float64)
    closes = ind_df["close"].to_numpy(dtype=np.float64)
    sig20_raw = ind_df["sig20_raw"].to_numpy(dtype=np.float64)
    n = len(dates)

    ind_cols = [c for c in ind_df.columns if c not in ("date", "close", "open", "sig20_raw")]
    ind_mat = ind_df[ind_cols].to_numpy(dtype=np.float32)
    t_minus_1_ind = np.full_like(ind_mat, np.nan)
    t_minus_1_ind[1:] = ind_mat[:-1]

    # Normalized 09:30 open gap at day T: ln(Open[T] / Close[T-1]) / sig20[T-1]
    open_gap_ret = np.zeros(n, dtype=np.float32)
    open_gap_z = np.zeros(n, dtype=np.float32)
    for i in range(1, n):
        if np.isfinite(opens[i]) and opens[i] > 0 and np.isfinite(closes[i - 1]) and closes[i - 1] > 0:
            gr = math.log(opens[i] / closes[i - 1])
            open_gap_ret[i] = gr
            if np.isfinite(sig20_raw[i - 1]) and sig20_raw[i - 1] > 1e-8:
                open_gap_z[i] = float(np.clip(gr / sig20_raw[i - 1], -6.0, 6.0))

    cross_dates = cross_df["date"].tolist()
    cross_num_cols = [c for c in cross_df.columns if c != "date" and c not in bge_cols]
    cross_mat = cross_df[cross_num_cols].to_numpy(dtype=np.float32)
    bge_mat = cross_df[bge_cols].to_numpy(dtype=np.float32)

    aligned_cross = np.full((n, cross_mat.shape[1]), np.nan, dtype=np.float32)
    aligned_bge = np.zeros((n, bge_mat.shape[1]), dtype=np.float32)
    for i, d_str in enumerate(dates):
        idx = bisect_left(cross_dates, d_str) - 1
        if idx >= 0:
            aligned_cross[i] = cross_mat[idx]
            aligned_bge[i] = bge_mat[idx]

    y_5d = np.full(n, np.nan, dtype=np.float32)
    y_3d = np.full(n, np.nan, dtype=np.float32)
    ret_5d = np.full(n, np.nan, dtype=np.float32)
    ret_3d = np.full(n, np.nan, dtype=np.float32)
    sharpe_5d = np.full(n, np.nan, dtype=np.float32)
    sample_w = np.ones(n, dtype=np.float32)
    target_date = [""] * n

    for i in range(n):
        if not np.isfinite(opens[i]) or opens[i] <= 0:
            continue
        if i + 2 < n and np.isfinite(closes[i + 2]):
            r3 = math.log(closes[i + 2] / opens[i])
            ret_3d[i] = r3
            y_3d[i] = float(closes[i + 2] > opens[i])
        if i + 4 < n and np.isfinite(closes[i + 4]):
            r5 = math.log(closes[i + 4] / opens[i])
            ret_5d[i] = r5
            y_5d[i] = float(closes[i + 4] > opens[i])
            target_date[i] = dates[i + 4]
            s20 = sig20_raw[i - 1] if i >= 1 and np.isfinite(sig20_raw[i - 1]) and sig20_raw[i - 1] > 1e-8 else 0.012
            z_mag = abs(r5) / (math.sqrt(5.0) * s20)
            sharpe_5d[i] = float(np.clip(r5 / (math.sqrt(5.0) * s20), -4.0, 4.0))
            # Emphasize clean directional moves over tiny 0.05% coin-flips
            sample_w[i] = float(0.5 + min(2.5, z_mag))

    ts_dates = pd.to_datetime(dates)
    dow = ts_dates.dayofweek.to_numpy(dtype=np.float32) / 4.0
    doy_sin = np.sin(2.0 * np.pi * ts_dates.dayofyear.to_numpy(dtype=np.float32) / 365.25)
    doy_cos = np.cos(2.0 * np.pi * ts_dates.dayofyear.to_numpy(dtype=np.float32) / 365.25)
    gap_veto_flag = (
        (open_gap_ret > 0.010) if market_key == "ssec"
        else (open_gap_ret > 0.020) if market_key == "qqq"
        else (open_gap_ret > 0.015)
    ).astype(np.float32)
    extra = np.column_stack([open_gap_z, open_gap_ret, gap_veto_flag, dow, doy_sin, doy_cos]).astype(np.float32)

    tab_cols = [f"tgt_{c}" for c in ind_cols] + cross_num_cols + [
        "open_gap_z", "open_gap_ret", "gap_veto_flag", "dow", "doy_sin", "doy_cos"
    ]
    X_tab = np.concatenate([t_minus_1_ind, aligned_cross, extra], axis=1).astype(np.float32)

    seq_picks = [
        "tgt_ret1_z", "tgt_s5", "tgt_vol_z20", "tgt_intraday", "tgt_dd60",
        "comp5", "f1_tnx20", "f2_tnx5", "f3_dxy20", "f4_hygtlt20", "f5_vix_off",
        "vix_term", "vxn_vix", "skew_z252", "fxi_r1", "cny_r5",
        "short_z20_us", "huijin_mean_z20", "fin_sent_z60", "open_gap_z",
    ]
    seq_idx = [tab_cols.index(c) for c in seq_picks]
    seq_raw = np.nan_to_num(X_tab[:, seq_idx], nan=0.0)
    seqs = np.zeros((n, seq_len, len(seq_picks)), dtype=np.float32)
    for i in range(seq_len - 1, n):
        seqs[i] = np.clip(seq_raw[i - seq_len + 1 : i + 1], -6.0, 6.0)

    return {
        "market": market_key,
        "dates": np.array(dates),
        "target_dates": np.array(target_date),
        "X_tab": X_tab,
        "tab_cols": tab_cols,
        "bge": aligned_bge,
        "seqs": seqs,
        "seq_cols": seq_picks,
        "y_5d": y_5d,
        "y_3d": y_3d,
        "ret_5d": ret_5d,
        "ret_3d": ret_3d,
        "sharpe_5d": sharpe_5d,
        "sample_w": sample_w,
    }


class SpecialistHybridNet(nn.Module):
    """Compact Gated-Residual + Causal Self-Attention + Multi-Scale Conv net for financial SNR."""
    def __init__(self, seq_dim: int, tab_dim: int, d_model: int = 64, dropout: float = 0.35):
        super().__init__()
        self.seq_proj = nn.Sequential(nn.Linear(seq_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=4)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.attn = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.pool_w = nn.Linear(d_model, 1)

        self.tab_net = nn.Sequential(
            nn.Linear(tab_dim, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.gate = nn.Linear(d_model * 2, d_model * 2)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 3),  # [logit_5d, logit_3d, pred_sharpe_5d]
        )

    def forward(self, seq: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        t_len = seq.size(1)
        h = self.seq_proj(seq)
        c = self.conv(h.transpose(1, 2))[:, :, :t_len].transpose(1, 2)
        h = h + 0.5 * c
        mask = torch.triu(torch.ones(t_len, t_len, device=seq.device, dtype=torch.bool), diagonal=1)
        z = self.attn(h, mask=mask)
        w = torch.softmax(self.pool_w(z), dim=1)
        s_repr = 0.5 * (z * w).sum(dim=1) + 0.5 * z[:, -1, :]
        t_repr = self.tab_net(tab)
        cat = torch.cat([s_repr, t_repr], dim=-1)
        gated = cat * torch.sigmoid(self.gate(cat))
        return self.head(gated)


def purged_kfold_indices(n: int, k: int = 5, purge: int = 8) -> list[tuple[np.ndarray, np.ndarray]]:
    """Time-contiguous 5-fold CV with 8-day purge buffer on both sides of val block."""
    fold_sizes = np.full(k, n // k, dtype=int)
    fold_sizes[: n % k] += 1
    bounds = np.cumsum(np.concatenate([[0], fold_sizes]))
    all_i = np.arange(n)
    splits = []
    for f in range(k):
        v_lo, v_hi = bounds[f], bounds[f + 1]
        va = all_i[v_lo:v_hi]
        tr_mask = (all_i < v_lo - purge) | (all_i >= v_hi + purge)
        splits.append((all_i[tr_mask], va))
    return splits


def train_specialist_step(
    S_all: np.ndarray,
    X_raw_all: np.ndarray,
    dom_idx: list[int],
    bge_all: np.ndarray,
    y5_all: np.ndarray,
    y3_all: np.ndarray,
    sh5_all: np.ndarray,
    w_all: np.ndarray,
    ages_years: np.ndarray,
    S_te: np.ndarray,
    X_raw_te: np.ndarray,
    bge_te: np.ndarray,
    device: str,
    save_bundle: dict | None = None,
) -> dict[str, np.ndarray]:
    """Run 5-Fold Purged CV on historical data (< test year) and predict test fold."""
    n = len(y5_all)
    pca = PCA(n_components=8, random_state=42)
    bge_p_all = pca.fit_transform(bge_all)
    bge_p_te = pca.transform(bge_te)

    X_all = np.hstack([X_raw_all, bge_p_all]).astype(np.float32)
    X_te = np.hstack([X_raw_te, bge_p_te]).astype(np.float32)

    med = np.nanmedian(X_all, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    def imp(a: np.ndarray) -> np.ndarray:
        out = a.copy()
        bad = ~np.isfinite(out)
        if bad.any():
            out[bad] = np.take(med, np.where(bad)[1])
        return out

    scaler = RobustScaler()
    X_nn_all = np.clip(scaler.fit_transform(imp(X_all)), -5.0, 5.0).astype(np.float32)
    X_nn_te = np.clip(scaler.transform(imp(X_te)), -5.0, 5.0).astype(np.float32)

    # Mild recency weighting (half-life ~ 9 years) combined with move-magnitude weight
    rec_w = np.exp(-0.075 * ages_years).astype(np.float32)
    comb_w = (w_all * rec_w).astype(np.float32)
    comb_w = comb_w / float(np.mean(comb_w))

    splits = purged_kfold_indices(n, k=4, purge=8)
    oof_nn = np.zeros(n, dtype=np.float64)
    oof_xgb = np.zeros(n, dtype=np.float64)
    oof_cb = np.zeros(n, dtype=np.float64)
    oof_lr = np.zeros(n, dtype=np.float64)
    oof_knn = np.zeros(n, dtype=np.float64)
    oof_dom = np.zeros(n, dtype=np.float64)

    te_nn_folds, te_xgb_folds, te_cb_folds, te_lr_folds, te_knn_folds, te_dom_folds = [], [], [], [], [], []
    te_3d_folds = []
    saved_nn, saved_xgb, saved_cb, saved_lr, saved_dom = [], [], [], [], []

    S_te_t = torch.from_numpy(S_te).to(device)
    X_te_t = torch.from_numpy(X_nn_te).to(device)

    for fold_i, (tr, va) in enumerate(splits):
        # 1. SpecialistHybridNet on GPU
        set_seed(100 + fold_i * 17)
        ds = TensorDataset(
            torch.from_numpy(S_all[tr]),
            torch.from_numpy(X_nn_all[tr]),
            torch.from_numpy(y5_all[tr]),
            torch.from_numpy(y3_all[tr]),
            torch.from_numpy(sh5_all[tr]),
            torch.from_numpy(comb_w[tr]),
        )
        loader = DataLoader(ds, batch_size=128, shuffle=True)
        net = SpecialistHybridNet(S_all.shape[2], X_nn_all.shape[1]).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=18)

        S_va_t = torch.from_numpy(S_all[va]).to(device)
        X_va_t = torch.from_numpy(X_nn_all[va]).to(device)
        best_sc = -1e9
        best_st = None
        best_vp = None

        for ep in range(18):
            net.train()
            for bs, bx, by5, by3, bsh, bw in loader:
                bs, bx, by5, by3, bsh, bw = (
                    bs.to(device), bx.to(device), by5.to(device),
                    by3.to(device), bsh.to(device), bw.to(device),
                )
                bs = bs + 0.05 * torch.randn_like(bs)
                bx = bx + 0.05 * torch.randn_like(bx)
                opt.zero_grad()
                out = net(bs, bx)
                l5 = nn.functional.binary_cross_entropy_with_logits(out[:, 0], by5 * 0.94 + 0.03, reduction="none")
                l3 = nn.functional.binary_cross_entropy_with_logits(out[:, 1], by3 * 0.94 + 0.03, reduction="none")
                ls = nn.functional.smooth_l1_loss(out[:, 2], bsh, beta=0.5, reduction="none")
                loss = ((l5 + 0.4 * l3 + 0.35 * ls) * bw).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()

            net.eval()
            with torch.inference_mode():
                vo = net(S_va_t, X_va_t)
                # Combine calibrated 5d probability + squashed expected Sharpe signal
                vp = 0.7 * torch.sigmoid(vo[:, 0]) + 0.3 * torch.sigmoid(vo[:, 2] * 1.2)
                vp_np = vp.cpu().numpy()
            auc = roc_auc_score(y5_all[va], vp_np) if len(np.unique(y5_all[va])) > 1 else 0.5
            sc = auc - 0.4 * brier_score_loss(y5_all[va], vp_np)
            if sc > best_sc:
                best_sc = sc
                best_vp = vp_np
                best_st = {k: v.detach().cpu() for k, v in net.state_dict().items()}

        oof_nn[va] = best_vp
        net.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        net.eval()
        with torch.inference_mode():
            to = net(S_te_t, X_te_t)
            tp = (0.7 * torch.sigmoid(to[:, 0]) + 0.3 * torch.sigmoid(to[:, 2] * 1.2)).cpu().numpy()
            tp3 = torch.sigmoid(to[:, 1]).cpu().numpy()
        te_nn_folds.append(tp)
        te_3d_folds.append(tp3)
        if save_bundle is not None:
            saved_nn.append(best_st)

        # 2. Specialist Shallow XGBoost GPU (weighted by move magnitude & recency)
        xm = xgb.XGBClassifier(
            n_estimators=500,
            learning_rate=0.015,
            max_depth=2,
            min_child_weight=55,
            subsample=0.65,
            colsample_bytree=0.40,
            reg_alpha=6.0,
            reg_lambda=35.0,
            tree_method="hist",
            device="cuda" if device == "cuda" else "cpu",
            eval_metric="logloss",
            early_stopping_rounds=40,
            random_state=42 + fold_i,
        )
        xm.fit(X_all[tr], y5_all[tr], sample_weight=comb_w[tr], eval_set=[(X_all[va], y5_all[va])], verbose=False)
        oof_xgb[va] = xm.predict_proba(X_all[va])[:, 1]
        te_xgb_folds.append(xm.predict_proba(X_te)[:, 1])
        if save_bundle is not None:
            saved_xgb.append(xm)

        # 3. Specialist CatBoost GPU
        cm = cb.CatBoostClassifier(
            iterations=700,
            learning_rate=0.02,
            depth=3,
            l2_leaf_reg=35.0,
            random_seed=42 + fold_i,
            task_type="GPU" if device == "cuda" else "CPU",
            verbose=False,
        )
        cm.fit(cb.Pool(X_all[tr], y5_all[tr], weight=comb_w[tr]), eval_set=cb.Pool(X_all[va], y5_all[va]), early_stopping_rounds=50, verbose=False)
        oof_cb[va] = cm.predict_proba(X_all[va])[:, 1]
        te_cb_folds.append(cm.predict_proba(X_te)[:, 1])
        if save_bundle is not None:
            saved_cb.append(cm)

        # 4. Heavily Regularized L2 Logistic Linear Forecaster (great low-SNR anchor!)
        lr = LogisticRegression(C=0.04, max_iter=500)
        lr.fit(X_nn_all[tr], y5_all[tr], sample_weight=comb_w[tr])
        oof_lr[va] = lr.predict_proba(X_nn_all[va])[:, 1]
        te_lr_folds.append(lr.predict_proba(X_nn_te)[:, 1])
        if save_bundle is not None:
            saved_lr.append(lr)

        # 5. Cosine Historical Analogue KNN (k=65, mirrors forecast-log's non-parametric analogue spirit!)
        knn = NearestNeighbors(n_neighbors=min(65, len(tr)), metric="cosine")
        knn.fit(X_nn_all[tr])
        dist_va, ind_va = knn.kneighbors(X_nn_all[va])
        w_knn_va = np.clip(1.0 - dist_va, 0.05, 1.0)
        oof_knn[va] = (y5_all[tr][ind_va] * w_knn_va).sum(axis=1) / w_knn_va.sum(axis=1)

        dist_te, ind_te = knn.kneighbors(X_nn_te)
        w_knn_te = np.clip(1.0 - dist_te, 0.05, 1.0)
        te_knn_folds.append((y5_all[tr][ind_te] * w_knn_te).sum(axis=1) / w_knn_te.sum(axis=1))

        # 6. Orthogonal Domain-Prior Structural Logistic + Shallow GBDT (18 clean macro/flow factors)
        dom_lr = LogisticRegression(C=0.20, max_iter=500)
        dom_lr.fit(X_nn_all[tr][:, dom_idx], y5_all[tr], sample_weight=comb_w[tr])
        dom_xgb = xgb.XGBClassifier(
            n_estimators=250, learning_rate=0.02, max_depth=2, min_child_weight=60,
            subsample=0.7, colsample_bytree=0.7, reg_lambda=30.0,
            tree_method="hist", device="cuda" if device == "cuda" else "cpu",
            eval_metric="logloss", early_stopping_rounds=30, random_state=77 + fold_i,
        )
        dom_xgb.fit(X_all[tr][:, dom_idx], y5_all[tr], sample_weight=comb_w[tr], eval_set=[(X_all[va][:, dom_idx], y5_all[va])], verbose=False)
        oof_dom[va] = 0.55 * dom_lr.predict_proba(X_nn_all[va][:, dom_idx])[:, 1] + 0.45 * dom_xgb.predict_proba(X_all[va][:, dom_idx])[:, 1]
        te_dom_folds.append(0.55 * dom_lr.predict_proba(X_nn_te[:, dom_idx])[:, 1] + 0.45 * dom_xgb.predict_proba(X_te[:, dom_idx])[:, 1])
        if save_bundle is not None:
            saved_dom.append((dom_lr, dom_xgb))

    oof_mat = np.column_stack([oof_nn, oof_xgb, oof_cb, oof_lr, oof_knn, oof_dom])
    te_mat = np.column_stack([
        np.mean(te_nn_folds, axis=0),
        np.mean(te_xgb_folds, axis=0),
        np.mean(te_cb_folds, axis=0),
        np.mean(te_lr_folds, axis=0),
        np.mean(te_knn_folds, axis=0),
        np.mean(te_dom_folds, axis=0),
    ])

    # Non-negative squared-edge ensemble weights learned strictly from OOF (< test year)!
    indiv_aucs = np.array([roc_auc_score(y5_all, oof_mat[:, j]) for j in range(6)])
    edges = np.maximum(0.001, indiv_aucs - 0.50) ** 1.5
    w_perf = edges / edges.sum()

    oof_ens = oof_mat @ w_perf
    te_ens = te_mat @ w_perf

    # Calibrate probability scale strictly on OOF via 1D Platt LogisticRegression
    cal = LogisticRegression(C=1.0)
    cal.fit(oof_ens.reshape(-1, 1), y5_all)
    oof_cal = cal.predict_proba(oof_ens.reshape(-1, 1))[:, 1]
    te_cal = cal.predict_proba(te_ens.reshape(-1, 1))[:, 1]

    # Causal ex-ante probability thresholds computed strictly from OOF (< test year)!
    q_thr = {p: float(np.quantile(oof_cal, p)) for p in (0.05, 0.10, 0.15, 0.80, 0.85, 0.90)}

    if save_bundle is not None:
        save_bundle.update({
            "pca": pca, "med": med, "scaler": scaler, "dom_idx": dom_idx,
            "nn_states": saved_nn, "xgb_models": saved_xgb, "cb_models": saved_cb,
            "lr_models": saved_lr, "dom_models": saved_dom,
            "w_perf": w_perf, "cal": cal, "oof_aucs": indiv_aucs.tolist(), "thresholds": q_thr,
        })

    return {
        "te_cal": te_cal,
        "te_3d": np.mean(te_3d_folds, axis=0),
        "te_mat": te_mat,
        "w_perf": w_perf,
        "oof_aucs": indiv_aucs,
        "thresholds": q_thr,
    }


def evaluate_v2(oos_df: pd.DataFrame, existing_df: pd.DataFrame, market_key: str) -> dict:
    sub = oos_df[(oos_df["market"] == market_key) & oos_df["y_5d"].notna()].copy()
    ex = existing_df[existing_df["market"] == market_key][["date", "flag", "sell_flag", "score"]].copy()
    m = sub.merge(ex, on="date", how="left")
    m["flag"] = m["flag"].fillna(0).astype(int)
    m["sell_flag"] = m["sell_flag"].fillna(0).astype(int)

    def summarize(df: pd.DataFrame, period: str) -> dict:
        y = df["y_5d"].to_numpy(dtype=int)
        p = df["p_ens_5d"].to_numpy(dtype=float)
        sr5 = (np.exp(df["ret_5d"].to_numpy(dtype=float)) - 1.0) * 100.0

        # Ex-ante causal thresholds (no ex-post quantile peeking!)
        ex_ante_tiers = {}
        for name, cond in (
            ("ex_ante_buy_90", df["p_ens_5d"] >= df["thr_90"]),
            ("ex_ante_buy_85", df["p_ens_5d"] >= df["thr_85"]),
            ("ex_ante_buy_80", df["p_ens_5d"] >= df["thr_80"]),
            ("ex_ante_sell_10", df["p_ens_5d"] <= df["thr_10"]),
            ("ex_ante_sell_05", df["p_ens_5d"] <= df["thr_05"]),
        ):
            sel = cond.to_numpy(dtype=bool)
            if sel.sum() > 0:
                is_sell = "sell" in name
                ex_ante_tiers[name] = {
                    "n": int(sel.sum()),
                    "hit_pct": round(float(np.mean((1 - y[sel]) if is_sell else y[sel])) * 100, 2),
                    "avg_signed_ret5_pct": round(float(np.mean((-sr5[sel]) if is_sell else sr5[sel])), 3),
                }

        # Direct comparison at EXACT same call count as existing forecast-log signals + hybrid resonance
        ex_b = (df["flag"] == 1).to_numpy()
        ex_s = (df["sell_flag"] == 1).to_numpy()
        vs_existing = {}
        if ex_b.sum() > 0:
            nb = int(ex_b.sum())
            top_k = np.argsort(p)[::-1][:nb]
            # Hybrid resonance: existing rule BUY confirmed by ML p >= median (or top 35%)
            res_mask = ex_b & (p >= df["thr_80"].to_numpy() * 0.0 + np.median(p))
            # Or union of top ML high-conviction + existing rule filtered by ML > 0.50
            smart_union = (df["p_ens_5d"] >= df["thr_90"]).to_numpy() | (ex_b & (p >= 0.52))
            vs_existing["buy"] = {
                "existing_n": nb,
                "existing_hit_pct": round(float(np.mean(y[ex_b])) * 100, 2),
                "existing_avg_ret5_pct": round(float(np.mean(sr5[ex_b])), 3),
                "ml_same_n_hit_pct": round(float(np.mean(y[top_k])) * 100, 2),
                "ml_same_n_avg_ret5_pct": round(float(np.mean(sr5[top_k])), 3),
                "hybrid_filtered_existing_n": int((ex_b & (p >= 0.52)).sum()),
                "hybrid_filtered_existing_hit_pct": round(float(np.mean(y[ex_b & (p >= 0.52)])) * 100, 2) if (ex_b & (p >= 0.52)).any() else None,
                "hybrid_filtered_avg_ret5_pct": round(float(np.mean(sr5[ex_b & (p >= 0.52)])), 3) if (ex_b & (p >= 0.52)).any() else None,
                "smart_union_n": int(smart_union.sum()),
                "smart_union_hit_pct": round(float(np.mean(y[smart_union])) * 100, 2) if smart_union.any() else None,
                "smart_union_avg_ret5_pct": round(float(np.mean(sr5[smart_union])), 3) if smart_union.any() else None,
            }
        if ex_s.sum() > 0:
            ns = int(ex_s.sum())
            bot_k = np.argsort(p)[:ns]
            vs_existing["sell"] = {
                "existing_n": ns,
                "existing_hit_pct": round(float(np.mean(1 - y[ex_s])) * 100, 2),
                "existing_avg_short_ret5_pct": round(float(np.mean(-sr5[ex_s])), 3),
                "ml_same_n_hit_pct": round(float(np.mean(1 - y[bot_k])) * 100, 2),
                "ml_same_n_avg_short_ret5_pct": round(float(np.mean(-sr5[bot_k])), 3),
            }

        models = {}
        for col in ("p_nn", "p_xgb", "p_cb", "p_lr", "p_knn", "p_dom", "p_ens_5d"):
            models[col] = {
                "auc": round(float(roc_auc_score(y, df[col])), 4),
                "brier": round(float(brier_score_loss(y, df[col])), 4),
            }

        return {
            "period": period,
            "n_days": len(df),
            "base_rate_pct": round(float(np.mean(y)) * 100, 2),
            "base_avg_ret5_pct": round(float(np.mean(sr5)), 3),
            "auc": round(float(roc_auc_score(y, p)), 4),
            "brier": round(float(brier_score_loss(y, p)), 4),
            "logloss": round(float(log_loss(y, np.clip(p, 1e-5, 1 - 1e-5))), 4),
            "models": models,
            "ex_ante_tiers": ex_ante_tiers,
            "vs_existing": vs_existing,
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
    parser.add_argument("--out-dir", type=Path, default=Path("/content/forecast_ml/artifacts_v2"))
    args = parser.parse_args()

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"V2 Specialist GPU Trainer on {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'})", flush=True)

    bars = load_bars(args.db)
    existing_sig = load_existing_signals(args.db)
    cross_df, bge_cols = compute_cross_asset_daily(bars, args.events, args.news)

    oos_rows = []
    prod_bundles = {}
    latest_forecasts = []

    for m_key, sym in MARKETS:
        d = build_market_dataset(m_key, sym, bars, cross_df, bge_cols, seq_len=45)
        dates = d["dates"]
        tdates = d["target_dates"]
        valid = (dates >= "2008-06-19") & np.isfinite(d["y_5d"]) & np.isfinite(d["y_3d"]) & np.isfinite(d["sharpe_5d"])
        years_num = pd.to_datetime(dates).year.to_numpy(dtype=np.float64) + pd.to_datetime(dates).dayofyear.to_numpy(dtype=np.float64) / 365.25

        dom_cols = [
            "comp5", "comp5_pct", "cal_cpi_win", "cal_nfp_win", "tnx_surge_veto",
            "oil_surge_veto", "skew_tail_veto", "gap_veto_flag", "open_gap_z",
            "tgt_s5", "tgt_vol_z20", "tgt_stretch_weak_vol", "tgt_oversold_pit",
            "short_z20_us", "huijin_mean_z20", "huijin_buy_trig", "cny_r20", "fxi_r1", "fin_sent_z60",
        ]
        dom_idx = [d["tab_cols"].index(c) for c in dom_cols]

        print(f"\n=== Market: {m_key} ({sym}) | resolved={int(valid.sum())} ===", flush=True)
        for year in range(2015, 2027):
            s_start = f"{year}-01-01"
            s_end = f"{year + 1}-01-01"
            tr_idx = np.where(valid & (dates < s_start) & (tdates < s_start))[0]
            te_idx = np.where(valid & (dates >= s_start) & (dates < s_end))[0]
            if len(te_idx) == 0:
                continue
            ages = float(year) - years_num[tr_idx]
            res = train_specialist_step(
                d["seqs"][tr_idx], d["X_tab"][tr_idx], dom_idx, d["bge"][tr_idx],
                d["y_5d"][tr_idx], d["y_3d"][tr_idx], d["sharpe_5d"][tr_idx], d["sample_w"][tr_idx], ages,
                d["seqs"][te_idx], d["X_tab"][te_idx], d["bge"][te_idx],
                device=device,
            )
            f_auc = roc_auc_score(d["y_5d"][te_idx], res["te_cal"])
            print(f"  [{m_key} {year}] n={len(te_idx)} OOS_AUC={f_auc:.4f} | OOF_AUCs={[round(x,3) for x in res['oof_aucs']]}", flush=True)

            thr = res["thresholds"]
            for j, idx in enumerate(te_idx):
                oos_rows.append({
                    "market": m_key,
                    "date": dates[idx],
                    "target_date": tdates[idx],
                    "y_5d": int(d["y_5d"][idx]),
                    "y_3d": int(d["y_3d"][idx]),
                    "ret_5d": float(d["ret_5d"][idx]),
                    "p_nn": float(res["te_mat"][j, 0]),
                    "p_xgb": float(res["te_mat"][j, 1]),
                    "p_cb": float(res["te_mat"][j, 2]),
                    "p_lr": float(res["te_mat"][j, 3]),
                    "p_knn": float(res["te_mat"][j, 4]),
                    "p_dom": float(res["te_mat"][j, 5]),
                    "p_ens_5d": float(res["te_cal"][j]),
                    "p_ens_3d": float(res["te_3d"][j]),
                    "thr_90": thr[0.90],
                    "thr_85": thr[0.85],
                    "thr_80": thr[0.80],
                    "thr_10": thr[0.10],
                    "thr_05": thr[0.05],
                })

        # Train final full-history production model for live forecasts (last 6 slots including 2026-12-07 next open!)
        all_tr = np.where(valid)[0]
        tail_idx = np.arange(max(0, len(dates) - 6), len(dates))
        ages_f = 2026.95 - years_num[all_tr]
        bundle = {"tab_cols": d["tab_cols"], "seq_cols": d["seq_cols"]}
        res_f = train_specialist_step(
            d["seqs"][all_tr], d["X_tab"][all_tr], dom_idx, d["bge"][all_tr],
            d["y_5d"][all_tr], d["y_3d"][all_tr], d["sharpe_5d"][all_tr], d["sample_w"][all_tr], ages_f,
            d["seqs"][tail_idx], d["X_tab"][tail_idx], d["bge"][tail_idx],
            device=device,
            save_bundle=bundle,
        )
        prod_bundles[m_key] = bundle
        thr_f = res_f["thresholds"]
        for j, idx in enumerate(tail_idx):
            p5 = float(res_f["te_cal"][j])
            sig_label = "STRONG_BUY" if p5 >= thr_f[0.90] else "BUY" if p5 >= thr_f[0.85] else "SELL" if p5 <= thr_f[0.10] else "NEUTRAL"
            latest_forecasts.append({
                "market": m_key,
                "date": dates[idx],
                "signal": sig_label,
                "p_up_5d": round(p5, 4),
                "p_up_3d": round(float(res_f["te_3d"][j]), 4),
                "thr_buy_85": round(thr_f[0.85], 4),
                "thr_buy_90": round(thr_f[0.90], 4),
                "thr_sell_10": round(thr_f[0.10], 4),
                "models_5d": {
                    "hybrid_net": round(float(res_f["te_mat"][j, 0]), 4),
                    "xgb_gpu": round(float(res_f["te_mat"][j, 1]), 4),
                    "catboost_gpu": round(float(res_f["te_mat"][j, 2]), 4),
                    "ridge_lr": round(float(res_f["te_mat"][j, 3]), 4),
                    "analogue_knn": round(float(res_f["te_mat"][j, 4]), 4),
                    "domain_prior": round(float(res_f["te_mat"][j, 5]), 4),
                },
            })

    oos_df = pd.DataFrame(oos_rows).sort_values(["market", "date"]).reset_index(drop=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    oos_df.to_parquet(args.out_dir / "ml_v2_oos_predictions.parquet", index=False)
    with open(args.out_dir / "ml_v2_production_models.pkl", "wb") as f:
        pickle.dump(prod_bundles, f)

    report = {
        "version": "v2_specialist_stationary_purged_cv",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "elapsed_sec": round(time.time() - t0, 1),
        "markets": {
            m_key: evaluate_v2(oos_df, existing_sig, m_key)
            for m_key, _ in MARKETS
        },
        "latest_forecasts": latest_forecasts,
    }
    (args.out_dir / "ml_v2_benchmark_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n=== V2 REPORT SUMMARY ===", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
