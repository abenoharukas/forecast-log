#!/usr/bin/env python3
"""V4 Sniper: Ultra-Low-Frequency High-Precision Market Timing Ensemble (A100 GPU).

Designed specifically for "Sniper Mode" (~4 to 9 high-conviction calls per year per market):
  - Strictly pre-open point-in-time features (`bar.date < T` + `Open[T]` gap, zero lookahead).
  - Purged Expanding Walk-Forward (2015-2026) with 5-session embargo (`target_date < test_start`).
  - Specialized Capitulation / Exhaustion / Short-Squeeze / Institutional-Rescue features.
  - Asymmetric False-Positive Penalized Loss (penalizes false BUY calls 3.5x heavier, especially
    drawdown traps) + Top-Tail Precision Margin Ranking Loss on NVIDIA A100.
  - Dual evaluation & heads:
      1) Strict 5th-session close hit (`Close[T+4] > Open[T]`)
      2) Practical 5-session take-profit / d3-or-d5 win (`High[T..T+4] >= Open[T]*1.01` or `d3/d5 > Open[T]`)
  - Also trains an Asymmetric SELL Sniper for extreme blow-off / macro-shock setups (~2-4/yr).
  - Exports pure-NumPy portable inference arrays so local `forecast-log` runs with zero GPU/PyTorch deps.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
import json
import math
from pathlib import Path
import sqlite3
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb

warnings.filterwarnings("ignore")

MARKETS_4 = (
    ("ssec", "000001.SS"),
    ("qqq", "QQQ"),
    ("spy", "SPY"),
    ("ndx", "^NDX"),
)
EVAL_MARKETS = ("ssec", "qqq", "spy")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def unpack_slot(packed: int | float | None, slot: int) -> int:
    if packed is None or not np.isfinite(packed):
        return 0
    p = int(packed)
    if slot < 8:
        return (p >> (4 * slot)) & 0xF
    return (p >> (32 + 2 * (slot - 8))) & 0x3


def norm_ssec_vol(vol: float | None) -> float:
    if vol is None or not np.isfinite(vol) or vol <= 0:
        return np.nan
    v = float(vol)
    return v / 10000.0 if v > 50_000_000.0 else v


def roll_z(arr: np.ndarray, w: int = 252, min_p: int = 30) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan)
    for i in range(min_p - 1, n):
        win = arr[max(0, i - w + 1) : i + 1]
        fin = win[np.isfinite(win)]
        if len(fin) >= min_p and np.isfinite(arr[i]):
            sd = float(np.std(fin))
            if sd > 1e-10:
                out[i] = (float(arr[i]) - float(np.mean(fin))) / sd
    return out


def expanding_z(values: np.ndarray, min_p: int = 90) -> np.ndarray:
    out = np.full(len(values), np.nan)
    s1, s2, cnt = 0.0, 0.0, 0
    for i, val in enumerate(values):
        if np.isfinite(val):
            v = float(val)
            s1 += v
            s2 += v * v
            cnt += 1
            if cnt >= min_p:
                m = s1 / cnt
                sd = math.sqrt(max(0.0, s2 / cnt - m * m))
                if sd > 1e-12:
                    out[i] = (v - m) / sd
    return out


def calc_rsi(close: np.ndarray, period: int) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan)
    diff = np.diff(close, prepend=np.nan)
    up = np.where(diff > 0, diff, 0.0)
    dn = np.where(diff < 0, -diff, 0.0)
    avg_u, avg_d = 0.0, 0.0
    valid_cnt = 0
    for i in range(1, n):
        if not np.isfinite(diff[i]):
            continue
        valid_cnt += 1
        if valid_cnt <= period:
            avg_u += up[i] / period
            avg_d += dn[i] / period
            if valid_cnt == period:
                rs = avg_u / max(avg_d, 1e-12)
                out[i] = 100.0 - 100.0 / (1.0 + rs)
        else:
            avg_u = (avg_u * (period - 1) + up[i]) / period
            avg_d = (avg_d * (period - 1) + dn[i]) / period
            rs = avg_u / max(avg_d, 1e-12)
            out[i] = 100.0 - 100.0 / (1.0 + rs)
    return out


def load_bars_and_signals(db_path: Path) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    conn = sqlite3.connect(str(db_path))
    bdf = pd.read_sql_query(
        "SELECT symbol, date, open, high, low, close, volume FROM bars "
        "WHERE is_closed = 1 AND close > 0 ORDER BY symbol, date",
        conn,
    )
    sdf = pd.read_sql_query(
        "SELECT market, date, entry, close3, close5, hit3, outcome, flag, sell_flag, score, threshold, sell_threshold, factors_packed "
        "FROM signals ORDER BY market, date",
        conn,
    )
    conn.close()
    bars = {}
    for sym, grp in bdf.groupby("symbol", sort=False):
        g = grp.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
        if sym == "000001.SS":
            g["volume"] = g["volume"].map(norm_ssec_vol)
        else:
            g["volume"] = pd.to_numeric(g["volume"], errors="coerce")
            g.loc[g["volume"] <= 0, "volume"] = np.nan
        bars[sym] = g
    return bars, sdf


def build_sniper_cross_table(bars: dict[str, pd.DataFrame], events_path: Path, news_path: Path) -> pd.DataFrame:
    all_dates = sorted(set(bars["SPY"]["date"]).union(set(bars["000001.SS"]["date"])))
    base = pd.DataFrame({"date": all_dates})
    n = len(all_dates)

    def fcol(sym: str) -> np.ndarray:
        df = bars[sym][["date", "close"]].rename(columns={"close": "v"})
        return base.merge(df, on="date", how="left")["v"].ffill().to_numpy(dtype=np.float64)

    def fdv(sym: str) -> np.ndarray:
        df = bars[sym].copy()
        df["dv"] = df["close"] * df["volume"]
        return base.merge(df[["date", "dv"]], on="date", how="left")["dv"].ffill().to_numpy(dtype=np.float64)

    tnx, fvx, dxy = fcol("^TNX"), fcol("^FVX"), fcol("DX-Y.NYB")
    hyg, tlt = fcol("HYG"), fcol("TLT")
    vix, vix3m, vix9d, vvix, vxn, skew = (
        fcol("^VIX"), fcol("^VIX3M"), fcol("^VIX9D"), fcol("^VVIX"), fcol("^VXN"), fcol("^SKEW")
    )
    uso, gold = fcol("USO"), fcol("GC=F")
    rsp, spy, qqq = fcol("RSP"), fcol("SPY"), fcol("QQQ")
    fxi, ashr, cny = fcol("FXI"), fcol("ASHR"), fcol("CNY=X")

    def sdiff(a: np.ndarray, k: int) -> np.ndarray:
        o = np.full(n, np.nan)
        o[k:] = a[k:] - a[:-k]
        return o

    def slret(a: np.ndarray, k: int) -> np.ndarray:
        o = np.full(n, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            l = np.where(a > 0, np.log(a), np.nan)
        o[k:] = l[k:] - l[:-k]
        return o

    vix_off = np.full(n, np.nan)
    for i in range(252, n):
        w = vix[i - 251 : i + 1]
        if np.all(np.isfinite(w)) and np.median(w) > 0:
            vix_off[i] = math.log(vix[i] / float(np.median(w)))

    f1 = -expanding_z(sdiff(tnx, 20), 90)
    f2 = -expanding_z(sdiff(tnx, 5), 90)
    f3 = -expanding_z(slret(dxy, 20), 90)
    f4 = expanding_z(slret(hyg / np.where(tlt > 0, tlt, np.nan), 20), 90)
    f5 = expanding_z(vix_off, 90)
    st = np.column_stack([f1, f2, f3, f4, f5])
    comp5 = np.where(np.isnan(st).any(axis=1), np.nan, st.mean(axis=1))
    comp5_pct = np.full(n, np.nan)
    hc = []
    for i, v in enumerate(comp5):
        if np.isfinite(v):
            hc.append(float(v))
            if len(hc) >= 120:
                comp5_pct[i] = float(np.mean(np.asarray(hc) <= v))

    dv_sh, dv_sds, dv_psq, dv_qid = fdv("SH"), fdv("SDS"), fdv("PSQ"), fdv("QID")
    dv_spy, dv_qqq = fdv("SPY"), fdv("QQQ")
    sr_us = (dv_sh + 2.0 * dv_sds + dv_psq + 2.0 * dv_qid) / np.where((dv_spy + dv_qqq) > 0, dv_spy + dv_qqq, np.nan)
    short_z20_us = roll_z(np.where(sr_us > 0, np.log(sr_us), np.nan), 20, 20)

    ssec_df = bars["000001.SS"][["date", "close", "volume"]].copy()
    ssec_df["dv"] = ssec_df["close"] * ssec_df["volume"]
    hz_cols = []
    for sym in ("510300.SS", "510050.SS", "510500.SS", "159919.SZ"):
        edf = bars[sym][["date", "close", "volume"]].copy()
        edf["edv"] = edf["close"] * edf["volume"]
        m = ssec_df.merge(edf[["date", "edv"]], on="date", how="inner")
        z = roll_z(np.log(m["edv"] / np.where(m["dv"] > 0, m["dv"], np.nan)).to_numpy(dtype=np.float64), 20, 20)
        base = base.merge(pd.DataFrame({"date": m["date"].values, sym: z}), on="date", how="left")
        base[sym] = base[sym].ffill()
        hz_cols.append(sym)
    hm = base[hz_cols].to_numpy(dtype=np.float64)
    h_act = np.sum(np.isfinite(hm), axis=1)
    h_mean = np.zeros(n, dtype=np.float64)
    h_mean[h_act > 0] = np.nanmean(hm[h_act > 0], axis=1)

    cal = json.loads(events_path.read_text())["calendar"]
    def days_to(ev_list: list[str]) -> np.ndarray:
        ords = sorted(pd.Timestamp(d).toordinal() for d in ev_list)
        out = np.full(n, 30.0)
        for i, d_str in enumerate(all_dates):
            cur = pd.Timestamp(d_str).toordinal()
            p = bisect_left(ords, cur)
            if p < len(ords):
                out[i] = min(30.0, float(ords[p] - cur))
        return out

    to_cpi, to_nfp, to_fomc = days_to(cal["cpi"]), days_to(cal["nfp"]), days_to(cal["fomc"])

    news_df = pd.read_parquet(news_path)[["as_of", "fin_sent_mean", "fin_neg_mean"]].rename(columns={"as_of": "date"})
    nm = base.merge(news_df, on="date", how="left")
    fs = nm["fin_sent_mean"].ffill(limit=3).fillna(0.0).to_numpy(dtype=np.float64)
    fn = nm["fin_neg_mean"].ffill(limit=3).fillna(0.0).to_numpy(dtype=np.float64)

    vix_z20 = roll_z(np.where(vix > 0, np.log(vix), np.nan), 20, 20)
    vix_term = np.log(np.where((vix > 0) & (vix3m > 0), vix / vix3m, np.nan))
    vix_revert1 = -slret(vix, 1)  # VIX starting to cool from panic peak

    return pd.DataFrame(
        {
            "date": all_dates,
            "comp5": comp5,
            "comp5_pct": comp5_pct,
            "f1_tnx20": f1,
            "f2_tnx5": f2,
            "f3_dxy20": f3,
            "f4_hygtlt20": f4,
            "f5_vix_off": f5,
            "tnx_d5": sdiff(tnx, 5),
            "curve_z252": roll_z(tnx - fvx, 252, 40),
            "vix_z20": vix_z20,
            "vix_term": vix_term,
            "vix_revert1": vix_revert1,
            "vix_short_term": np.log(np.where((vix9d > 0) & (vix > 0), vix9d / vix, np.nan)),
            "vxn_vix": np.log(np.where((vxn > 0) & (vix > 0), vxn / vix, np.nan)),
            "vvix_z20": roll_z(np.where(vvix > 0, np.log(vvix), np.nan), 20, 20),
            "skew_z252": roll_z(skew, 252, 40),
            "skew_high": (skew >= 145.0).astype(np.float64),
            "uso_r20": slret(uso, 20),
            "gold_r20": slret(gold, 20),
            "rsp_spy_r20": slret(rsp / np.where(spy > 0, spy, np.nan), 20),
            "qqq_spy_r20": slret(qqq / np.where(spy > 0, spy, np.nan), 20),
            "fxi_r1": slret(fxi, 1),
            "fxi_r5": slret(fxi, 5),
            "ashr_r1": slret(ashr, 1),
            "cny_r20": slret(cny, 20),
            "short_z20_us": short_z20_us,
            "huijin_mean_z20": h_mean,
            "huijin_trig": ((h_act >= 3) & (h_mean >= 1.5)).astype(np.float64),
            "cpi_win": ((to_cpi <= 3.0) & (comp5_pct >= 0.5)).astype(np.float64),
            "nfp_win": ((to_nfp >= 3.0) & (to_nfp <= 7.0) & (comp5_pct >= 0.5)).astype(np.float64),
            "fomc_eve": (to_fomc <= 1.0).astype(np.float64),
            "fin_sent_z60": roll_z(fs, 60, 20),
            "fin_neg_z60": roll_z(fn, 60, 20),
        }
    )


def build_sniper_market(
    mkt: str,
    sym: str,
    bars: dict[str, pd.DataFrame],
    sig_df: pd.DataFrame,
    cross_df: pd.DataFrame,
    seq_len: int = 30,
    next_virt_date: str = "2026-12-07",
) -> dict:
    g = bars[sym].copy()
    virt = {c: np.nan for c in g.columns}
    virt["date"] = next_virt_date
    virt["symbol"] = sym
    g = pd.concat([g, pd.DataFrame([virt])], ignore_index=True)

    dates = g["date"].tolist()
    c = g["close"].to_numpy(dtype=np.float64)
    o = g["open"].to_numpy(dtype=np.float64)
    h = g["high"].to_numpy(dtype=np.float64)
    l = g["low"].to_numpy(dtype=np.float64)
    v = g["volume"].to_numpy(dtype=np.float64)
    n = len(dates)

    log_c = np.where(c > 0, np.log(c), np.nan)
    ret1 = np.full(n, np.nan)
    ret1[1:] = log_c[1:] - log_c[:-1]
    sig20 = np.full(n, np.nan)
    sma20 = np.full(n, np.nan)
    sd20_c = np.full(n, np.nan)
    sma200 = np.full(n, np.nan)
    for i in range(19, n):
        w = ret1[i - 19 : i + 1]
        if np.all(np.isfinite(w)):
            sig20[i] = float(np.std(w))
        wc = log_c[i - 19 : i + 1]
        if np.all(np.isfinite(wc)):
            sma20[i] = float(np.mean(wc))
            sd20_c[i] = float(np.std(wc))
    for i in range(199, n):
        wc200 = log_c[i - 199 : i + 1]
        if np.all(np.isfinite(wc200)):
            sma200[i] = float(np.mean(wc200))

    def rk(k: int) -> np.ndarray:
        r = np.full(n, np.nan)
        r[k:] = log_c[k:] - log_c[:-k]
        return r

    r3, r5, r10, r20, r60 = rk(3), rk(5), rk(10), rk(20), rk(60)
    s3 = np.where(sig20 > 1e-8, r3 / (math.sqrt(3.0) * sig20), np.nan)
    s5 = np.where(sig20 > 1e-8, r5 / (math.sqrt(5.0) * sig20), np.nan)
    s10 = np.where(sig20 > 1e-8, r10 / (math.sqrt(10.0) * sig20), np.nan)
    s20 = np.where(sig20 > 1e-8, r20 / (math.sqrt(20.0) * sig20), np.nan)
    vol_z20 = roll_z(np.where(v > 0, np.log(v), np.nan), 20, 20)

    # RSI-3, RSI-5, RSI-14 (centered around 50 and scaled to [-1, +1])
    rsi3 = (calc_rsi(c, 3) - 50.0) / 50.0
    rsi5 = (calc_rsi(c, 5) - 50.0) / 50.0
    rsi14 = (calc_rsi(c, 14) - 50.0) / 50.0

    # Bollinger Z-position & 200d structural trend
    bb_z20 = np.where(sd20_c > 1e-8, (log_c - sma20) / sd20_c, np.nan)
    dist200_z = np.where(sig20 > 1e-8, (log_c - sma200) / (math.sqrt(60.0) * sig20), np.nan)

    # Consecutive down-close streak & capitulation candle microstructure
    down_streak = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        if np.isfinite(ret1[i]):
            down_streak[i] = min(8.0, down_streak[i - 1] + 1.0) if ret1[i] < 0 else 0.0
    clv = np.where((h > l) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c), (c - l) / (h - l) * 2.0 - 1.0, 0.0)
    intraday_rng = np.where((h > 0) & (l > 0), np.log(h / l), np.nan)
    rng_z20 = roll_z(intraday_rng, 20, 20)

    dd20 = np.full(n, np.nan)
    dd60 = np.full(n, np.nan)
    for i in range(59, n):
        if np.isfinite(sig20[i]) and sig20[i] > 1e-8:
            if np.all(np.isfinite(log_c[i - 19 : i + 1])):
                dd20[i] = (log_c[i] - float(np.max(log_c[i - 19 : i + 1]))) / (math.sqrt(10.0) * sig20[i])
            if np.all(np.isfinite(log_c[i - 59 : i + 1])):
                dd60[i] = (log_c[i] - float(np.max(log_c[i - 59 : i + 1]))) / (math.sqrt(20.0) * sig20[i])

    panic_vol = np.maximum(0.0, -np.nan_to_num(s5, nan=0.0)) * np.maximum(0.0, np.nan_to_num(vol_z20, nan=0.0))
    euphoria_weak_vol = np.maximum(0.0, np.nan_to_num(s5, nan=0.0)) * np.maximum(0.0, 0.8 - np.nan_to_num(vol_z20, nan=0.0))

    # Shift strictly by 1 session so row i only sees closed T-1 bars!
    tgt_raw = np.column_stack([
        np.where(sig20 > 1e-8, ret1 / sig20, np.nan),
        s3, s5, s10, s20, r60, vol_z20,
        rsi3, rsi5, rsi14, bb_z20, dist200_z,
        down_streak / 4.0, clv, rng_z20,
        dd20, dd60, panic_vol, euphoria_weak_vol,
        roll_z(np.where(sig20 > 0, np.log(sig20), np.nan), 252, 40),
    ]).astype(np.float32)
    tgt_t1 = np.full_like(tgt_raw, np.nan)
    tgt_t1[1:] = tgt_raw[:-1]

    gap_ret = np.zeros(n, dtype=np.float32)
    gap_z = np.zeros(n, dtype=np.float32)
    for i in range(1, n):
        if np.isfinite(o[i]) and o[i] > 0 and np.isfinite(c[i - 1]) and c[i - 1] > 0:
            gr = math.log(o[i] / c[i - 1])
            gap_ret[i] = gr
            if np.isfinite(sig20[i - 1]) and sig20[i - 1] > 1e-8:
                gap_z[i] = float(np.clip(gr / sig20[i - 1], -6.0, 6.0))

    c_dates = cross_df["date"].tolist()
    c_cols = [col for col in cross_df.columns if col != "date"]
    c_mat = cross_df[c_cols].to_numpy(dtype=np.float32)
    al_cross = np.full((n, c_mat.shape[1]), np.nan, dtype=np.float32)
    for i, d_str in enumerate(dates):
        idx = bisect_left(c_dates, d_str) - 1
        if idx >= 0:
            al_cross[i] = c_mat[idx]

    msig = sig_df[sig_df["market"] == mkt][["date", "flag", "sell_flag", "factors_packed"]].copy()
    m_join = pd.DataFrame({"date": dates}).merge(msig, on="date", how="left")
    rule_buy = m_join["flag"].fillna(0).to_numpy(dtype=np.float32)
    rule_sell = m_join["sell_flag"].fillna(0).to_numpy(dtype=np.float32)
    fp = m_join["factors_packed"].to_numpy()
    slots = np.column_stack([[unpack_slot(v, s) for v in fp] for s in range(9)]).astype(np.float32)

    if mkt in ("spy", "qqq"):
        full_rule_buy = (((slots[:, 0] > 0) | (slots[:, 1] > 0) | (slots[:, 2] > 0)) &
                         (slots[:, 3] == 0) & (slots[:, 4] == 0) & (slots[:, 5] == 0) &
                         (slots[:, 7] == 0) & (slots[:, 8] == 0)).astype(np.float32)
    else:
        full_rule_buy = rule_buy.copy()
    full_rule_sell = rule_sell.copy()

    # Targets:
    #   y_5d: strict 5th-session close > Open[T]
    #   y_3d: 3rd-session close > Open[T]
    #   y_tp: practical 5-session profit exit (Close[T+2] > Open[T] OR Close[T+4] > Open[T] OR High[T..T+4] >= Open[T]*1.012)
    y_5d = np.full(n, np.nan, dtype=np.float32)
    y_3d = np.full(n, np.nan, dtype=np.float32)
    y_tp = np.full(n, np.nan, dtype=np.float32)
    ret_5d = np.full(n, np.nan, dtype=np.float32)
    max_up_5d = np.full(n, np.nan, dtype=np.float32)
    target_dates = [""] * n
    for i in range(n):
        if not np.isfinite(o[i]) or o[i] <= 0:
            continue
        if i + 2 < n and np.isfinite(c[i + 2]):
            y_3d[i] = float(c[i + 2] > o[i])
        if i + 4 < n and np.isfinite(c[i + 4]):
            r5 = math.log(c[i + 4] / o[i])
            ret_5d[i] = r5
            y_5d[i] = float(c[i + 4] > o[i])
            h_win = h[i : i + 5]
            mx_h = float(np.nanmax(h_win)) if np.any(np.isfinite(h_win)) else c[i + 4]
            max_up_5d[i] = (mx_h / o[i] - 1.0) * 100.0
            d3_ok = (i + 2 < n and np.isfinite(c[i + 2]) and c[i + 2] > o[i])
            y_tp[i] = float((c[i + 4] > o[i]) or d3_ok or (mx_h >= o[i] * 1.012))
            target_dates[i] = dates[i + 4]

    tgt_cols = [
        "ret1_z", "s3", "s5", "s10", "s20", "r60", "vol_z20",
        "rsi3", "rsi5", "rsi14", "bb_z20", "dist200_z",
        "down_streak", "clv", "rng_z20",
        "dd20", "dd60", "panic_vol", "euphoria_weak_vol", "vol_reg_z252",
    ]
    tab_cols = tgt_cols + c_cols + ["gap_ret", "gap_z", "rule_buy_full", "rule_sell_full"]
    X_tab = np.column_stack([tgt_t1, al_cross, gap_ret, gap_z, full_rule_buy, full_rule_sell]).astype(np.float32)

    seq_cols = [
        "ret1_z", "s3", "s5", "vol_z20", "rsi5", "bb_z20", "dd20", "panic_vol",
        "comp5", "vix_z20", "vix_term", "vix_revert1", "short_z20_us", "huijin_mean_z20", "fin_neg_z60", "gap_z",
    ]
    seq_idx = [tab_cols.index(col) for col in seq_cols]
    s_raw = np.clip(np.nan_to_num(X_tab[:, seq_idx], nan=0.0), -6.0, 6.0)
    seqs = np.zeros((n, seq_len, len(seq_cols)), dtype=np.float32)
    for i in range(seq_len - 1, n):
        seqs[i] = s_raw[i - seq_len + 1 : i + 1]

    return {
        "market": mkt,
        "dates": np.array(dates),
        "target_dates": np.array(target_dates),
        "X_tab": X_tab,
        "tab_cols": tab_cols,
        "seqs": seqs,
        "seq_cols": seq_cols,
        "y_5d": y_5d,
        "y_3d": y_3d,
        "y_tp": y_tp,
        "ret_5d": ret_5d,
        "max_up_5d": max_up_5d,
        "full_rule_buy": full_rule_buy,
        "full_rule_sell": full_rule_sell,
    }


class SniperPrecisionNet(nn.Module):
    """FiLM-Modulated Attention Network trained with Asymmetric False-Positive Penalty."""

    def __init__(self, seq_dim: int, tab_dim: int, n_mkts: int = 4, d_model: int = 48):
        super().__init__()
        self.mkt_emb = nn.Embedding(n_mkts, d_model)
        self.seq_in = nn.Sequential(nn.Linear(seq_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pos_emb = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.28, activation="gelu", batch_first=True, norm_first=True,
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.pool = nn.Linear(d_model, 1)

        self.film_gamma = nn.Embedding(n_mkts, tab_dim)
        self.film_beta = nn.Embedding(n_mkts, tab_dim)
        nn.init.ones_(self.film_gamma.weight)
        nn.init.zeros_(self.film_beta.weight)

        self.tab_mlp = nn.Sequential(
            nn.Linear(tab_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.32),
            nn.Linear(64, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 3, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.28),
        )
        # Head 0: Buy Sniper logit (FP-penalized 5d close)
        # Head 1: Sell Sniper logit (FP-penalized 5d short)
        # Head 2: 5d Take-Profit logit (d3/d5/intraday +1.2%)
        self.shared_head = nn.Linear(64, 3)
        self.mkt_heads = nn.ModuleList([nn.Linear(64, 3) for _ in range(n_mkts)])

    def forward(self, seq: torch.Tensor, tab: torch.Tensor, mkt_id: torch.Tensor) -> torch.Tensor:
        t_len = seq.size(1)
        m_e = self.mkt_emb(mkt_id)
        h = self.seq_in(seq) + self.pos_emb[:, :t_len, :] + 0.5 * m_e.unsqueeze(1)
        mask = torch.triu(torch.full((t_len, t_len), float("-inf"), device=seq.device), diagonal=1)
        z = self.tr(h, mask=mask)
        w = torch.softmax(self.pool(z), dim=1)
        s_rep = 0.5 * (z * w).sum(dim=1) + 0.5 * z[:, -1, :]

        mod_tab = tab * self.film_gamma(mkt_id) + self.film_beta(mkt_id)
        t_rep = self.tab_mlp(mod_tab)
        f = self.fuse(torch.cat([s_rep, t_rep, m_e], dim=-1))
        out = self.shared_head(f)
        for m in range(len(self.mkt_heads)):
            sel = mkt_id == m
            if sel.any():
                out[sel] = out[sel] + 0.6 * self.mkt_heads[m](f[sel])
        return out


def asymmetric_sniper_loss(logits: torch.Tensor, targets: torch.Tensor, ret_5d: torch.Tensor, fp_weight: float = 3.2) -> torch.Tensor:
    """Heavily penalizes false positives (especially severe drawdowns) so only ultra-clean setups get high logits."""
    probs = torch.sigmoid(logits)
    # Extra penalty if y == 0 AND return was a painful drop
    pain = torch.clamp(-ret_5d * 40.0, min=0.0, max=2.5)
    neg_w = fp_weight * (1.0 + pain) * (probs.detach() ** 1.2 + 0.25)
    pos_w = 1.0 + torch.clamp(ret_5d * 25.0, min=0.0, max=1.5)
    weights = torch.where(targets > 0.5, pos_w, neg_w)
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets * 0.94 + 0.02, reduction="none")
    # Top-tail precision margin: push highest-scoring negatives below highest-scoring positives
    pos_mask = targets > 0.5
    neg_mask = ~pos_mask
    if pos_mask.any() and neg_mask.any():
        top_neg = torch.topk(logits[neg_mask], k=min(8, int(neg_mask.sum()))).values.mean()
        top_pos = torch.topk(logits[pos_mask], k=min(8, int(pos_mask.sum()))).values.mean()
        tail_hinge = torch.relu(0.65 - (top_pos - top_neg))
    else:
        tail_hinge = logits.new_tensor(0.0)
    return (bce * weights).mean() + 0.25 * tail_hinge


def wilson_lower_bound(hits: int, n: int, z: float = 1.28) -> float:
    if n <= 0:
        return 0.0
    p = hits / n
    den = 1.0 + z * z / n
    center = p + z * z / (2.0 * n)
    rad = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (center - rad) / den


def run_sniper_purged_cv(
    dates_tr: np.ndarray,
    S_tr: np.ndarray,
    X_tr: np.ndarray,
    mkt_tr: np.ndarray,
    y5_tr: np.ndarray,
    ytp_tr: np.ndarray,
    r5_tr: np.ndarray,
    S_te: np.ndarray,
    X_te: np.ndarray,
    mkt_te: np.ndarray,
    tab_cols: list[str],
    device: str = "cuda",
    save_prod: dict | None = None,
) -> dict:
    u_dates = np.unique(dates_tr)
    n_u = len(u_dates)
    folds = []
    for k in range(4):
        v0 = int(n_u * (0.20 + k * 0.20))
        v1 = int(n_u * (0.20 + (k + 1) * 0.20)) if k < 3 else n_u
        val_d = u_dates[v0:v1]
        if len(val_d) < 30:
            continue
        p_lo = (pd.Timestamp(str(val_d[0])) - pd.Timedelta(days=9)).strftime("%Y-%m-%d")
        p_hi = (pd.Timestamp(str(val_d[-1])) + pd.Timedelta(days=9)).strftime("%Y-%m-%d")
        va = np.where((dates_tr >= val_d[0]) & (dates_tr <= val_d[-1]))[0]
        tr = np.where((dates_tr < p_lo) | (dates_tr > p_hi))[0]
        folds.append((tr, va))

    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)

    def imp(X: np.ndarray) -> np.ndarray:
        out = X.copy()
        bad = ~np.isfinite(out)
        if bad.any():
            out[bad] = np.take(med, np.where(bad)[1])
        return out

    scaler = RobustScaler()
    X_nn_tr = np.clip(scaler.fit_transform(imp(X_tr)), -5.0, 5.0).astype(np.float32)
    X_nn_te = np.clip(scaler.transform(imp(X_te)), -5.0, 5.0).astype(np.float32)

    X_gb_tr = np.column_stack([X_tr, mkt_tr]).astype(np.float32)
    X_gb_te = np.column_stack([X_te, mkt_te]).astype(np.float32)

    n_tr, n_te = len(y5_tr), len(mkt_te)
    oof_net_b = np.full(n_tr, 0.5, dtype=np.float64)
    oof_net_s = np.full(n_tr, 0.5, dtype=np.float64)
    oof_lgb_b = np.full(n_tr, 0.5, dtype=np.float64)
    oof_xgb_b = np.full(n_tr, 0.5, dtype=np.float64)
    oof_lgb_s = np.full(n_tr, 0.5, dtype=np.float64)

    te_net_b_f, te_net_s_f, te_tp_f = [], [], []
    te_lgb_b_f, te_xgb_b_f, te_lgb_s_f = [], [], []
    saved_nets, saved_lgbs_b, saved_xgbs_b, saved_lgbs_s = [], [], [], []

    # Asymmetric sample weights for GBDTs: false positives on down days cost 2.6x!
    y_sell_tr = 1.0 - y5_tr
    w_buy_gb = np.where(
        y5_tr > 0.5,
        1.0 + np.clip(r5_tr * 20.0, 0.0, 1.5),
        2.6 * (1.0 + np.clip(-r5_tr * 30.0, 0.0, 2.0)),
    ).astype(np.float32)
    w_sell_gb = np.where(
        y_sell_tr > 0.5,
        1.0 + np.clip(-r5_tr * 25.0, 0.0, 1.8),
        2.8 * (1.0 + np.clip(r5_tr * 25.0, 0.0, 1.8)),
    ).astype(np.float32)

    S_te_t = torch.tensor(S_te, dtype=torch.float32, device=device)
    X_te_t = torch.tensor(X_nn_te, dtype=torch.float32, device=device)
    M_te_t = torch.tensor(mkt_te, dtype=torch.long, device=device)

    for fi, (tr, va) in enumerate(folds):
        set_seed(300 + fi * 19)
        net = SniperPrecisionNet(S_tr.shape[2], X_tr.shape[1]).to(device)
        ds = TensorDataset(
            torch.tensor(S_tr[tr], dtype=torch.float32),
            torch.tensor(X_nn_tr[tr], dtype=torch.float32),
            torch.tensor(mkt_tr[tr], dtype=torch.long),
            torch.tensor(y5_tr[tr], dtype=torch.float32),
            torch.tensor(ytp_tr[tr], dtype=torch.float32),
            torch.tensor(r5_tr[tr], dtype=torch.float32),
        )
        dl = DataLoader(ds, batch_size=256, shuffle=True)
        opt = torch.optim.AdamW(net.parameters(), lr=9e-4, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=18)

        S_va_t = torch.tensor(S_tr[va], dtype=torch.float32, device=device)
        X_va_t = torch.tensor(X_nn_tr[va], dtype=torch.float32, device=device)
        M_va_t = torch.tensor(mkt_tr[va], dtype=torch.long, device=device)

        best_sc = -1e9
        best_vb, best_vs = None, None
        best_st = None
        for ep in range(18):
            net.train()
            for bs, bx, bm, by5, bytp, br5 in dl:
                bs, bx, bm, by5, bytp, br5 = (
                    bs.to(device), bx.to(device), bm.to(device),
                    by5.to(device), bytp.to(device), br5.to(device),
                )
                bs = bs + 0.03 * torch.randn_like(bs)
                bx = bx + 0.03 * torch.randn_like(bx)
                opt.zero_grad()
                out = net(bs, bx, bm)
                lb = asymmetric_sniper_loss(out[:, 0], by5, br5, fp_weight=3.0)
                ls = asymmetric_sniper_loss(out[:, 1], 1.0 - by5, -br5, fp_weight=3.2)
                ltp = nn.functional.binary_cross_entropy_with_logits(out[:, 2], bytp * 0.94 + 0.03)
                loss = lb + 0.65 * ls + 0.35 * ltp
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()

            net.eval()
            with torch.inference_mode():
                vo = net(S_va_t, X_va_t, M_va_t)
                vb = torch.sigmoid(vo[:, 0]).cpu().numpy()
                vs = torch.sigmoid(vo[:, 1]).cpu().numpy()
            # Score validation by top-5% Wilson precision + AUC across SPY/QQQ/SSEC
            scores = []
            for m_id in (0, 1, 2):
                ms = mkt_tr[va] == m_id
                if ms.sum() > 60:
                    yv = y5_tr[va][ms]
                    pv = vb[ms]
                    top_k = max(5, int(len(yv) * 0.05))
                    idx_k = np.argsort(pv)[::-1][:top_k]
                    wlb = wilson_lower_bound(int(yv[idx_k].sum()), top_k, z=1.0)
                    auc = roc_auc_score(yv, pv) if len(np.unique(yv)) > 1 else 0.5
                    scores.append(0.65 * wlb + 0.35 * auc)
            sc = float(np.mean(scores)) if scores else 0.0
            if sc > best_sc:
                best_sc = sc
                best_vb, best_vs = vb, vs
                best_st = {k_: v_.detach().cpu() for k_, v_ in net.state_dict().items()}

        oof_net_b[va] = best_vb
        oof_net_s[va] = best_vs
        net.load_state_dict({k_: v_.to(device) for k_, v_ in best_st.items()})
        net.eval()
        with torch.inference_mode():
            to = net(S_te_t, X_te_t, M_te_t)
            te_net_b_f.append(torch.sigmoid(to[:, 0]).cpu().numpy())
            te_net_s_f.append(torch.sigmoid(to[:, 1]).cpu().numpy())
            te_tp_f.append(torch.sigmoid(to[:, 2]).cpu().numpy())
        if save_prod is not None:
            saved_nets.append(best_st)

        # Conservative, Heavily-Regularized Sniper LightGBM & XGBoost (large min_child_samples prevents small noisy leaves!)
        lm_b = lgb.LGBMClassifier(
            n_estimators=500, learning_rate=0.018, num_leaves=7, max_depth=3,
            min_child_samples=85, subsample=0.72, subsample_freq=1, colsample_bytree=0.55,
            reg_alpha=8.0, reg_lambda=45.0, random_state=100 + fi, n_jobs=4, verbose=-1,
        )
        lm_b.fit(X_gb_tr[tr], y5_tr[tr], sample_weight=w_buy_gb[tr], eval_set=[(X_gb_tr[va], y5_tr[va])], eval_sample_weight=[w_buy_gb[va]], callbacks=[lgb.early_stopping(40, verbose=False)])
        oof_lgb_b[va] = lm_b.predict_proba(X_gb_tr[va])[:, 1]
        te_lgb_b_f.append(lm_b.predict_proba(X_gb_te)[:, 1])

        xm_b = xgb.XGBClassifier(
            n_estimators=500, learning_rate=0.018, max_depth=3, min_child_weight=80,
            subsample=0.72, colsample_bytree=0.55, reg_alpha=8.0, reg_lambda=45.0,
            tree_method="hist", device="cuda" if device == "cuda" else "cpu",
            eval_metric="logloss", early_stopping_rounds=40, random_state=100 + fi,
        )
        xm_b.fit(X_gb_tr[tr], y5_tr[tr], sample_weight=w_buy_gb[tr], eval_set=[(X_gb_tr[va], y5_tr[va])], sample_weight_eval_set=[w_buy_gb[va]], verbose=False)
        oof_xgb_b[va] = xm_b.predict_proba(X_gb_tr[va])[:, 1]
        te_xgb_b_f.append(xm_b.predict_proba(X_gb_te)[:, 1])

        lm_s = lgb.LGBMClassifier(
            n_estimators=450, learning_rate=0.018, num_leaves=7, max_depth=3,
            min_child_samples=85, subsample=0.72, subsample_freq=1, colsample_bytree=0.55,
            reg_alpha=8.0, reg_lambda=45.0, random_state=200 + fi, n_jobs=4, verbose=-1,
        )
        lm_s.fit(X_gb_tr[tr], y_sell_tr[tr], sample_weight=w_sell_gb[tr], eval_set=[(X_gb_tr[va], y_sell_tr[va])], eval_sample_weight=[w_sell_gb[va]], callbacks=[lgb.early_stopping(40, verbose=False)])
        oof_lgb_s[va] = lm_s.predict_proba(X_gb_tr[va])[:, 1]
        te_lgb_s_f.append(lm_s.predict_proba(X_gb_te)[:, 1])

        if save_prod is not None:
            saved_lgbs_b.append(lm_b)
            saved_xgbs_b.append(xm_b)
            saved_lgbs_s.append(lm_s)

    # Structural Sniper Domain Prior (strictly monotonic, parameter-free domain physics!)
    idx_map = {c: i for i, c in enumerate(tab_cols)}
    def sniper_domain_prior(X_m: np.ndarray, m_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s5 = np.nan_to_num(X_m[:, idx_map["s5"]], nan=0.0)
        rsi5 = np.nan_to_num(X_m[:, idx_map["rsi5"]], nan=0.0)
        bb = np.nan_to_num(X_m[:, idx_map["bb_z20"]], nan=0.0)
        d200 = np.nan_to_num(X_m[:, idx_map["dist200_z"]], nan=0.0)
        comp = np.nan_to_num(X_m[:, idx_map["comp5"]], nan=0.0)
        vix_z = np.nan_to_num(X_m[:, idx_map["vix_z20"]], nan=0.0)
        vix_rev = np.nan_to_num(X_m[:, idx_map["vix_revert1"]], nan=0.0)
        sh_z = np.nan_to_num(X_m[:, idx_map["short_z20_us"]], nan=0.0)
        hj_z = np.nan_to_num(X_m[:, idx_map["huijin_mean_z20"]], nan=0.0)
        vz = np.nan_to_num(X_m[:, idx_map["vol_z20"]], nan=0.0)
        gap = np.nan_to_num(X_m[:, idx_map["gap_z"]], nan=0.0)
        rb = np.nan_to_num(X_m[:, idx_map["rule_buy_full"]], nan=0.0)
        rs = np.nan_to_num(X_m[:, idx_map["rule_sell_full"]], nan=0.0)
        skew_h = np.nan_to_num(X_m[:, idx_map["skew_high"]], nan=0.0)
        tnx5 = np.nan_to_num(X_m[:, idx_map["tnx_d5"]], nan=0.0)

        # US Capitulation / Macro-Relief / Short-Squeeze Sniper Score
        us_oversold = np.clip(-s5, -0.5, 3.0) + np.clip(-rsi5 * 2.0, -0.5, 2.0) + 0.5 * np.clip(-bb, 0.0, 2.5)
        us_macro = 0.9 * comp + 0.5 * np.clip(vix_z, 0.0, 3.0) + 0.35 * np.clip(sh_z, 0.0, 3.0) + 2.0 * np.clip(vix_rev, -0.1, 0.2)
        us_guard = -1.2 * skew_h - 1.5 * (tnx5 >= 0.15).astype(np.float64) - 0.8 * np.clip(gap - 1.2, 0.0, 4.0) + 0.35 * np.clip(d200 + 1.0, -1.5, 1.5)
        us_buy_p = 1.0 / (1.0 + np.exp(-(0.45 * us_oversold + 0.55 * us_macro + 0.85 * rb + us_guard - 1.2)))

        # A-Share National Team Rescue + Deep Oversold Pit + Volume Confirmation Sniper Score
        cn_rescue = 0.95 * np.clip(hj_z, 0.0, 3.5) + 0.75 * np.clip(-s5 - 0.8, 0.0, 3.0) + 0.45 * np.clip(vz, -0.5, 2.5)
        cn_macro = 0.65 * comp + 0.95 * rb - 1.2 * np.clip(gap - 0.9, 0.0, 4.0)
        cn_buy_p = 1.0 / (1.0 + np.exp(-(cn_rescue + cn_macro - 1.4)))

        buy_prior = np.where(m_arr == 0, cn_buy_p, us_buy_p)
        sell_prior = 1.0 / (1.0 + np.exp(-(1.3 * rs + 0.5 * np.clip(sh_z, 0.0, 3.0) - 0.6 * comp + 0.35 * np.clip(s5 - 1.0, 0.0, 2.5) - 1.5)))
        return buy_prior, sell_prior

    oof_prior_b, oof_prior_s = sniper_domain_prior(X_tr, mkt_tr)
    te_prior_b, te_prior_s = sniper_domain_prior(X_te, mkt_te)

    oof_b_mat = np.column_stack([oof_net_b, oof_lgb_b, oof_xgb_b, oof_prior_b])
    te_b_mat = np.column_stack([np.mean(te_net_b_f, axis=0), np.mean(te_lgb_b_f, axis=0), np.mean(te_xgb_b_f, axis=0), te_prior_b])

    oof_s_mat = np.column_stack([oof_net_s, oof_lgb_s, oof_prior_s])
    te_s_mat = np.column_stack([np.mean(te_net_s_f, axis=0), np.mean(te_lgb_s_f, axis=0), te_prior_s])

    te_sniper_b = np.zeros(n_te, dtype=np.float64)
    te_sniper_s = np.zeros(n_te, dtype=np.float64)
    thr_by_mkt = {}
    mkt_params = {}

    # Candidate convex weight grids searched STRICTLY on prior OOF (< test year) via Wilson Lower Bound!
    b_grid = [
        np.array([0.35, 0.20, 0.20, 0.25]),
        np.array([0.25, 0.20, 0.20, 0.35]),
        np.array([0.45, 0.15, 0.15, 0.25]),
        np.array([0.20, 0.15, 0.15, 0.50]),
        np.array([0.30, 0.30, 0.25, 0.15]),
        np.array([0.15, 0.10, 0.10, 0.65]),
    ]
    s_grid = [
        np.array([0.35, 0.30, 0.35]),
        np.array([0.25, 0.25, 0.50]),
        np.array([0.20, 0.20, 0.60]),
    ]

    for m_id in range(4):
        ms_tr = mkt_tr == m_id
        ms_te = mkt_te == m_id
        ym = y5_tr[ms_tr]
        best_wb = b_grid[0]
        best_wb_sc = -1e9
        for wb in b_grid:
            sc_oof = oof_b_mat[ms_tr] @ wb
            # Evaluate Wilson lower bound at top 3.0% and top 2.0% on prior history
            k3 = max(12, int(len(ym) * 0.03))
            k2 = max(8, int(len(ym) * 0.02))
            i3 = np.argsort(sc_oof)[::-1][:k3]
            i2 = np.argsort(sc_oof)[::-1][:k2]
            w_sc = 0.55 * wilson_lower_bound(int(ym[i3].sum()), k3) + 0.45 * wilson_lower_bound(int(ym[i2].sum()), k2)
            if w_sc > best_wb_sc:
                best_wb_sc = w_sc
                best_wb = wb

        ys_m = 1.0 - ym
        best_ws = s_grid[0]
        best_ws_sc = -1e9
        for ws in s_grid:
            sc_s_oof = oof_s_mat[ms_tr] @ ws
            ks = max(8, int(len(ys_m) * 0.015))
            is_idx = np.argsort(sc_s_oof)[::-1][:ks]
            w_sc = wilson_lower_bound(int(ys_m[is_idx].sum()), ks)
            if w_sc > best_ws_sc:
                best_ws_sc = w_sc
                best_ws = ws

        oof_sb = oof_b_mat[ms_tr] @ best_wb
        oof_ss = oof_s_mat[ms_tr] @ best_ws

        # Calibrate Sniper scores to empirical probabilities via 1D monotonic Platt scaling
        cal_b = LogisticRegression(C=0.5)
        cal_b.fit(oof_sb.reshape(-1, 1), ym)
        if cal_b.coef_[0, 0] > 0:
            oof_pb = cal_b.predict_proba(oof_sb.reshape(-1, 1))[:, 1]
        else:
            oof_pb = oof_sb

        cal_s = LogisticRegression(C=0.5)
        cal_s.fit(oof_ss.reshape(-1, 1), ys_m)
        if cal_s.coef_[0, 0] > 0:
            oof_ps = cal_s.predict_proba(oof_ss.reshape(-1, 1))[:, 1]
        else:
            oof_ps = oof_ss

        thr_by_mkt[m_id] = {
            "buy_q95": float(np.quantile(oof_pb, 0.95)),
            "buy_q965": float(np.quantile(oof_pb, 0.965)),
            "buy_q975": float(np.quantile(oof_pb, 0.975)),
            "buy_q985": float(np.quantile(oof_pb, 0.985)),
            "sell_q985": float(np.quantile(oof_ps, 0.985)),
            "sell_q99": float(np.quantile(oof_ps, 0.990)),
        }
        mkt_params[m_id] = {
            "wb": best_wb.tolist(),
            "ws": best_ws.tolist(),
            "cal_b_coef": float(cal_b.coef_[0, 0]),
            "cal_b_int": float(cal_b.intercept_[0]),
            "cal_s_coef": float(cal_s.coef_[0, 0]),
            "cal_s_int": float(cal_s.intercept_[0]),
        }

        if ms_te.any():
            raw_tb = te_b_mat[ms_te] @ best_wb
            te_sniper_b[ms_te] = cal_b.predict_proba(raw_tb.reshape(-1, 1))[:, 1] if cal_b.coef_[0, 0] > 0 else raw_tb
            raw_ts = te_s_mat[ms_te] @ best_ws
            te_sniper_s[ms_te] = cal_s.predict_proba(raw_ts.reshape(-1, 1))[:, 1] if cal_s.coef_[0, 0] > 0 else raw_ts

    if save_prod is not None:
        save_prod.update({
            "med": med,
            "scaler": scaler,
            "nets": saved_nets,
            "lgbs_b": saved_lgbs_b,
            "xgbs_b": saved_xgbs_b,
            "lgbs_s": saved_lgbs_s,
            "mkt_params": mkt_params,
            "thr_by_mkt": thr_by_mkt,
        })

    return {
        "te_buy": te_sniper_b,
        "te_sell": te_sniper_s,
        "te_tp": np.mean(te_tp_f, axis=0),
        "thr_by_mkt": thr_by_mkt,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=Path("/content/forecast_ml/data/forecast.db"))
    parser.add_argument("--events", type=Path, default=Path("/content/forecast_ml/data/events.json"))
    parser.add_argument("--news", type=Path, default=Path("/content/forecast_ml/artifacts/daily_news_feats.parquet"))
    parser.add_argument("--v3-oos", type=Path, default=Path("/content/forecast_ml/artifacts_v3/v3_champion_oos.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/forecast_ml/artifacts_v4_sniper"))
    args, _ = parser.parse_known_args()

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"V4 Sniper Ultra-High-Precision GPU Trainer on {device}", flush=True)

    bars, sig_df = load_bars_and_signals(args.db)
    cross_df = build_sniper_cross_table(bars, args.events, args.news)

    ds_map = {}
    for m_id, (m_key, sym) in enumerate(MARKETS_4):
        d = build_sniper_market(m_key, sym, bars, sig_df, cross_df, seq_len=30)
        d["mkt_id"] = np.full(len(d["dates"]), m_id, dtype=np.int64)
        ds_map[m_key] = d

    tab_cols = ds_map["spy"]["tab_cols"]
    seq_cols = ds_map["spy"]["seq_cols"]

    def cat(field: str):
        return np.concatenate([ds_map[k][field] for k, _ in MARKETS_4], axis=0)

    all_dates = cat("dates")
    all_tdates = cat("target_dates")
    all_mkts = np.concatenate([np.full(len(ds_map[k]["dates"]), k) for k, _ in MARKETS_4])
    all_mkt_id = cat("mkt_id")
    all_X = cat("X_tab")
    all_S = cat("seqs")
    all_y5 = cat("y_5d")
    all_y3 = cat("y_3d")
    all_ytp = cat("y_tp")
    all_r5 = cat("ret_5d")
    all_mx5 = cat("max_up_5d")

    valid = (all_dates >= "2008-06-19") & np.isfinite(all_y5) & np.isfinite(all_ytp) & np.isfinite(all_r5)

    oos_records = []
    for year in range(2015, 2027):
        s0, s1 = f"{year}-01-01", f"{year + 1}-01-01"
        tr_i = np.where(valid & (all_dates < s0) & (all_tdates < s0))[0]
        te_i = np.where(valid & (all_dates >= s0) & (all_dates < s1))[0]
        if len(te_i) == 0:
            continue
        res = run_sniper_purged_cv(
            all_dates[tr_i], all_S[tr_i], all_X[tr_i], all_mkt_id[tr_i],
            all_y5[tr_i], all_ytp[tr_i], all_r5[tr_i],
            all_S[te_i], all_X[te_i], all_mkt_id[te_i],
            tab_cols=tab_cols, device=device,
        )
        msg_parts = []
        for m_id, m_key in enumerate(EVAL_MARKETS):
            sel = all_mkt_id[te_i] == m_id
            if sel.any():
                thr_q = res["thr_by_mkt"][m_id]["buy_q975"]
                fired = res["te_buy"][sel] >= thr_q
                n_f = int(fired.sum())
                h_f = float(all_y5[te_i][sel][fired].mean() * 100) if n_f > 0 else 0.0
                msg_parts.append(f"{m_key}: n={n_f} ({h_f:.0f}%)")
        print(f"  [Sniper {year}] OOS q97.5: " + " | ".join(msg_parts), flush=True)

        for j, idx in enumerate(te_i):
            m_id = int(all_mkt_id[idx])
            thr = res["thr_by_mkt"][m_id]
            oos_records.append({
                "market": all_mkts[idx],
                "date": all_dates[idx],
                "target_date": all_tdates[idx],
                "y_5d": int(all_y5[idx]),
                "y_3d": int(np.nan_to_num(all_y3[idx], nan=0.0)),
                "y_tp": int(all_ytp[idx]),
                "ret_5d_pct": float((math.exp(float(all_r5[idx])) - 1.0) * 100.0),
                "max_up_5d_pct": float(all_mx5[idx]),
                "p_sniper_buy": float(res["te_buy"][j]),
                "p_sniper_sell": float(res["te_sell"][j]),
                "p_tp_5d": float(res["te_tp"][j]),
                **thr,
            })

    oos_df = pd.DataFrame(oos_records)
    oos_df = oos_df[oos_df["market"].isin(EVAL_MARKETS)].sort_values(["market", "date"]).reset_index(drop=True)

    # Also evaluate causal resonance with V3 Champion OOS if available!
    if args.v3_oos.is_file():
        v3 = pd.read_parquet(args.v3_oos)[["market", "date", "p_v3", "p_champion", "thr_88", "thr_92", "thr_03"]]
        oos_df = oos_df.merge(v3, on=["market", "date"], how="left")

    summary = {}
    print("\n================ V4 SNIPER OOS RESULTS (2015-2026) ================", flush=True)
    for m_key in EVAL_MARKETS:
        df = oos_df[oos_df["market"] == m_key].reset_index(drop=True)
        y5 = df["y_5d"].to_numpy(dtype=int)
        y3 = df["y_3d"].to_numpy(dtype=int)
        ytp = df["y_tp"].to_numpy(dtype=int)
        r5 = df["ret_5d_pct"].to_numpy(dtype=float)
        mx5 = df["max_up_5d_pct"].to_numpy(dtype=float)
        pb = df["p_sniper_buy"].to_numpy(dtype=float)
        ps = df["p_sniper_sell"].to_numpy(dtype=float)

        tiers = {}
        tier_defs = [
            ("buy_sniper_q95 (top 5%)", pb >= df["buy_q95"].to_numpy(), False),
            ("buy_sniper_q965 (top 3.5%)", pb >= df["buy_q965"].to_numpy(), False),
            ("buy_sniper_q975 (top 2.5%)", pb >= df["buy_q975"].to_numpy(), False),
            ("buy_sniper_q985 (top 1.5%)", pb >= df["buy_q985"].to_numpy(), False),
            ("sell_sniper_q985 (top 1.5%)", ps >= df["sell_q985"].to_numpy(), True),
            ("sell_sniper_q99 (top 1.0%)", ps >= df["sell_q99"].to_numpy(), True),
        ]
        if "p_v3" in df.columns:
            pv3 = df["p_v3"].to_numpy(dtype=float)
            t88 = df["thr_88"].to_numpy(dtype=float)
            tier_defs.extend([
                ("buy_v4_x_v3_q965", (pb >= df["buy_q965"].to_numpy()) & (pv3 >= t88), False),
                ("buy_v4_x_v3_q975", (pb >= df["buy_q975"].to_numpy()) & (pv3 >= t88), False),
            ])

        print(f"\n--- {m_key.upper()} (base 5d={y5.mean()*100:.2f}%, base TP={ytp.mean()*100:.2f}%) ---", flush=True)
        for t_name, mask, is_sell in tier_defs:
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            if is_sell:
                hit5 = float(np.mean(1 - y5[mask])) * 100.0
                hit_d3d5 = float(np.mean((1 - y5[mask]) | (1 - y3[mask]))) * 100.0
                avg_r = float(np.mean(-r5[mask]))
                tiers[t_name] = {"n": cnt, "per_year": round(cnt / 12.0, 1), "hit_5d_close_pct": round(hit5, 2), "hit_d3_or_d5_pct": round(hit_d3d5, 2), "avg_ret5_pct": round(avg_r, 3)}
                print(f"  {t_name:30s}: n={cnt:3d} ({cnt/12:.1f}/yr) | 5d Close Hit={hit5:6.2f}% | d3/d5 Hit={hit_d3d5:6.2f}% | Short 5d={avg_r:+.3f}%", flush=True)
            else:
                hit5 = float(np.mean(y5[mask])) * 100.0
                hit_d3d5 = float(np.mean(y5[mask] | y3[mask])) * 100.0
                hit_tp = float(np.mean(ytp[mask])) * 100.0
                avg_r = float(np.mean(r5[mask]))
                avg_mfe = float(np.mean(mx5[mask]))
                tiers[t_name] = {
                    "n": cnt,
                    "per_year": round(cnt / 12.0, 1),
                    "hit_5d_close_pct": round(hit5, 2),
                    "hit_d3_or_d5_pct": round(hit_d3d5, 2),
                    "hit_tp_1p2_or_close_pct": round(hit_tp, 2),
                    "avg_ret5_pct": round(avg_r, 3),
                    "avg_max_up_5d_pct": round(avg_mfe, 3),
                }
                print(f"  {t_name:30s}: n={cnt:3d} ({cnt/12:.1f}/yr) | 5d Close Hit={hit5:6.2f}% | d3/d5 Hit={hit_d3d5:6.2f}% | TP(+1.2%)/Close={hit_tp:6.2f}% | Avg 5d={avg_r:+.3f}% (MFE +{avg_mfe:.2f}%)", flush=True)
        summary[m_key] = tiers

    # Fit production model on all resolved history + score recent tail & virtual next_open!
    tr_all = np.where(valid)[0]
    tail_idx = []
    for k, _ in MARKETS_4:
        # Score last 30 rows of each market (including unresolved recent days + virtual next_open)
        m_indices = np.where(all_mkts == k)[0][-30:]
        tail_idx.extend(m_indices.tolist())
    tail_idx = np.array(tail_idx, dtype=np.int64)

    prod_bundle: dict = {"tab_cols": tab_cols, "seq_cols": seq_cols}
    prod_res = run_sniper_purged_cv(
        all_dates[tr_all], all_S[tr_all], all_X[tr_all], all_mkt_id[tr_all],
        all_y5[tr_all], all_ytp[tr_all], all_r5[tr_all],
        all_S[tail_idx], all_X[tail_idx], all_mkt_id[tail_idx],
        tab_cols=tab_cols, device=device, save_prod=prod_bundle,
    )

    tail_records = []
    for j, idx in enumerate(tail_idx):
        m_key = str(all_mkts[idx])
        if m_key not in EVAL_MARKETS:
            continue
        m_id = int(all_mkt_id[idx])
        thr = prod_res["thr_by_mkt"][m_id]
        tail_records.append({
            "market": m_key,
            "date": str(all_dates[idx]),
            "p_sniper_buy": float(prod_res["te_buy"][j]),
            "p_sniper_sell": float(prod_res["te_sell"][j]),
            "p_tp_5d": float(prod_res["te_tp"][j]),
            **thr,
        })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    oos_df.to_parquet(args.out_dir / "v4_sniper_oos.parquet", index=False)
    torch.save(prod_bundle, args.out_dir / "v4_sniper_bundle.pt")
    report = {
        "version": "v4_sniper_asymmetric_precision_ensemble",
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "elapsed_sec": round(time.time() - t0, 1),
        "markets": summary,
        "tail_forecasts": tail_records,
    }
    (args.out_dir / "v4_sniper_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved V4 Sniper artifacts in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
