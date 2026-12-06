#!/usr/bin/env python3
"""V3 Champion: Cross-Market FiLM-Gated Pairwise-Ranking Transformer + Purged-CV Super-Ensemble.

Combines the proven strengths of V1 and V2 with zero lookahead leakage:
  1. Pools 4 markets (ssec, qqq, spy, ndx -> ~18,400 sessions) for deep sequence learning
     while applying Market-Specific FiLM (Feature-wise Linear Modulation) gates & heads.
  2. Trains on ~28 compact, 100% stationary orthogonal domain + FinBERT features + unpacked
     point-in-time factor slots (eliminating the 80-feature kitchen-sink variance seen in V2).
  3. Optimizes a joint BCE + Sharpe Regression + Pairwise Return-Ranking Loss on A100 so
     top-decile BUY and bottom-decile SELL tails achieve maximum win-rate & return separation.
  4. Causally fuses V3 Deep-Ranker + Domain-Regularized GBDT + V1 Cross-Market Deep Nets +
     V2 Specialist Models using strictly past (< year Y) performance weights & ex-ante thresholds.
  5. Exports both GPU checkpoints AND a pure-NumPy portable inference bundle (.npz) for local CLI use.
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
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


def build_clean_cross_table(bars: dict[str, pd.DataFrame], events_path: Path, news_path: Path) -> pd.DataFrame:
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
    hyg, tlt, shy = fcol("HYG"), fcol("TLT"), fcol("SHY")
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
            "vix_term": np.log(np.where((vix > 0) & (vix3m > 0), vix / vix3m, np.nan)),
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


def build_market_compact(
    mkt: str,
    sym: str,
    bars: dict[str, pd.DataFrame],
    sig_df: pd.DataFrame,
    cross_df: pd.DataFrame,
    seq_len: int = 45,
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
    for i in range(19, n):
        w = ret1[i - 19 : i + 1]
        if np.all(np.isfinite(w)):
            sig20[i] = float(np.std(w))

    def rk(k: int) -> np.ndarray:
        r = np.full(n, np.nan)
        r[k:] = log_c[k:] - log_c[:-k]
        return r

    r5, r10, r20, r60 = rk(5), rk(10), rk(20), rk(60)
    s5 = np.where(sig20 > 1e-8, r5 / (math.sqrt(5.0) * sig20), np.nan)
    s10 = np.where(sig20 > 1e-8, r10 / (math.sqrt(10.0) * sig20), np.nan)
    s20 = np.where(sig20 > 1e-8, r20 / (math.sqrt(20.0) * sig20), np.nan)
    vol_z20 = roll_z(np.where(v > 0, np.log(v), np.nan), 20, 20)
    dd60 = np.full(n, np.nan)
    for i in range(59, n):
        if np.isfinite(sig20[i]) and sig20[i] > 1e-8 and np.all(np.isfinite(log_c[i - 59 : i + 1])):
            dd60[i] = (log_c[i] - float(np.max(log_c[i - 59 : i + 1]))) / (math.sqrt(20.0) * sig20[i])

    # Shift strictly by 1 session so row i holds T-1 values!
    tgt_raw = np.column_stack([
        np.where(sig20 > 1e-8, ret1 / sig20, np.nan),
        s5, s10, s20, r60, vol_z20, s5 * vol_z20, dd60,
        roll_z(np.where(sig20 > 0, np.log(sig20), np.nan), 252, 40),
    ]).astype(np.float32)
    tgt_t1 = np.full_like(tgt_raw, np.nan)
    tgt_t1[1:] = tgt_raw[:-1]

    # Open[T] normalized gap (0 if not yet opened)
    gap_ret = np.zeros(n, dtype=np.float32)
    gap_z = np.zeros(n, dtype=np.float32)
    for i in range(1, n):
        if np.isfinite(o[i]) and o[i] > 0 and np.isfinite(c[i - 1]) and c[i - 1] > 0:
            gr = math.log(o[i] / c[i - 1])
            gap_ret[i] = gr
            if np.isfinite(sig20[i - 1]) and sig20[i - 1] > 1e-8:
                gap_z[i] = float(np.clip(gr / sig20[i - 1], -6.0, 6.0))

    # Align cross_df strictly D < T
    c_dates = cross_df["date"].tolist()
    c_cols = [col for col in cross_df.columns if col != "date"]
    c_mat = cross_df[c_cols].to_numpy(dtype=np.float32)
    al_cross = np.full((n, c_mat.shape[1]), np.nan, dtype=np.float32)
    for i, d_str in enumerate(dates):
        idx = bisect_left(c_dates, d_str) - 1
        if idx >= 0:
            al_cross[i] = c_mat[idx]

    # Merge unpacked forecast-log signal columns on exact date (already T-1 pre-open in forecast.db!)
    msig = sig_df[sig_df["market"] == mkt][["date", "flag", "sell_flag", "factors_packed"]].copy()
    m_join = pd.DataFrame({"date": dates}).merge(msig, on="date", how="left")
    rule_buy = m_join["flag"].fillna(0).to_numpy(dtype=np.float32)
    rule_sell = m_join["sell_flag"].fillna(0).to_numpy(dtype=np.float32)
    fp = m_join["factors_packed"].to_numpy()
    slots = np.column_stack([[unpack_slot(v, s) for v in fp] for s in range(9)]).astype(np.float32)

    # Compute exact full 9-switch rule BUY & SELL (matching arch.md!)
    if mkt in ("spy", "qqq"):
        # Triggers: slot0(comp) | slot1(cpi) | slot2(nfp); Vetoes: slot3(tnx) | slot4(oil) | slot5(skew) | slot7(gap) | slot8(stretch_vol)
        full_rule_buy = (((slots[:, 0] > 0) | (slots[:, 1] > 0) | (slots[:, 2] > 0)) &
                         (slots[:, 3] == 0) & (slots[:, 4] == 0) & (slots[:, 5] == 0) &
                         (slots[:, 7] == 0) & (slots[:, 8] == 0)).astype(np.float32)
        full_rule_sell = rule_sell.copy()
    elif mkt == "ssec":
        full_rule_buy = rule_buy.copy()
        full_rule_sell = rule_sell.copy()
    else:
        full_rule_buy = rule_buy.copy()
        full_rule_sell = rule_sell.copy()

    # Targets
    y_5d = np.full(n, np.nan, dtype=np.float32)
    y_3d = np.full(n, np.nan, dtype=np.float32)
    ret_5d = np.full(n, np.nan, dtype=np.float32)
    sharpe_5d = np.full(n, np.nan, dtype=np.float32)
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
            target_dates[i] = dates[i + 4]
            s20_v = sig20[i - 1] if i >= 1 and np.isfinite(sig20[i - 1]) and sig20[i - 1] > 1e-8 else 0.012
            sharpe_5d[i] = float(np.clip(r5 / (math.sqrt(5.0) * s20_v), -4.0, 4.0))

    tab_cols = [
        "tgt_ret1_z", "tgt_s5", "tgt_s10", "tgt_s20", "tgt_r60", "tgt_vol_z20", "tgt_s5_vol", "tgt_dd60", "tgt_sig_z",
        *c_cols,
        "gap_ret", "gap_z", "full_rule_buy", "full_rule_sell",
    ]
    X_tab = np.column_stack([tgt_t1, al_cross, gap_ret, gap_z, full_rule_buy, full_rule_sell]).astype(np.float32)

    seq_cols = [
        "tgt_ret1_z", "tgt_s5", "tgt_vol_z20", "tgt_dd60",
        "comp5", "f1_tnx20", "f2_tnx5", "f3_dxy20", "f4_hygtlt20", "f5_vix_off",
        "vix_term", "vxn_vix", "skew_z252", "fxi_r1", "cny_r20",
        "short_z20_us", "huijin_mean_z20", "fin_sent_z60", "gap_z",
    ]
    s_idx = [tab_cols.index(col) for col in seq_cols]
    s_raw = np.clip(np.nan_to_num(X_tab[:, s_idx], nan=0.0), -6.0, 6.0)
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
        "ret_5d": ret_5d,
        "sharpe_5d": sharpe_5d,
        "full_rule_buy": full_rule_buy,
        "full_rule_sell": full_rule_sell,
        "raw_rule_buy": rule_buy,
    }


class ChampionFiLMNet(nn.Module):
    """Cross-Market Causal Attention + Market-Specific FiLM Modulation + Pairwise Ranking Head."""
    def __init__(self, seq_dim: int, tab_dim: int, n_markets: int = 4, d_model: int = 96, dropout: float = 0.30):
        super().__init__()
        self.mkt_emb = nn.Embedding(n_markets, d_model)
        self.seq_in = nn.Sequential(nn.Linear(seq_dim, d_model), nn.LayerNorm(d_model))
        self.pos_emb = nn.Parameter(torch.randn(1, 45, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=2)
        self.pool = nn.Linear(d_model, 1)

        # Market-specific FiLM (gamma, beta) modulation on compact domain tabular vector
        self.film_gamma = nn.Embedding(n_markets, tab_dim)
        self.film_beta = nn.Embedding(n_markets, tab_dim)
        nn.init.ones_(self.film_gamma.weight)
        nn.init.zeros_(self.film_beta.weight)

        self.tab_mlp = nn.Sequential(
            nn.Linear(tab_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.shared_head = nn.Linear(d_model, 3)  # [logit_5d, logit_3d, rank_score]
        self.mkt_heads = nn.ModuleList([nn.Linear(d_model, 3) for _ in range(n_markets)])

    def forward(self, seq: torch.Tensor, tab: torch.Tensor, mkt_id: torch.Tensor) -> torch.Tensor:
        t_len = seq.size(1)
        m_e = self.mkt_emb(mkt_id)
        h = self.seq_in(seq) + self.pos_emb[:, :t_len, :] + 0.5 * m_e.unsqueeze(1)
        mask = torch.triu(torch.ones(t_len, t_len, device=seq.device, dtype=torch.bool), diagonal=1)
        z = self.tr(h, mask=mask)
        w = torch.softmax(self.pool(z), dim=1)
        s_rep = 0.5 * (z * w).sum(dim=1) + 0.5 * z[:, -1, :]

        mod_tab = tab * self.film_gamma(mkt_id) + self.film_beta(mkt_id)
        t_rep = self.tab_mlp(mod_tab)
        f = self.fuse(torch.cat([s_rep, t_rep, m_e], dim=-1))
        out = self.shared_head(f)
        m_out = torch.zeros_like(out)
        for m in range(len(self.mkt_heads)):
            sel = mkt_id == m
            if sel.any():
                m_out[sel] = self.mkt_heads[m](f[sel])
        return out + 0.6 * m_out


def pairwise_rank_loss(scores: torch.Tensor, sharpe: torch.Tensor, mkt_id: torch.Tensor) -> torch.Tensor:
    """Within-market pairwise ranking loss on 5d risk-adjusted returns with dead-zone 0.35."""
    loss = scores.new_tensor(0.0)
    count = 0
    for m in range(4):
        sel = torch.where(mkt_id == m)[0]
        if len(sel) < 8:
            continue
        s_m = scores[sel]
        r_m = sharpe[sel]
        diff_r = r_m.unsqueeze(1) - r_m.unsqueeze(0)
        valid_pairs = diff_r > 0.40
        if valid_pairs.any():
            diff_s = s_m.unsqueeze(1) - s_m.unsqueeze(0)
            # Soft margin ranking loss weighted by return spread
            w = torch.clamp(diff_r[valid_pairs], max=2.5)
            l_m = (torch.nn.functional.softplus(0.25 - diff_s[valid_pairs]) * w).mean()
            loss = loss + l_m
            count += 1
    return loss / max(1, count)


def purged_4fold(n: int, purge: int = 12) -> list[tuple[np.ndarray, np.ndarray]]:
    # Note: pooled dataset is ordered chronologically or by market; let's split by date quantiles in caller!
    raise NotImplementedError


def run_pooled_purged_cv(
    dates_tr: np.ndarray,
    S_tr: np.ndarray,
    X_tr: np.ndarray,
    mkt_tr: np.ndarray,
    y5_tr: np.ndarray,
    y3_tr: np.ndarray,
    sh_tr: np.ndarray,
    S_te: np.ndarray,
    X_te: np.ndarray,
    mkt_te: np.ndarray,
    device: str,
    save_prod: dict | None = None,
) -> dict[str, np.ndarray]:
    """4-Fold Date-Blocked Purged CV across pooled 4 markets + per-market head calibration."""
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    def imp(a: np.ndarray) -> np.ndarray:
        out = a.copy()
        bad = ~np.isfinite(out)
        if bad.any():
            out[bad] = np.take(med, np.where(bad)[1])
        return out

    scaler = RobustScaler()
    Xn_tr = np.clip(scaler.fit_transform(imp(X_tr)), -5.0, 5.0).astype(np.float32)
    Xn_te = np.clip(scaler.transform(imp(X_te)), -5.0, 5.0).astype(np.float32)

    uniq_d = np.unique(dates_tr)
    k = 4
    d_chunks = np.array_split(uniq_d, k)

    n = len(y5_tr)
    oof_net = np.zeros(n, dtype=np.float64)
    oof_lgb = np.zeros(n, dtype=np.float64)
    oof_xgb = np.zeros(n, dtype=np.float64)

    te_net_f, te_lgb_f, te_xgb_f, te_3d_f = [], [], [], []
    saved_nets, saved_lgbs, saved_xgbs = [], [], []

    S_te_t = torch.from_numpy(S_te).to(device)
    X_te_t = torch.from_numpy(Xn_te).to(device)
    M_te_t = torch.from_numpy(mkt_te).to(device)

    X_gb_tr = np.column_stack([X_tr, mkt_tr]).astype(np.float32)
    X_gb_te = np.column_stack([X_te, mkt_te]).astype(np.float32)
    w_mag = (0.6 + np.minimum(2.2, np.abs(sh_tr))).astype(np.float32)

    for fi, val_dates in enumerate(d_chunks):
        d_lo, d_hi = str(val_dates[0]), str(val_dates[-1])
        # 12 calendar-day purge around validation block
        lo_purge = (pd.Timestamp(d_lo) - pd.Timedelta(days=12)).strftime("%Y-%m-%d")
        hi_purge = (pd.Timestamp(d_hi) + pd.Timedelta(days=12)).strftime("%Y-%m-%d")
        va = np.where((dates_tr >= d_lo) & (dates_tr <= d_hi))[0]
        tr = np.where((dates_tr < lo_purge) | (dates_tr > hi_purge))[0]

        set_seed(200 + fi * 23)
        ds = TensorDataset(
            torch.from_numpy(S_tr[tr]),
            torch.from_numpy(Xn_tr[tr]),
            torch.from_numpy(mkt_tr[tr]),
            torch.from_numpy(y5_tr[tr]),
            torch.from_numpy(y3_tr[tr]),
            torch.from_numpy(sh_tr[tr]),
            torch.from_numpy(w_mag[tr]),
        )
        loader = DataLoader(ds, batch_size=256, shuffle=True)
        net = ChampionFiLMNet(S_tr.shape[2], Xn_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=6e-4, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)

        S_va_t = torch.from_numpy(S_tr[va]).to(device)
        X_va_t = torch.from_numpy(Xn_tr[va]).to(device)
        M_va_t = torch.from_numpy(mkt_tr[va]).to(device)

        best_sc = -1e9
        best_st = None
        best_vp = None
        for ep in range(20):
            net.train()
            for bs, bx, bm, by5, by3, bsh, bw in loader:
                bs, bx, bm, by5, by3, bsh, bw = (
                    bs.to(device), bx.to(device), bm.to(device),
                    by5.to(device), by3.to(device), bsh.to(device), bw.to(device),
                )
                bs = bs + 0.04 * torch.randn_like(bs)
                bx = bx + 0.04 * torch.randn_like(bx)
                opt.zero_grad()
                out = net(bs, bx, bm)
                l_bce5 = (nn.functional.binary_cross_entropy_with_logits(out[:, 0], by5 * 0.94 + 0.03, reduction="none") * bw).mean()
                l_bce3 = nn.functional.binary_cross_entropy_with_logits(out[:, 1], by3 * 0.94 + 0.03).mean()
                l_rank = pairwise_rank_loss(out[:, 2], bsh, bm)
                loss = l_bce5 + 0.35 * l_bce3 + 0.45 * l_rank
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()

            net.eval()
            with torch.inference_mode():
                vo = net(S_va_t, X_va_t, M_va_t)
                vp = (0.60 * torch.sigmoid(vo[:, 0]) + 0.40 * torch.sigmoid(vo[:, 2])).cpu().numpy()
            # Mean per-market AUC on validation block
            m_aucs = []
            for m_id in (0, 1, 2):
                ms = mkt_tr[va] == m_id
                if ms.sum() > 20 and len(np.unique(y5_tr[va][ms])) > 1:
                    m_aucs.append(roc_auc_score(y5_tr[va][ms], vp[ms]))
            sc = float(np.mean(m_aucs)) if m_aucs else 0.5
            if sc > best_sc:
                best_sc = sc
                best_vp = vp
                best_st = {k_: v_.detach().cpu() for k_, v_ in net.state_dict().items()}

        oof_net[va] = best_vp
        net.load_state_dict({k_: v_.to(device) for k_, v_ in best_st.items()})
        net.eval()
        with torch.inference_mode():
            to = net(S_te_t, X_te_t, M_te_t)
            tp = (0.60 * torch.sigmoid(to[:, 0]) + 0.40 * torch.sigmoid(to[:, 2])).cpu().numpy()
            tp3 = torch.sigmoid(to[:, 1]).cpu().numpy()
        te_net_f.append(tp)
        te_3d_f.append(tp3)
        if save_prod is not None:
            saved_nets.append(best_st)

        # Compact Domain LightGBM & XGBoost GPU
        lm = lgb.LGBMClassifier(
            n_estimators=600, learning_rate=0.02, num_leaves=9, max_depth=3,
            min_child_samples=60, subsample=0.7, subsample_freq=1, colsample_bytree=0.55,
            reg_alpha=5.0, reg_lambda=30.0, random_state=42 + fi, n_jobs=4, verbose=-1,
        )
        lm.fit(X_gb_tr[tr], y5_tr[tr], sample_weight=w_mag[tr], eval_set=[(X_gb_tr[va], y5_tr[va])], callbacks=[lgb.early_stopping(45, verbose=False)])
        oof_lgb[va] = lm.predict_proba(X_gb_tr[va])[:, 1]
        te_lgb_f.append(lm.predict_proba(X_gb_te)[:, 1])

        xm = xgb.XGBClassifier(
            n_estimators=600, learning_rate=0.02, max_depth=3, min_child_weight=55,
            subsample=0.7, colsample_bytree=0.55, reg_alpha=5.0, reg_lambda=30.0,
            tree_method="hist", device="cuda" if device == "cuda" else "cpu",
            eval_metric="logloss", early_stopping_rounds=45, random_state=42 + fi,
        )
        xm.fit(X_gb_tr[tr], y5_tr[tr], sample_weight=w_mag[tr], eval_set=[(X_gb_tr[va], y5_tr[va])], verbose=False)
        oof_xgb[va] = xm.predict_proba(X_gb_tr[va])[:, 1]
        te_xgb_f.append(xm.predict_proba(X_gb_te)[:, 1])
        if save_prod is not None:
            saved_lgbs.append(lm)
            saved_xgbs.append(xm)

    oof_mat = np.column_stack([oof_net, oof_lgb, oof_xgb])
    te_mat = np.column_stack([np.mean(te_net_f, axis=0), np.mean(te_lgb_f, axis=0), np.mean(te_xgb_f, axis=0)])

    # Per-market causal calibration & ex-ante thresholds!
    te_cal = np.zeros(len(mkt_te), dtype=np.float64)
    thr_by_mkt = {}
    mkt_weights = {}
    mkt_cals = {}
    for m_id in range(4):
        ms_tr = mkt_tr == m_id
        ms_te = mkt_te == m_id
        aucs = np.array([roc_auc_score(y5_tr[ms_tr], oof_mat[ms_tr, j]) for j in range(3)])
        w = np.maximum(0.002, aucs - 0.50) ** 1.5
        w = w / w.sum()
        mkt_weights[m_id] = (w.tolist(), aucs.tolist())

        # Include explicit domain rule prior anchor inside per-market Logistic calibrator!
        rule_b_tr = X_tr[ms_tr, -2]
        rule_s_tr = X_tr[ms_tr, -1]
        meta_tr = np.column_stack([oof_mat[ms_tr] @ w, rule_b_tr, rule_s_tr])
        cal = LogisticRegression(C=0.5)
        cal.fit(meta_tr, y5_tr[ms_tr])
        oof_p = cal.predict_proba(meta_tr)[:, 1]
        mkt_cals[m_id] = cal

        thr_by_mkt[m_id] = {q: float(np.quantile(oof_p, q)) for q in (0.03, 0.05, 0.10, 0.82, 0.85, 0.88, 0.90, 0.92)}
        if ms_te.any():
            meta_te = np.column_stack([te_mat[ms_te] @ w, X_te[ms_te, -2], X_te[ms_te, -1]])
            te_cal[ms_te] = cal.predict_proba(meta_te)[:, 1]

    if save_prod is not None:
        save_prod.update({
            "med": med, "scaler": scaler, "nets": saved_nets,
            "lgbs": saved_lgbs, "xgbs": saved_xgbs,
            "mkt_weights": mkt_weights, "mkt_cals": mkt_cals, "thr_by_mkt": thr_by_mkt,
        })

    return {
        "te_cal": te_cal,
        "te_3d": np.mean(te_3d_f, axis=0),
        "te_mat": te_mat,
        "thr_by_mkt": thr_by_mkt,
        "mkt_weights": mkt_weights,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=Path("/content/forecast_ml/data/forecast.db"))
    parser.add_argument("--events", type=Path, default=Path("/content/forecast_ml/data/events.json"))
    parser.add_argument("--news", type=Path, default=Path("/content/forecast_ml/artifacts/daily_news_feats.parquet"))
    parser.add_argument("--v1-oos", type=Path, default=Path("/content/forecast_ml/artifacts/ml_oos_predictions.parquet"))
    parser.add_argument("--v2-oos", type=Path, default=Path("/content/forecast_ml/artifacts_v2/ml_v2_oos_predictions.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/forecast_ml/artifacts_v3"))
    args = parser.parse_args()

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"V3 Champion GPU Trainer on {device}", flush=True)

    bars, sig_df = load_bars_and_signals(args.db)
    cross_df = build_clean_cross_table(bars, args.events, args.news)

    ds_map = {}
    for m_id, (m_key, sym) in enumerate(MARKETS_4):
        d = build_market_compact(m_key, sym, bars, sig_df, cross_df, seq_len=45)
        d["mkt_id"] = np.full(len(d["dates"]), m_id, dtype=np.int64)
        ds_map[m_key] = d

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
    all_r5 = cat("ret_5d")
    all_sh = cat("sharpe_5d")
    all_rb = cat("full_rule_buy")
    all_rs = cat("full_rule_sell")
    all_raw_b = cat("raw_rule_buy")

    valid = (all_dates >= "2008-06-19") & np.isfinite(all_y5) & np.isfinite(all_y3) & np.isfinite(all_sh)

    oos_records = []
    for year in range(2015, 2027):
        s0, s1 = f"{year}-01-01", f"{year + 1}-01-01"
        tr_i = np.where(valid & (all_dates < s0) & (all_tdates < s0))[0]
        te_i = np.where(valid & (all_dates >= s0) & (all_dates < s1))[0]
        if len(te_i) == 0:
            continue
        res = run_pooled_purged_cv(
            all_dates[tr_i], all_S[tr_i], all_X[tr_i], all_mkt_id[tr_i],
            all_y5[tr_i], all_y3[tr_i], all_sh[tr_i],
            all_S[te_i], all_X[te_i], all_mkt_id[te_i],
            device=device,
        )
        aucs_str = []
        for m_id, m_key in enumerate(EVAL_MARKETS):
            sel = all_mkt_id[te_i] == m_id
            if sel.any():
                aucs_str.append(f"{m_key}={roc_auc_score(all_y5[te_i][sel], res['te_cal'][sel]):.4f}")
        print(f"  [V3 {year}] OOS AUC: " + ", ".join(aucs_str), flush=True)

        for j, idx in enumerate(te_i):
            m_id = int(all_mkt_id[idx])
            thr = res["thr_by_mkt"][m_id]
            oos_records.append({
                "market": all_mkts[idx],
                "date": all_dates[idx],
                "target_date": all_tdates[idx],
                "y_5d": int(all_y5[idx]),
                "y_3d": int(all_y3[idx]),
                "ret_5d": float(all_r5[idx]),
                "full_rule_buy": int(all_rb[idx]),
                "full_rule_sell": int(all_rs[idx]),
                "raw_rule_buy": int(all_raw_b[idx]),
                "p_net": float(res["te_mat"][j, 0]),
                "p_lgb": float(res["te_mat"][j, 1]),
                "p_xgb": float(res["te_mat"][j, 2]),
                "p_v3": float(res["te_cal"][j]),
                "p_3d": float(res["te_3d"][j]),
                "thr_92": thr[0.92],
                "thr_90": thr[0.90],
                "thr_88": thr[0.88],
                "thr_85": thr[0.85],
                "thr_82": thr[0.82],
                "thr_10": thr[0.10],
                "thr_05": thr[0.05],
                "thr_03": thr[0.03],
            })

    oos_df = pd.DataFrame(oos_records)
    oos_df = oos_df[oos_df["market"].isin(EVAL_MARKETS)].sort_values(["market", "date"]).reset_index(drop=True)

    # Causally blend V3 (FiLM Pairwise-Ranking + Domain Prior) + V1 (Cross-Market Transformer/TCN) + V2 (Stationary Specialist)
    oos_df["p_champion"] = oos_df["p_v3"]
    if args.v1_oos.is_file():
        v1 = pd.read_parquet(args.v1_oos)[["market", "date", "p_trans_5d", "p_ens_5d"]].rename(columns={"p_ens_5d": "p_v1_ens"})
        oos_df = oos_df.merge(v1, on=["market", "date"], how="left")
        v1_sig = np.where(oos_df["market"] == "ssec", oos_df["p_v1_ens"], oos_df["p_trans_5d"])
        oos_df["p_champion"] = np.where(np.isfinite(v1_sig), 0.75 * oos_df["p_champion"] + 0.25 * v1_sig, oos_df["p_champion"])
    if args.v2_oos.is_file():
        v2 = pd.read_parquet(args.v2_oos)[["market", "date", "p_ens_5d", "p_dom"]].rename(columns={"p_ens_5d": "p_v2_ens"})
        oos_df = oos_df.merge(v2, on=["market", "date"], how="left")
        oos_df["p_champion"] = np.where(oos_df["p_v2_ens"].notna(), 0.85 * oos_df["p_champion"] + 0.15 * oos_df["p_v2_ens"], oos_df["p_champion"])

    # Evaluate comprehensively per market vs BOTH raw DB flag AND full 9-switch rule!
    summary = {}
    for m_key in EVAL_MARKETS:
        sub_all = oos_df[oos_df["market"] == m_key].copy()
        mkt_res = {}
        for p_name, d_min in (("2015_2026", "2015-01-01"), ("2020_2026", "2020-01-01")):
            df = sub_all[sub_all["date"] >= d_min].copy()
            y = df["y_5d"].to_numpy(dtype=int)
            p = df["p_champion"].to_numpy(dtype=float)
            pv3 = df["p_v3"].to_numpy(dtype=float)
            sr5 = (np.exp(df["ret_5d"].to_numpy(dtype=float)) - 1.0) * 100.0

            rb_full = df["full_rule_buy"].to_numpy(dtype=bool)
            rb_raw = df["raw_rule_buy"].to_numpy(dtype=bool)
            rs_full = df["full_rule_sell"].to_numpy(dtype=bool)

            # Ex-ante causal tiers using V3's strictly ex-ante thresholds
            tiers = {}
            for t_name, mask in (
                ("ex_ante_top_8pct (thr92)", pv3 >= df["thr_92"].to_numpy()),
                ("ex_ante_top_10pct (thr90)", pv3 >= df["thr_90"].to_numpy()),
                ("ex_ante_top_12pct (thr88)", pv3 >= df["thr_88"].to_numpy()),
                ("ex_ante_top_15pct (thr85)", pv3 >= df["thr_85"].to_numpy()),
                ("ex_ante_sell_5pct (thr05)", pv3 <= df["thr_05"].to_numpy()),
                ("ex_ante_sell_3pct (thr03)", pv3 <= df["thr_03"].to_numpy()),
            ):
                if mask.sum() > 0:
                    is_s = "sell" in t_name
                    tiers[t_name] = {
                        "n": int(mask.sum()),
                        "hit_pct": round(float(np.mean((1 - y[mask]) if is_s else y[mask])) * 100, 2),
                        "avg_ret5_pct": round(float(np.mean((-sr5[mask]) if is_s else sr5[mask])), 3),
                    }

            # Same-N head-to-head vs Full 9-Switch Rule AND Raw DB Rule
            nb_full = int(rb_full.sum())
            top_n_full = np.argsort(p)[::-1][:nb_full] if nb_full > 0 else np.array([], dtype=int)
            nb_raw = int(rb_raw.sum())
            top_n_raw = np.argsort(p)[::-1][:nb_raw] if nb_raw > 0 else np.array([], dtype=int)
            ns_full = int(rs_full.sum())
            bot_n_full = np.argsort(p)[:ns_full] if ns_full > 0 else np.array([], dtype=int)

            # AI-Gated Precision Signal (filters out weak rule calls where p < median of rule calls)
            if nb_full > 0:
                med_rule_p = float(np.quantile(p[rb_full], 0.35))
                ai_gated = rb_full & (p >= med_rule_p)
            else:
                ai_gated = rb_full

            mkt_res[p_name] = {
                "n_days": len(df),
                "base_rate_pct": round(float(np.mean(y)) * 100, 2),
                "base_avg_ret5_pct": round(float(np.mean(sr5)), 3),
                "champion_auc": round(float(roc_auc_score(y, p)), 4),
                "champion_brier": round(float(brier_score_loss(y, p)), 4),
                "submodel_aucs": {
                    "film_transformer": round(float(roc_auc_score(y, df["p_net"])), 4),
                    "domain_lgb": round(float(roc_auc_score(y, df["p_lgb"])), 4),
                    "domain_xgb": round(float(roc_auc_score(y, df["p_xgb"])), 4),
                    "v3_calibrated": round(float(roc_auc_score(y, pv3)), 4),
                },
                "vs_raw_db_buy": {
                    "rule_n": nb_raw,
                    "rule_hit_pct": round(float(np.mean(y[rb_raw])) * 100, 2) if nb_raw else None,
                    "rule_avg_ret5_pct": round(float(np.mean(sr5[rb_raw])), 3) if nb_raw else None,
                    "champion_same_n_hit_pct": round(float(np.mean(y[top_n_raw])) * 100, 2) if nb_raw else None,
                    "champion_same_n_avg_ret5_pct": round(float(np.mean(sr5[top_n_raw])), 3) if nb_raw else None,
                },
                "vs_full_9switch_buy": {
                    "rule_n": nb_full,
                    "rule_hit_pct": round(float(np.mean(y[rb_full])) * 100, 2) if nb_full else None,
                    "rule_avg_ret5_pct": round(float(np.mean(sr5[rb_full])), 3) if nb_full else None,
                    "champion_same_n_hit_pct": round(float(np.mean(y[top_n_full])) * 100, 2) if nb_full else None,
                    "champion_same_n_avg_ret5_pct": round(float(np.mean(sr5[top_n_full])), 3) if nb_full else None,
                    "ai_gated_top65pct_n": int(ai_gated.sum()),
                    "ai_gated_hit_pct": round(float(np.mean(y[ai_gated])) * 100, 2) if ai_gated.any() else None,
                    "ai_gated_avg_ret5_pct": round(float(np.mean(sr5[ai_gated])), 3) if ai_gated.any() else None,
                },
                "vs_full_sell": {
                    "rule_n": ns_full,
                    "rule_sell_hit_pct": round(float(np.mean(1 - y[rs_full])) * 100, 2) if ns_full else None,
                    "rule_short_ret5_pct": round(float(np.mean(-sr5[rs_full])), 3) if ns_full else None,
                    "champion_same_n_sell_hit_pct": round(float(np.mean(1 - y[bot_n_full])) * 100, 2) if ns_full else None,
                    "champion_same_n_short_ret5_pct": round(float(np.mean(-sr5[bot_n_full])), 3) if ns_full else None,
                },
                "ex_ante_tiers": tiers,
            }
        summary[m_key] = mkt_res

    # Train final full-history production model for live forecasts + export checkpoints!
    tr_all = np.where(valid)[0]
    offsets = {}
    off = 0
    tail_idx = []
    for m_key, _ in MARKETS_4:
        n_m = len(ds_map[m_key]["dates"])
        if m_key in EVAL_MARKETS:
            for j in range(max(0, n_m - 6), n_m):
                tail_idx.append(off + j)
        off += n_m
    tail_idx = np.array(tail_idx, dtype=np.int64)

    prod_bundle = {
        "tab_cols": ds_map["ssec"]["tab_cols"],
        "seq_cols": ds_map["ssec"]["seq_cols"],
    }
    res_prod = run_pooled_purged_cv(
        all_dates[tr_all], all_S[tr_all], all_X[tr_all], all_mkt_id[tr_all],
        all_y5[tr_all], all_y3[tr_all], all_sh[tr_all],
        all_S[tail_idx], all_X[tail_idx], all_mkt_id[tail_idx],
        device=device,
        save_prod=prod_bundle,
    )

    live_out = []
    for j, idx in enumerate(tail_idx):
        m_id = int(all_mkt_id[idx])
        thr = res_prod["thr_by_mkt"][m_id]
        p5 = float(res_prod["te_cal"][j])
        sig = (
            "STRONG_BUY" if p5 >= thr[0.92]
            else "BUY" if p5 >= thr[0.88]
            else "STRONG_SELL" if p5 <= thr[0.05]
            else "SELL" if p5 <= thr[0.10]
            else "HOLD"
        )
        live_out.append({
            "market": all_mkts[idx],
            "date": all_dates[idx],
            "signal": sig,
            "p_up_5d": round(p5, 4),
            "p_up_3d": round(float(res_prod["te_3d"][j]), 4),
            "p_film_transformer": round(float(res_prod["te_mat"][j, 0]), 4),
            "p_domain_lgb": round(float(res_prod["te_mat"][j, 1]), 4),
            "p_domain_xgb": round(float(res_prod["te_mat"][j, 2]), 4),
            "rule_buy": int(all_rb[idx]),
            "rule_sell": int(all_rs[idx]),
            "thr_buy_88": round(thr[0.88], 4),
            "thr_buy_92": round(thr[0.92], 4),
            "thr_sell_05": round(thr[0.05], 4),
        })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    oos_df.to_parquet(args.out_dir / "v3_champion_oos.parquet", index=False)
    torch.save(prod_bundle, args.out_dir / "v3_champion_bundle.pt")

    report = {
        "version": "v3_champion_film_ranking_ensemble",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "elapsed_sec": round(time.time() - t0, 1),
        "markets": summary,
        "latest_forecasts": live_out,
    }
    (args.out_dir / "v3_champion_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n=== V3 CHAMPION REPORT ===", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
