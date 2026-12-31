#!/usr/bin/env python3
"""Train & Export V6.0 Kronos-Inspired High-Frequency Meta-Ensemble (`highfreq_v6.npz`).

Architectural upgrades over V5.1 (inspired by Kronos, AAAI 2026, arXiv:2508.02739):
  1. Hierarchical Binary Spherical Quantization (BSQ) Candlestick Tokenizer:
     - Quantizes multi-day scale-invariant candlestick sequences (`[O, H, L, C, Vol/Turnover, Gap]` clipped `[-5, 5]`)
       into coarse (`s1_bits`) + fine (`s2_bits`) discrete tokens with Coarse-to-Fine Empirical-Bayes shrinkage.
     - Includes 16-symbol multi-market pooled candlestick pretraining (`70,800+` historical bars strictly `< Y-01-01`)
       with target-market Empirical-Bayes fine-tuning for A-shares (`000001.SS`), and 5-bar instance-normalized
       trajectory BSQ for US markets (`SPY`, `QQQ`).
  2. Turnover & VWAP Center-of-Gravity Microstructure (`[-5, 5]` window-clipped):
     - Adds 5-day & 20-day volume-weighted typical-price deviation (`vwap5_z`, `vwap20_z`), turnover-weighted
       wick absorption (`vol_wick_diff`), and 5d/20d range compression (`range_comp5`).
  3. Multi-Path Bagged Neural & Heterogeneous Family Uncertainty Lower-Confidence-Bound (LCB):
     - Trains 5 diverse-seed Asymmetric Multi-Task SiLU MLP trajectories per fold alongside L2 Logistic and
       Packed Depth-2 Histogram GBDT, penalizing cross-path & cross-family dispersion (`std`) causally.
  4. Unified US Oversold Capitulation Stage-1 Rescue:
     - Pairs 9-switch triggers with veto-clean (`all_v_ok`) extreme oversold capitulation (`rsi2 <= -0.85` or `s5 <= -1.40`),
       allowing V6 LCB to swap noisy marginal setups for high-consensus capitulation reversals.

Strictly Point-in-Time & Zero Lookahead Leakage:
  - Every bar feature, BSQ SVD axis, token posterior, scaler, sub-model, and threshold for test year `Y` (`2015..2026`)
    is fitted strictly on resolved rows with `date < f"{Y}-01-01" AND target_date < f"{Y}-01-01"`.
  - Pure vectorized NumPy + Python stdlib (~14s on Apple Silicon, zero PyTorch/LightGBM/XGBoost runtime dependencies).
"""
from __future__ import annotations

from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import ml_train_v5_highfreq as v5t
from forecast_log.artifacts_db import load_cross_market
from forecast_log.db import connect, db_path
from forecast_log.highfreq import (
    CN_REGIME_BASKET,
    US_REGIME_BASKET,
    _stationary_prior as compute_v61_prior,
    compute_qlib_vsumd5,
    compute_ssec_rzrq_features,
    compute_vibe_fused_regime,
)

OUT_MODEL_PATH = ROOT / "src" / "forecast_log" / "models" / "highfreq_v6.npz"
OUT_REPORT_PATH = ROOT / "artifacts" / "ml_champion" / "v6_kronos_report.json"

V6_MICRO_COLS = ["vwap5_z", "vwap20_z", "vol_wick_diff", "range_comp5"]
V6_CN_RZRQ_COLS = ["rz_chg5_z", "rz_chg20_z"]
US_BASE_NO_NEWS_COLS = [c for c in v5t.US_META_COLS if c not in ("fin_neg_z60", "fin_sent_z60")]
CN_BASE_NO_NEWS_COLS = [c for c in v5t.CN_META_COLS if c not in ("fin_neg_z60", "fin_sent_z60")]
US_V6_META_COLS = US_BASE_NO_NEWS_COLS + V6_MICRO_COLS
CN_V6_META_COLS = CN_BASE_NO_NEWS_COLS + V6_MICRO_COLS + V6_CN_RZRQ_COLS
ALL_V6_COLS = [c for c in v5t.ALL_V5_COLS if c not in ("fin_neg_z60", "fin_sent_z60")] + V6_MICRO_COLS + V6_CN_RZRQ_COLS

EQUITY_CORPUS_SYMBOLS = (
    "SPY", "QQQ", "^NDX", "^GSPC", "RSP", "HYG",
    "000001.SS", "399001.SZ", "510300.SS", "510050.SS", "510500.SS",
    "510880.SS", "159915.SZ", "159919.SZ", "FXI", "ASHR",
)


def compute_symbol_kronos_arrays(
    dates: list[str],
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    v: np.ndarray,
) -> dict[str, Any]:
    """Compute strictly causal (`< i` closed bars + `Open[i]` gap) V6 microstructure (`4-D`),
    5-bar trajectory BSQ vector (`kseq`, `26-D`), and 3-bar/5-bar scale-free anatomy vector (`kvec`, `22-D`).
    Supports trailing `next_open` slots where `o[i]` is NaN (`gz = 0.0`, closed window uses `i-5..i-1`).
    """
    n = len(dates)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_c = np.where(c > 0, np.log(c), np.nan)
        log_o = np.where(o > 0, np.log(o), log_c)
        log_h = np.where(h > 0, np.log(h), log_c)
        log_l = np.where(l > 0, np.log(l), log_c)
    ret1 = np.full(n, np.nan)
    ret1[1:] = log_c[1:] - log_c[:-1]

    sig20 = np.full(n, np.nan)
    for i in range(19, n):
        w = ret1[i - 19 : i + 1]
        if np.all(np.isfinite(w)):
            sig20[i] = float(np.std(w))

    with np.errstate(divide="ignore", invalid="ignore"):
        rng_hl = np.where(h > l, h - l, 1.0)
        valid_hl = (h > l) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c) & np.isfinite(o)
        body = np.where(valid_hl, (c - o) / rng_hl, 0.0)
        clv = np.where(valid_hl, (c - l) / rng_hl * 2.0 - 1.0, 0.0)
        lwick = np.where(valid_hl, (np.minimum(o, c) - l) / rng_hl, 0.0)
        uwick = np.where(valid_hl, (h - np.maximum(o, c)) / rng_hl, 0.0)
        bar_rng = np.where((h > 0) & (l > 0), np.log(h / l), np.nan)

    tp = np.where(np.isfinite(h) & np.isfinite(l) & np.isfinite(c), (h + l + 2.0 * c) / 4.0, c)
    with np.errstate(divide="ignore", invalid="ignore"):
        amt = np.where((tp > 0) & (v > 0), tp * v, np.nan)
        log_amt = np.where(amt > 0, np.log(amt), np.where(v > 0, np.log(v), np.nan))
        log_v = np.where(v > 0, np.log(v), np.nan)
    amt_z20 = np.nan_to_num(v5t._roll_z(log_amt, 20, 12), nan=0.0)
    vol_z20 = np.nan_to_num(v5t._roll_z(log_v, 20, 15), nan=0.0)
    rng_z20 = np.nan_to_num(v5t._roll_z(bar_rng, 20, 12), nan=0.0)

    vwap5_z = np.zeros(n, dtype=np.float64)
    vwap20_z = np.zeros(n, dtype=np.float64)
    range_comp5 = np.zeros(n, dtype=np.float64)
    for i in range(19, n):
        s20 = sig20[i]
        if not (np.isfinite(s20) and s20 > 1e-8 and np.isfinite(c[i]) and c[i] > 0):
            continue
        v5_w = v[i - 4 : i + 1]
        tp5_w = tp[i - 4 : i + 1]
        if np.all(np.isfinite(v5_w)) and np.sum(v5_w) > 0 and np.all(np.isfinite(tp5_w)):
            vw5 = float(np.sum(tp5_w * v5_w) / np.sum(v5_w))
            if vw5 > 0:
                vwap5_z[i] = float(np.clip(math.log(c[i] / vw5) / (math.sqrt(3.0) * s20), -5.0, 5.0))
        v20_w = v[i - 19 : i + 1]
        tp20_w = tp[i - 19 : i + 1]
        if np.all(np.isfinite(v20_w)) and np.sum(v20_w) > 0 and np.all(np.isfinite(tp20_w)):
            vw20 = float(np.sum(tp20_w * v20_w) / np.sum(v20_w))
            if vw20 > 0:
                vwap20_z[i] = float(np.clip(math.log(c[i] / vw20) / (math.sqrt(10.0) * s20), -5.0, 5.0))
        r5_w = bar_rng[i - 4 : i + 1]
        r20_w = bar_rng[i - 19 : i + 1]
        if np.all(np.isfinite(r5_w)) and np.all(np.isfinite(r20_w)) and np.mean(r20_w) > 1e-8:
            range_comp5[i] = float(np.clip(math.log(float(np.mean(r5_w)) / float(np.mean(r20_w))), -3.0, 3.0))

    vol_wick_vz = np.clip((lwick - uwick) * np.clip(vol_z20 + 1.0, 0.25, 3.0), -5.0, 5.0)
    ret_z = np.where(sig20 > 1e-8, np.clip(ret1 / sig20, -5.0, 5.0), 0.0)

    # Shift T-1 bar microstructure to entry day `i`
    micro_t1 = np.zeros((n, 4), dtype=np.float64)
    raw_micro = np.column_stack([vwap5_z, vwap20_z, vol_wick_vz, range_comp5])
    micro_t1[1:] = np.nan_to_num(raw_micro[:-1], nan=0.0)

    # 26-D 5-bar trajectory sequence (US) and 22-D 3d/5d anatomy sequence (CN / Universal Corpus)
    kseq = np.zeros((n, 26), dtype=np.float64)
    kvec = np.zeros((n, 22), dtype=np.float64)
    valid_seq = np.zeros(n, dtype=bool)

    for i in range(21, n):
        w_o = log_o[i - 5 : i]
        w_h = log_h[i - 5 : i]
        w_l = log_l[i - 5 : i]
        w_c = log_c[i - 5 : i]
        if np.all(np.isfinite(w_c)) and np.all(np.isfinite(w_h)) and np.all(np.isfinite(w_l)):
            p_stack = np.concatenate([w_o, w_h, w_l, w_c])
            p_mean = float(np.mean(p_stack))
            p_std = max(float(np.std(p_stack)), float(sig20[i - 1]) if np.isfinite(sig20[i - 1]) else 1e-3, 1e-4)
            no = np.clip((w_o - p_mean) / p_std, -5.0, 5.0)
            nh = np.clip((w_h - p_mean) / p_std, -5.0, 5.0)
            nl = np.clip((w_l - p_mean) / p_std, -5.0, 5.0)
            nc = np.clip((w_c - p_mean) / p_std, -5.0, 5.0)

            w_a20 = log_amt[i - 20 : i]
            w_a5 = log_amt[i - 5 : i]
            if np.all(np.isfinite(w_a5)) and np.sum(np.isfinite(w_a20)) >= 10:
                am_m = float(np.nanmean(w_a20))
                am_s = max(float(np.nanstd(w_a20)), 1e-3)
                na = np.clip((w_a5 - am_m) / am_s, -5.0, 5.0)
            else:
                na = np.zeros(5, dtype=np.float64)

            s_prev = max(float(sig20[i - 1]) if np.isfinite(sig20[i - 1]) else p_std, 1e-4)
            gz = float(np.clip((log_o[i] - log_c[i - 1]) / s_prev, -5.0, 5.0)) if (np.isfinite(log_o[i]) and np.isfinite(log_c[i - 1])) else 0.0
            kseq[i] = np.concatenate([no, nh, nl, nc, na, [gz]])

            if np.isfinite(sig20[i - 1]) and sig20[i - 1] > 1e-8:
                s5_z = float(np.clip((log_c[i - 1] - log_c[i - 6]) / (math.sqrt(5.0) * sig20[i - 1]), -5.0, 5.0)) if np.isfinite(log_c[i - 6]) else 0.0
                kvec[i] = np.concatenate([
                    np.nan_to_num(ret_z[i - 3 : i], nan=0.0),
                    body[i - 3 : i] * 2.0,
                    clv[i - 3 : i] * 1.5,
                    (lwick[i - 3 : i] - uwick[i - 3 : i]) * 2.5,
                    np.clip(rng_z20[i - 3 : i], -4.0, 4.0),
                    np.clip(amt_z20[i - 3 : i], -4.0, 4.0),
                    [s5_z, vwap5_z[i - 1], range_comp5[i - 1], gz],
                ])
                valid_seq[i] = True

    y5 = np.full(n, np.nan)
    tdates = np.full(n, "", dtype="U10")
    for i in range(n - 4):
        if np.isfinite(o[i]) and o[i] > 0 and np.isfinite(c[i + 4]) and c[i + 4] > 0:
            y5[i] = 1.0 if c[i + 4] > o[i] else 0.0
            tdates[i] = dates[i + 4]

    return {
        "dates": np.array(dates, dtype="U10"),
        "date_map": {d: idx for idx, d in enumerate(dates)},
        "micro": micro_t1,
        "kseq": kseq,
        "kvec": kvec,
        "valid_seq": valid_seq,
        "y5": y5,
        "tdates": tdates,
    }


def eval_bsq_tokens(K: np.ndarray, bsq_mean: np.ndarray, bsq_proj: np.ndarray, bsq_table: np.ndarray) -> np.ndarray:
    """Unified 8-line pure-NumPy BSQ candlestick tokenizer inference."""
    Kc = K - bsq_mean
    Ks = Kc / np.maximum(np.linalg.norm(Kc, axis=1, keepdims=True), 1e-6)
    bits = (Ks @ bsq_proj >= 0.0).astype(np.int32)
    tok = np.zeros(K.shape[0], dtype=np.int32)
    for b in range(bits.shape[1]):
        tok |= bits[:, b] << b
    return bsq_table[tok]


def fit_trajectory_bsq(
    K_all: np.ndarray,
    K_cand: np.ndarray,
    y_cand: np.ndarray,
    sw_cand: np.ndarray,
    s1_bits: int = 3,
    s2_bits: int = 3,
    m1: float = 22.0,
    m2: float = 28.0,
) -> dict[str, Any]:
    """Fit 26-D 5-bar instance-normalized Hierarchical BSQ (SVD on `< s0` bars, Empirical-Bayes on `< s0` candidates)."""
    tot_bits = s1_bits + s2_bits
    b_mean = np.mean(K_all, axis=0)
    Kc = K_all - b_mean
    Ks = Kc / np.maximum(np.linalg.norm(Kc, axis=1, keepdims=True), 1e-6)
    _, sv, vt = np.linalg.svd(Ks, full_matrices=False)
    b_proj = (vt[:tot_bits].T / np.maximum(sv[:tot_bits] / math.sqrt(max(len(K_all), 1)), 1e-4)).astype(np.float64)

    Kcc = K_cand - b_mean
    Kcs = Kcc / np.maximum(np.linalg.norm(Kcc, axis=1, keepdims=True), 1e-6)
    bits = (Kcs @ b_proj >= 0.0).astype(np.int32)
    c1 = np.zeros(len(K_cand), dtype=np.int32)
    for b in range(s1_bits):
        c1 |= bits[:, b] << b
    cf = c1.copy()
    for b in range(s2_bits):
        cf |= bits[:, s1_bits + b] << (s1_bits + b)

    base_p = float(np.sum(sw_cand * y_cand) / max(float(np.sum(sw_cand)), 1e-6))
    n_c1, n_cf = 1 << s1_bits, 1 << tot_bits
    coarse_p = np.full(n_c1, base_p, dtype=np.float64)
    fine_p = np.full(n_cf, base_p, dtype=np.float64)
    for i1 in range(n_c1):
        m = c1 == i1
        coarse_p[i1] = (float(np.sum(sw_cand[m] * y_cand[m])) + m1 * base_p) / (float(np.sum(sw_cand[m])) + m1)
    for idxf in range(n_cf):
        p1 = idxf & (n_c1 - 1)
        m = cf == idxf
        fine_p[idxf] = (float(np.sum(sw_cand[m] * y_cand[m])) + m2 * coarse_p[p1]) / (float(np.sum(sw_cand[m])) + m2)

    return {
        "mean": b_mean.astype(np.float32),
        "proj": b_proj.astype(np.float32),
        "table": fine_p.astype(np.float32),
        "base_p": base_p,
    }


def fit_universal_bsq(
    K_pool: np.ndarray,
    edge_pool: np.ndarray,
    K_loc: np.ndarray,
    y_loc: np.ndarray,
    sw_loc: np.ndarray,
    s1_bits: int = 4,
    s2_bits: int = 3,
    m_univ: float = 80.0,
    m_local: float = 22.0,
) -> dict[str, Any]:
    """Fit 22-D 16-symbol Multi-Market Pooled BSQ (`< s0`) + target-market Empirical-Bayes fine-tuning (`< s0`)."""
    tot_bits = s1_bits + s2_bits
    b_mean = np.mean(K_pool, axis=0)
    Kc = K_pool - b_mean
    Ks = Kc / np.maximum(np.linalg.norm(Kc, axis=1, keepdims=True), 1e-6)
    _, svals, vt = np.linalg.svd(Ks, full_matrices=False)
    n_pca = tot_bits - 1
    pca_axes = vt[:n_pca].T / np.maximum(svals[:n_pca] / math.sqrt(max(len(K_pool), 1)), 1e-4)
    w_sup = np.linalg.solve(Ks.T @ Ks + 250.0 * np.eye(Ks.shape[1]), Ks.T @ edge_pool)
    w_sup = w_sup / max(float(np.linalg.norm(w_sup)), 1e-6)
    b_proj = np.column_stack([w_sup, pca_axes]).astype(np.float64)

    def _enc(Km: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Kmc = Km - b_mean
        Kms = Kmc / np.maximum(np.linalg.norm(Kmc, axis=1, keepdims=True), 1e-6)
        bits = (Kms @ b_proj >= 0.0).astype(np.int32)
        c1 = np.zeros(len(Km), dtype=np.int32)
        for b in range(s1_bits):
            c1 |= bits[:, b] << b
        cf = c1.copy()
        for b in range(s2_bits):
            cf |= bits[:, s1_bits + b] << (s1_bits + b)
        return c1, cf

    c1_p, cf_p = _enc(K_pool)
    n_c1, n_cf = 1 << s1_bits, 1 << tot_bits
    coarse_univ = np.zeros(n_c1, dtype=np.float64)
    fine_univ = np.zeros(n_cf, dtype=np.float64)
    for i1 in range(n_c1):
        m = c1_p == i1
        cnt = int(np.sum(m))
        if cnt > 0:
            coarse_univ[i1] = float(np.sum(edge_pool[m])) / (cnt + m_univ)
    for idxf in range(n_cf):
        p1 = idxf & (n_c1 - 1)
        m = cf_p == idxf
        cnt = int(np.sum(m))
        fine_univ[idxf] = (float(np.sum(edge_pool[m])) + m_univ * coarse_univ[p1]) / (cnt + m_univ)

    base_loc = float(np.sum(sw_loc * y_loc) / max(float(np.sum(sw_loc)), 1e-6))
    c1_l, cf_l = _enc(K_loc)
    coarse_loc = np.zeros(n_c1, dtype=np.float64)
    fine_loc = np.zeros(n_cf, dtype=np.float64)
    for i1 in range(n_c1):
        m = c1_l == i1
        prior_p = float(np.clip(base_loc + coarse_univ[i1], 0.15, 0.90))
        coarse_loc[i1] = (float(np.sum(sw_loc[m] * y_loc[m])) + m_local * prior_p) / (float(np.sum(sw_loc[m])) + m_local)
    for idxf in range(n_cf):
        p1 = idxf & (n_c1 - 1)
        m = cf_l == idxf
        prior_f = float(np.clip(coarse_loc[p1] + (fine_univ[idxf] - coarse_univ[p1]), 0.15, 0.90))
        fine_loc[idxf] = (float(np.sum(sw_loc[m] * y_loc[m])) + m_local * prior_f) / (float(np.sum(sw_loc[m])) + m_local)

    return {
        "mean": b_mean.astype(np.float32),
        "proj": b_proj.astype(np.float32),
        "table": fine_loc.astype(np.float32),
        "base_p": base_loc,
    }


def fit_v6_continuous_fold(
    mkt: str,
    X_meta: np.ndarray,
    y5: np.ndarray,
    ytp: np.ndarray,
    r5: np.ndarray,
    seed_base: int,
) -> dict[str, Any]:
    med, cen, scl = v5t.standardize_fit(X_meta)
    X_tr = v5t.standardize_apply(X_meta, med, cen, scl)
    fp_w = 1.65 if mkt == "ssec" else 1.60
    pain = np.clip((-r5 - 0.005) * 35.0, 0.0, 2.5)
    sw_b = np.where(y5 > 0.5, 1.0 + np.clip(r5 * 18.0, 0.0, 1.2), fp_w * (1.0 + pain))

    l2_reg = 45.0 if mkt == "ssec" else 68.0
    n_est = 85 if mkt == "ssec" else 75
    seed_stride = 19 if mkt == "ssec" else 17
    seed_off = 200 if mkt == "ssec" else 300

    w_lr, b_lr = v5t.fit_penalized_logistic(X_tr, y5, sw_b, l2=l2_reg)
    gb = v5t.VectorizedHistGBDT(
        n_estimators=n_est,
        lr=0.028 if mkt == "ssec" else 0.025,
        max_depth=2,
        min_child_weight=35.0 if mkt == "ssec" else 32.0,
        reg_lambda=50.0 if mkt == "ssec" else 60.0,
        colsample=0.65,
        subsample=0.75,
        seed=42 + seed_base,
    ).fit(X_tr, y5, sw_b)

    # 5 diverse-seed Multi-Task SiLU MLP trajectories across ALL markets (enables path dispersion uncertainty!)
    mlps = [
        v5t.AsymmetricMultiTaskMLP(
            X_tr.shape[1],
            hid=28,
            lr=2.0e-3 if mkt == "ssec" else 1.8e-3,
            wd=5.0e-2 if mkt == "ssec" else 6.0e-2,
            epochs=25 if mkt == "ssec" else 22,
            fp_weight=fp_w,
            seed=seed_off + sd * seed_stride + seed_base,
        ).fit(X_tr, y5, ytp, r5)
        for sd in range(5)
    ]

    return {
        "med": med,
        "center": cen,
        "scale": scl,
        "w_lr": w_lr,
        "b_lr": np.array([b_lr], dtype=np.float32),
        "gb": gb.export_arrays(),
        "mlps": [m.weights for m in mlps],
        "sw_b": sw_b,
    }


def eval_v6_continuous_fold(
    mkt: str,
    X_meta_raw: np.ndarray,
    prior_b: np.ndarray,
    fold_model: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Xn = v5t.standardize_apply(X_meta_raw, fold_model["med"], fold_model["center"], fold_model["scale"])
    p_lr = 1.0 / (1.0 + np.exp(-np.clip(Xn @ fold_model["w_lr"] + float(fold_model["b_lr"][0]), -12.0, 12.0)))
    p_gb = v5t.eval_packed_depth2_gbdt(Xn, fold_model["gb"])

    mlp_p5_list, mlp_ptp_list = [], []
    for st in fold_model["mlps"]:
        z1 = Xn @ st["W1"] + st["b1"]
        a1 = z1 / (1.0 + np.exp(-np.clip(z1, -12.0, 12.0)))
        z2 = a1 @ st["W2"] + st["b2"]
        a2 = z2 / (1.0 + np.exp(-np.clip(z2, -12.0, 12.0)))
        out = a2 @ st["W3"] + st["b3"]
        p = 1.0 / (1.0 + np.exp(-np.clip(out, -12.0, 12.0)))
        mlp_p5_list.append(p[:, 0])
        mlp_ptp_list.append(p[:, 1])

    p5_mat = np.stack(mlp_p5_list, axis=0)
    p_mlp = np.mean(p5_mat, axis=0)
    mlp_std = np.std(p5_mat, axis=0)
    p_tp = np.mean(mlp_ptp_list, axis=0)
    p_ml = 0.35 * p_lr + 0.35 * p_gb + 0.30 * p_mlp
    w_ml = 0.40 if mkt == "ssec" else 0.30
    p_v6 = w_ml * p_ml + (1.0 - w_ml) * prior_b
    return p_v6, p_tp, mlp_std


def load_kronos_corpus() -> tuple[dict[str, dict[str, Any]], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    conn = connect(db_path(ROOT))
    try:
        q_marks = ",".join("?" for _ in EQUITY_CORPUS_SYMBOLS)
        rows = conn.execute(
            f"SELECT symbol, date, open, high, low, close, volume FROM bars "
            f"WHERE symbol IN ({q_marks}) AND is_closed = 1 ORDER BY symbol, date",
            EQUITY_CORPUS_SYMBOLS,
        ).fetchall()
    finally:
        conn.close()

    raw: dict[str, dict[str, list]] = {}
    for sym, dt_s, o_v, h_v, l_v, c_v, v_v in rows:
        b = raw.setdefault(sym, {"dates": [], "o": [], "h": [], "l": [], "c": [], "v": []})
        b["dates"].append(str(dt_s))
        b["o"].append(float(o_v) if o_v is not None else math.nan)
        b["h"].append(float(h_v) if h_v is not None else math.nan)
        b["l"].append(float(l_v) if l_v is not None else math.nan)
        b["c"].append(float(c_v) if c_v is not None else math.nan)
        vv = float(v_v) if v_v is not None else math.nan
        if sym == "000001.SS":
            vv = v5t._norm_ssec_vol(vv)
        b["v"].append(vv)

    corpus: dict[str, dict[str, Any]] = {}
    p_dates_list, p_tdates_list, p_kvec_list, p_edge_list = [], [], [], []
    for sym, b in raw.items():
        cd = compute_symbol_kronos_arrays(
            b["dates"],
            np.array(b["o"], dtype=np.float64),
            np.array(b["h"], dtype=np.float64),
            np.array(b["l"], dtype=np.float64),
            np.array(b["c"], dtype=np.float64),
            np.array(b["v"], dtype=np.float64),
        )
        corpus[sym] = cd
        ok = cd["valid_seq"] & np.isfinite(cd["y5"]) & (cd["tdates"] != "") & (cd["dates"] >= "2004-01-01")
        if int(np.sum(ok)) < 100:
            continue
        idx_ok = np.where(ok)[0]
        yv = cd["y5"][idx_ok]
        csum = np.cumsum(yv)
        sym_edge = np.zeros(len(idx_ok), dtype=np.float64)
        for j in range(len(idx_ok)):
            j_prev = max(0, j - 6)
            j_lo = max(0, j_prev - 500)
            base_j = (csum[j_prev] - csum[j_lo]) / max(j_prev - j_lo, 1) if j_prev > j_lo + 30 else 0.54
            sym_edge[j] = yv[j] - base_j
        p_dates_list.append(cd["dates"][idx_ok])
        p_tdates_list.append(cd["tdates"][idx_ok])
        p_kvec_list.append(cd["kvec"][idx_ok])
        p_edge_list.append(sym_edge)

    return (
        corpus,
        np.concatenate(p_dates_list),
        np.concatenate(p_tdates_list),
        np.vstack(p_kvec_list),
        np.concatenate(p_edge_list),
    )


def train_and_export() -> None:
    t0 = time.time()
    ds = v5t.build_datasets()
    corpus, pool_dates, pool_tdates, pool_kvec, pool_edge = load_kronos_corpus()

    conn_rz = connect(db_path(ROOT))
    try:
        rz_rows = conn_rz.execute(
            "SELECT date, close FROM bars WHERE symbol = 'CN_RZRQ.EM' AND is_closed = 1 AND close > 0 ORDER BY date"
        ).fetchall()
        all_regime_syms = tuple(sorted(set(US_REGIME_BASKET).union(CN_REGIME_BASKET)))
        qm_reg = ",".join("?" for _ in all_regime_syms)
        reg_rows = conn_rz.execute(
            f"SELECT symbol, date, close, volume FROM bars WHERE symbol IN ({qm_reg}) AND is_closed = 1 AND close > 0 ORDER BY symbol, date",
            all_regime_syms,
        ).fetchall()
    finally:
        conn_rz.close()
    rz_dates = [str(r[0]) for r in rz_rows]
    rz_bal = np.array([float(r[1]) for r in rz_rows], dtype=np.float64)

    reg_raw: dict[str, dict[str, list]] = {}
    for sym_r, dt_r, cl_r, vl_r in reg_rows:
        rb = reg_raw.setdefault(str(sym_r), {"dates": [], "c": [], "v": []})
        rb["dates"].append(str(dt_r))
        rb["c"].append(float(cl_r))
        vv_r = v5t._norm_ssec_vol(vl_r) if str(sym_r) == "000001.SS" else (float(vl_r) if vl_r is not None else math.nan)
        rb["v"].append(vv_r)
    basket_series_all: dict[str, tuple[list[str], np.ndarray]] = {
        k_s: (v_s["dates"], np.array(v_s["c"], dtype=np.float64))
        for k_s, v_s in reg_raw.items()
    }

    npz_payload: dict[str, np.ndarray] = {
        "us_meta_cols": np.array(US_V6_META_COLS, dtype="U24"),
        "cn_meta_cols": np.array(CN_V6_META_COLS, dtype="U24"),
        "rzrq_dates": np.array(rz_dates, dtype="U10"),
        "rzrq_bal": rz_bal.astype(np.float32),
    }

    oos_mkt_all: list[str] = []
    oos_dt_all: list[str] = []
    oos_p_hf_all: list[float] = []
    oos_p_v5_all: list[float] = []
    oos_p_tp_all: list[float] = []
    oos_thr_buy_all: list[float] = []
    oos_thr_strong_all: list[float] = []
    oos_buy_flag_all: list[int] = []
    oos_sell_flag_all: list[int] = []

    report_markets: dict[str, Any] = {}
    mkt_sym = {"spy": "SPY", "qqq": "QQQ", "ssec": "000001.SS"}

    for mkt in ("spy", "qqq", "ssec"):
        d = ds[mkt]
        cd = corpus[mkt_sym[mkt]]
        dmap = cd["date_map"]
        dates = d["dates"]
        tdates = d["target_dates"]
        y5 = d["y_5d"]
        y3 = d["y_3d"]
        ytp = d["y_tp"]
        ys5 = d["y_sell_5d"]
        ys3 = d["y_sell_3d"]
        r5 = d["ret_5d"]
        rb9 = d["rb9"]
        stage1_b = d["stage1_b"]
        n = len(dates)

        kseq_d = np.zeros((n, 26), dtype=np.float64)
        kvec_d = np.zeros((n, 22), dtype=np.float64)
        micro_d = np.zeros((n, 4), dtype=np.float64)
        for i, dt_s in enumerate(dates):
            bi = dmap.get(str(dt_s))
            if bi is not None:
                kseq_d[i] = cd["kseq"][bi]
                kvec_d[i] = cd["kvec"][bi]
                micro_d[i] = cd["micro"][bi]

        # Unified US oversold capitulation Stage-1 rescue (`all_v_ok & ((rsi2 <= -0.85) | (s5 <= -1.40))`)
        if mkt in ("spy", "qqq"):
            doc = load_cross_market(ROOT, mkt, _include_cross_ref=False)
            assert doc is not None
            comp = doc["components"]
            all_v_ok = (
                (np.array(comp["tnx_surge_veto"]) == 0)
                & (np.array(comp["oil_surge_veto"]) == 0)
                & (np.array(comp["skew_tail_veto"]) == 0)
                & (np.array(comp[f"{mkt}_gap_veto"]) == 0)
                & (np.array(comp[f"{mkt}_stretch_vol_veto"]) == 0)
            )
            rsi2_a = np.nan_to_num(d["X"][:, d["idx"]["rsi2"]], nan=0.0)
            s5_a = np.nan_to_num(d["X"][:, d["idx"]["s5"]], nan=0.0)
            cand_b = rb9 | (all_v_ok & ((rsi2_a <= -0.85) | (s5_a <= -1.40)))
            train_stage1 = cand_b
        else:
            cand_b = rb9.copy()
            train_stage1 = stage1_b

        exp_base = np.full(n, 0.55)
        s_y, cnt_y, ptr = 0.0, 0, 0
        res_idx = np.where(np.isfinite(y5) & (tdates != ""))[0]
        res_order = res_idx[np.argsort(tdates[res_idx])]
        for i in range(n):
            while ptr < len(res_order) and tdates[res_order[ptr]] < dates[i]:
                s_y += float(y5[res_order[ptr]])
                cnt_y += 1
                ptr += 1
            if cnt_y >= 200:
                exp_base[i] = s_y / cnt_y

        base_cols = US_BASE_NO_NEWS_COLS if mkt in ("spy", "qqq") else CN_BASE_NO_NEWS_COLS
        X_base = d["X"][:, [d["idx"][c] for c in base_cols]]
        if mkt == "ssec":
            rz5_d, rz20_d = compute_ssec_rzrq_features(dates, rz_dates, rz_bal)
            X_meta = np.column_stack([X_base, micro_d, rz5_d, rz20_d])
            meta_cols_cur = CN_V6_META_COLS
        else:
            X_meta = np.column_stack([X_base, micro_d])
            meta_cols_cur = US_V6_META_COLS
        col_map = {c: j for j, c in enumerate(meta_cols_cur)}
        prior_b = compute_v61_prior(mkt, X_meta, col_map, cand_b if mkt == "spy" else rb9, d["both_us"])

        valid = (dates >= "2006-08-01") & np.isfinite(y5) & np.isfinite(r5) & np.isfinite(ytp)
        oos_mask_all = dates >= "2015-01-01"
        oos_indices = np.where(oos_mask_all)[0]

        v4_pb = np.where(np.isfinite(d["v4_pb"]), d["v4_pb"], 0.57)
        v3_p5 = np.where(np.isfinite(d["v3_p5"]), d["v3_p5"], 0.59)
        v4_s_margin = d["v4_ps"] - d["v4_sq985"]
        v3_s_ok = np.isfinite(d["v3_pv3"]) & np.isfinite(d["v3_t03"]) & (d["v3_pv3"] <= d["v3_t03"])
        tom_arr = d["X"][:, d["idx"]["tom_flag"]] > 0.5
        d200_arr = np.nan_to_num(d["X"][:, d["idx"]["dist200_z"]], nan=0.0)
        dg_raw = X_base[:, col_map["div_growth_r20"]] if "div_growth_r20" in col_map else np.zeros(n)
        dg_arr = np.nan_to_num(dg_raw, nan=0.0)

        v6_oos = np.full(n, np.nan)
        tp_oos = np.full(n, np.nan)
        pbsq_oos = np.full(n, np.nan)
        bsq_edge_oos = np.full(n, np.nan)
        mstd_oos = np.full(n, np.nan)
        mstd_cent_oos = np.full(n, np.nan)
        hstd_cent_oos = np.full(n, np.nan)
        q_buy_fold = np.full(n, np.nan)
        q_strong_fold = np.full(n, np.nan)
        dg_veto_oos = np.full(n, np.inf)

        for year in range(2015, 2027):
            s0, s1_dt = f"{year}-01-01", f"{year + 1}-01-01"
            if mkt in ("spy", "qqq"):
                lo_win = f"{year - 10}-01-01"
                tr_c = np.where(valid & train_stage1 & (dates >= lo_win) & (dates < s0) & (tdates < s0))[0]
                if len(tr_c) < 80:
                    tr_c = np.where(valid & train_stage1 & (dates < s0) & (tdates < s0))[0]
            else:
                tr_c = np.where(valid & train_stage1 & (dates < s0) & (tdates < s0))[0]
            te = np.where((dates >= s0) & (dates < s1_dt))[0]
            if len(te) == 0:
                continue

            fold_m = fit_v6_continuous_fold(mkt, X_meta[tr_c], y5[tr_c], ytp[tr_c], r5[tr_c], seed_base=year)
            pv6_tr, _, ms_tr = eval_v6_continuous_fold(mkt, X_meta[tr_c], prior_b[tr_c], fold_m)
            pv6_te, ptp_te, ms_te = eval_v6_continuous_fold(mkt, X_meta[te], prior_b[te], fold_m)

            if mkt in ("spy", "qqq"):
                tr_all_bars = np.where(valid & (dates < s0) & (tdates < s0))[0]
                bsq_m = fit_trajectory_bsq(kseq_d[tr_all_bars], kseq_d[tr_c], y5[tr_c], fold_m["sw_b"])
                pb_tr = eval_bsq_tokens(kseq_d[tr_c], bsq_m["mean"], bsq_m["proj"], bsq_m["table"])
                pb_te = eval_bsq_tokens(kseq_d[te], bsq_m["mean"], bsq_m["proj"], bsq_m["table"])
            else:
                pmask = (pool_dates < s0) & (pool_tdates < s0)
                bsq_m = fit_universal_bsq(pool_kvec[pmask], pool_edge[pmask], kvec_d[tr_c], y5[tr_c], fold_m["sw_b"])
                pb_tr = eval_bsq_tokens(kvec_d[tr_c], bsq_m["mean"], bsq_m["proj"], bsq_m["table"])
                pb_te = eval_bsq_tokens(kvec_d[te], bsq_m["mean"], bsq_m["proj"], bsq_m["table"])

            v6_oos[te] = pv6_te
            tp_oos[te] = ptp_te
            pbsq_oos[te] = pb_te
            bsq_edge_oos[te] = pb_te - bsq_m["base_p"]
            mstd_oos[te] = ms_te

            if mkt == "ssec":
                tr_dg_fin = dg_raw[tr_c][np.isfinite(dg_raw[tr_c])]
                v_thr = float(np.quantile(tr_dg_fin, 0.75)) if len(tr_dg_fin) >= 50 else 0.06
                dg_veto_oos[te] = v_thr
                rb_m = rb9[tr_c] & (dg_arr[tr_c] <= v_thr)
            else:
                rb_m = cand_b[tr_c]

            med_ms = float(np.median(ms_tr[rb_m]))
            hs_tr = np.std(np.vstack([pv6_tr, v4_pb[tr_c], v3_p5[tr_c]]), axis=0)
            hs_te = np.std(np.vstack([pv6_te, v4_pb[te], v3_p5[te]]), axis=0)
            med_hs = float(np.median(hs_tr[rb_m]))
            mstd_cent_oos[te] = ms_te - med_ms
            hstd_cent_oos[te] = hs_te - med_hs

            if mkt == "spy":
                c_tr = 0.80 * pv6_tr + 0.20 * pb_tr
                ss_tr = np.nanstd(np.vstack([pv6_tr, pb_tr, v4_pb[tr_c], v3_p5[tr_c]]), axis=0) + 0.50 * ms_tr
                sc_tr = 0.35 * c_tr + 0.40 * v4_pb[tr_c] + 0.25 * v3_p5[tr_c] - 0.25 * ss_tr
                q_buy_fold[te] = float(np.quantile(sc_tr[rb_m], 0.38))
                q_strong_fold[te] = float(np.quantile(sc_tr[rb_m], 0.65))
            elif mkt == "ssec":
                v6_mod_tr = pv6_tr + 0.15 * (pb_tr - bsq_m["base_p"]) - 0.50 * (ms_tr - med_ms) - 0.25 * (hs_tr - med_hs)
                sc_tr = 0.88 * v6_mod_tr + 0.12 * v4_pb[tr_c]
                q_buy_fold[te] = float(np.quantile(sc_tr[rb_m], 0.10))
                q_strong_fold[te] = float(np.quantile(sc_tr[rb_m], 0.55))

        if mkt == "spy":
            p_core = 0.80 * v6_oos + 0.20 * pbsq_oos
            sub_s = np.nanstd(np.vstack([v6_oos, pbsq_oos, v4_pb, v3_p5]), axis=0) + 0.50 * mstd_oos
            p_hf = 0.35 * p_core + 0.40 * v4_pb + 0.25 * v3_p5 - 0.25 * sub_s
        elif mkt == "qqq":
            p_hf = 0.65 * v4_pb + 0.35 * v3_p5 + 0.04 * bsq_edge_oos - 0.01 * mstd_cent_oos
        else:
            v6_mod = v6_oos + 0.15 * bsq_edge_oos - 0.50 * mstd_cent_oos - 0.25 * hstd_cent_oos
            p_hf = 0.88 * v6_mod + 0.12 * v4_pb

        buy_flag = np.zeros(n, dtype=np.int32)
        sell_flag = np.zeros(n, dtype=np.int32)
        thr_buy = np.full(n, 0.60)
        thr_strong = np.full(n, 0.65)

        short_z_arr = np.nan_to_num(d["X"][:, d["idx"]["short_z20_us"]], nan=0.0) if "short_z20_us" in d["idx"] else np.zeros(n)
        sym_r_entry = reg_raw[mkt_sym[mkt]]
        vsumd5_d = compute_qlib_vsumd5(sym_r_entry["dates"], np.array(sym_r_entry["v"], dtype=np.float64), dates)
        _, fused_d = compute_vibe_fused_regime(
            dates,
            basket_series_all,
            US_REGIME_BASKET if mkt in ("spy", "qqq") else CN_REGIME_BASKET,
        )

        for idx in oos_indices:
            cur_d = dates[idx]
            if mkt == "spy":
                past = oos_mask_all & (tdates != "") & (tdates < cur_d) & cand_b & np.isfinite(p_hf)
                if int(np.sum(past)) < 30:
                    tb = float(q_buy_fold[idx])
                    ts = float(q_strong_fold[idx])
                else:
                    tb = float(np.quantile(p_hf[past], 0.38))
                    ts = float(np.quantile(p_hf[past], 0.65))
                prev_cand = bool((idx >= 1 and cand_b[idx - 1]) or (idx >= 2 and cand_b[idx - 2]))
                day1_ok = bool(prev_cand or short_z_arr[idx] >= 0.30 or p_hf[idx] >= 0.5 * (tb + ts))
                fused_ok = bool(not (fused_d[idx] > 0.5 and vsumd5_d[idx] <= -0.15 and p_hf[idx] < 0.5 * (tb + ts)))
                is_b = 1 if (cand_b[idx] and p_hf[idx] >= tb and day1_ok and fused_ok) else 0
                is_s = 1 if (not is_b and v3_s_ok[idx] and (not tom_arr[idx]) and np.isfinite(v4_s_margin[idx]) and v4_s_margin[idx] >= -0.025) else 0
            elif mkt == "qqq":
                tb = float(exp_base[idx] + 0.0144)
                ts = float(exp_base[idx] + 0.0350)
                fused_ok = bool(not (fused_d[idx] > 0.5 and vsumd5_d[idx] <= -0.15 and p_hf[idx] < 0.5 * (tb + ts)))
                is_b = 1 if (cand_b[idx] and p_hf[idx] >= tb and fused_ok) else 0
                v4_top_s = bool(np.isfinite(v4_s_margin[idx]) and v4_s_margin[idx] >= 0.0)
                is_s = 1 if (not is_b and v3_s_ok[idx] and (d200_arr[idx] <= 0.50 or v4_top_s)) else 0
            else:
                tb = float(q_buy_fold[idx])
                ts = float(q_strong_fold[idx])
                fused_ok = bool(not (fused_d[idx] > 0.5 and vsumd5_d[idx] <= -0.15 and p_hf[idx] < ts))
                is_b = 1 if (rb9[idx] and (dg_arr[idx] <= float(dg_veto_oos[idx])) and p_hf[idx] >= tb and fused_ok) else 0
                v4_hit_s = np.isfinite(v4_s_margin[idx]) and v4_s_margin[idx] >= 0.0
                v3_hit_s = v3_s_ok[idx] and (not tom_arr[idx]) and np.isfinite(v4_s_margin[idx]) and v4_s_margin[idx] >= -0.005
                is_s = 1 if (not is_b and (v4_hit_s or v3_hit_s)) else 0

            buy_flag[idx] = is_b
            sell_flag[idx] = is_s
            thr_buy[idx] = tb
            thr_strong[idx] = ts

            oos_mkt_all.append(mkt)
            oos_dt_all.append(str(cur_d))
            oos_p_hf_all.append(float(p_hf[idx]))
            oos_p_v5_all.append(float(v6_oos[idx]))
            oos_p_tp_all.append(float(0.55 * tp_oos[idx] + 0.45 * np.nan_to_num(d["v4_ptp"][idx], nan=tp_oos[idx])))
            oos_thr_buy_all.append(tb)
            oos_thr_strong_all.append(ts)
            oos_buy_flag_all.append(int(is_b))
            oos_sell_flag_all.append(int(is_s))

        # Fit full-history production V6 model for live `next_open` & new sessions
        if mkt in ("spy", "qqq"):
            tr_live = np.where(valid & train_stage1 & (dates >= "2016-01-01"))[0]
        else:
            tr_live = np.where(valid & train_stage1)[0]
        prod_m = fit_v6_continuous_fold(mkt, X_meta[tr_live], y5[tr_live], ytp[tr_live], r5[tr_live], seed_base=2027)
        pv6_ltr, _, ms_ltr = eval_v6_continuous_fold(mkt, X_meta[tr_live], prior_b[tr_live], prod_m)

        if mkt in ("spy", "qqq"):
            tr_all_live = np.where(valid)[0]
            prod_bsq = fit_trajectory_bsq(kseq_d[tr_all_live], kseq_d[tr_live], y5[tr_live], prod_m["sw_b"])
            pb_ltr = eval_bsq_tokens(kseq_d[tr_live], prod_bsq["mean"], prod_bsq["proj"], prod_bsq["table"])
            rb_live_m = cand_b[tr_live]
        else:
            prod_bsq = fit_universal_bsq(pool_kvec, pool_edge, kvec_d[tr_live], y5[tr_live], prod_m["sw_b"])
            pb_ltr = eval_bsq_tokens(kvec_d[tr_live], prod_bsq["mean"], prod_bsq["proj"], prod_bsq["table"])
            live_dg_fin = dg_raw[tr_live][np.isfinite(dg_raw[tr_live])]
            live_dg_veto_tmp = float(np.quantile(live_dg_fin, 0.75)) if len(live_dg_fin) >= 50 else 0.06
            rb_live_m = rb9[tr_live] & (dg_arr[tr_live] <= live_dg_veto_tmp)

        live_med_mstd = float(np.median(ms_ltr[rb_live_m]))
        hs_ltr = np.std(np.vstack([pv6_ltr, v4_pb[tr_live], v3_p5[tr_live]]), axis=0)
        live_med_hstd = float(np.median(hs_ltr[rb_live_m]))
        live_dg_veto = 999.0

        if mkt == "spy":
            past_cand_oos = oos_mask_all & np.isfinite(y5) & cand_b & np.isfinite(p_hf)
            live_tb = float(np.quantile(p_hf[past_cand_oos], 0.38))
            live_ts = float(np.quantile(p_hf[past_cand_oos], 0.65))
        elif mkt == "qqq":
            live_base = float(np.mean(y5[np.isfinite(y5)]))
            live_tb = live_base + 0.0144
            live_ts = live_base + 0.0350
        else:
            live_dg_fin = dg_raw[tr_live][np.isfinite(dg_raw[tr_live])]
            live_dg_veto = float(np.quantile(live_dg_fin, 0.75)) if len(live_dg_fin) >= 50 else 0.06
            v6_mod_ltr = pv6_ltr + 0.15 * (pb_ltr - prod_bsq["base_p"]) - 0.50 * (ms_ltr - live_med_mstd) - 0.25 * (hs_ltr - live_med_hstd)
            sc_ltr = 0.88 * v6_mod_ltr + 0.12 * v4_pb[tr_live]
            live_tb = float(np.quantile(sc_ltr[rb_live_m], 0.10))
            live_ts = float(np.quantile(sc_ltr[rb_live_m], 0.55))

        pfx = f"mkt_{mkt}"
        npz_payload[f"{pfx}.med"] = prod_m["med"]
        npz_payload[f"{pfx}.center"] = prod_m["center"]
        npz_payload[f"{pfx}.scale"] = prod_m["scale"]
        npz_payload[f"{pfx}.w_lr"] = prod_m["w_lr"]
        npz_payload[f"{pfx}.b_lr"] = prod_m["b_lr"]
        for gk, gv in prod_m["gb"].items():
            npz_payload[f"{pfx}.gb.{gk}"] = gv
        for mi, mw in enumerate(prod_m["mlps"]):
            for wk, wv in mw.items():
                npz_payload[f"{pfx}.mlp{mi}.{wk}"] = wv
        npz_payload[f"{pfx}.bsq.mean"] = prod_bsq["mean"]
        npz_payload[f"{pfx}.bsq.proj"] = prod_bsq["proj"]
        npz_payload[f"{pfx}.bsq.table"] = prod_bsq["table"]
        npz_payload[f"{pfx}.live_thr"] = np.array(
            [live_tb, live_ts, float(exp_base[-1]), live_dg_veto, float(prod_bsq["base_p"]), live_med_mstd, live_med_hstd],
            dtype=np.float32,
        )

        def summarize_slice(start_dt: str) -> dict[str, Any]:
            sl = (dates >= start_dt) & np.isfinite(y5)
            b_sl = sl & (buy_flag == 1)
            s_sl = sl & (sell_flag == 1)
            v3_b_sl = sl & rb9
            yrs = max(1.0, float(np.sum(sl)) / 252.0)
            b_n = int(np.sum(b_sl))
            s_n = int(np.sum(s_sl))
            b_h5 = int(np.sum(y5[b_sl]))
            b_h35 = int(np.sum((y5[b_sl] == 1) | (y3[b_sl] == 1)))
            s_h5 = int(np.sum(ys5[s_sl]))
            s_h35 = int(np.sum((ys5[s_sl] == 1) | (ys3[s_sl] == 1)))
            tot_n = b_n + s_n
            return {
                "n_days": int(np.sum(sl)),
                "base_up_5d_pct": round(float(np.mean(y5[sl])) * 100.0, 2),
                "buy_n": b_n,
                "buy_per_year": round(b_n / yrs, 1),
                "buy_hit_5d_pct": round(b_h5 / max(b_n, 1) * 100.0, 2),
                "buy_hit_d3d5_pct": round(b_h35 / max(b_n, 1) * 100.0, 2),
                "buy_avg_ret5_pct": round(float(np.mean((np.exp(r5[b_sl]) - 1.0) * 100.0)) if b_n else 0.0, 3),
                "sell_n": s_n,
                "sell_hit_5d_pct": round(s_h5 / max(s_n, 1) * 100.0, 2),
                "sell_hit_d3d5_pct": round(s_h35 / max(s_n, 1) * 100.0, 2),
                "sell_avg_short_ret5_pct": round(float(np.mean((1.0 - np.exp(r5[s_sl])) * 100.0)) if s_n else 0.0, 3),
                "combined_n": tot_n,
                "combined_hit_5d_pct": round((b_h5 + s_h5) / max(tot_n, 1) * 100.0, 2),
                "combined_hit_d3d5_pct": round((b_h35 + s_h35) / max(tot_n, 1) * 100.0, 2),
                "v3_baseline_buy_n": int(np.sum(v3_b_sl)),
                "v3_baseline_buy_hit_5d_pct": round(float(np.mean(y5[v3_b_sl])) * 100.0, 2),
            }

        s_2015 = summarize_slice("2015-01-01")
        s_2020 = summarize_slice("2020-01-01")
        report_markets[mkt] = {"2015_2026": s_2015, "2020_2026": s_2020}
        print(
            f"[{mkt.upper()} V6.2 2015-2026 OOS] "
            f"BUY n={s_2015['buy_n']} ({s_2015['buy_per_year']}/yr) "
            f"5d={s_2015['buy_hit_5d_pct']:.2f}% (vs V3 {s_2015['v3_baseline_buy_hit_5d_pct']:.2f}%) "
            f"d3/d5={s_2015['buy_hit_d3d5_pct']:.2f}% avg5d={s_2015['buy_avg_ret5_pct']:+.3f}% | "
            f"SELL n={s_2015['sell_n']} 5d={s_2015['sell_hit_5d_pct']:.2f}% d3/d5={s_2015['sell_hit_d3d5_pct']:.2f}% | "
            f"TOTAL 5d={s_2015['combined_hit_5d_pct']:.2f}% (d3/d5={s_2015['combined_hit_d3d5_pct']:.2f}%) | "
            f"[2020+ BUY 5d={s_2020['buy_hit_5d_pct']:.2f}%]"
        )

    npz_payload["oos_market"] = np.array(oos_mkt_all, dtype="U8")
    npz_payload["oos_date"] = np.array(oos_dt_all, dtype="U10")
    npz_payload["oos_p_hf"] = np.array(oos_p_hf_all, dtype=np.float32)
    npz_payload["oos_p_v5"] = np.array(oos_p_v5_all, dtype=np.float32)
    npz_payload["oos_p_tp"] = np.array(oos_p_tp_all, dtype=np.float32)
    npz_payload["oos_thr_buy"] = np.array(oos_thr_buy_all, dtype=np.float32)
    npz_payload["oos_thr_strong"] = np.array(oos_thr_strong_all, dtype=np.float32)
    npz_payload["oos_buy_flag"] = np.array(oos_buy_flag_all, dtype=np.int8)
    npz_payload["oos_sell_flag"] = np.array(oos_sell_flag_all, dtype=np.int8)

    OUT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_MODEL_PATH, **npz_payload)

    OUT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_doc = {
        "release": "v6.2",
        "version": "v6.2_vibe_fused_regime_forced_flow_kronos_meta_ensemble",
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime": "pure_numpy_vectorized",
        "elapsed_sec": round(time.time() - t0, 2),
        "weights_size_kb": round(OUT_MODEL_PATH.stat().st_size / 1024.0, 1),
        "validation_protocol": "Strict Purged Expanding Walk-Forward (2015-2026, date < Y-01-01 AND target_date < Y-01-01, zero lookahead)",
        "markets": report_markets,
    }
    OUT_REPORT_PATH.write_text(json.dumps(report_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {OUT_MODEL_PATH.relative_to(ROOT)} ({report_doc['weights_size_kb']} KB) and {OUT_REPORT_PATH.relative_to(ROOT)} in {report_doc['elapsed_sec']}s.")


if __name__ == "__main__":
    train_and_export()
