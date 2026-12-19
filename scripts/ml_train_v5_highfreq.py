#!/usr/bin/env python3
"""Train & Export V5 High-Frequency Two-Stage Meta-Ensemble (`highfreq_v5.npz`).

Strictly Point-in-Time & Zero Lookahead Leakage:
  1. Every feature at session `T` uses strictly `bar.date < T AND is_closed = 1` + `Open[T]` entry gap
     (`log(Open[T] / Close[T-1])`), settled against `base_close = Open[T]` at `Close[T+2]` (3d) and `Close[T+4]` (5d).
  2. Purged Expanding Walk-Forward (`2015..2026`): every scaler, L2 Logistic Meta-Classifier, Drawdown-Penalized
     Depth-2 Histogram GBDT, Multi-Task Asymmetric MLP (`y_5d` + `y_tp` auxiliary head), and ex-ante threshold
     for test year `Y` is fitted strictly on resolved rows with `date < f"{Y}-01-01" AND target_date < f"{Y}-01-01"`.
  3. Causal Expanding Base-Rate / Quantile Gates at session `t` use strictly resolved rows with `target_date < date[t]`.
  4. Zero external ML framework dependency: trains & exports in pure vectorized NumPy + Python stdlib (~15s on Apple M4),
     saving `src/forecast_log/models/highfreq_v5.npz` and `artifacts/ml_champion/v5_highfreq_report.json`.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from datetime import UTC, date, datetime
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from forecast_log import champion, sniper
from forecast_log.artifacts_db import load_cross_market
from forecast_log.champion import (
    MARKET_IDS,
    MARKET_SYMBOLS,
    _expanding_z,
    _norm_ssec_vol,
    _roll_z,
    _unpack_slot,
)

OUT_MODEL_PATH = ROOT / "src" / "forecast_log" / "models" / "highfreq_v5.npz"
OUT_REPORT_PATH = ROOT / "artifacts" / "ml_champion" / "v5_highfreq_report.json"

US_META_COLS = [
    "s3", "s5", "s10", "s20", "dd20", "dd60", "dist200_z", "vol_z20",
    "rsi2", "rsi5", "bb_z20", "clv", "lower_wick", "upper_wick", "quiet_pullback",
    "vix_z20", "vix_short", "vix_revert1", "vvix_z20", "skew_z252",
    "short_z20_us", "hyg_tlt_r5", "f4_hygtlt20", "gap_z", "tom_flag", "nfp_win", "cpi_win", "comp5",
]

CN_META_COLS = [
    "r60", "dd60", "dist200_z", "s5", "s10", "vol_z20",
    "tom_flag", "qqq_spy_r20", "f4_hygtlt20", "f3_dxy20",
    "huijin_mean_z20", "fxi_r1", "cny_r20", "clv", "gap_z", "fin_neg_z60", "to_fomc", "comp5",
    "div_growth_r20", "sh_sz_r20", "sz_vol_z20",
]

ALL_V5_COLS = [
    "ret1_z", "s2", "s3", "s5", "s10", "s20", "r60", "vol_z20",
    "rsi2", "rsi3", "rsi5", "rsi14", "bb_z20", "dist50_z", "dist200_z",
    "down_streak", "up_streak", "clv", "ibs3", "lower_wick", "upper_wick", "rng_z20",
    "dd20", "dd60", "panic_vol", "euphoria_weak_vol", "quiet_pullback", "vol_reg_z252",
    "comp5", "comp5_pct", "f1_tnx20", "f2_tnx5", "f3_dxy20", "f4_hygtlt20", "f5_vix_off",
    "tnx_d5", "curve_z252", "vix_z20", "vix_term", "vix_short", "vix_revert1",
    "vxn_vix", "vvix_z20", "skew_z252", "skew_high",
    "hyg_tlt_r5", "rsp_spy_r20", "qqq_spy_r20", "uso_r20", "gold_r20",
    "fxi_r1", "fxi_r5", "ashr_r1", "cny_r20",
    "short_z20_us", "huijin_mean_z20", "huijin_trig",
    "cpi_win", "nfp_win", "fomc_eve", "to_fomc", "fin_sent_z60", "fin_neg_z60",
    "div_growth_r20", "sh_sz_r20", "sz_vol_z20",
    "gap_ret", "gap_z", "tom_flag", "dow_mon", "dow_fri",
]


def _calc_rsi(close: np.ndarray, period: int) -> np.ndarray:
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


def standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_imp = np.where(np.isfinite(X), X, med)
    q25 = np.percentile(X_imp, 25, axis=0)
    q75 = np.percentile(X_imp, 75, axis=0)
    scale = np.where((q75 - q25) > 1e-6, (q75 - q25) / 1.349, np.std(X_imp, axis=0))
    scale = np.where(scale > 1e-6, scale, 1.0)
    center = np.median(X_imp, axis=0)
    return med.astype(np.float32), center.astype(np.float32), scale.astype(np.float32)


def standardize_apply(X: np.ndarray, med: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    X_imp = np.where(np.isfinite(X), X, med)
    return np.clip((X_imp - center) / scale, -5.0, 5.0).astype(np.float64)


def fit_penalized_logistic(
    X: np.ndarray,
    y: np.ndarray,
    sample_w: np.ndarray,
    l2: float = 50.0,
    max_iter: int = 30,
) -> tuple[np.ndarray, float]:
    n, d = X.shape
    Xb = np.column_stack([X, np.ones(n, dtype=np.float64)])
    w = np.zeros(d + 1, dtype=np.float64)
    reg = np.diag([l2] * d + [0.0])
    for _ in range(max_iter):
        z = np.clip(Xb @ w, -15.0, 15.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = Xb.T @ (sample_w * (p - y)) + reg @ w
        s = np.maximum(sample_w * p * (1.0 - p), 1e-6)
        H = (Xb.T * s) @ Xb + reg
        step = np.linalg.solve(H, g)
        w -= step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return w[:-1].astype(np.float32), float(w[-1])


class VectorizedHistGBDT:
    """Fast vectorized depth-2 second-order histogram GBDT with portable flat-array export."""

    def __init__(
        self,
        n_estimators: int = 80,
        lr: float = 0.028,
        max_depth: int = 2,
        min_child_weight: float = 32.0,
        reg_lambda: float = 55.0,
        colsample: float = 0.65,
        subsample: float = 0.75,
        n_bins: int = 31,
        seed: int = 42,
    ):
        self.n_estimators = n_estimators
        self.lr = lr
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.colsample = colsample
        self.subsample = subsample
        self.n_bins = n_bins
        self.seed = seed
        self.base_score = 0.0
        self.trees: list[list[tuple]] = []

    def fit(self, X: np.ndarray, y: np.ndarray, sample_w: np.ndarray) -> VectorizedHistGBDT:
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        qs = np.linspace(0.03, 0.97, self.n_bins)
        thresholds = np.quantile(X, qs, axis=0).T  # (d, B)
        X_bin = np.empty((n, d), dtype=np.uint8)
        for j in range(d):
            X_bin[:, j] = np.searchsorted(thresholds[j], X[:, j], side="left")

        pos_rate = float(np.clip(np.sum(sample_w * y) / np.sum(sample_w), 0.05, 0.95))
        self.base_score = math.log(pos_rate / (1.0 - pos_rate))
        raw = np.full(n, self.base_score, dtype=np.float64)
        B = self.n_bins + 1
        self.trees = []

        for _ in range(self.n_estimators):
            p = 1.0 / (1.0 + np.exp(-np.clip(raw, -15.0, 15.0)))
            grad = sample_w * (p - y)
            hess = np.maximum(sample_w * p * (1.0 - p), 1e-6)

            row_mask = rng.random(n) < self.subsample if self.subsample < 1.0 else np.ones(n, dtype=bool)
            col_idx = rng.choice(d, size=max(1, int(d * self.colsample)), replace=False)

            tree_nodes: list[tuple] = []
            node_assign = np.full(n, -1, dtype=np.int32)
            node_assign[row_mask] = 0
            full_assign = np.zeros(n, dtype=np.int32)

            for depth in range(self.max_depth + 1):
                n_nodes = 1 << depth
                if depth == self.max_depth:
                    for nid in range(n_nodes):
                        sel = node_assign == nid
                        G = float(grad[sel].sum())
                        H = float(hess[sel].sum())
                        leaf_v = -self.lr * G / (H + self.reg_lambda) if H >= 1.0 else 0.0
                        tree_nodes.append(("leaf", float(np.clip(leaf_v, -0.5, 0.5))))
                        raw[full_assign == nid] += tree_nodes[-1][1]
                    break

                next_node_assign = np.full(n, -1, dtype=np.int32)
                next_full_assign = np.zeros(n, dtype=np.int32)
                for nid in range(n_nodes):
                    sel = node_assign == nid
                    G_tot = float(grad[sel].sum())
                    H_tot = float(hess[sel].sum())
                    if H_tot < 2.0 * self.min_child_weight:
                        tree_nodes.append(("split", 0, 1e9))
                        next_node_assign[sel] = 2 * nid
                        next_full_assign[full_assign == nid] = 2 * nid
                        continue

                    Xb_sub = X_bin[sel][:, col_idx]
                    g_sub = grad[sel]
                    h_sub = hess[sel]
                    m_c = len(col_idx)
                    flat_idx = (np.arange(m_c)[None, :] * B + Xb_sub).ravel()
                    G_hist = np.bincount(flat_idx, weights=np.repeat(g_sub, m_c), minlength=m_c * B).reshape(m_c, B)
                    H_hist = np.bincount(flat_idx, weights=np.repeat(h_sub, m_c), minlength=m_c * B).reshape(m_c, B)

                    G_left = np.cumsum(G_hist[:, :-1], axis=1)
                    H_left = np.cumsum(H_hist[:, :-1], axis=1)
                    G_right = G_tot - G_left
                    H_right = H_tot - H_left

                    valid = (H_left >= self.min_child_weight) & (H_right >= self.min_child_weight)
                    if not np.any(valid):
                        tree_nodes.append(("split", 0, 1e9))
                        next_node_assign[sel] = 2 * nid
                        next_full_assign[full_assign == nid] = 2 * nid
                        continue

                    parent_score = (G_tot * G_tot) / (H_tot + self.reg_lambda)
                    gain = np.where(
                        valid,
                        (G_left * G_left) / (H_left + self.reg_lambda)
                        + (G_right * G_right) / (H_right + self.reg_lambda)
                        - parent_score,
                        -1e9,
                    )
                    best_flat = int(np.argmax(gain))
                    bc, bb = divmod(best_flat, B - 1)
                    if gain[bc, bb] <= 1e-4:
                        tree_nodes.append(("split", 0, 1e9))
                        next_node_assign[sel] = 2 * nid
                        next_full_assign[full_assign == nid] = 2 * nid
                        continue

                    orig_col = int(col_idx[bc])
                    thr_val = float(thresholds[orig_col, bb])
                    tree_nodes.append(("split", orig_col, thr_val))

                    go_l_sub = X[sel, orig_col] <= thr_val
                    sel_idx = np.where(sel)[0]
                    next_node_assign[sel_idx[go_l_sub]] = 2 * nid
                    next_node_assign[sel_idx[~go_l_sub]] = 2 * nid + 1

                    f_sel = full_assign == nid
                    f_idx = np.where(f_sel)[0]
                    go_l_full = X[f_sel, orig_col] <= thr_val
                    next_full_assign[f_idx[go_l_full]] = 2 * nid
                    next_full_assign[f_idx[~go_l_full]] = 2 * nid + 1

                node_assign = next_node_assign
                full_assign = next_full_assign
            self.trees.append(tree_nodes)
        return self

    def export_arrays(self) -> dict[str, np.ndarray]:
        """Pack depth-2 binary trees into flat NumPy arrays for zero-dependency runtime inference."""
        n_t = len(self.trees)
        # Depth-2 complete binary tree has 3 internal split nodes + 4 leaf values per tree
        split_col = np.zeros((n_t, 3), dtype=np.int16)
        split_thr = np.zeros((n_t, 3), dtype=np.float32)
        leaf_val = np.zeros((n_t, 4), dtype=np.float32)
        for ti, nodes in enumerate(self.trees):
            for s_i in range(3):
                split_col[ti, s_i] = int(nodes[s_i][1])
                split_thr[ti, s_i] = float(nodes[s_i][2])
            for l_i in range(4):
                leaf_val[ti, l_i] = float(nodes[3 + l_i][1])
        return {
            "base_score": np.array([self.base_score], dtype=np.float32),
            "split_col": split_col,
            "split_thr": split_thr,
            "leaf_val": leaf_val,
        }

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        arrs = self.export_arrays()
        return eval_packed_depth2_gbdt(X, arrs)


def eval_packed_depth2_gbdt(X: np.ndarray, arrs: dict[str, np.ndarray]) -> np.ndarray:
    n = X.shape[0]
    raw = np.full(n, float(arrs["base_score"][0]), dtype=np.float64)
    sc = arrs["split_col"]
    st = arrs["split_thr"]
    lv = arrs["leaf_val"]
    for ti in range(sc.shape[0]):
        g0 = X[:, sc[ti, 0]] <= st[ti, 0]
        g1_l = X[:, sc[ti, 1]] <= st[ti, 1]
        g1_r = X[:, sc[ti, 2]] <= st[ti, 2]
        leaf_idx = np.where(
            g0,
            np.where(g1_l, 0, 1),
            np.where(g1_r, 2, 3),
        )
        raw += lv[ti, leaf_idx]
    return 1.0 / (1.0 + np.exp(-np.clip(raw, -15.0, 15.0)))


class AsymmetricMultiTaskMLP:
    """2-Layer SiLU MLP with Drawdown-Penalized 5d BCE + Auxiliary 5d Take-Profit Head (`y_tp`)."""

    def __init__(
        self,
        in_dim: int,
        hid: int = 28,
        lr: float = 2e-3,
        wd: float = 5e-2,
        epochs: int = 25,
        fp_weight: float = 1.65,
        seed: int = 42,
    ):
        self.in_dim = in_dim
        self.hid = hid
        self.lr = lr
        self.wd = wd
        self.epochs = epochs
        self.fp_weight = fp_weight
        self.seed = seed
        self.weights: dict[str, np.ndarray] = {}

    def fit(self, X: np.ndarray, y5: np.ndarray, ytp: np.ndarray, ret5: np.ndarray) -> AsymmetricMultiTaskMLP:
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        h = self.hid
        W1 = rng.normal(0.0, math.sqrt(2.0 / d), (d, h))
        b1 = np.zeros(h)
        W2 = rng.normal(0.0, math.sqrt(2.0 / h), (h, h))
        b2 = np.zeros(h)
        W3 = rng.normal(0.0, math.sqrt(1.0 / h), (h, 2))
        b3 = np.zeros(2)

        params = [W1, b1, W2, b2, W3, b3]
        m_adam = [np.zeros_like(p) for p in params]
        v_adam = [np.zeros_like(p) for p in params]

        pain = np.clip((-ret5 - 0.008) * 35.0, 0.0, 2.5)
        w_b = np.where(y5 > 0.5, 1.0 + np.clip(ret5 * 18.0, 0.0, 1.3), self.fp_weight * (1.0 + pain))

        t = 0
        bs = 128
        for ep in range(self.epochs):
            perm = rng.permutation(n)
            cur_lr = self.lr * 0.5 * (1.0 + math.cos(math.pi * ep / self.epochs))
            for s in range(0, n, bs):
                idx = perm[s : s + bs]
                if len(idx) < 8:
                    continue
                xb = X[idx] + rng.normal(0.0, 0.04, (len(idx), d))
                yb = y5[idx] * 0.94 + 0.03
                ytpb = ytp[idx] * 0.94 + 0.03
                wb = w_b[idx]

                z1 = xb @ W1 + b1
                s1 = 1.0 / (1.0 + np.exp(-np.clip(z1, -12.0, 12.0)))
                a1 = z1 * s1
                drop1 = (rng.random(a1.shape) > 0.25).astype(np.float64) / 0.75
                a1d = a1 * drop1

                z2 = a1d @ W2 + b2
                s2 = 1.0 / (1.0 + np.exp(-np.clip(z2, -12.0, 12.0)))
                a2 = z2 * s2
                drop2 = (rng.random(a2.shape) > 0.25).astype(np.float64) / 0.75
                a2d = a2 * drop2

                out = a2d @ W3 + b3
                p = 1.0 / (1.0 + np.exp(-np.clip(out, -12.0, 12.0)))

                dout = np.column_stack([
                    (p[:, 0] - yb) * wb,
                    0.08 * (p[:, 1] - ytpb),
                ]) / len(idx)

                gW3 = a2d.T @ dout
                gb3 = dout.sum(axis=0)
                da2 = (dout @ W3.T) * drop2
                dz2 = da2 * (s2 + z2 * s2 * (1.0 - s2))
                gW2 = a1d.T @ dz2
                gb2 = dz2.sum(axis=0)
                da1 = (dz2 @ W2.T) * drop1
                dz1 = da1 * (s1 + z1 * s1 * (1.0 - s1))
                gW1 = xb.T @ dz1
                gb1 = dz1.sum(axis=0)

                grads = [gW1, gb1, gW2, gb2, gW3, gb3]
                t += 1
                for i_p in range(6):
                    m_adam[i_p] = 0.9 * m_adam[i_p] + 0.1 * grads[i_p]
                    v_adam[i_p] = 0.999 * v_adam[i_p] + 0.001 * (grads[i_p] ** 2)
                    mh = m_adam[i_p] / (1.0 - 0.9 ** t)
                    vh = v_adam[i_p] / (1.0 - 0.999 ** t)
                    if i_p in (0, 2, 4):
                        params[i_p] *= 1.0 - cur_lr * self.wd
                    params[i_p] -= cur_lr * mh / (np.sqrt(vh) + 1e-8)

        self.weights = {
            "W1": W1.astype(np.float32),
            "b1": b1.astype(np.float32),
            "W2": W2.astype(np.float32),
            "b2": b2.astype(np.float32),
            "W3": W3.astype(np.float32),
            "b3": b3.astype(np.float32),
        }
        return self

    def predict_proba(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        st = self.weights
        z1 = X @ st["W1"] + st["b1"]
        a1 = z1 / (1.0 + np.exp(-np.clip(z1, -12.0, 12.0)))
        z2 = a1 @ st["W2"] + st["b2"]
        a2 = z2 / (1.0 + np.exp(-np.clip(z2, -12.0, 12.0)))
        out = a2 @ st["W3"] + st["b3"]
        p = 1.0 / (1.0 + np.exp(-np.clip(out, -12.0, 12.0)))
        return p[:, 0], p[:, 1]


def compute_stationary_prior(mkt: str, X_meta: np.ndarray, col_map: dict[str, int], rb9: np.ndarray, both_us: np.ndarray | None = None) -> np.ndarray:
    """Strictly monotonic, pre-2015 validated domain meta-prior (zero rate-level drift)."""
    g = lambda nm: np.nan_to_num(X_meta[:, col_map[nm]], nan=0.0)
    if mkt in ("spy", "qqq"):
        bu = both_us.astype(np.float64) if both_us is not None else rb9.astype(np.float64)
        sc = (
            0.45 * bu
            + 0.42 * g("tom_flag")
            + 0.35 * g("nfp_win")
            + 0.30 * np.clip(g("vol_z20"), -1.0, 2.0)
            - 0.35 * np.clip(g("vvix_z20") - 0.3, -0.8, 2.5)
            - 0.30 * (g("quiet_pullback") > 0.25).astype(np.float64)
            + 0.28 * np.clip(-g("s5"), -0.4, 2.5)
            - 0.22 * np.clip(g("s10") - 0.5, -0.5, 2.0)
            + 0.25 * np.clip(g("short_z20_us"), -0.3, 2.5)
            + 0.25 * np.clip(g("dist200_z") + 0.6, -1.2, 1.2)
            + 2.0 * np.where(g("vix_z20") > 0.4, np.clip(g("vix_revert1"), -0.08, 0.12), 0.0)
            + 8.0 * np.clip(g("hyg_tlt_r5"), -0.02, 0.02)
            - 0.20 * np.clip(g("skew_z252") - 0.6, 0.0, 2.0)
            - 0.20 * np.clip(g("upper_wick") - 0.5, 0.0, 1.0)
            - 0.40
        )
    else:
        sc = (
            0.50 * rb9.astype(np.float64)
            - 4.5 * np.clip(g("r60"), -0.18, 0.18)
            - 0.25 * np.clip(g("dist200_z"), -1.5, 2.0)
            - 0.30 * np.clip(g("s5") - 0.5, -1.5, 2.0)
            + 0.55 * g("tom_flag")
            + 5.5 * np.clip(g("qqq_spy_r20"), -0.04, 0.05)
            + 0.35 * np.clip(g("f4_hygtlt20"), -1.5, 2.0)
            + 0.25 * np.clip(g("f3_dxy20"), -1.5, 2.0)
            + 0.40 * np.clip(g("huijin_mean_z20"), 0.0, 3.0)
            + 0.25 * np.clip(g("vol_z20"), -0.5, 2.2)
            - 0.20 * np.clip(g("fin_neg_z60"), -1.0, 2.5)
            - 0.50 * np.clip(g("gap_z") - 0.5, 0.0, 3.0)
            - (5.5 * np.clip(g("div_growth_r20"), -0.14, 0.14) if "div_growth_r20" in col_map else 0.0)
            - (3.0 * np.clip(g("sh_sz_r20"), -0.10, 0.10) if "sh_sz_r20" in col_map else 0.0)
            + (0.20 * np.clip(g("sz_vol_z20"), -1.0, 2.2) if "sz_vol_z20" in col_map else 0.0)
        )
    return 1.0 / (1.0 + np.exp(-np.clip(sc, -10.0, 10.0)))


def build_datasets() -> dict[str, dict[str, Any]]:
    cw = champion.load_weights()
    sw = sniper.load_sniper_weights()
    assert cw is not None and sw is not None, "Missing V3/V4 base weights"
    v3_live_all = champion._get_live_map(ROOT)
    v4_live_all = sniper.get_sniper_live_map(ROOT)

    conn = sqlite3.connect(str(ROOT / "data" / "forecast.db"))
    conn.row_factory = sqlite3.Row
    try:
        b_rows = conn.execute(
            "SELECT symbol, date, open, high, low, close, volume FROM bars "
            "WHERE is_closed = 1 AND close > 0 ORDER BY symbol, date"
        ).fetchall()
    finally:
        conn.close()

    bars: dict[str, dict[str, Any]] = {}
    for r in b_rows:
        sym = str(r["symbol"])
        d_s = str(r["date"])
        b = bars.setdefault(sym, {"dates": [], "o": [], "h": [], "l": [], "c": [], "v": []})
        vol_v = _norm_ssec_vol(r["volume"]) if sym == "000001.SS" else (float(r["volume"]) if r["volume"] and float(r["volume"]) > 0 else math.nan)
        if b["dates"] and b["dates"][-1] == d_s:
            b["o"][-1] = float(r["open"]) if r["open"] is not None else math.nan
            b["h"][-1] = float(r["high"]) if r["high"] is not None else math.nan
            b["l"][-1] = float(r["low"]) if r["low"] is not None else math.nan
            b["c"][-1] = float(r["close"])
            b["v"][-1] = vol_v
        else:
            b["dates"].append(d_s)
            b["o"].append(float(r["open"]) if r["open"] is not None else math.nan)
            b["h"].append(float(r["high"]) if r["high"] is not None else math.nan)
            b["l"].append(float(r["low"]) if r["low"] is not None else math.nan)
            b["c"].append(float(r["close"]))
            b["v"].append(vol_v)

    all_dates = sorted(set(bars["SPY"]["dates"]).union(set(bars["000001.SS"]["dates"])))
    n_all = len(all_dates)
    d_idx_map = {d: i for i, d in enumerate(all_dates)}

    def ffill_arr(sym: str, dv: bool = False) -> np.ndarray:
        out = np.full(n_all, np.nan)
        b = bars.get(sym)
        if not b:
            return out
        for d_s, c_v, v_v in zip(b["dates"], b["c"], b["v"]):
            pos = d_idx_map.get(d_s)
            if pos is not None:
                out[pos] = (c_v * v_v) if dv else c_v
        last = math.nan
        for i in range(n_all):
            if math.isfinite(out[i]):
                last = out[i]
            else:
                out[i] = last
        return out

    tnx, fvx, dxy = ffill_arr("^TNX"), ffill_arr("^FVX"), ffill_arr("DX-Y.NYB")
    hyg, tlt = ffill_arr("HYG"), ffill_arr("TLT")
    vix, vix3m, vix9d, vvix, vxn, skew = (
        ffill_arr("^VIX"), ffill_arr("^VIX3M"), ffill_arr("^VIX9D"),
        ffill_arr("^VVIX"), ffill_arr("^VXN"), ffill_arr("^SKEW"),
    )
    uso, gold = ffill_arr("USO"), ffill_arr("GC=F")
    rsp, spy, qqq = ffill_arr("RSP"), ffill_arr("SPY"), ffill_arr("QQQ")
    fxi, ashr, cny = ffill_arr("FXI"), ffill_arr("ASHR"), ffill_arr("CNY=X")

    def sdiff(a: np.ndarray, k: int) -> np.ndarray:
        o = np.full(n_all, np.nan)
        o[k:] = a[k:] - a[:-k]
        return o

    def slret(a: np.ndarray, k: int) -> np.ndarray:
        o = np.full(n_all, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            l = np.where(a > 0, np.log(a), np.nan)
        o[k:] = l[k:] - l[:-k]
        return o

    vix_off = np.full(n_all, np.nan)
    for i in range(252, n_all):
        w = vix[i - 251 : i + 1]
        if np.all(np.isfinite(w)) and np.median(w) > 0:
            vix_off[i] = math.log(vix[i] / float(np.median(w)))

    f1 = -_expanding_z(sdiff(tnx, 20), 90)
    f2 = -_expanding_z(sdiff(tnx, 5), 90)
    f3 = -_expanding_z(slret(dxy, 20), 90)
    f4 = _expanding_z(slret(hyg / np.where(tlt > 0, tlt, np.nan), 20), 90)
    f5 = _expanding_z(vix_off, 90)
    st = np.column_stack([f1, f2, f3, f4, f5])
    comp5 = np.where(np.isnan(st).any(axis=1), np.nan, st.mean(axis=1))
    comp5_pct = np.full(n_all, np.nan)
    hc: list[float] = []
    for i, v in enumerate(comp5):
        if np.isfinite(v):
            hc.append(float(v))
            if len(hc) >= 120:
                comp5_pct[i] = float(np.mean(np.asarray(hc) <= v))

    dv_sh, dv_sds, dv_psq, dv_qid = ffill_arr("SH", True), ffill_arr("SDS", True), ffill_arr("PSQ", True), ffill_arr("QID", True)
    dv_spy, dv_qqq = ffill_arr("SPY", True), ffill_arr("QQQ", True)
    sr_us = (dv_sh + 2.0 * dv_sds + dv_psq + 2.0 * dv_qid) / np.where((dv_spy + dv_qqq) > 0, dv_spy + dv_qqq, np.nan)
    short_z20_us = _roll_z(np.where(sr_us > 0, np.log(sr_us), np.nan), 20, 20)

    ssec_b = bars["000001.SS"]
    ssec_dv_map = {
        d: c_v * v_v
        for d, c_v, v_v in zip(ssec_b["dates"], ssec_b["c"], ssec_b["v"])
        if math.isfinite(c_v) and math.isfinite(v_v) and v_v > 0
    }
    hz_mat = np.full((n_all, 4), np.nan)
    for j, sym in enumerate(("510300.SS", "510050.SS", "510500.SS", "159919.SZ")):
        eb = bars.get(sym)
        if not eb:
            continue
        m_dates, m_ratios = [], []
        for d_s, c_v, v_v in zip(eb["dates"], eb["c"], eb["v"]):
            den = ssec_dv_map.get(d_s)
            if den and den > 0 and math.isfinite(c_v) and math.isfinite(v_v) and v_v > 0:
                m_dates.append(d_s)
                m_ratios.append(math.log((c_v * v_v) / den))
        z_arr = _roll_z(np.array(m_ratios, dtype=np.float64), 20, 20)
        for d_s, z_v in zip(m_dates, z_arr):
            pos = d_idx_map.get(d_s)
            if pos is not None:
                hz_mat[pos, j] = z_v
        last = math.nan
        for i in range(n_all):
            if math.isfinite(hz_mat[i, j]):
                last = hz_mat[i, j]
            else:
                hz_mat[i, j] = last

    h_act = np.sum(np.isfinite(hz_mat), axis=1)
    h_mean = np.zeros(n_all, dtype=np.float64)
    if np.any(h_act > 0):
        h_mean[h_act > 0] = np.nanmean(hz_mat[h_act > 0], axis=1)

    cal = json.loads((ROOT / "data" / "events.json").read_text(encoding="utf-8"))["calendar"]

    def days_to(ev_list: list[str]) -> np.ndarray:
        ords = sorted(date.fromisoformat(d).toordinal() for d in ev_list)
        out = np.full(n_all, 30.0)
        for i, d_s in enumerate(all_dates):
            cur = date.fromisoformat(d_s).toordinal()
            p = bisect_left(ords, cur)
            if p < len(ords):
                out[i] = min(30.0, float(ords[p] - cur))
        return out

    to_cpi, to_nfp, to_fomc = days_to(cal["cpi"]), days_to(cal["nfp"]), days_to(cal["fomc"])

    sent_map, neg_map = cw["news_sent_map"], cw["news_neg_map"]
    fs = np.full(n_all, np.nan)
    fn = np.full(n_all, np.nan)
    for i, d_s in enumerate(all_dates):
        if d_s in sent_map:
            fs[i] = sent_map[d_s]
            fn[i] = neg_map[d_s]
    for arr in (fs, fn):
        last, gap = 0.0, 99
        for i in range(n_all):
            if math.isfinite(arr[i]):
                last, gap = arr[i], 0
            elif gap < 3:
                arr[i] = last
                gap += 1
            else:
                arr[i] = 0.0

    vix_z20 = _roll_z(np.where(vix > 0, np.log(vix), np.nan), 20, 20)
    vix_term = np.log(np.where((vix > 0) & (vix3m > 0), vix / vix3m, np.nan))
    vix_short = np.log(np.where((vix9d > 0) & (vix > 0), vix9d / vix, np.nan))
    vix_revert1 = -slret(vix, 1)
    hyg_tlt_r5 = slret(hyg / np.where(tlt > 0, tlt, np.nan), 5)

    ss_dates = ssec_b["dates"]
    n_ss = len(ss_dates)
    ss_close = np.array(ssec_b["c"], dtype=np.float64)

    def _cn_align_on_ssec(sym: str, use_vol: bool = False) -> np.ndarray:
        arr = np.full(n_ss, np.nan)
        eb = bars.get(sym)
        if not eb or not eb["dates"]:
            return arr
        ed = eb["dates"]
        ev = eb["v"] if use_vol else eb["c"]
        for i_s, d_s in enumerate(ss_dates):
            j_e = bisect_right(ed, d_s) - 1
            if j_e >= 0 and math.isfinite(ev[j_e]) and ev[j_e] > 0:
                arr[i_s] = float(ev[j_e])
        return arr

    def _cn_lret20(a: np.ndarray) -> np.ndarray:
        out_r = np.full(n_ss, np.nan)
        if n_ss <= 20:
            return out_r
        with np.errstate(divide="ignore", invalid="ignore"):
            ok = (a[20:] > 0) & (a[:-20] > 0) & np.isfinite(a[20:]) & np.isfinite(a[:-20])
            sl = np.full(n_ss - 20, np.nan)
            sl[ok] = np.log(a[20:][ok] / a[:-20][ok])
            out_r[20:] = sl
        return out_r

    def _map_ss_to_all(vals_ss: np.ndarray) -> np.ndarray:
        out_a = np.full(n_all, np.nan)
        for d_s, val_v in zip(ss_dates, vals_ss):
            pos = d_idx_map.get(d_s)
            if pos is not None and math.isfinite(val_v):
                out_a[pos] = float(val_v)
        last_v = math.nan
        for i_a in range(n_all):
            if math.isfinite(out_a[i_a]):
                last_v = out_a[i_a]
            else:
                out_a[i_a] = last_v
        return out_a

    div_r20 = _cn_lret20(_cn_align_on_ssec("510880.SS"))
    cyb_r20 = _cn_lret20(_cn_align_on_ssec("159915.SZ"))
    sz_r20 = _cn_lret20(_cn_align_on_ssec("399001.SZ"))
    sz_v_ss = _cn_align_on_ssec("399001.SZ", use_vol=True)
    dg_ss = div_r20 - np.where(np.isfinite(cyb_r20), cyb_r20, sz_r20)
    shsz_ss = _cn_lret20(ss_close) - sz_r20
    with np.errstate(divide="ignore", invalid="ignore"):
        szvol_ss = _roll_z(np.where(sz_v_ss > 0, np.log(sz_v_ss), np.nan), 20, 15)

    div_growth_r20 = _map_ss_to_all(dg_ss)
    sh_sz_r20 = _map_ss_to_all(shsz_ss)
    sz_vol_z20 = _map_ss_to_all(szvol_ss)

    cross_mat = np.column_stack([
        comp5, comp5_pct, f1, f2, f3, f4, f5,
        sdiff(tnx, 5), _roll_z(tnx - fvx, 252, 40),
        vix_z20, vix_term, vix_short, vix_revert1,
        np.log(np.where((vxn > 0) & (vix > 0), vxn / vix, np.nan)),
        _roll_z(np.where(vvix > 0, np.log(vvix), np.nan), 20, 20),
        _roll_z(skew, 252, 40), (skew >= 145.0).astype(np.float64),
        hyg_tlt_r5,
        slret(rsp / np.where(spy > 0, spy, np.nan), 20),
        slret(qqq / np.where(spy > 0, spy, np.nan), 20),
        slret(uso, 20), slret(gold, 20),
        slret(fxi, 1), slret(fxi, 5), slret(ashr, 1), slret(cny, 20),
        short_z20_us, h_mean, ((h_act >= 3) & (h_mean >= 1.5)).astype(np.float64),
        ((to_cpi <= 3.0) & (comp5_pct >= 0.5)).astype(np.float64),
        ((to_nfp >= 3.0) & (to_nfp <= 7.0) & (comp5_pct >= 0.5)).astype(np.float64),
        (to_fomc <= 1.0).astype(np.float64), to_fomc,
        _roll_z(fs, 60, 20), _roll_z(fn, 60, 20),
        div_growth_r20, sh_sz_r20, sz_vol_z20,
    ]).astype(np.float64)

    idx_all = {c: i for i, c in enumerate(ALL_V5_COLS)}
    out: dict[str, dict[str, Any]] = {}

    for mkt, sym in (("spy", "SPY"), ("qqq", "QQQ"), ("ssec", "000001.SS")):
        doc = load_cross_market(ROOT, mkt, _include_cross_ref=False)
        assert doc is not None
        comp_doc = doc["components"]
        b = bars[sym]
        b_dates = b["dates"]
        n_b = len(b_dates)
        c = np.array(b["c"], dtype=np.float64)
        o = np.array(b["o"], dtype=np.float64)
        h = np.array(b["h"], dtype=np.float64)
        l = np.array(b["l"], dtype=np.float64)
        v = np.array(b["v"], dtype=np.float64)

        log_c = np.where(c > 0, np.log(c), np.nan)
        ret1 = np.full(n_b, np.nan)
        ret1[1:] = log_c[1:] - log_c[:-1]
        sig20 = np.full(n_b, np.nan)
        sma20 = np.full(n_b, np.nan)
        sd20_c = np.full(n_b, np.nan)
        sma50 = np.full(n_b, np.nan)
        sma200 = np.full(n_b, np.nan)
        for i in range(19, n_b):
            w = ret1[i - 19 : i + 1]
            if np.all(np.isfinite(w)):
                sig20[i] = float(np.std(w))
            wc = log_c[i - 19 : i + 1]
            if np.all(np.isfinite(wc)):
                sma20[i] = float(np.mean(wc))
                sd20_c[i] = float(np.std(wc))
        for i in range(49, n_b):
            wc50 = log_c[i - 49 : i + 1]
            if np.all(np.isfinite(wc50)):
                sma50[i] = float(np.mean(wc50))
        for i in range(199, n_b):
            wc200 = log_c[i - 199 : i + 1]
            if np.all(np.isfinite(wc200)):
                sma200[i] = float(np.mean(wc200))

        def rk(k: int) -> np.ndarray:
            r = np.full(n_b, np.nan)
            r[k:] = log_c[k:] - log_c[:-k]
            return r

        r2, r3, r5, r10, r20, r60 = rk(2), rk(3), rk(5), rk(10), rk(20), rk(60)
        s2 = np.where(sig20 > 1e-8, r2 / (math.sqrt(2.0) * sig20), np.nan)
        s3 = np.where(sig20 > 1e-8, r3 / (math.sqrt(3.0) * sig20), np.nan)
        s5 = np.where(sig20 > 1e-8, r5 / (math.sqrt(5.0) * sig20), np.nan)
        s10 = np.where(sig20 > 1e-8, r10 / (math.sqrt(10.0) * sig20), np.nan)
        s20 = np.where(sig20 > 1e-8, r20 / (math.sqrt(20.0) * sig20), np.nan)
        vol_z20 = _roll_z(np.where(v > 0, np.log(v), np.nan), 20, 20)

        rsi2 = (_calc_rsi(c, 2) - 50.0) / 50.0
        rsi3 = (_calc_rsi(c, 3) - 50.0) / 50.0
        rsi5 = (_calc_rsi(c, 5) - 50.0) / 50.0
        rsi14 = (_calc_rsi(c, 14) - 50.0) / 50.0
        bb_z20 = np.where(sd20_c > 1e-8, (log_c - sma20) / sd20_c, np.nan)
        dist50_z = np.where(sig20 > 1e-8, (log_c - sma50) / (math.sqrt(20.0) * sig20), np.nan)
        dist200_z = np.where(sig20 > 1e-8, (log_c - sma200) / (math.sqrt(60.0) * sig20), np.nan)

        down_streak = np.zeros(n_b, dtype=np.float64)
        up_streak = np.zeros(n_b, dtype=np.float64)
        for i in range(1, n_b):
            if np.isfinite(ret1[i]):
                down_streak[i] = min(8.0, down_streak[i - 1] + 1.0) if ret1[i] < 0 else 0.0
                up_streak[i] = min(8.0, up_streak[i - 1] + 1.0) if ret1[i] > 0 else 0.0

        with np.errstate(divide="ignore", invalid="ignore"):
            rng_hl = np.where(h > l, h - l, 1.0)
            valid_hl = (h > l) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c) & np.isfinite(o)
            clv = np.where(valid_hl, (c - l) / rng_hl * 2.0 - 1.0, 0.0)
            ibs = np.where(valid_hl, (c - l) / rng_hl, 0.5)
            lower_wick = np.where(valid_hl, (np.minimum(o, c) - l) / rng_hl, 0.0)
            upper_wick = np.where(valid_hl, (h - np.maximum(o, c)) / rng_hl, 0.0)
            intraday_rng = np.where((h > 0) & (l > 0), np.log(h / l), np.nan)
        ibs3 = np.full(n_b, 0.5)
        for i in range(2, n_b):
            ibs3[i] = float(np.mean(ibs[i - 2 : i + 1]))
        rng_z20 = _roll_z(intraday_rng, 20, 20)

        dd20 = np.full(n_b, np.nan)
        dd60 = np.full(n_b, np.nan)
        for i in range(59, n_b):
            if np.isfinite(sig20[i]) and sig20[i] > 1e-8:
                if np.all(np.isfinite(log_c[i - 19 : i + 1])):
                    dd20[i] = (log_c[i] - float(np.max(log_c[i - 19 : i + 1]))) / (math.sqrt(10.0) * sig20[i])
                if np.all(np.isfinite(log_c[i - 59 : i + 1])):
                    dd60[i] = (log_c[i] - float(np.max(log_c[i - 59 : i + 1]))) / (math.sqrt(20.0) * sig20[i])

        panic_vol = np.maximum(0.0, -np.nan_to_num(s5, nan=0.0)) * np.maximum(0.0, np.nan_to_num(vol_z20, nan=0.0))
        euphoria_weak_vol = np.maximum(0.0, np.nan_to_num(s5, nan=0.0)) * np.maximum(0.0, 0.8 - np.nan_to_num(vol_z20, nan=0.0))
        quiet_pullback = np.maximum(0.0, -np.nan_to_num(s5, nan=0.0)) * np.maximum(0.0, -np.nan_to_num(vol_z20, nan=0.0))

        tgt_raw = np.column_stack([
            np.where(sig20 > 1e-8, ret1 / sig20, np.nan),
            s2, s3, s5, s10, s20, r60, vol_z20,
            rsi2, rsi3, rsi5, rsi14, bb_z20, dist50_z, dist200_z,
            down_streak / 4.0, up_streak / 4.0, clv, ibs3 - 0.5, lower_wick, upper_wick, rng_z20,
            dd20, dd60, panic_vol, euphoria_weak_vol, quiet_pullback,
            _roll_z(np.where(sig20 > 0, np.log(sig20), np.nan), 252, 40),
        ])
        tgt_t1 = np.full_like(tgt_raw, np.nan)
        tgt_t1[1:] = tgt_raw[:-1]

        gap_ret = np.zeros(n_b, dtype=np.float64)
        gap_z = np.zeros(n_b, dtype=np.float64)
        for i in range(1, n_b):
            if np.isfinite(o[i]) and o[i] > 0 and np.isfinite(c[i - 1]) and c[i - 1] > 0:
                gr = math.log(o[i] / c[i - 1])
                gap_ret[i] = gr
                if np.isfinite(sig20[i - 1]) and sig20[i - 1] > 1e-8:
                    gap_z[i] = float(np.clip(gr / sig20[i - 1], -6.0, 6.0))

        b_idx_map = {d_s: i for i, d_s in enumerate(b_dates)}
        doc_times = doc["time"]
        n_d = len(doc_times)

        X_doc = np.full((n_d, len(ALL_V5_COLS)), np.nan, dtype=np.float64)
        y_5d = np.full(n_d, np.nan)
        y_3d = np.full(n_d, np.nan)
        y_tp = np.full(n_d, np.nan)
        y_sell_5d = np.full(n_d, np.nan)
        y_sell_3d = np.full(n_d, np.nan)
        ret_5d = np.full(n_d, np.nan)
        target_dates = np.full(n_d, "", dtype="U10")
        v3_p5 = np.full(n_d, np.nan)
        v3_pv3 = np.full(n_d, np.nan)
        v3_t03 = np.full(n_d, np.nan)
        v4_pb = np.full(n_d, np.nan)
        v4_ps = np.full(n_d, np.nan)
        v4_ptp = np.full(n_d, np.nan)
        v4_sq985 = np.full(n_d, np.nan)

        for k, d_s in enumerate(doc_times):
            bi = b_idx_map.get(d_s)
            ci = bisect_left(all_dates, d_s) - 1
            dt_obj = date.fromisoformat(d_s)
            tom = 1.0 if (dt_obj.day <= 4 or dt_obj.day >= 27) else 0.0
            dow_m = 1.0 if dt_obj.weekday() == 0 else 0.0
            dow_f = 1.0 if dt_obj.weekday() == 4 else 0.0
            if bi is not None and ci >= 0:
                X_doc[k] = np.concatenate([tgt_t1[bi], cross_mat[ci], [gap_ret[bi], gap_z[bi], tom, dow_m, dow_f]])

            out_v = doc["outcome"][k]
            h3_v = doc["hit3"][k]
            bc = doc["base_close"][k]
            c3_v = doc["close3"][k]
            c5_v = doc["close5"][k]
            if out_v is not None and bc is not None and c5_v is not None and bc > 0 and c5_v > 0:
                y_5d[k] = float(out_v)
                y_3d[k] = float(h3_v) if h3_v is not None else 0.0
                ret_5d[k] = math.log(float(c5_v) / float(bc))
                y_sell_5d[k] = 1.0 if float(c5_v) < float(bc) else 0.0
                y_sell_3d[k] = 1.0 if (c3_v is not None and float(c3_v) < float(bc)) else 0.0
                h_win = h[bi : bi + 5] if (bi is not None and bi + 4 < n_b) else np.array([], dtype=np.float64)
                max_h = float(np.nanmax(h_win)) if (len(h_win) and np.any(np.isfinite(h_win))) else float(c5_v)
                y_tp[k] = 1.0 if (y_5d[k] == 1.0 or y_3d[k] == 1.0 or max_h >= float(bc) * 1.012) else 0.0
                if bi is not None and bi + 4 < n_b:
                    target_dates[k] = b_dates[bi + 4]
                else:
                    target_dates[k] = d_s

            crec = cw["oos_lookup"].get((mkt, d_s)) or v3_live_all.get(mkt, {}).get(d_s)
            srec = sw["oos_lookup"].get((mkt, d_s)) or v4_live_all.get(mkt, {}).get(d_s)
            if crec is not None:
                v3_p5[k] = crec["p_up_5d"]
                v3_pv3[k] = crec.get("p_v3", crec["p_up_5d"])
                v3_t03[k] = crec.get("thr_03", crec["thr_05"])
            if srec is not None:
                v4_pb[k] = srec["p_sniper_buy"]
                v4_ps[k] = srec["p_sniper_sell"]
                v4_ptp[k] = srec["p_tp_5d"]
                v4_sq985[k] = srec["sell_q985"]

        if mkt in ("spy", "qqq"):
            c0 = np.array(comp_doc["composite"]) > 0
            c1 = np.array(comp_doc["cal_cpi"]) > 0
            c2 = np.array(comp_doc["cal_nfp"]) > 0
            v3_ok = np.array(comp_doc["tnx_surge_veto"]) == 0
            v4_ok = np.array(comp_doc["oil_surge_veto"]) == 0
            v5_ok = np.array(comp_doc["skew_tail_veto"]) == 0
            v7_ok = np.array(comp_doc[f"{mkt}_gap_veto"]) == 0
            v8_ok = np.array(comp_doc[f"{mkt}_stretch_vol_veto"]) == 0
            all_v_ok = v3_ok & v4_ok & v5_ok & v7_ok & v8_ok
            full_rb = (c0 | c1 | c2) & all_v_ok
            stage1_b = full_rb.copy()
        else:
            full_rb = np.array(doc["flag"], dtype=bool)
            cpct = np.nan_to_num(X_doc[:, idx_all["comp5_pct"]], nan=0.5)
            s5_a = np.nan_to_num(X_doc[:, idx_all["s5"]], nan=0.0)
            r60_a = np.nan_to_num(X_doc[:, idx_all["r60"]], nan=0.0)
            tom_a = np.nan_to_num(X_doc[:, idx_all["tom_flag"]], nan=0.0)
            hj_a = np.nan_to_num(X_doc[:, idx_all["huijin_mean_z20"]], nan=0.0)
            gap_ok = np.array(comp_doc["ssec_gap_veto"]) == 0
            extra_cn = (
                ((tom_a > 0.5) & (cpct >= 0.72) & (r60_a <= 0.04) & gap_ok)
                | ((s5_a <= -1.35) & (r60_a <= 0.05) & gap_ok)
                | ((hj_a >= 1.25) & gap_ok)
            )
            stage1_b = full_rb | extra_cn

        out[mkt] = {
            "dates": np.array(doc_times, dtype="U10"),
            "target_dates": target_dates,
            "X": X_doc,
            "idx": idx_all,
            "y_5d": y_5d,
            "y_3d": y_3d,
            "y_tp": y_tp,
            "y_sell_5d": y_sell_5d,
            "y_sell_3d": y_sell_3d,
            "ret_5d": ret_5d,
            "rb9": full_rb,
            "stage1_b": stage1_b,
            "rs9": np.array(doc["sell_flag"], dtype=bool),
            "v3_p5": v3_p5,
            "v3_pv3": v3_pv3,
            "v3_t03": v3_t03,
            "v4_pb": v4_pb,
            "v4_ps": v4_ps,
            "v4_ptp": v4_ptp,
            "v4_sq985": v4_sq985,
        }

    spy_rb_map = dict(zip(out["spy"]["dates"].tolist(), out["spy"]["rb9"].tolist()))
    qqq_rb_map = dict(zip(out["qqq"]["dates"].tolist(), out["qqq"]["rb9"].tolist()))
    for mkt in ("spy", "qqq"):
        out[mkt]["both_us"] = np.array(
            [bool(spy_rb_map.get(dt, False) and qqq_rb_map.get(dt, False)) for dt in out[mkt]["dates"]],
            dtype=bool,
        )
    out["ssec"]["both_us"] = None
    return out


def fit_market_v5_fold(
    mkt: str,
    X_meta: np.ndarray,
    y5: np.ndarray,
    ytp: np.ndarray,
    r5: np.ndarray,
    seed_base: int,
) -> dict[str, Any]:
    med, cen, scl = standardize_fit(X_meta)
    X_tr = standardize_apply(X_meta, med, cen, scl)
    fp_w = 1.65 if mkt == "ssec" else 1.60
    pain = np.clip((-r5 - 0.005) * 35.0, 0.0, 2.5)
    sw_b = np.where(y5 > 0.5, 1.0 + np.clip(r5 * 18.0, 0.0, 1.2), fp_w * (1.0 + pain))

    w_lr, b_lr = fit_penalized_logistic(X_tr, y5, sw_b, l2=45.0 if mkt == "ssec" else 65.0)
    gb = VectorizedHistGBDT(
        n_estimators=85 if mkt == "ssec" else 70,
        lr=0.028 if mkt == "ssec" else 0.025,
        max_depth=2,
        min_child_weight=35.0 if mkt == "ssec" else 32.0,
        reg_lambda=50.0 if mkt == "ssec" else 60.0,
        colsample=0.65,
        subsample=0.75,
        seed=42 + seed_base,
    ).fit(X_tr, y5, sw_b)

    n_mlp = 3 if mkt == "ssec" else 1
    mlps = [
        AsymmetricMultiTaskMLP(
            X_tr.shape[1],
            hid=28,
            lr=2.0e-3 if mkt == "ssec" else 1.8e-3,
            wd=5.0e-2 if mkt == "ssec" else 6.0e-2,
            epochs=25 if mkt == "ssec" else 22,
            fp_weight=fp_w,
            seed=(200 + sd + seed_base) if mkt == "ssec" else (142 + seed_base),
        ).fit(X_tr, y5, ytp, r5)
        for sd in range(n_mlp)
    ]

    return {
        "med": med,
        "center": cen,
        "scale": scl,
        "w_lr": w_lr,
        "b_lr": np.array([b_lr], dtype=np.float32),
        "gb": gb.export_arrays(),
        "mlps": [m.weights for m in mlps],
    }


def eval_market_v5_fold(
    mkt: str,
    X_meta_raw: np.ndarray,
    prior_b: np.ndarray,
    fold_model: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    Xn = standardize_apply(X_meta_raw, fold_model["med"], fold_model["center"], fold_model["scale"])
    p_lr = 1.0 / (1.0 + np.exp(-np.clip(Xn @ fold_model["w_lr"] + float(fold_model["b_lr"][0]), -12.0, 12.0)))
    p_gb = eval_packed_depth2_gbdt(Xn, fold_model["gb"])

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

    p_mlp = np.mean(mlp_p5_list, axis=0)
    p_tp = np.mean(mlp_ptp_list, axis=0)
    p_ml = 0.35 * p_lr + 0.35 * p_gb + 0.30 * p_mlp
    w_ml = 0.40 if mkt == "ssec" else 0.30
    p_v5 = w_ml * p_ml + (1.0 - w_ml) * prior_b
    return p_v5, p_tp


def train_and_export() -> None:
    t0 = time.time()
    ds = build_datasets()

    npz_payload: dict[str, np.ndarray] = {
        "us_meta_cols": np.array(US_META_COLS, dtype="U24"),
        "cn_meta_cols": np.array(CN_META_COLS, dtype="U24"),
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

    for mkt in ("spy", "qqq", "ssec"):
        d = ds[mkt]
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
        rs9 = d["rs9"]
        n = len(dates)

        # Strictly causal expanding unconditional 5d base win rate `exp_base[i]` (resolved tdates < dates[i])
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

        cols = US_META_COLS if mkt in ("spy", "qqq") else CN_META_COLS
        X_meta = d["X"][:, [d["idx"][c] for c in cols]]
        col_map = {c: j for j, c in enumerate(cols)}
        prior_b = compute_stationary_prior(mkt, X_meta, col_map, rb9, d["both_us"])

        valid = (dates >= "2006-08-01") & np.isfinite(y5) & np.isfinite(r5) & np.isfinite(ytp)

        # Walk-forward arrays across ALL sessions >= 2015-01-01 (including recent unresolved tail!)
        oos_mask_all = dates >= "2015-01-01"
        oos_indices = np.where(oos_mask_all)[0]
        v5_oos = np.full(n, np.nan)
        tp_oos = np.full(n, np.nan)
        rb_q12_oos = np.full(n, np.nan)
        rb_q20_oos = np.full(n, np.nan)
        rb_q25_oos = np.full(n, np.nan)
        rb_q35_oos = np.full(n, np.nan)
        rb_q55_oos = np.full(n, np.nan)
        dg_veto_oos = np.full(n, np.inf)
        dg_raw = X_meta[:, col_map["div_growth_r20"]] if "div_growth_r20" in col_map else np.zeros(n)
        dg_arr = np.nan_to_num(dg_raw, nan=0.0)

        for year in range(2015, 2027):
            s0, s1_dt = f"{year}-01-01", f"{year + 1}-01-01"
            if mkt in ("spy", "qqq"):
                lo_win = f"{year - 10}-01-01"
                tr_c = np.where(valid & stage1_b & (dates >= lo_win) & (dates < s0) & (tdates < s0))[0]
                if len(tr_c) < 80:
                    tr_c = np.where(valid & stage1_b & (dates < s0) & (tdates < s0))[0]
            else:
                tr_c = np.where(valid & stage1_b & (dates < s0) & (tdates < s0))[0]

            te = np.where((dates >= s0) & (dates < s1_dt))[0]
            if len(te) == 0:
                continue

            fold_m = fit_market_v5_fold(mkt, X_meta[tr_c], y5[tr_c], ytp[tr_c], r5[tr_c], seed_base=year)
            pv5_tr, _ = eval_market_v5_fold(mkt, X_meta[tr_c], prior_b[tr_c], fold_m)
            pv5_te, ptp_te = eval_market_v5_fold(mkt, X_meta[te], prior_b[te], fold_m)

            v5_oos[te] = pv5_te
            tp_oos[te] = ptp_te
            if mkt == "ssec":
                tr_dg_fin = dg_raw[tr_c][np.isfinite(dg_raw[tr_c])]
                v_thr = float(np.quantile(tr_dg_fin, 0.75)) if len(tr_dg_fin) >= 50 else 0.06
                dg_veto_oos[te] = v_thr
                tr_rb_vals = pv5_tr[rb9[tr_c] & (dg_arr[tr_c] <= v_thr)]
            else:
                tr_rb_vals = pv5_tr[rb9[tr_c]]
            rb_q12_oos[te] = float(np.quantile(tr_rb_vals, 0.12))
            rb_q20_oos[te] = float(np.quantile(tr_rb_vals, 0.20))
            rb_q25_oos[te] = float(np.quantile(tr_rb_vals, 0.25))
            rb_q35_oos[te] = float(np.quantile(tr_rb_vals, 0.35))
            rb_q55_oos[te] = float(np.quantile(tr_rb_vals, 0.55))

        # Construct Super-Ensemble score & strictly causal thresholds on 2015..2026
        v4_pb = np.where(np.isfinite(d["v4_pb"]), d["v4_pb"], 0.57)
        v3_p5 = np.where(np.isfinite(d["v3_p5"]), d["v3_p5"], 0.59)
        v4_s_margin = d["v4_ps"] - d["v4_sq985"]
        v3_s_ok = np.isfinite(d["v3_pv3"]) & np.isfinite(d["v3_t03"]) & (d["v3_pv3"] <= d["v3_t03"])
        tom_arr = d["X"][:, d["idx"]["tom_flag"]] > 0.5
        d200_arr = np.nan_to_num(d["X"][:, d["idx"]["dist200_z"]], nan=0.0)

        if mkt == "spy":
            p_hf = 0.35 * v5_oos + 0.40 * v4_pb + 0.25 * v3_p5
        elif mkt == "qqq":
            p_hf = 0.65 * v4_pb + 0.35 * v3_p5
        else:
            p_hf = v5_oos.copy()

        buy_flag = np.zeros(n, dtype=np.int32)
        sell_flag = np.zeros(n, dtype=np.int32)
        thr_buy = np.full(n, 0.60)
        thr_strong = np.full(n, 0.65)

        for idx in oos_indices:
            cur_d = dates[idx]
            if mkt == "spy":
                past = oos_mask_all & (tdates != "") & (tdates < cur_d) & rb9 & np.isfinite(p_hf)
                if int(np.sum(past)) < 25:
                    tb = float(rb_q20_oos[idx])
                    ts = float(rb_q55_oos[idx])
                    is_b = 1 if (rb9[idx] and v5_oos[idx] >= tb) else 0
                else:
                    tb = float(np.quantile(p_hf[past], 0.20))
                    ts = float(np.quantile(p_hf[past], 0.55))
                    is_b = 1 if (rb9[idx] and p_hf[idx] >= tb) else 0
                is_s = 1 if (not is_b and v3_s_ok[idx] and (not tom_arr[idx]) and np.isfinite(v4_s_margin[idx]) and v4_s_margin[idx] >= -0.025) else 0
            elif mkt == "qqq":
                tb = float(exp_base[idx] + 0.012)
                ts = float(exp_base[idx] + 0.035)
                is_b = 1 if (rb9[idx] and p_hf[idx] >= tb) else 0
                is_s = 1 if (not is_b and v3_s_ok[idx] and d200_arr[idx] <= 0.50) else 0
            else:
                # SSEC: 9-Switch + Causal Defensive-Huddle Veto (div_growth_r20 <= ex-ante q75) + V5 Meta >= ex-ante q12
                tb = float(rb_q12_oos[idx])
                ts = float(rb_q55_oos[idx])
                is_b = 1 if (rb9[idx] and (dg_arr[idx] <= float(dg_veto_oos[idx])) and p_hf[idx] >= tb) else 0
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
            oos_p_v5_all.append(float(v5_oos[idx]))
            oos_p_tp_all.append(float(0.55 * tp_oos[idx] + 0.45 * np.nan_to_num(d["v4_ptp"][idx], nan=tp_oos[idx])))
            oos_thr_buy_all.append(tb)
            oos_thr_strong_all.append(ts)
            oos_buy_flag_all.append(int(is_b))
            oos_sell_flag_all.append(int(is_s))

        # Fit production full-history model (`2006..latest` resolved) for live `next_open` & future sessions!
        if mkt in ("spy", "qqq"):
            lo_live = "2016-01-01"
            tr_live = np.where(valid & stage1_b & (dates >= lo_live))[0]
        else:
            tr_live = np.where(valid & stage1_b)[0]
        prod_m = fit_market_v5_fold(mkt, X_meta[tr_live], y5[tr_live], ytp[tr_live], r5[tr_live], seed_base=2027)
        pv5_live_tr, _ = eval_market_v5_fold(mkt, X_meta[tr_live], prior_b[tr_live], prod_m)

        # Store live reference distribution & thresholds in `.npz`
        past_rb_oos = oos_mask_all & np.isfinite(y5) & rb9 & np.isfinite(p_hf)
        live_dg_veto = 999.0
        if mkt == "spy":
            live_tb = float(np.quantile(p_hf[past_rb_oos], 0.20))
            live_ts = float(np.quantile(p_hf[past_rb_oos], 0.55))
        elif mkt == "qqq":
            live_base = float(np.mean(y5[np.isfinite(y5)]))
            live_tb = live_base + 0.012
            live_ts = live_base + 0.035
        else:
            live_dg_fin = dg_raw[tr_live][np.isfinite(dg_raw[tr_live])]
            live_dg_veto = float(np.quantile(live_dg_fin, 0.75)) if len(live_dg_fin) >= 50 else 0.06
            rb_live_eff = rb9[tr_live] & (dg_arr[tr_live] <= live_dg_veto)
            live_tb = float(np.quantile(pv5_live_tr[rb_live_eff], 0.12))
            live_ts = float(np.quantile(pv5_live_tr[rb_live_eff], 0.55))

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
        npz_payload[f"{pfx}.live_thr"] = np.array([live_tb, live_ts, float(exp_base[-1]), live_dg_veto], dtype=np.float32)

        # Compute exact OOS benchmark report (2015-2026 & 2020-2026) matching `web/points.html::computeOosModeStats`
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
            f"[{mkt.upper()} 2015-2026 OOS] "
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
        "release": "v5.1",
        "version": "v5.1_highfreq_two_stage_meta_super_ensemble",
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
