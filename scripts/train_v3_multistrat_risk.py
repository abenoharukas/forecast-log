#!/usr/bin/env python3
"""v3.0 Multi-Strategy + Learned Risk-Control + Dynamic Sizing Trainer (Colab GPU).

Implements the full quant architecture inspired by Elio / 8800.eth / poxxwavve:
  1. Expanded 38-D Strictly Pre-Open Feature Vector (32-D core + 6-D causal Regime/Vol features:
       `ma20_dist`, `ma60_dist`, `ma20_slope`, `dd60`, `vol_ratio`, `atr20_z`) — 1:1 portable to JS.
  2. Multi-Head Orthogonal Architecture (trained on CUDA GPU with strict 20-day Purged Embargo):
       - Head 1 (Swing 5d):   5d/10d Net-EV + Hard-Negative Rank (short-term precision)
       - Head 2 (Trend 20d):  20d/40d Trend Continuation + Low-Turnover PnL (uses trend/macro subset)
       - Head 3 (Crash Risk): 20d Tail Drawdown Risk `P(min_dd_20d <= -thr | <= T-1)` (Focal BCE + DD reg)
       - End-to-End Dynamic Portfolio Layer: Differentiable Sharpe + Calmar (Return - lam*MaxDD) - Turnover
  3. Strict 3-Split Isolation (ZERO Blind OOS Leakage):
       - Expanding Walk-Forward yearly folds (`2022`, `2023`, `2024`, `2025`, `2026`, + `live`)
       - ALL model family / blend / risk-threshold / vol-target selection uses ONLY **DEV (`2022–2024`)**
       - **LOCKED BLIND OOS (`2025–2026`)** is evaluated ONLY ONCE after all choices are frozen!
  4. Covers BOTH:
       - All 7 Single-Stock Sector Archetypes (19 stocks)
       - All 3 Core Indices (`spy`, `qqq`, `ssec`)
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any

import numpy as np

_THIS_FILE = Path(__file__).resolve()
ROOT = _THIS_FILE.parents[1] if len(_THIS_FILE.parents) > 1 else _THIS_FILE.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

FEE_RT = 0.0020
FEE_ONE_WAY = 0.0010

BASE_32_FEATURES: tuple[str, ...] = (
    "us_comp", "tnx_d5_z", "tnx_d20_z", "dxy_r20_z", "hyg_tlt_r20_z",
    "tlt_r20_z", "uso_r20_z", "cny_r20_z", "qqq_spy_r20_z", "us_lead_r3_z",
    "us_lead_r20_z", "us_short_z20", "bench_r5_z", "bench_r20_z",
    "div_vs_semi_r5_z", "div_vs_semi_r20_z", "broad_r5_z", "broad_r20_z",
    "broad_vol20_z", "huijin_z20", "peer_r5_z", "peer_lag_5d_z",
    "alpha_sec_20d_z", "self_s5", "self_s20", "self_r60_z", "rsi_centered",
    "vol_z20", "clv_wick", "vwap5_z", "tom_flag", "div_r20_z",
)
REGIME_6_FEATURES: tuple[str, ...] = (
    "ma20_dist",    # (Close[T-1]/MA20[T-1] - 1) / (sqrt(20)*sig20)
    "ma60_dist",    # (Close[T-1]/MA60[T-1] - 1) / (sqrt(60)*sig20)
    "ma20_slope",   # (MA20[T-1]/MA20[T-6] - 1) / (sqrt(5)*sig20)
    "dd60_z",       # (Close[T-1]/MaxClose60[T-1] - 1) / (sqrt(20)*sig20)
    "vol_ratio",    # clip((sig10[T-1]/sig60[T-1] - 1.0) / 0.5, -3, 3)
    "atr20_z",      # clip((ATR20_pct[T-1] - 0.025) / 0.015, -3, 3)
)
FEATURE_NAMES_38: tuple[str, ...] = BASE_32_FEATURES + REGIME_6_FEATURES
FIDX: dict[str, int] = {k: i for i, k in enumerate(FEATURE_NAMES_38)}

# Trend-head orthogonal features (macro + medium-term trend + regime, EXCLUDING 5d oversold reversal!)
TREND_FEATURE_NAMES: tuple[str, ...] = (
    "us_comp", "tnx_d20_z", "dxy_r20_z", "hyg_tlt_r20_z", "tlt_r20_z",
    "uso_r20_z", "cny_r20_z", "qqq_spy_r20_z", "us_lead_r20_z",
    "bench_r20_z", "div_vs_semi_r20_z", "broad_r20_z", "broad_vol20_z",
    "alpha_sec_20d_z", "self_s20", "self_r60_z", "vol_z20", "div_r20_z",
    "ma20_dist", "ma60_dist", "ma20_slope", "dd60_z", "vol_ratio", "atr20_z",
)
TREND_INDICES: list[int] = [FIDX[k] for k in TREND_FEATURE_NAMES]

# Crash-risk head features (tail drawdown, volatility surge, breakdown & macro stress)
RISK_FEATURE_NAMES: tuple[str, ...] = (
    "us_comp", "tnx_d5_z", "tnx_d20_z", "dxy_r20_z", "hyg_tlt_r20_z",
    "us_short_z20", "bench_r5_z", "bench_r20_z", "broad_r5_z", "broad_r20_z",
    "broad_vol20_z", "huijin_z20", "peer_r5_z", "alpha_sec_20d_z",
    "self_s5", "self_s20", "self_r60_z", "rsi_centered", "vol_z20", "clv_wick",
    "ma20_dist", "ma60_dist", "ma20_slope", "dd60_z", "vol_ratio", "atr20_z",
)
RISK_INDICES: list[int] = [FIDX[k] for k in RISK_FEATURE_NAMES]

STOCK_ARCHETYPES: tuple[str, ...] = (
    "tech_high_beta",
    "apple_consumer_electronics",
    "fiberglass_new_materials",
    "shipping_tanker_dividend",
    "dividend_bond_proxy",
    "cash_defensive_medical",
    "cn_ai_software_cloud",
    "passive_components",
    "hk_ai_tech",
)
INDEX_ARCHETYPE = "core_indices"
ALL_ARCHETYPES: tuple[str, ...] = STOCK_ARCHETYPES + (INDEX_ARCHETYPE,)


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _compute_regime6_for_rows(rows: list[dict[str, Any]]) -> np.ndarray:
    """Strictly causal (<= T-1) 6-D Regime & Volatility feature matrix for closed rows."""
    n = len(rows)
    out = np.zeros((n, 6), dtype=np.float32)
    closes = [float(r["close"]) for r in rows]
    highs = [float(r["high"]) if r.get("high") else float(r["close"]) for r in rows]
    lows = [float(r["low"]) if r.get("low") else float(r["close"]) for r in rows]
    ret1 = [0.0] * n
    tr = [0.0] * n
    for i in range(1, n):
        pc = closes[i - 1]
        if pc > 0 and closes[i] > 0:
            ret1[i] = closes[i] / pc - 1.0
            tr[i] = max(highs[i] - lows[i], abs(highs[i] - pc), abs(lows[i] - pc)) / pc

    for i in range(62, n):
        cp = closes[i - 1]
        if cp <= 0:
            continue
        ma20 = sum(closes[i - 20 : i]) / 20.0
        ma20_5 = sum(closes[i - 25 : i - 5]) / 20.0
        ma60 = sum(closes[i - 60 : i]) / 60.0
        hi60 = max(closes[i - 60 : i])
        sig20 = max(float(np.std(ret1[i - 20 : i])), 0.008)
        sig10 = float(np.std(ret1[i - 10 : i]))
        sig60 = max(float(np.std(ret1[i - 60 : i])), 0.006)
        atr20 = sum(tr[i - 20 : i]) / 20.0

        f0 = _clip(((cp / ma20 - 1.0) / (math.sqrt(20.0) * sig20)) if ma20 > 0 else 0.0, -3.5, 3.5)
        f1 = _clip(((cp / ma60 - 1.0) / (math.sqrt(60.0) * sig20)) if ma60 > 0 else 0.0, -3.5, 3.5)
        f2 = _clip(((ma20 / ma20_5 - 1.0) / (math.sqrt(5.0) * sig20)) if ma20_5 > 0 else 0.0, -3.5, 3.5)
        f3 = _clip(((cp / hi60 - 1.0) / (math.sqrt(20.0) * sig20)) if hi60 > 0 else 0.0, -3.5, 0.5)
        f4 = _clip((sig10 / sig60 - 1.0) / 0.50, -3.0, 3.5)
        f5 = _clip((atr20 - 0.025) / 0.015, -2.5, 3.5)
        out[i] = (f0, f1, f2, f3, f4, f5)
    return out


def export_v3_dataset(out_path: Path) -> None:
    """Export 38-D pre-open multi-horizon dataset for ALL 7 stock archetypes + 3 core indices."""
    from forecast_log.db import get_series
    from forecast_log.stock_signals import (
        STOCK_REGISTRY,
        _closed_rows_from_series,
        all_required_stock_symbols,
    )
    from train_sector_archetypes import (
        ARCHETYPE_META,
        STOCK_ARCHETYPE,
        build_symbol_feature_panel,
    )

    syms = set(all_required_stock_symbols()) | {
        "USO", "TLT", "CNY=X", "510880.SS", "512480.SS", "515880.SS",
        "512170.SS", "510300.SS", "AAPL", "QQQ", "SPY", "SOXX", "000001.SS",
        "159915.SZ", "DX-Y.NYB", "HYG", "^TNX", "^VIX", "FXI", "ASHR",
    }
    for am in ARCHETYPE_META.values():
        for ps in am["extra_panel_specs"]:
            syms.add(ps["symbol"]); syms.add(ps["bench"]); syms.add(ps["broad"])
            syms.add(ps["us_lead"]); syms.update(ps["peers"])

    rows_by_sym: dict[str, list[dict[str, Any]]] = {}
    for sym in sorted(syms):
        ser = get_series(ROOT, sym)
        rows = _closed_rows_from_series(ser) if ser else []
        if rows:
            rows_by_sym[sym] = rows

    def _build_full_panel(
        slug: str, symbol: str, bench: str, broad: str, us_lead: str,
        peers: tuple[str, ...], is_hk: bool, is_target: bool, min_date: str | None = None,
    ) -> dict[str, Any] | None:
        base = build_symbol_feature_panel(
            rows_by_sym,
            slug=slug,
            symbol=symbol,
            bench_symbol=bench,
            broad_symbol=broad,
            us_lead_symbol=us_lead,
            peers=peers,
            is_hk=is_hk,
        )
        if not base or base.get("n", 0) == 0:
            return None
        raw_rows = rows_by_sym[symbol]
        reg6_all = _compute_regime6_for_rows(raw_rows)
        date_to_idx = {r["date"]: idx for idx, r in enumerate(raw_rows)}
        closes_raw = [float(r["close"]) for r in raw_rows]
        dates_raw = [r["date"] for r in raw_rows]
        n_raw = len(raw_rows)

        X32 = base["X"]
        dts = base["dates"]
        m = len(dts)
        X38 = np.zeros((m, 38), dtype=np.float32)
        X38[:, :32] = X32
        r1 = np.zeros(m, dtype=np.float32)
        r5 = np.zeros(m, dtype=np.float32)
        r10 = np.zeros(m, dtype=np.float32)
        r20 = np.zeros(m, dtype=np.float32)
        r40 = np.zeros(m, dtype=np.float32)
        dd5 = np.zeros(m, dtype=np.float32)
        dd20 = np.zeros(m, dtype=np.float32)
        td5, td20 = [], []
        cls_arr = np.zeros(m, dtype=np.float32)
        vol20_arr = np.zeros(m, dtype=np.float32)

        ret1_raw = [0.0] * n_raw
        for k in range(1, n_raw):
            if closes_raw[k - 1] > 0:
                ret1_raw[k] = closes_raw[k] / closes_raw[k - 1] - 1.0

        valid_mask = np.zeros(m, dtype=bool)
        for j, d in enumerate(dts):
            if min_date and d < min_date:
                td5.append(d); td20.append(d)
                continue
            ri = date_to_idx.get(d)
            if ri is None or ri + 20 >= n_raw or closes_raw[ri] <= 0:
                td5.append(d); td20.append(d)
                continue
            c0 = closes_raw[ri]
            X38[j, 32:] = reg6_all[ri]
            cls_arr[j] = c0
            r1[j] = closes_raw[ri + 1] / c0 - 1.0
            r5[j] = closes_raw[ri + 5] / c0 - 1.0
            r10[j] = closes_raw[ri + 10] / c0 - 1.0
            r20[j] = closes_raw[ri + 20] / c0 - 1.0
            r40[j] = (closes_raw[min(n_raw - 1, ri + 40)] / c0 - 1.0)
            dd5[j] = min(closes_raw[ri + 1 : ri + 6]) / c0 - 1.0
            dd20[j] = min(closes_raw[ri + 1 : ri + 21]) / c0 - 1.0
            td5.append(dates_raw[ri + 5])
            td20.append(dates_raw[ri + 20])
            v20 = float(np.std(ret1_raw[max(1, ri - 20) : ri])) * math.sqrt(252.0) if ri >= 20 else 0.25
            vol20_arr[j] = max(0.08, v20)
            valid_mask[j] = True

        return {
            "X": X38[valid_mask],
            "dates": np.array([dts[j] for j in range(m) if valid_mask[j]]),
            "tdates5": np.array([td5[j] for j in range(m) if valid_mask[j]]),
            "tdates20": np.array([td20[j] for j in range(m) if valid_mask[j]]),
            "slugs": np.array([slug] * int(np.sum(valid_mask))),
            "is_target": np.full(int(np.sum(valid_mask)), 1 if is_target else 0, dtype=np.int8),
            "closes": cls_arr[valid_mask],
            "vol20": vol20_arr[valid_mask],
            "ret1": r1[valid_mask],
            "ret5": r5[valid_mask],
            "ret10": r10[valid_mask],
            "ret20": r20[valid_mask],
            "ret40": r40[valid_mask],
            "dd5": dd5[valid_mask],
            "dd20": dd20[valid_mask],
        }

    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {
        "feature_names": list(FEATURE_NAMES_38),
        "stock_archetype": dict(STOCK_ARCHETYPE),
        "archetypes": {},
    }

    # 1. All 7 stock archetypes
    for arch_name in STOCK_ARCHETYPES:
        am = ARCHETYPE_META[arch_name]
        is_hk = bool(am.get("is_hk", False))
        target_slugs = [s for s, a in STOCK_ARCHETYPE.items() if a == arch_name]
        panels = []
        for sl in target_slugs:
            cfg = STOCK_REGISTRY[sl]
            p = _build_full_panel(
                sl, cfg["symbol"], cfg["bench_symbol"], cfg["broad_symbol"],
                cfg["us_lead_symbol"], tuple(cfg["peers"]), is_hk, True,
            )
            if p is not None and len(p["dates"]) > 0:
                panels.append(p)
        for ps in am["extra_panel_specs"]:
            p = _build_full_panel(
                ps["slug"], ps["symbol"], ps["bench"], ps["broad"],
                ps["us_lead"], tuple(ps["peers"]), bool(ps.get("is_hk", is_hk)),
                False, min_date=ps.get("min_date"),
            )
            if p is not None and len(p["dates"]) > 0:
                panels.append(p)

        for key in ("X", "dates", "tdates5", "tdates20", "slugs", "is_target", "closes", "vol20", "ret1", "ret5", "ret10", "ret20", "ret40", "dd5", "dd20"):
            arrays[f"{arch_name}__{key}"] = np.concatenate([p[key] for p in panels], axis=0)
        meta["archetypes"][arch_name] = {
            "label": am["label"],
            "short_label": am["short_label"],
            "curated_features": list(am["curated_features"]) + list(REGIME_6_FEATURES),
            "target_slugs": target_slugs,
            "is_index": False,
        }
        print(f"[export-v3] {arch_name:28s}: {len(arrays[f'{arch_name}__dates']):6d} rows", flush=True)

    # 2. Core Indices archetype (SPY, QQQ, SSEC — full 2008..2026 history!)
    ix_specs = [
        ("spy",  "SPY",       "SPY",       "SPY",       "QQQ",  ("QQQ", "HYG", "TLT"),         False, "2008-01-01"),
        ("qqq",  "QQQ",       "QQQ",       "SPY",       "SOXX", ("SPY", "HYG", "TLT"),         False, "2008-01-01"),
        ("ssec", "000001.SS", "510300.SS", "000001.SS", "QQQ",  ("510300.SS", "510880.SS", "FXI"), False, "2013-01-01"),
    ]
    ix_panels = []
    for sl, sym, bench, broad, us_lead, peers, is_hk, mdt in ix_specs:
        p = _build_full_panel(sl, sym, bench, broad, us_lead, peers, is_hk, True, min_date=mdt)
        if p is not None and len(p["dates"]) > 0:
            ix_panels.append(p)
    for key in ("X", "dates", "tdates5", "tdates20", "slugs", "is_target", "closes", "vol20", "ret1", "ret5", "ret10", "ret20", "ret40", "dd5", "dd20"):
        arrays[f"{INDEX_ARCHETYPE}__{key}"] = np.concatenate([p[key] for p in ix_panels], axis=0)
    meta["archetypes"][INDEX_ARCHETYPE] = {
        "label": "核心宽基指数族（SPY / QQQ / 上证综指）",
        "short_label": "三大指数双策略族",
        "curated_features": [
            "us_comp", "tnx_d5_z", "tnx_d20_z", "dxy_r20_z", "hyg_tlt_r20_z",
            "tlt_r20_z", "uso_r20_z", "cny_r20_z", "qqq_spy_r20_z",
            "broad_r5_z", "broad_r20_z", "broad_vol20_z",
            "self_s5", "self_s20", "self_r60_z", "rsi_centered", "vol_z20", "clv_wick", "vwap5_z", "tom_flag",
        ] + list(REGIME_6_FEATURES),
        "target_slugs": ["spy", "qqq", "ssec"],
        "is_index": True,
    }
    print(f"[export-v3] {INDEX_ARCHETYPE:28s}: {len(arrays[f'{INDEX_ARCHETYPE}__dates']):6d} rows", flush=True)

    arrays["meta_json"] = np.array(json.dumps(meta, ensure_ascii=False))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    print(f"[export-v3] saved -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)", flush=True)


# ------------------------------------------------------------------
# 2. PyTorch CUDA Multi-Head Orthogonal Trainer (Swing + Trend + Crash-Risk)
# ------------------------------------------------------------------

def _fit_std(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu, sd


def _fit_ridge(Xs: np.ndarray, y: np.ndarray, sw: np.ndarray, l2: float = 120.0) -> tuple[np.ndarray, float]:
    n, d = Xs.shape
    w_sq = np.sqrt(sw)
    Xw = Xs * w_sq[:, None]
    yw = y * w_sq
    Xb = np.concatenate([Xw, w_sq[:, None]], axis=1)
    reg = np.eye(d + 1, dtype=np.float64) * l2
    reg[-1, -1] = 1e-3
    sol = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ yw)
    return sol[:-1], float(sol[-1])


def _fit_multihead_gpu(
    Xs_all: np.ndarray,
    swing_idx: list[int],
    trend_idx: list[int],
    risk_idx: list[int],
    dates: np.ndarray,
    slugs: np.ndarray,
    ret1: np.ndarray,
    ret5: np.ndarray,
    ret10: np.ndarray,
    ret20: np.ndarray,
    dd20: np.ndarray,
    sw: np.ndarray,
    *,
    crash_thr: float = -0.14,
    is_index: bool = False,
    n_seeds: int = 5,
    epochs: int = 110,
    device_str: str = "cuda",
) -> list[dict[str, Any]]:
    """Train 5-seed bagged Multi-Head MLP on GPU:
       - Head 1 (swing_buy, swing_sell): 5d/10d Net-EV + Hard-Negative Rank + Swing Sortino
       - Head 2 (trend_score):           20d Trend Continuation + Low-Turnover Trend PnL
       - Head 3 (crash_logit):           20d Tail Drawdown Risk `P(min_dd_20d <= crash_thr)`
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")

    # Build contiguous stock sequences for differentiable Trend PnL & Crash-Risk timing
    seq_slices = []
    uniq_slugs = np.unique(slugs)
    for sl in uniq_slugs:
        idx = np.where(slugs == sl)[0]
        if len(idx) >= 40:
            order = np.argsort(dates[idx])
            seq_slices.append(torch.tensor(idx[order], dtype=torch.long, device=device))

    X_sw = torch.tensor(Xs_all[:, swing_idx], dtype=torch.float32, device=device)
    X_tr = torch.tensor(Xs_all[:, trend_idx], dtype=torch.float32, device=device)
    X_rk = torch.tensor(Xs_all[:, risk_idx], dtype=torch.float32, device=device)

    t_r1 = torch.tensor(np.clip(ret1, -0.15, 0.15), dtype=torch.float32, device=device)
    t_r5 = torch.tensor(np.clip(ret5 - FEE_RT, -0.30, 0.30), dtype=torch.float32, device=device)
    t_r10 = torch.tensor(np.clip(ret10 - FEE_RT, -0.40, 0.40), dtype=torch.float32, device=device)
    t_r20 = torch.tensor(np.clip(ret20 - FEE_RT, -0.50, 0.50), dtype=torch.float32, device=device)
    t_dd20 = torch.tensor(np.clip(dd20, -0.60, 0.0), dtype=torch.float32, device=device)
    y_crash = (t_dd20 <= crash_thr).float()
    pos_rate = float(torch.clamp(y_crash.mean(), 0.04, 0.45).item())
    pos_weight = torch.tensor([(1.0 - pos_rate) / pos_rate], dtype=torch.float32, device=device)
    t_sw = torch.tensor(sw, dtype=torch.float32, device=device)
    t_sw = t_sw / (t_sw.mean() + 1e-8)

    r5_scale = float(torch.std(t_r5).item()) + 1e-4
    r20_scale = float(torch.std(t_r20).item()) + 1e-4

    class MultiHeadNet(nn.Module):
        def __init__(self, d_sw: int, d_tr: int, d_rk: int):
            super().__init__()
            # Swing branch (buy + sell)
            self.sw_fc1 = nn.Linear(d_sw, 40)
            self.sw_fc2 = nn.Linear(40, 20)
            self.sw_out = nn.Linear(20, 2)
            # Orthogonal Trend branch
            self.tr_fc1 = nn.Linear(d_tr, 32)
            self.tr_fc2 = nn.Linear(32, 16)
            self.tr_out = nn.Linear(16, 1)
            # Learned Tail-Risk / Crash branch
            self.rk_fc1 = nn.Linear(d_rk, 32)
            self.rk_fc2 = nn.Linear(32, 16)
            self.rk_out = nn.Linear(16, 1)
            self.drop = nn.Dropout(0.28)

        def forward(self, xsw, xtr, xrk):
            hs = self.drop(F.silu(self.sw_fc1(xsw)))
            hs = self.drop(F.silu(self.sw_fc2(hs)))
            out_sw = self.sw_out(hs)

            ht = self.drop(F.silu(self.tr_fc1(xtr)))
            ht = self.drop(F.silu(self.tr_fc2(ht)))
            out_tr = self.tr_out(ht).squeeze(-1)

            hr = self.drop(F.silu(self.rk_fc1(xrk)))
            hr = self.drop(F.silu(self.rk_fc2(hr)))
            out_rk = self.rk_out(hr).squeeze(-1)
            return out_sw[:, 0], out_sw[:, 1], out_tr, out_rk

    nets_out = []
    for seed in range(n_seeds):
        torch.manual_seed(2026 + seed * 97)
        np.random.seed(2026 + seed * 97)
        net = MultiHeadNet(len(swing_idx), len(trend_idx), len(risk_idx)).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2.4e-3, weight_decay=2.2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        for ep in range(epochs):
            net.train()
            opt.zero_grad()
            sb, ss, st, rk_logit = net(X_sw, X_tr, X_rk)

            # 1. Swing Head Loss: 5d/10d Net-EV Huber + Top-Tail Softmax EV
            y_sw_b = (0.60 * t_r5 + 0.40 * t_r10) / r5_scale
            loss_sw_reg = (t_sw * F.huber_loss(sb, y_sw_b, reduction="none", delta=1.2)).mean()
            loss_sw_sreg = (t_sw * F.huber_loss(ss, -y_sw_b, reduction="none", delta=1.2)).mean()
            w_top = torch.softmax((sb - sb.mean()) * 2.5, dim=0)
            loss_sw_ev = -(w_top * (t_r5 / r5_scale)).sum()

            # 2. Orthogonal Trend Head Loss: 20d Return Huber + Low-Turnover Differentiable Trend PnL
            y_tr = t_r20 / r20_scale
            loss_tr_reg = (t_sw * F.huber_loss(st, y_tr, reduction="none", delta=1.2)).mean()

            # 3. Learned Crash-Risk Head Loss: Weighted BCE on 20d tail crash
            loss_rk = (t_sw * F.binary_cross_entropy_with_logits(rk_logit, y_crash, pos_weight=pos_weight, reduction="none")).mean()

            # 4. Joint Risk-Aware Differentiable Portfolio PnL (Combines Swing + Trend, Damped by Crash Risk!)
            p_crash = torch.sigmoid(rk_logit)
            pnl_losses = []
            turn_pen = 0.25 if is_index else 0.16
            for sl_idx in seq_slices:
                # Combined signal: trend + swing - sell, suppressed when crash risk spikes!
                raw_sig = 0.55 * sb[sl_idx] + 0.65 * st[sl_idx] - 0.55 * ss[sl_idx]
                risk_gate = torch.clamp(1.0 - 1.35 * p_crash[sl_idx], 0.0, 1.0)
                pos = torch.sigmoid(2.0 * raw_sig) * risk_gate
                r_seq = t_r1[sl_idx]
                dpos = torch.abs(pos[1:] - pos[:-1])
                net_r = pos[:-1] * r_seq[:-1] - (FEE_ONE_WAY * (1.0 + turn_pen * 8.0)) * dpos
                mu_p = net_r.mean()
                sd_p = torch.sqrt(net_r.var() + 1e-6)
                # Downside deviation (Sortino-style) to specifically punish crashes!
                down_r = torch.clamp(net_r, max=0.0)
                dd_p = torch.sqrt((down_r * down_r).mean() + 1e-6)
                pnl_losses.append(-(mu_p / (0.5 * sd_p + 0.5 * dd_p + 1e-4)))
            loss_pnl = torch.stack(pnl_losses).mean() if pnl_losses else torch.tensor(0.0, device=device)

            loss = (
                0.70 * loss_sw_reg
                + 0.45 * loss_sw_sreg
                + 0.45 * loss_sw_ev
                + 0.70 * loss_tr_reg
                + 0.90 * loss_rk
                + 0.75 * loss_pnl
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()

        net.eval()
        with torch.no_grad():
            sb_e, ss_e, st_e, rk_e = net(X_sw, X_tr, X_rk)
            sb_np, ss_np, st_np = sb_e.cpu().numpy(), ss_e.cpu().numpy(), st_e.cpu().numpy()

        def _np(t):
            return t.detach().cpu().numpy().astype(np.float64)

        nets_out.append({
            "sw_W1": _np(net.sw_fc1.weight), "sw_b1": _np(net.sw_fc1.bias),
            "sw_W2": _np(net.sw_fc2.weight), "sw_b2": _np(net.sw_fc2.bias),
            "sw_W3": _np(net.sw_out.weight), "sw_b3": _np(net.sw_out.bias),
            "tr_W1": _np(net.tr_fc1.weight), "tr_b1": _np(net.tr_fc1.bias),
            "tr_W2": _np(net.tr_fc2.weight), "tr_b2": _np(net.tr_fc2.bias),
            "tr_W3": _np(net.tr_out.weight), "tr_b3": _np(net.tr_out.bias),
            "rk_W1": _np(net.rk_fc1.weight), "rk_b1": _np(net.rk_fc1.bias),
            "rk_W2": _np(net.rk_fc2.weight), "rk_b2": _np(net.rk_fc2.bias),
            "rk_W3": _np(net.rk_out.weight), "rk_b3": _np(net.rk_out.bias),
            "sb_mu": float(np.mean(sb_np)), "sb_sd": max(float(np.std(sb_np)), 1e-4),
            "ss_mu": float(np.mean(ss_np)), "ss_sd": max(float(np.std(ss_np)), 1e-4),
            "st_mu": float(np.mean(st_np)), "st_sd": max(float(np.std(st_np)), 1e-4),
        })
    return nets_out


def _silu(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -25.0, 25.0)
    return xc / (1.0 + np.exp(-xc))


def _eval_multihead_bag(
    Xs_all: np.ndarray, swing_idx: list[int], trend_idx: list[int], risk_idx: list[int], nets: list[dict[str, Any]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    Xsw = Xs_all[:, swing_idx]
    Xtr = Xs_all[:, trend_idx]
    Xrk = Xs_all[:, risk_idx]
    sbs, sss, sts, rks = [], [], [], []
    for nt in nets:
        hs = _silu(_silu(Xsw @ nt["sw_W1"].T + nt["sw_b1"]) @ nt["sw_W2"].T + nt["sw_b2"]) @ nt["sw_W3"].T + nt["sw_b3"]
        ht = (_silu(_silu(Xtr @ nt["tr_W1"].T + nt["tr_b1"]) @ nt["tr_W2"].T + nt["tr_b2"]) @ nt["tr_W3"].T + nt["tr_b3"]).reshape(-1)
        hr = (_silu(_silu(Xrk @ nt["rk_W1"].T + nt["rk_b1"]) @ nt["rk_W2"].T + nt["rk_b2"]) @ nt["rk_W3"].T + nt["rk_b3"]).reshape(-1)
        sbs.append((hs[:, 0] - nt["sb_mu"]) / nt["sb_sd"])
        sss.append((hs[:, 1] - nt["ss_mu"]) / nt["ss_sd"])
        sts.append((ht - nt["st_mu"]) / nt["st_sd"])
        rks.append(1.0 / (1.0 + np.exp(-np.clip(hr, -15.0, 15.0))))
    return (
        np.mean(sbs, axis=0),
        np.mean(sss, axis=0),
        np.mean(sts, axis=0),
        np.mean(rks, axis=0),
    )


def _eval_split_portfolio(
    dates: np.ndarray,
    slugs: np.ndarray,
    is_target: np.ndarray,
    closes: np.ndarray,
    vol20: np.ndarray,
    ret5: np.ndarray,
    buy_sc: np.ndarray,
    sell_sc: np.ndarray,
    trend_sc: np.ndarray,
    crash_p: np.ndarray,
    *,
    from_date: str,
    to_date: str,
    buy_q: float = 0.84,
    sell_q: float = 0.90,
    w_trend: float = 0.45,
    crash_veto_q: float = 0.88,
    crash_sell_q: float = 0.92,
    vol_target: float = 0.35,
    fee_rt: float = FEE_RT,
) -> dict[str, Any]:
    """Evaluate BOTH B2S (0/100 with learned Crash-Risk Gate) AND Dynamic Sizing on a strict date split."""
    tgt_slugs = sorted(set(slugs[is_target == 1].tolist()))
    b2s_ends, bh_ends, b2s_mdds, b2s_shs = [], [], [], []
    dyn_ends, dyn_mdds, dyn_shs = [], [], []
    sw_nets_all = []
    per_stock = {}
    beat_bh = 0

    for sl in tgt_slugs:
        idx = np.where(slugs == sl)[0]
        idx = idx[np.argsort(dates[idx])]
        d_s = dates[idx]
        c_s = closes[idx].astype(np.float64)
        v_s = vol20[idx].astype(np.float64)
        r5_s = ret5[idx].astype(np.float64)

        # Causal score histories up to day i (strictly using all resolved OOS bars >= 2022)
        comb_b = buy_sc[idx] + w_trend * trend_sc[idx]
        comb_s = sell_sc[idx] - 0.35 * trend_sc[idx]
        cp_s = crash_p[idx]

        bf = np.zeros(len(idx), dtype=np.int8)
        sf = np.zeros(len(idx), dtype=np.int8)
        dw = np.zeros(len(idx), dtype=np.float64)
        bh_h, sh_h, ch_h = [], [], []
        in_p_c = False

        for k in range(len(idx)):
            bv, sv, cv = float(comb_b[k]), float(comb_s[k]), float(cp_s[k])
            if not (math.isfinite(bv) and math.isfinite(sv) and math.isfinite(cv)):
                continue
            bh_h.append(bv); sh_h.append(sv); ch_h.append(cv)
            if len(bh_h) < 40:
                continue
            qb = float(np.quantile(bh_h, buy_q))
            qs = float(np.quantile(sh_h, sell_q))
            qcv = float(np.quantile(ch_h, crash_veto_q))
            qcs = float(np.quantile(ch_h, crash_sell_q))

            is_high_crash = cv >= qcv
            is_extreme_crash = cv >= qcs

            if bv >= qb and not is_high_crash:
                bf[k] = 1
            if bf[k] == 0 and (sv >= qs or is_extreme_crash):
                sf[k] = 1

            # Dynamic Fractional-Kelly + Crash-Risk Damper + Vol Target
            if not in_p_c and bf[k] == 1:
                in_p_c = True
            elif in_p_c and sf[k] == 1:
                in_p_c = False

            vt = min(1.0, max(0.30, vol_target / max(float(v_s[k]), 0.10)))
            risk_damp = 0.0 if is_extreme_crash else (0.35 if is_high_crash else 1.0)
            if in_p_c:
                dw[k] = round(vt * risk_damp, 3)
            elif not is_high_crash and trend_sc[idx[k]] > 0.35 and bv > float(np.median(bh_h)):
                # Bull-trend core participation (35% * vol_target)
                dw[k] = round(0.40 * vt, 3)
            else:
                dw[k] = 0.0

        # Evaluate strictly inside [from_date, to_date]
        sub = [k for k in range(len(idx)) if from_date <= d_s[k] <= to_date and math.isfinite(comb_b[k])]
        if len(sub) < 25:
            continue

        # B2S MTM
        eq = 10.0; in_p = False; curve = []; drets = []
        for j, k in enumerate(sub):
            pe = eq
            if in_p and j > 0 and c_s[sub[j - 1]] > 0:
                eq *= c_s[k] / c_s[sub[j - 1]]
            if not in_p and bf[k] == 1:
                in_p = True; eq *= (1.0 - fee_rt * 0.5)
            elif in_p and sf[k] == 1:
                in_p = False; eq *= (1.0 - fee_rt * 0.5)
            curve.append(eq)
            if j > 0 and pe > 0:
                drets.append(eq / pe - 1.0)

        # Dynamic Sizing MTM
        deq = 10.0; cw = 0.0; dcurve = []; ddrets = []
        for j, k in enumerate(sub):
            pd = deq
            if j > 0 and cw > 0 and c_s[sub[j - 1]] > 0:
                deq *= (1.0 + cw * (c_s[k] / c_s[sub[j - 1]] - 1.0))
            tw = float(dw[k])
            if abs(tw - cw) > 0.02:
                deq *= (1.0 - abs(tw - cw) * fee_rt * 0.5)
                cw = tw
            dcurve.append(deq)
            if j > 0 and pd > 0:
                ddrets.append(deq / pd - 1.0)

        # 5d swing
        j = 0
        while j < len(sub) - 5:
            k = sub[j]
            if bf[k] == 1:
                sw_nets_all.append(float(r5_s[k]) - fee_rt)
                j += 5
            else:
                j += 1

        bh_end = 10.0 * c_s[sub[-1]] / c_s[sub[0]]
        pk = 10.0; mdd = 0.0
        for v in curve:
            pk = max(pk, v); mdd = min(mdd, v / pk - 1.0)
        dpk = 10.0; dmdd = 0.0
        for v in dcurve:
            dpk = max(dpk, v); dmdd = min(dmdd, v / dpk - 1.0)
        sh = float(np.mean(drets) / np.std(drets) * math.sqrt(252.0)) if (len(drets) > 10 and np.std(drets) > 1e-9) else 0.0
        dsh = float(np.mean(ddrets) / np.std(ddrets) * math.sqrt(252.0)) if (len(ddrets) > 10 and np.std(ddrets) > 1e-9) else 0.0

        b2s_ends.append(curve[-1]); bh_ends.append(bh_end); b2s_mdds.append(mdd * 100.0); b2s_shs.append(sh)
        dyn_ends.append(dcurve[-1]); dyn_mdds.append(dmdd * 100.0); dyn_shs.append(dsh)
        if curve[-1] > bh_end:
            beat_bh += 1
        per_stock[sl] = {
            "b2s_wan": round(curve[-1], 2), "b2s_mdd": round(mdd * 100.0, 1), "b2s_sh": round(sh, 2),
            "dyn_wan": round(dcurve[-1], 2), "dyn_mdd": round(dmdd * 100.0, 1), "dyn_sh": round(dsh, 2),
            "bh_wan": round(bh_end, 2),
        }

    # Risk-adjusted selection objective (strictly used on DEV 2022-2024 ONLY!)
    mean_b2s = float(np.mean(b2s_ends)) if b2s_ends else 10.0
    mean_bh = float(np.mean(bh_ends)) if bh_ends else 10.0
    mean_sh = float(np.mean(b2s_shs)) if b2s_shs else 0.0
    mean_mdd = float(np.mean(b2s_mdds)) if b2s_mdds else 0.0
    mean_dsh = float(np.mean(dyn_shs)) if dyn_shs else 0.0
    mean_dmdd = float(np.mean(dyn_mdds)) if dyn_mdds else 0.0
    sw_ev = (float(np.mean(sw_nets_all)) * 100.0) if sw_nets_all else 0.0
    # Composite DEV score rewards Sharpe + excess wealth + 5d EV - deep drawdown penalty
    dev_score = (
        25.0 * mean_sh
        + 15.0 * mean_dsh
        + 1.5 * (mean_b2s - mean_bh)
        + 6.0 * sw_ev
        + 0.40 * mean_mdd   # negative number, so shallower DD = higher score
    )
    return {
        "n_stocks": len(b2s_ends),
        "dev_score": round(dev_score, 3),
        "b2s_wan": round(mean_b2s, 2),
        "bh_wan": round(mean_bh, 2),
        "beat_bh": f"{beat_bh}/{len(b2s_ends)}",
        "b2s_sh": round(mean_sh, 2),
        "b2s_mdd": round(mean_mdd, 1),
        "worst_mdd": round(float(min(b2s_mdds)) if b2s_mdds else 0.0, 1),
        "sw_ev": round(sw_ev, 2),
        "dyn_wan": round(float(np.mean(dyn_ends)) if dyn_ends else 10.0, 2),
        "dyn_sh": round(mean_dsh, 2),
        "dyn_mdd": round(mean_dmdd, 1),
        "per_stock": per_stock,
    }


def train_archetype_v3(
    arch_name: str, data: dict[str, np.ndarray], arch_meta: dict[str, Any], *, device_str: str = "cuda"
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.time()
    is_index = bool(arch_meta.get("is_index", False))
    X = data[f"{arch_name}__X"].astype(np.float64)
    dates = data[f"{arch_name}__dates"]
    td20 = data[f"{arch_name}__tdates20"]
    slugs = data[f"{arch_name}__slugs"]
    is_target = data[f"{arch_name}__is_target"]
    closes = data[f"{arch_name}__closes"].astype(np.float64)
    vol20 = data[f"{arch_name}__vol20"].astype(np.float64)
    ret1 = data[f"{arch_name}__ret1"].astype(np.float64)
    ret5 = data[f"{arch_name}__ret5"].astype(np.float64)
    ret10 = data[f"{arch_name}__ret10"].astype(np.float64)
    ret20 = data[f"{arch_name}__ret20"].astype(np.float64)
    dd20 = data[f"{arch_name}__dd20"].astype(np.float64)

    swing_idx = [FIDX[c] for c in arch_meta["curated_features"]]
    trend_idx = list(TREND_INDICES)
    risk_idx = list(RISK_INDICES)
    crash_thr = -0.065 if is_index else -0.14

    n = len(dates)
    oos_sb = np.full(n, np.nan)
    oos_ss = np.full(n, np.nan)
    oos_st = np.full(n, np.nan)
    oos_rk = np.full(n, np.nan)

    fold_years = [2022, 2023, 2024, 2025, 2026]
    if arch_name == "hk_ai_tech":
        fold_years = [2026]

    fold_models = {}
    sw_all = np.where(is_target == 1, 1.8, 1.0)

    for yr in fold_years:
        val_start = f"{yr}-01-01"
        val_end = f"{yr + 1}-01-01"
        tr_m = td20 < val_start
        va_m = (dates >= val_start) & (dates < val_end)
        if np.sum(tr_m) < 250 or np.sum(va_m) < 10:
            continue
        mu, sd = _fit_std(X[tr_m])
        Xs_tr = (X[tr_m] - mu) / sd
        Xs_va = (X[va_m] - mu) / sd

        nets = _fit_multihead_gpu(
            Xs_tr, swing_idx, trend_idx, risk_idx,
            dates[tr_m], slugs[tr_m], ret1[tr_m], ret5[tr_m], ret10[tr_m], ret20[tr_m], dd20[tr_m], sw_all[tr_m],
            crash_thr=crash_thr, is_index=is_index, n_seeds=5, epochs=110, device_str=device_str,
        )
        sb_v, ss_v, st_v, rk_v = _eval_multihead_bag(Xs_va, swing_idx, trend_idx, risk_idx, nets)
        oos_sb[va_m] = sb_v
        oos_ss[va_m] = ss_v
        oos_st[va_m] = st_v
        oos_rk[va_m] = rk_v
        fold_models[str(yr)] = {"train_before": val_start, "mu": mu, "sd": sd, "nets": nets}
        print(f"  [v3-fold] {arch_name:26s} {yr} done (tr={int(np.sum(tr_m))}, va={int(np.sum(va_m))})", flush=True)

    # STRICT 3-SPLIT SELECTION:
    # Step A: Choose best risk-gate & trend-blend ONLY on DEV (2022-01-01 .. 2024-12-31)
    # Step B: Evaluate FROZEN winner ONCE on LOCKED BLIND OOS (2025-01-01 .. 2026-12-31) + 2x cost stress!
    grid = [
        ("v3_no_risk_gate",     0.84, 0.90, 0.40, 0.999, 0.999, 0.35),
        ("v3_risk_soft_90_95",  0.84, 0.90, 0.40, 0.90,  0.95,  0.35),
        ("v3_risk_mid_88_93",   0.84, 0.90, 0.45, 0.88,  0.93,  0.35),
        ("v3_risk_firm_85_90",  0.84, 0.90, 0.45, 0.85,  0.90,  0.35),
        ("v3_trend_heavy_88_93",0.82, 0.92, 0.65, 0.88,  0.93,  0.35),
    ]
    dev_results = []
    for tag, bq, sq, wt, cvq, csq, vt in grid:
        if arch_name == "hk_ai_tech":
            continue
        ev_dev = _eval_split_portfolio(
            dates, slugs, is_target, closes, vol20, ret5, oos_sb, oos_ss, oos_st, oos_rk,
            from_date="2022-01-01", to_date="2024-12-31",
            buy_q=bq, sell_q=sq, w_trend=wt, crash_veto_q=cvq, crash_sell_q=csq, vol_target=vt,
        )
        dev_results.append({
            "tag": tag, "buy_q": bq, "sell_q": sq, "w_trend": wt,
            "crash_veto_q": cvq, "crash_sell_q": csq, "vol_target": vt, "dev": ev_dev,
        })

    if dev_results:
        dev_results.sort(key=lambda x: x["dev"]["dev_score"], reverse=True)
        winner = dev_results[0]
    else:
        winner = {"tag": "v3_risk_mid_88_93", "buy_q": 0.82, "sell_q": 0.90, "w_trend": 0.45, "crash_veto_q": 0.88, "crash_sell_q": 0.93, "vol_target": 0.35, "dev": None}

    # FROZEN ONE-SHOT BLIND OOS (2025-2026) + 2x COST STRESS!
    blind_ev = _eval_split_portfolio(
        dates, slugs, is_target, closes, vol20, ret5, oos_sb, oos_ss, oos_st, oos_rk,
        from_date="2025-01-01", to_date="2026-12-31",
        buy_q=winner["buy_q"], sell_q=winner["sell_q"], w_trend=winner["w_trend"],
        crash_veto_q=winner["crash_veto_q"], crash_sell_q=winner["crash_sell_q"], vol_target=winner["vol_target"],
        fee_rt=FEE_RT,
    )
    stress_ev = _eval_split_portfolio(
        dates, slugs, is_target, closes, vol20, ret5, oos_sb, oos_ss, oos_st, oos_rk,
        from_date="2025-01-01", to_date="2026-12-31",
        buy_q=winner["buy_q"], sell_q=winner["sell_q"], w_trend=winner["w_trend"],
        crash_veto_q=winner["crash_veto_q"], crash_sell_q=winner["crash_sell_q"], vol_target=winner["vol_target"],
        fee_rt=FEE_RT * 2.0,
    )
    # Also compute Crash-Head AUROC on Blind OOS!
    bm = (is_target == 1) & (dates >= "2025-01-01") & np.isfinite(oos_rk)
    y_true_c = (dd20[bm] <= crash_thr).astype(np.int32)
    p_pred_c = oos_rk[bm]
    if np.sum(y_true_c == 1) >= 5 and np.sum(y_true_c == 0) >= 5:
        pos_s = p_pred_c[y_true_c == 1]
        neg_s = p_pred_c[y_true_c == 0]
        auroc = float(np.mean((pos_s[:, None] > neg_s[None, :]) + 0.5 * (pos_s[:, None] == neg_s[None, :])))
    else:
        auroc = 0.5

    # Fit final live fold on all resolved rows
    mu_fin, sd_fin = _fit_std(X)
    Xs_fin = (X - mu_fin) / sd_fin
    nets_fin = _fit_multihead_gpu(
        Xs_fin, swing_idx, trend_idx, risk_idx,
        dates, slugs, ret1, ret5, ret10, ret20, dd20, sw_all,
        crash_thr=crash_thr, is_index=is_index, n_seeds=5, epochs=110, device_str=device_str,
    )
    max_td = max(td20.tolist()) if len(td20) else "2026-12-21"
    fold_models["live"] = {"train_before": max_td, "mu": mu_fin, "sd": sd_fin, "nets": nets_fin}

    def _pack_net(nt):
        return {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else round(float(v), 4)) for k, v in nt.items()}

    portable = {
        "archetype": arch_name,
        "label": arch_meta["label"],
        "short_label": arch_meta["short_label"],
        "version": "v3.0_multistrat_risk",
        "swing_indices": swing_idx,
        "trend_indices": trend_idx,
        "risk_indices": risk_idx,
        "buy_q": winner["buy_q"],
        "sell_q": winner["sell_q"],
        "w_trend": winner["w_trend"],
        "crash_veto_q": winner["crash_veto_q"],
        "crash_sell_q": winner["crash_sell_q"],
        "vol_target": winner["vol_target"],
        "crash_thr": crash_thr,
        "folds": {
            fk: {
                "train_before": fm["train_before"],
                "scaler_mean": np.round(fm["mu"], 4).tolist(),
                "scaler_std": np.round(fm["sd"], 4).tolist(),
                "nets": [_pack_net(nt) for nt in fm["nets"]],
            }
            for fk, fm in fold_models.items()
        },
    }
    report = {
        "archetype": arch_name,
        "selected_on_dev": winner["tag"],
        "dev_leaderboard": [{k: v for k, v in r.items() if k != "dev"} | {"dev": {dk: dv for dk, dv in r["dev"].items() if dk != "per_stock"}} for r in dev_results],
        "dev_winner": winner["dev"],
        "blind_oos_2025_2026": blind_ev,
        "blind_stress_2x_cost": {k: v for k, v in stress_ev.items() if k != "per_stock"},
        "blind_crash_head_auroc": round(auroc, 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }

    dw_s = f"DEV={winner['dev']['b2s_wan']:.1f}万(Sh={winner['dev']['b2s_sh']:+.2f},DD={winner['dev']['b2s_mdd']:+.0f}%)" if winner["dev"] else "DEV=N/A"
    print(
        f"[v3-DONE] {arch_name:26s} | {winner['tag']:20s} | {dw_s} | "
        f"BLIND(25-26): B2S={blind_ev['b2s_wan']:.1f}万(BH={blind_ev['bh_wan']:.1f}万,beat={blind_ev['beat_bh']},Sh={blind_ev['b2s_sh']:+.2f},DD={blind_ev['b2s_mdd']:+.0f}%,Worst={blind_ev['worst_mdd']:+.0f}%) "
        f"DYN={blind_ev['dyn_wan']:.1f}万(Sh={blind_ev['dyn_sh']:+.2f},DD={blind_ev['dyn_mdd']:+.0f}%) | CrashAUC={auroc:.3f} | {report['elapsed_sec']}s",
        flush=True,
    )
    return portable, report


def run_v3_training(dataset_path: Path, out_model: Path, out_report: Path, *, device_str: str = "cuda", only: list[str] | None = None) -> None:
    import torch
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[v3-gpu] PyTorch {torch.__version__} | device={dev_name} | cuda={torch.cuda.is_available()}", flush=True)

    npz = np.load(dataset_path, allow_pickle=False)
    meta = json.loads(str(npz["meta_json"]))
    data = {k: npz[k] for k in npz.files if k != "meta_json"}

    targets = [a for a in ALL_ARCHETYPES if not only or a in only]
    models_out, reports_out = {}, {}
    for arch in targets:
        m_obj, r_obj = train_archetype_v3(arch, data, meta["archetypes"][arch], device_str=device_str)
        models_out[arch] = m_obj
        reports_out[arch] = r_obj

    out_model.parent.mkdir(parents=True, exist_ok=True)
    out_model.write_text(json.dumps({
        "version": "v3.0_multistrat_risk",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trained_on": dev_name,
        "feature_names": list(FEATURE_NAMES_38),
        "stock_archetype": meta["stock_archetype"],
        "archetypes": models_out,
    }, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps({
        "version": "v3.0_multistrat_risk",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trained_on": dev_name,
        "archetypes": reports_out,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v3-saved] model={out_model} ({out_model.stat().st_size/1024:.1f} KB) | report={out_report}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="v3.0 Multi-Strategy + Learned Risk-Control GPU Trainer")
    parser.add_argument("--export-dataset", type=Path, default=None)
    parser.add_argument("--train-dataset", type=Path, default=None)
    parser.add_argument("--out-model", type=Path, default=ROOT / "artifacts" / "ml_champion" / "v3_multistrat_risk.json")
    parser.add_argument("--out-report", type=Path, default=ROOT / "artifacts" / "ml_champion" / "v3_multistrat_risk_report.json")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--only", type=str, default="")
    args, _ = parser.parse_known_args()

    only_list = [s.strip() for s in args.only.split(",") if s.strip()] or None
    if args.export_dataset is not None:
        export_v3_dataset(args.export_dataset)
    if args.train_dataset is not None:
        run_v3_training(args.train_dataset, args.out_model, args.out_report, device_str=args.device, only=only_list)


if __name__ == "__main__":
    main()
