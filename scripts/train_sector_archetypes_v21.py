#!/usr/bin/env python3
"""v2.1 Sector-Tailored Multi-Horizon EV + Hard-Negative Return-Rank + Joint Buy/Sell PnL Trainer.

Builds on v2.0 findings to maximize real OOS money across all 6 economic sector archetypes:
  1. Adds 20-day Close-to-Close returns (`ret_20d_c`) with strict 20-day Purged Embargo
     (`tdates20 < val_start` whenever 20d targets are used) — ZERO future leakage.
  2. Sector-tailored loss profiles:
       - `tech_high_beta` & `hk_ai_tech`: Dual-Objective (5d/10d Net-EV Huber + Hard-Negative
         Return Ranking Loss + Differentiable 5d Swing EV + Joint Buy/Sell PnL Loss).
         Combines v1's sharp 5d top-tail precision with v2.0's high-Sharpe Buy-to-Sell holding.
       - `fiberglass_new_materials` & `shipping_tanker_dividend`: Medium-Horizon Cyclical
         (5d/10d/20d Net-EV + 10d Return Ranking + high-weight Low-Turnover Joint PnL Loss).
       - `dividend_bond_proxy` & `cash_defensive_medical`: Capital-Preservation & 20d Regime
         Protection (5d/10d/20d Net-EV + heavy turnover penalty + deep-drawdown avoidance).
  3. 3-Way Fair OOS Champion Arena on identical Close-entry 2022-2026 OOS rows:
       Compares `v1` (hit-rate) vs `v2.0` (5d/10d EV+PnL) vs `v2.1` (sector-tailored multi-horizon)
       across principled causal threshold profiles (`std q85/88`, `low_churn q85/93`, `trend_hold q78/95`)
       and emits a unified Champion model (`sector_archetypes_champion.json`) picking the strictly
       highest real-money OOS winner per archetype (with per-archetype `hf_buy_q` / `hf_sell_q`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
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
HORIZON = 5

FEATURE_NAMES: tuple[str, ...] = (
    "us_comp", "tnx_d5_z", "tnx_d20_z", "dxy_r20_z", "hyg_tlt_r20_z",
    "tlt_r20_z", "uso_r20_z", "cny_r20_z", "qqq_spy_r20_z", "us_lead_r3_z",
    "us_lead_r20_z", "us_short_z20", "bench_r5_z", "bench_r20_z",
    "div_vs_semi_r5_z", "div_vs_semi_r20_z", "broad_r5_z", "broad_r20_z",
    "broad_vol20_z", "huijin_z20", "peer_r5_z", "peer_lag_5d_z",
    "alpha_sec_20d_z", "self_s5", "self_s20", "self_r60_z", "rsi_centered",
    "vol_z20", "clv_wick", "vwap5_z", "tom_flag", "div_r20_z",
)
FEATURE_IDX: dict[str, int] = {k: i for i, k in enumerate(FEATURE_NAMES)}

ARCHETYPE_ORDER: tuple[str, ...] = (
    "tech_high_beta",
    "hk_ai_tech",
    "dividend_bond_proxy",
    "shipping_tanker_dividend",
    "fiberglass_new_materials",
    "cash_defensive_medical",
    "apple_consumer_electronics",
    "cn_ai_software_cloud",
    "passive_components",
)

# Sector-specific loss profiles (grounded in economic horizon & volatility structure)
ARCHETYPE_LOSS_PROFILE: dict[str, dict[str, Any]] = {
    "tech_high_beta": {
        "style": "dual_swing_pnl",
        "w_r5": 0.50, "w_r10": 0.30, "w_r20": 0.20,
        "w_rank": 0.45, "rank_horizon": 5, "rank_thr": 0.015,
        "w_swing": 0.50, "w_pnl": 0.60, "turn_pen": 0.10,
        "use_20d_embargo": True,
        "allowed_thresholds": [("q85_88", 0.85, 0.88), ("q85_93", 0.85, 0.93)],
    },
    "hk_ai_tech": {
        "style": "dual_swing_pnl",
        "w_r5": 0.50, "w_r10": 0.30, "w_r20": 0.20,
        "w_rank": 0.40, "rank_horizon": 5, "rank_thr": 0.015,
        "w_swing": 0.50, "w_pnl": 0.60, "turn_pen": 0.12,
        "use_20d_embargo": True,
        "allowed_thresholds": [("q85_88", 0.85, 0.88), ("q85_93", 0.85, 0.93)],
    },
    "fiberglass_new_materials": {
        "style": "cyclical_swing_trend",
        "w_r5": 0.35, "w_r10": 0.40, "w_r20": 0.25,
        "w_rank": 0.35, "rank_horizon": 10, "rank_thr": 0.015,
        "w_swing": 0.45, "w_pnl": 0.75, "turn_pen": 0.16,
        "use_20d_embargo": True,
        "allowed_thresholds": [("q85_88", 0.85, 0.88), ("q85_93", 0.85, 0.93), ("q78_95", 0.78, 0.95)],
    },
    "shipping_tanker_dividend": {
        "style": "cyclical_trend_ride",
        "w_r5": 0.25, "w_r10": 0.35, "w_r20": 0.40,
        "w_rank": 0.30, "rank_horizon": 10, "rank_thr": 0.020,
        "w_swing": 0.35, "w_pnl": 0.85, "turn_pen": 0.22,
        "use_20d_embargo": True,
        "allowed_thresholds": [("q85_88", 0.85, 0.88), ("q85_93", 0.85, 0.93), ("q78_95", 0.78, 0.95)],
    },
    "dividend_bond_proxy": {
        "style": "dividend_regime_hold",
        "w_r5": 0.20, "w_r10": 0.35, "w_r20": 0.45,
        "w_rank": 0.25, "rank_horizon": 20, "rank_thr": 0.012,
        "w_swing": 0.30, "w_pnl": 0.85, "turn_pen": 0.25,
        "use_20d_embargo": True,
        "allowed_thresholds": [("q85_88", 0.85, 0.88), ("q85_93", 0.85, 0.93), ("q78_95", 0.78, 0.95)],
    },
    "cash_defensive_medical": {
        "style": "defensive_dual_ev",
        "w_r5": 0.40, "w_r10": 0.35, "w_r20": 0.25,
        "w_rank": 0.40, "rank_horizon": 5, "rank_thr": 0.012,
        "w_swing": 0.50, "w_pnl": 0.65, "turn_pen": 0.16,
        "use_20d_embargo": True,
        "allowed_thresholds": [("q85_88", 0.85, 0.88), ("q85_93", 0.85, 0.93), ("q78_95", 0.78, 0.95)],
    },
    "apple_consumer_electronics": {
        "style": "apple_chain_swing_trend",
        "w_r5": 0.40, "w_r10": 0.35, "w_r20": 0.25,
        "w_rank": 0.40, "rank_horizon": 5, "rank_thr": 0.015,
        "w_swing": 0.45, "w_pnl": 0.75, "turn_pen": 0.16,
        "use_20d_embargo": True,
        "allowed_thresholds": [("q85_88", 0.85, 0.88), ("q85_93", 0.85, 0.93), ("q78_95", 0.78, 0.95)],
    },
    "cn_ai_software_cloud": {
        "style": "cyclical_trend_20d",
        "w_r5": 0.28, "w_r10": 0.37, "w_r20": 0.35,
        "w_rank": 0.35, "rank_horizon": 10, "rank_thr": 0.018,
        "w_swing": 0.38, "w_pnl": 0.85, "turn_pen": 0.20,
        "use_20d_embargo": True,
        "allowed_thresholds": [("q82_90", 0.82, 0.90), ("q85_88", 0.85, 0.88), ("q85_93", 0.85, 0.93), ("q78_95", 0.78, 0.95)],
    },
    "passive_components": {
        "style": "balanced_swing_trend",
        "w_r5": 0.40, "w_r10": 0.35, "w_r20": 0.25,
        "w_rank": 0.40, "rank_horizon": 5, "rank_thr": 0.015,
        "w_swing": 0.45, "w_pnl": 0.75, "turn_pen": 0.16,
        "use_20d_embargo": True,
        "allowed_thresholds": [("q82_90", 0.82, 0.90), ("q85_88", 0.85, 0.88), ("q85_93", 0.85, 0.93), ("q78_95", 0.78, 0.95)],
    },
}


# ------------------------------------------------------------------
# 1. Local Dataset Export (adds ret_20d_c & tdates20 for strict 20d embargo)
# ------------------------------------------------------------------

def export_v21_dataset(out_path: Path) -> None:
    from forecast_log.db import get_series
    from forecast_log.stock_signals import (
        STOCK_REGISTRY,
        _closed_rows_from_series,
        all_required_stock_symbols,
    )
    from train_sector_archetypes import (
        ARCHETYPE_META,
        STOCK_ARCHETYPE,
        _log_ret,
        _std_pop,
        build_symbol_feature_panel,
    )

    syms = set(all_required_stock_symbols()) | {
        "USO", "TLT", "CNY=X", "510880.SS", "512480.SS",
        "515880.SS", "512170.SS", "510300.SS",
    }
    for am in ARCHETYPE_META.values():
        for ps in am["extra_panel_specs"]:
            syms.add(ps["symbol"])
            syms.add(ps["bench"])
            syms.add(ps["broad"])
            syms.add(ps["us_lead"])
            syms.update(ps["peers"])

    rows_by_sym: dict[str, list[dict[str, Any]]] = {}
    for sym in sorted(syms):
        rows_by_sym[sym] = _closed_rows_from_series(get_series(ROOT, sym))

    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {
        "feature_names": list(FEATURE_NAMES),
        "stock_archetype": dict(STOCK_ARCHETYPE),
        "archetypes": {},
    }

    for arch_name, am in ARCHETYPE_META.items():
        buckets: dict[str, list[np.ndarray]] = {
            k: []
            for k in (
                "X", "dates", "tdates5", "tdates10", "tdates20", "slugs", "is_target",
                "closes", "sig20",
                "ret_1d_c", "ret_5d_c", "ret_10d_c", "ret_20d_c", "min_dd_5d_c", "min_dd_10d_c",
                "hit_1_5_c",
            )
        }

        target_slugs = [s for s, a in STOCK_ARCHETYPE.items() if a == arch_name]
        items: list[tuple[dict[str, Any], bool]] = []
        for slug in target_slugs:
            cfg = STOCK_REGISTRY[slug]
            items.append((
                {
                    "slug": slug, "symbol": cfg["symbol"],
                    "bench": cfg["bench_symbol"], "broad": cfg["broad_symbol"],
                    "us_lead": cfg["us_lead_symbol"], "peers": tuple(cfg["peers"]),
                    "is_hk": cfg["market_type"] == "hk",
                },
                True,
            ))
        for ps in am["extra_panel_specs"]:
            items.append(({**ps, "is_hk": bool(ps.get("is_hk", False))}, False))

        stock_counts: dict[str, int] = {}
        for spec, is_tgt in items:
            panel = build_symbol_feature_panel(
                rows_by_sym,
                slug=spec["slug"], symbol=spec["symbol"],
                bench_symbol=spec["bench"], broad_symbol=spec["broad"],
                us_lead_symbol=spec["us_lead"], peers=spec["peers"], is_hk=spec["is_hk"],
            )
            if panel["n"] == 0:
                continue

            closed = rows_by_sym.get(spec["symbol"]) or []
            c_dates = [r["date"] for r in closed]
            c_closes = [float(r["close"]) for r in closed]
            date_to_idx = {d: i for i, d in enumerate(c_dates)}
            n_c = len(c_dates)

            c_prev = [float("nan")] + c_closes[:-1]
            r1_p = _log_ret(c_prev, 1)
            sig20_full = [0.025] * n_c
            for i in range(7, n_c):
                rw = [r1_p[j] for j in range(max(2, i - 19), i + 1) if math.isfinite(r1_p[j])]
                if len(rw) >= 5:
                    sig20_full[i] = max(_std_pop(rw), 0.005)

            p_dates = panel["dates"]
            p_X = panel["X"]
            min_d = spec.get("min_date")

            keep_rows: list[int] = []
            td5, td10, td20 = [], [], []
            cl_l, s20_l, r1_l, r5_l, r10_l, r20_l, dd5_l, dd10_l, h15_l = (
                [], [], [], [], [], [], [], [], []
            )

            for k_row in range(len(p_dates)):
                d_iso = str(p_dates[k_row])
                if min_d and d_iso < min_d:
                    continue
                idx = date_to_idx.get(d_iso)
                if idx is None or idx + 5 >= n_c:
                    continue
                b0 = c_closes[idx]
                if not (math.isfinite(b0) and b0 > 0.0):
                    continue
                win5 = c_closes[idx + 1 : idx + 6]
                if any((not math.isfinite(v) or v <= 0.0) for v in win5):
                    continue

                r1 = c_closes[idx + 1] / b0 - 1.0
                r5 = c_closes[idx + 5] / b0 - 1.0
                if idx + 10 < n_c and math.isfinite(c_closes[idx + 10]) and c_closes[idx + 10] > 0.0:
                    r10 = c_closes[idx + 10] / b0 - 1.0
                    t10 = c_dates[idx + 10]
                    win10 = [v for v in c_closes[idx + 1 : idx + 11] if math.isfinite(v) and v > 0]
                    dd10 = min(win10) / b0 - 1.0
                else:
                    r10, t10, dd10 = r5, c_dates[idx + 5], min(win5) / b0 - 1.0

                if idx + 20 < n_c and math.isfinite(c_closes[idx + 20]) and c_closes[idx + 20] > 0.0:
                    r20 = c_closes[idx + 20] / b0 - 1.0
                    t20 = c_dates[idx + 20]
                else:
                    r20, t20 = r10, t10

                keep_rows.append(k_row)
                td5.append(c_dates[idx + 5])
                td10.append(t10)
                td20.append(t20)
                cl_l.append(b0)
                s20_l.append(sig20_full[idx])
                r1_l.append(r1)
                r5_l.append(r5)
                r10_l.append(r10)
                r20_l.append(r20)
                dd5_l.append(min(win5) / b0 - 1.0)
                dd10_l.append(dd10)
                h15_l.append(1.0 if max(win5) > b0 else 0.0)

            cnt = len(keep_rows)
            if cnt == 0:
                continue
            kr = np.array(keep_rows, dtype=np.int64)
            stock_counts[spec["slug"]] = cnt
            buckets["X"].append(p_X[kr])
            buckets["dates"].append(p_dates[kr])
            buckets["tdates5"].append(np.array(td5, dtype="U10"))
            buckets["tdates10"].append(np.array(td10, dtype="U10"))
            buckets["tdates20"].append(np.array(td20, dtype="U10"))
            buckets["slugs"].append(np.full(cnt, spec["slug"], dtype="U24"))
            buckets["is_target"].append(np.full(cnt, 1 if is_tgt else 0, dtype=np.int8))
            buckets["closes"].append(np.array(cl_l, dtype=np.float32))
            buckets["sig20"].append(np.array(s20_l, dtype=np.float32))
            buckets["ret_1d_c"].append(np.array(r1_l, dtype=np.float32))
            buckets["ret_5d_c"].append(np.array(r5_l, dtype=np.float32))
            buckets["ret_10d_c"].append(np.array(r10_l, dtype=np.float32))
            buckets["ret_20d_c"].append(np.array(r20_l, dtype=np.float32))
            buckets["min_dd_5d_c"].append(np.array(dd5_l, dtype=np.float32))
            buckets["min_dd_10d_c"].append(np.array(dd10_l, dtype=np.float32))
            buckets["hit_1_5_c"].append(np.array(h15_l, dtype=np.float32))

        for k, vlist in buckets.items():
            arrays[f"{arch_name}__{k}"] = np.concatenate(vlist, axis=0)
        meta["archetypes"][arch_name] = {
            "label": am["label"],
            "short_label": am["short_label"],
            "curated_features": am["curated_features"],
            "target_slugs": target_slugs,
            "stock_counts": stock_counts,
            "total_rows": int(arrays[f"{arch_name}__X"].shape[0]),
        }
        print(f"[export-v21] {arch_name:28s}: {arrays[f'{arch_name}__X'].shape[0]:6d} rows", flush=True)

    arrays["meta_json"] = np.array(json.dumps(meta, ensure_ascii=False))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    print(f"[export-v21] saved -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)", flush=True)


# ------------------------------------------------------------------
# 2. v2.1 Multi-Horizon EV + Hard-Negative Return Rank + Joint PnL
# ------------------------------------------------------------------

def _standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-5, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32)


def _multi_horizon_targets(
    ret5: np.ndarray, ret10: np.ndarray, ret20: np.ndarray,
    dd5: np.ndarray, dd10: np.ndarray, sig20: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s20 = np.maximum(sig20.astype(np.float64), 0.006)
    d5 = math.sqrt(5.0) * s20
    d10 = math.sqrt(10.0) * s20
    d20 = math.sqrt(20.0) * s20
    r5z = np.clip((ret5.astype(np.float64) - FEE_RT) / d5, -3.2, 3.2).astype(np.float32)
    r10z = np.clip((ret10.astype(np.float64) - FEE_RT) / d10, -3.2, 3.2).astype(np.float32)
    r20z = np.clip((ret20.astype(np.float64) - FEE_RT) / d20, -3.2, 3.2).astype(np.float32)
    dd5z = np.clip(dd5.astype(np.float64) / d5, -3.2, 0.5).astype(np.float32)
    dd10z = np.clip(dd10.astype(np.float64) / d10, -3.2, 0.5).astype(np.float32)
    return r5z, r10z, r20z, dd5z, dd10z


def _fit_v21_ridge(
    Xs: np.ndarray,
    r5z: np.ndarray, r10z: np.ndarray, r20z: np.ndarray,
    dd5z: np.ndarray, dd10z: np.ndarray,
    sample_w: np.ndarray,
    prof: dict[str, Any],
    l2_alpha: float = 180.0,
) -> tuple[np.ndarray, float, np.ndarray, float]:
    r5a = np.where(r5z < 0.0, 1.45 * r5z, r5z)
    r10a = np.where(r10z < 0.0, 1.35 * r10z, r10z)
    r20a = np.where(r20z < 0.0, 1.25 * r20z, r20z)

    y_buy = (
        prof["w_r5"] * r5a + prof["w_r10"] * r10a + prof["w_r20"] * r20a + 0.15 * dd5z
    ).astype(np.float64)
    y_buy -= np.average(y_buy, weights=sample_w)

    # Sell only when multi-horizon forward drift (especially 10d & 20d) turns negative
    y_sell = -(
        0.25 * r5z + 0.35 * r10z + 0.40 * r20z + 0.15 * dd10z
    ).astype(np.float64)
    y_sell -= np.average(y_sell, weights=sample_w)

    w = sample_w.astype(np.float64)
    Xd = Xs.astype(np.float64)
    Xw = Xd * w[:, None]
    d = Xs.shape[1]
    A = Xw.T @ Xd + float(l2_alpha) * np.eye(d, dtype=np.float64)

    cb = np.linalg.solve(A, Xw.T @ y_buy)
    cb = (cb / max(float(np.std(Xd @ cb)), 1e-6)).astype(np.float32)
    bb = float(-np.mean(Xd @ cb))

    cs = np.linalg.solve(A, Xw.T @ y_sell)
    cs = (cs / max(float(np.std(Xd @ cs)), 1e-6)).astype(np.float32)
    bs = float(-np.mean(Xd @ cs))
    return cb, bb, cs, bs


def _fit_v21_mlp_gpu(
    Xs_tr: np.ndarray,
    dates_tr: np.ndarray,
    slugs_tr: np.ndarray,
    ret1_tr: np.ndarray,
    ret5_tr: np.ndarray,
    ret10_tr: np.ndarray,
    ret20_tr: np.ndarray,
    r5z: np.ndarray, r10z: np.ndarray, r20z: np.ndarray,
    dd5z: np.ndarray, dd10z: np.ndarray,
    sample_w: np.ndarray,
    prof: dict[str, Any],
    *,
    n_seeds: int = 5,
    hidden1: int = 24,
    hidden2: int = 12,
    epochs: int = 100,
    lr: float = 2.2e-3,
    weight_decay: float = 3.5e-2,
    dropout: float = 0.28,
    device_str: str = "auto",
) -> list[dict[str, np.ndarray]]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str
    )
    n_tr, d_in = Xs_tr.shape
    X_t = torch.tensor(np.clip(Xs_tr, -4.0, 4.0), dtype=torch.float32, device=device)

    # Targets for the 4 portable output heads:
    #   head 0: primary swing net-EV (blended by sector horizon weights)
    #   head 1: medium-horizon 10d/20d net-EV
    #   head 2: drawdown-adjusted utility
    #   head 3: trend-aware sell/exit urgency (heavily penalized if selling during 20d uptrend)
    t0_np = prof["w_r5"] * r5z + prof["w_r10"] * r10z + prof["w_r20"] * r20z
    t1_np = 0.55 * r10z + 0.45 * r20z
    t2_np = 0.60 * r5z + 0.40 * dd5z
    t3_np = -(0.25 * r5z + 0.35 * r10z + 0.40 * r20z + 0.15 * dd10z)

    t0_t = torch.tensor(t0_np, dtype=torch.float32, device=device)
    t1_t = torch.tensor(t1_np, dtype=torch.float32, device=device)
    t2_t = torch.tensor(t2_np, dtype=torch.float32, device=device)
    t3_t = torch.tensor(t3_np, dtype=torch.float32, device=device)
    r20z_t = torch.tensor(r20z, dtype=torch.float32, device=device)

    net5_t = torch.tensor(np.clip(ret5_tr - FEE_RT, -0.25, 0.25), dtype=torch.float32, device=device)
    ret1_t = torch.tensor(np.clip(ret1_tr, -0.12, 0.12), dtype=torch.float32, device=device)
    sw_t = torch.tensor(sample_w, dtype=torch.float32, device=device)

    # Ranking target by sector horizon
    rh = prof["rank_horizon"]
    rank_ret_np = ret5_tr if rh == 5 else (ret10_tr if rh == 10 else ret20_tr)
    rank_net_t = torch.tensor(rank_ret_np - FEE_RT, dtype=torch.float32, device=device)
    rank_thr = float(prof["rank_thr"])
    pos_idx_all = torch.where(rank_net_t > rank_thr)[0]
    neg_idx_all = torch.where(rank_net_t < -rank_thr)[0]

    # Chronological per-stock sequences for Joint Buy-to-Sell PnL Loss
    stock_seqs: list[torch.Tensor] = []
    stock_weights: list[float] = []
    for sl in np.unique(slugs_tr):
        idxs = np.where(slugs_tr == sl)[0]
        if len(idxs) < 40:
            continue
        order = np.argsort(dates_tr[idxs])
        idxs_sorted = idxs[order]
        stock_seqs.append(torch.tensor(idxs_sorted, dtype=torch.long, device=device))
        stock_weights.append(float(np.mean(sample_w[idxs_sorted])))
    sw_seq_sum = max(sum(stock_weights), 1e-6)

    class CompactEVMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(d_in, hidden1)
            self.drop1 = nn.Dropout(dropout)
            self.fc2 = nn.Linear(hidden1, hidden2)
            self.drop2 = nn.Dropout(dropout * 0.7)
            self.fc3 = nn.Linear(hidden2, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.fc1(x))
            h = self.drop1(h)
            h = F.silu(self.fc2(h))
            h = self.drop2(h)
            return self.fc3(h)

    nets_out: list[dict[str, np.ndarray]] = []
    for seed_idx in range(n_seeds):
        seed = 20261224 + seed_idx * 173
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        model = CompactEVMLP().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr * 1.4, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

        model.train()
        for ep in range(epochs):
            xb = X_t + (0.06 * torch.randn_like(X_t) if ep < int(epochs * 0.85) else 0.0)
            out = model(xb)

            # 1) Asymmetric Multi-Horizon EV Huber Loss
            e0 = F.smooth_l1_loss(out[:, 0], t0_t, reduction="none", beta=0.75)
            w0 = torch.where((t0_t < 0.0) & (out[:, 0] > 0.0), 2.3, 1.0)
            e1 = F.smooth_l1_loss(out[:, 1], t1_t, reduction="none", beta=0.75)
            w1 = torch.where((t1_t < 0.0) & (out[:, 1] > 0.0), 1.9, 1.0)
            e2 = F.smooth_l1_loss(out[:, 2], t2_t, reduction="none", beta=0.75)
            e3 = F.smooth_l1_loss(out[:, 3], t3_t, reduction="none", beta=0.75)
            # Strongly penalize false sell during 20-day rallies!
            w3 = torch.where((r20z_t > 0.15) & (out[:, 3] > 0.0), 2.2, 1.0)

            loss_reg = (
                (e0 * w0 * sw_t).mean()
                + 0.65 * (e1 * w1 * sw_t).mean()
                + 0.45 * (e2 * sw_t).mean()
                + 0.65 * (e3 * w3 * sw_t).mean()
            )

            buy_sc = 0.55 * out[:, 0] + 0.30 * out[:, 1] + 0.15 * out[:, 2]
            sell_sc = out[:, 3]
            b_norm = (buy_sc - buy_sc.mean()) / buy_sc.std().clamp_min(0.25)
            s_norm = (sell_sc - sell_sc.mean()) / sell_sc.std().clamp_min(0.25)

            # 2) Hard-Negative Return Ranking Loss (ranks true net winners above true net losers)
            loss_rank = torch.tensor(0.0, device=device)
            if prof["w_rank"] > 0 and pos_idx_all.numel() >= 16 and neg_idx_all.numel() >= 16:
                p_sub = pos_idx_all[torch.randperm(pos_idx_all.numel(), device=device)[:256]]
                n_sub = neg_idx_all[torch.randperm(neg_idx_all.numel(), device=device)[:256]]
                p_sc = b_norm[p_sub]
                n_sc = b_norm[n_sub]
                k_hard = min(96, max(16, n_sc.numel() // 2))
                hard_neg = torch.topk(n_sc, k_hard).values
                diff = p_sc.unsqueeze(1) - hard_neg.unsqueeze(0)
                loss_rank = F.softplus(0.40 - diff).mean()

            # 3) Differentiable 5-Day Swing Net-EV / Downside Risk Loss
            g_entry = torch.sigmoid(2.2 * (b_norm - 0.85))
            gw = g_entry * sw_t
            gw_sum = gw.sum() + 1.0
            ev_sel = (gw * net5_t).sum() / gw_sum
            down_sel = torch.sqrt((gw * F.relu(-net5_t).pow(2)).sum() / gw_sum + 1e-5)
            loss_swing = -(ev_sel / (down_sel + 0.012)) + 0.25 * (g_entry.mean() - 0.16).pow(2)

            # 4) Differentiable Joint Buy-to-Sell Long-Only PnL Loss (with 0.20% round-trip fee)
            loss_pnl = torch.tensor(0.0, device=device)
            if stock_seqs and prof["w_pnl"] > 0.0:
                net_edge = b_norm - s_norm
                pnl_acc = torch.tensor(0.0, device=device)
                t_pen = float(prof["turn_pen"])
                for seq_idx, seq_w in zip(stock_seqs, stock_weights):
                    edge_s = net_edge[seq_idx]
                    r1_s = ret1_t[seq_idx]
                    pos_s = torch.sigmoid(2.2 * edge_s)
                    turn_s = torch.abs(pos_s[1:] - pos_s[:-1])
                    strat_r = pos_s[:-1] * r1_s[:-1] - FEE_ONE_WAY * turn_s
                    pos_cent = pos_s[:-1] - pos_s[:-1].mean().detach()
                    alpha_r = pos_cent * r1_s[:-1] - FEE_ONE_WAY * turn_s
                    sh_tot = strat_r.mean() / (strat_r.std() + 1e-4)
                    sh_alp = alpha_r.mean() / (alpha_r.std() + 1e-4)
                    seq_obj = -(0.55 * sh_tot + 0.45 * sh_alp) + t_pen * turn_s.mean()
                    pnl_acc = pnl_acc + (seq_w / sw_seq_sum) * seq_obj
                loss_pnl = pnl_acc

            loss = (
                loss_reg
                + prof["w_rank"] * loss_rank
                + prof["w_swing"] * loss_swing
                + prof["w_pnl"] * loss_pnl
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            tr_out = model(X_t).cpu().numpy()
        tr_buy = 0.55 * tr_out[:, 0] + 0.30 * tr_out[:, 1] + 0.15 * tr_out[:, 2]
        tr_sell = tr_out[:, 3]
        buy_mu, buy_sd = float(np.mean(tr_buy)), max(float(np.std(tr_buy)), 1e-5)
        sell_mu, sell_sd = float(np.mean(tr_sell)), max(float(np.std(tr_sell)), 1e-5)

        sd_dict = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
        nets_out.append({
            "W1": sd_dict["fc1.weight"].T, "b1": sd_dict["fc1.bias"],
            "W2": sd_dict["fc2.weight"].T, "b2": sd_dict["fc2.bias"],
            "W3": sd_dict["fc3.weight"].T, "b3": sd_dict["fc3.bias"],
            "buy_mu": np.float32(buy_mu), "buy_sd": np.float32(buy_sd),
            "sell_mu": np.float32(sell_mu), "sell_sd": np.float32(sell_sd),
        })
    return nets_out


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _eval_mlp_bag(
    Xs: np.ndarray, nets: list[dict[str, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    Xc = np.clip(Xs, -4.0, 4.0)
    b_preds, s_preds = [], []
    for net in nets:
        h1 = _silu(Xc @ net["W1"] + net["b1"])
        h2 = _silu(h1 @ net["W2"] + net["b2"])
        out = h2 @ net["W3"] + net["b3"]
        b_raw = 0.55 * out[:, 0] + 0.30 * out[:, 1] + 0.15 * out[:, 2]
        s_raw = out[:, 3]
        b_preds.append((b_raw - float(net["buy_mu"])) / float(net["buy_sd"]))
        s_preds.append((s_raw - float(net["sell_mu"])) / float(net["sell_sd"]))
    B = np.stack(b_preds, axis=0)
    S = np.stack(s_preds, axis=0)
    return np.mean(B, axis=0), np.std(B, axis=0), np.mean(S, axis=0), np.std(S, axis=0)


# ------------------------------------------------------------------
# 3. Money-First Evaluator & 3-Way Champion Arena (v1 vs v2.0 vs v2.1)
# ------------------------------------------------------------------

def _eval_stock_money(
    dates_s: np.ndarray, closes_s: np.ndarray, ret5_s: np.ndarray,
    buy_flags: np.ndarray, sell_flags: np.ndarray, oos_mask: np.ndarray,
) -> dict[str, Any]:
    idx_oos = np.where(oos_mask)[0]
    if len(idx_oos) < 5:
        return {"n_obs": int(len(idx_oos)), "swing": None, "b2s": None, "bh": None}

    swing_nets: list[float] = []
    last_i = -999
    for idx in idx_oos:
        if buy_flags[idx] == 1 and (idx - last_i) >= HORIZON:
            r5 = float(ret5_s[idx])
            if math.isfinite(r5):
                swing_nets.append(r5 - FEE_RT)
                last_i = int(idx)

    r5_all = ret5_s[idx_oos]
    r5_all = r5_all[np.isfinite(r5_all)]
    rand_net = float(np.mean(r5_all) - FEE_RT) if len(r5_all) else 0.0

    d0, d1 = str(dates_s[idx_oos[0]]), str(dates_s[idx_oos[-1]])
    yr_span = max(0.25, (datetime.fromisoformat(d1) - datetime.fromisoformat(d0)).days / 365.25)
    bh_mult = float(closes_s[idx_oos[-1]] / closes_s[idx_oos[0]]) if closes_s[idx_oos[0]] > 0 else 1.0
    bh_cagr = (bh_mult ** (1.0 / yr_span) - 1.0) * 100.0 if bh_mult > 0 else -100.0

    n_sw = len(swing_nets)
    if n_sw > 0:
        arr = np.array(swing_nets, dtype=np.float64)
        ev_pct = float(np.mean(arr) * 100.0)
        alpha_pct = float((np.mean(arr) - rand_net) * 100.0)
        sd_sw = float(np.std(arr, ddof=1)) if n_sw > 1 else 0.0
        tr = float((np.mean(arr) - rand_net) / (sd_sw / math.sqrt(n_sw))) if sd_sw > 1e-9 else 0.0
        sum_w = float(np.sum(arr[arr > 0.0]))
        sum_l = float(-np.sum(arr[arr <= 0.0]))
        pf = (sum_w / sum_l) if sum_l > 1e-9 else (9.99 if sum_w > 0 else 0.0)
        eq = 1.0
        for r in arr:
            eq *= max(0.05, 1.0 + float(r))
        sw_end_wan = 10.0 * eq
        sw_cagr = (eq ** (1.0 / yr_span) - 1.0) * 100.0 if eq > 0 else -100.0
        c5_wr = float(np.mean(arr > 0.0) * 100.0)
    else:
        ev_pct, alpha_pct, tr, pf, sw_end_wan, sw_cagr, c5_wr = 0.0, -rand_net * 100.0, 0.0, 0.0, 10.0, 0.0, 0.0

    # Long-Only Joint Buy-to-Sell
    in_pos = False
    entry_px = 0.0
    b2s_eq = 1.0
    b2s_trades: list[float] = []
    daily_eq = [1.0]
    hold_days = 0
    prev_c = float(closes_s[idx_oos[0]])

    for idx in idx_oos:
        cur_c = float(closes_s[idx])
        if in_pos and prev_c > 0 and cur_c > 0:
            daily_eq.append(daily_eq[-1] * (cur_c / prev_c))
            hold_days += 1
        else:
            daily_eq.append(daily_eq[-1])
        if not in_pos and buy_flags[idx] == 1 and cur_c > 0:
            in_pos = True
            entry_px = cur_c
            daily_eq[-1] *= (1.0 - FEE_ONE_WAY)
        elif in_pos and sell_flags[idx] == 1 and cur_c > 0:
            net_tr = (cur_c / entry_px) * (1.0 - FEE_RT) - 1.0
            b2s_trades.append(net_tr)
            b2s_eq *= max(0.05, 1.0 + net_tr)
            daily_eq[-1] *= (1.0 - FEE_ONE_WAY)
            in_pos = False
            entry_px = 0.0
        prev_c = cur_c

    if in_pos and entry_px > 0 and prev_c > 0:
        net_tr = (prev_c / entry_px) * (1.0 - FEE_RT) - 1.0
        b2s_trades.append(net_tr)
        b2s_eq *= max(0.05, 1.0 + net_tr)
        daily_eq[-1] *= (1.0 - FEE_ONE_WAY)

    eq_arr = np.array(daily_eq, dtype=np.float64)
    peaks = np.maximum.accumulate(eq_arr)
    mdd_pct = float(np.min(eq_arr / np.maximum(peaks, 1e-9) - 1.0) * 100.0)
    dr = eq_arr[1:] / np.maximum(eq_arr[:-1], 1e-9) - 1.0
    b2s_sharpe = float((np.mean(dr) / np.std(dr)) * math.sqrt(252.0)) if np.std(dr) > 1e-9 else 0.0
    b2s_end_wan = 10.0 * b2s_eq
    b2s_cagr = (b2s_eq ** (1.0 / yr_span) - 1.0) * 100.0 if b2s_eq > 0 else -100.0
    b2s_wr = float(np.mean(np.array(b2s_trades) > 0.0) * 100.0) if b2s_trades else 0.0

    return {
        "n_obs": int(len(idx_oos)),
        "yr_span": round(yr_span, 2),
        "bh": {"end_wan": round(10.0 * bh_mult, 2), "cagr_pct": round(bh_cagr, 2)},
        "swing": {
            "trades": n_sw, "ev_pct": round(ev_pct, 3), "rand_ev_pct": round(rand_net * 100.0, 3),
            "alpha_pct": round(alpha_pct, 3), "t_vs_rand": round(tr, 2),
            "c5_wr_pct": round(c5_wr, 1), "pf": round(min(pf, 9.99), 2),
            "end_wan": round(sw_end_wan, 2), "cagr_pct": round(sw_cagr, 2),
            "raw_nets": swing_nets,
        },
        "b2s": {
            "trades": len(b2s_trades), "win_rate_pct": round(b2s_wr, 1),
            "end_wan": round(b2s_end_wan, 2), "cagr_pct": round(b2s_cagr, 2),
            "excess_vs_bh_cagr": round(b2s_cagr - bh_cagr, 2),
            "sharpe": round(b2s_sharpe, 2), "mdd_pct": round(mdd_pct, 1),
            "hold_ratio_pct": round(100.0 * hold_days / max(1, len(idx_oos)), 1),
        },
    }


def _eval_scores_money(
    b_scores: np.ndarray, s_scores: np.ndarray,
    dates: np.ndarray, slugs: np.ndarray, is_target: np.ndarray,
    closes: np.ndarray, ret5: np.ndarray,
    *, buy_q: float, sell_q: float, min_hist: int = 30,
) -> dict[str, Any]:
    n = len(b_scores)
    buy_flag = np.zeros(n, dtype=np.int8)
    sell_flag = np.zeros(n, dtype=np.int8)

    per_stock: dict[str, Any] = {}
    pooled_sw, pooled_rand, b2s_cagrs, b2s_sh, b2s_ex, bh_cagrs, sw_cagrs = (
        [], [], [], [], [], [], []
    )

    for sl in sorted(set(slugs[(is_target == 1) & np.isfinite(b_scores)].tolist())):
        idxs = np.where(slugs == sl)[0]
        idxs = idxs[np.argsort(dates[idxs])]
        b_hist, s_hist = [], []
        for idx in idxs:
            bv, sv = float(b_scores[idx]), float(s_scores[idx])
            if not (math.isfinite(bv) and math.isfinite(sv)):
                continue
            b_hist.append(bv)
            s_hist.append(sv)
            if len(b_hist) >= min_hist:
                if bv >= float(np.quantile(b_hist, buy_q)):
                    buy_flag[idx] = 1
                elif sv >= float(np.quantile(s_hist, sell_q)):
                    sell_flag[idx] = 1

        oos_m = np.isfinite(b_scores[idxs])
        res = _eval_stock_money(dates[idxs], closes[idxs], ret5[idxs], buy_flag[idxs], sell_flag[idxs], oos_m)
        if res["swing"] is not None:
            pooled_sw.extend(res["swing"]["raw_nets"])
            pooled_rand.extend(ret5[idxs][oos_m & np.isfinite(ret5[idxs])].tolist())
            b2s_cagrs.append(res["b2s"]["cagr_pct"])
            b2s_sh.append(res["b2s"]["sharpe"])
            b2s_ex.append(res["b2s"]["excess_vs_bh_cagr"])
            bh_cagrs.append(res["bh"]["cagr_pct"])
            sw_cagrs.append(res["swing"]["cagr_pct"])
            per_stock[sl] = {**res, "swing": {k: v for k, v in res["swing"].items() if k != "raw_nets"}}

    n_sw = len(pooled_sw)
    rand_ev = (float(np.mean(pooled_rand)) - FEE_RT) if pooled_rand else 0.0
    if n_sw > 0:
        arr = np.array(pooled_sw, dtype=np.float64)
        ev_pct = float(np.mean(arr) * 100.0)
        alpha_pct = float((np.mean(arr) - rand_ev) * 100.0)
        sd_a = float(np.std(arr, ddof=1)) if n_sw > 1 else 0.0
        tr = float((np.mean(arr) - rand_ev) / (sd_a / math.sqrt(n_sw))) if sd_a > 1e-9 else 0.0
        sw_w, sw_l = float(np.sum(arr[arr > 0.0])), float(-np.sum(arr[arr <= 0.0]))
        pf = (sw_w / sw_l) if sw_l > 1e-9 else (9.99 if sw_w > 0 else 0.0)
        c5_wr = float(np.mean(arr > 0.0) * 100.0)
    else:
        ev_pct, alpha_pct, tr, pf, c5_wr = 0.0, -rand_ev * 100.0, 0.0, 0.0, 0.0

    oos_tgt = (is_target == 1) & np.isfinite(b_scores)
    ic_r5 = (
        float(np.corrcoef(b_scores[oos_tgt], ret5[oos_tgt])[0, 1])
        if (np.sum(oos_tgt) > 10 and np.std(b_scores[oos_tgt]) > 1e-8)
        else 0.0
    )

    sw_out = {
        "trades": n_sw, "ev_pct": round(ev_pct, 3), "rand_ev_pct": round(rand_ev * 100.0, 3),
        "alpha_pct": round(alpha_pct, 3), "t_vs_rand": round(tr, 2),
        "c5_wr_pct": round(c5_wr, 1), "pf": round(min(pf, 9.99), 2),
        "mean_stock_cagr_pct": round(float(np.mean(sw_cagrs)), 2) if sw_cagrs else 0.0,
    }
    b2s_out = {
        "mean_cagr_pct": round(float(np.mean(b2s_cagrs)), 2) if b2s_cagrs else 0.0,
        "mean_bh_cagr_pct": round(float(np.mean(bh_cagrs)), 2) if bh_cagrs else 0.0,
        "mean_excess_vs_bh_pct": round(float(np.mean(b2s_ex)), 2) if b2s_ex else 0.0,
        "mean_sharpe": round(float(np.mean(b2s_sh)), 2) if b2s_sh else 0.0,
    }
    # Unified Money Champion Score: rewards BOTH strong 5d swing EV/PF AND high-Sharpe Buy-to-Sell CAGR!
    pf_cap = min(sw_out["pf"], 3.5)
    score = (
        16.0 * sw_out["ev_pct"]
        + 20.0 * sw_out["alpha_pct"]
        + 3.5 * min(max(sw_out["t_vs_rand"], -3.0), 4.0)
        + 6.0 * (pf_cap - 1.0)
        + 16.0 * b2s_out["mean_sharpe"]
        + 0.60 * b2s_out["mean_cagr_pct"]
        + 25.0 * ic_r5
    )
    return {
        "n_obs": int(np.sum(oos_tgt)),
        "buy_q": buy_q,
        "sell_q": sell_q,
        "ic_ret5_close": round(ic_r5, 4),
        "money_score": round(score, 2),
        "swing_pooled": sw_out,
        "b2s_mean": b2s_out,
        "per_stock": per_stock,
    }


def _infer_saved_model_oos(
    arch_obj: dict[str, Any], X_full: np.ndarray, dates: np.ndarray, arch_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(dates)
    b_sc = np.full(n, np.nan, dtype=np.float64)
    s_sc = np.full(n, np.nan, dtype=np.float64)
    X_sub = X_full[:, arch_obj["feature_indices"]]
    folds = arch_obj["folds"]
    alpha = float(arch_obj.get("alpha_linear", 1.0))
    lcb = float(arch_obj.get("lcb_lambda", 0.0))
    min_oos = "2026-01-01" if arch_name == "hk_ai_tech" else "2022-01-01"

    for fk in sorted(k for k in folds.keys() if k != "live"):
        if fk == "2026H2":
            m = (dates >= "2026-07-01") & (dates < "2027-01-01")
        elif fk == "2026" and "2026H2" in folds:
            m = (dates >= "2026-01-01") & (dates < "2026-07-01")
        else:
            yr = int(fk)
            m = (dates >= f"{yr}-01-01") & (dates < f"{yr + 1}-01-01")
        m = m & (dates >= min_oos)
        if not np.any(m):
            continue
        fobj = folds[fk]
        mu = np.array(fobj["scaler_mean"], dtype=np.float64)
        sd = np.array(fobj["scaler_std"], dtype=np.float64)
        Xs = (X_sub[m].astype(np.float64) - mu) / sd
        lin_b = Xs @ np.array(fobj["ridge_buy_w"], dtype=np.float64) + float(fobj["ridge_buy_b"])
        lin_s = Xs @ np.array(fobj["ridge_sell_w"], dtype=np.float64) + float(fobj["ridge_sell_b"])
        nets_raw = fobj.get("mlp_nets") or []
        if nets_raw and alpha < 0.999:
            nets_np = [{
                "W1": np.array(nt["W1"], dtype=np.float64), "b1": np.array(nt["b1"], dtype=np.float64),
                "W2": np.array(nt["W2"], dtype=np.float64), "b2": np.array(nt["b2"], dtype=np.float64),
                "W3": np.array(nt["W3"], dtype=np.float64), "b3": np.array(nt["b3"], dtype=np.float64),
                "buy_mu": float(nt["buy_mu"]), "buy_sd": float(nt["buy_sd"]),
                "sell_mu": float(nt["sell_mu"]), "sell_sd": float(nt["sell_sd"]),
            } for nt in nets_raw]
            mb, mbsd, ms, mssd = _eval_mlp_bag(Xs, nets_np)
            b_sc[m] = alpha * lin_b + (1.0 - alpha) * (mb - lcb * mbsd)
            s_sc[m] = alpha * lin_s + (1.0 - alpha) * (ms - lcb * mssd)
        else:
            b_sc[m] = lin_b
            s_sc[m] = lin_s
    return b_sc, s_sc


# ------------------------------------------------------------------
# 4. Walk-Forward Training + 3-Way Champion Selection per Archetype
# ------------------------------------------------------------------

def train_and_select_champion(
    arch_name: str,
    data: dict[str, np.ndarray],
    arch_meta: dict[str, Any],
    v1_arch: dict[str, Any] | None,
    v20_arch: dict[str, Any] | None,
    *,
    device_str: str = "auto",
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.time()
    prof = ARCHETYPE_LOSS_PROFILE[arch_name]
    X_full = data[f"{arch_name}__X"]
    dates = data[f"{arch_name}__dates"]
    tdates5 = data[f"{arch_name}__tdates5"]
    tdates10 = data[f"{arch_name}__tdates10"]
    tdates20 = data[f"{arch_name}__tdates20"]
    slugs = data[f"{arch_name}__slugs"]
    is_target = data[f"{arch_name}__is_target"]
    closes = data[f"{arch_name}__closes"]
    sig20 = data[f"{arch_name}__sig20"]
    ret1 = data[f"{arch_name}__ret_1d_c"]
    ret5 = data[f"{arch_name}__ret_5d_c"]
    ret10 = data[f"{arch_name}__ret_10d_c"]
    ret20 = data[f"{arch_name}__ret_20d_c"]
    dd5 = data[f"{arch_name}__min_dd_5d_c"]
    dd10 = data[f"{arch_name}__min_dd_10d_c"]

    curated_cols = arch_meta["curated_features"]
    col_indices = [FEATURE_IDX[c] for c in curated_cols]
    X_cur = X_full[:, col_indices]

    r5z, r10z, r20z, dd5z, dd10z = _multi_horizon_targets(ret5, ret10, ret20, dd5, dd10, sig20)
    sw_all = np.where(is_target == 1, 1.30, 1.0).astype(np.float32)

    n = len(dates)
    ridge_l2 = 180.0 if n > 8000 else 150.0
    mlp_wd = 3.5e-2 if n > 8000 else 5.0e-2
    mlp_drop = 0.25 if n > 8000 else 0.34
    mlp_h1, mlp_h2 = (24, 12) if n > 8000 else (16, 8)

    if arch_name == "hk_ai_tech":
        fold_specs = [("2026", "2026-01-01", "2026-07-01"), ("2026H2", "2026-07-01", "2027-01-01")]
    else:
        fold_specs = [(str(yr), f"{yr}-01-01", f"{yr + 1}-01-01") for yr in (2022, 2023, 2024, 2025, 2026)]

    oos_lin_b = np.full(n, np.nan, dtype=np.float64)
    oos_lin_s = np.full(n, np.nan, dtype=np.float64)
    oos_mlp_b = np.full(n, np.nan, dtype=np.float64)
    oos_mlp_b_sd = np.full(n, np.nan, dtype=np.float64)
    oos_mlp_s = np.full(n, np.nan, dtype=np.float64)
    oos_mlp_s_sd = np.full(n, np.nan, dtype=np.float64)

    fold_models_raw: dict[str, dict[str, Any]] = {}
    for fk, val_start, val_end in fold_specs:
        # Strict 20-day Purged & Embargoed split!
        tr_mask = (dates < val_start) & (tdates5 < val_start) & (tdates10 < val_start) & (tdates20 < val_start)
        va_mask = (dates >= val_start) & (dates < val_end)
        if np.sum(tr_mask) < 200 or np.sum(va_mask) == 0:
            continue

        mu, sd = _standardize_fit(X_cur[tr_mask])
        Xs_tr = (X_cur[tr_mask] - mu) / sd
        Xs_va = (X_cur[va_mask] - mu) / sd

        wb, bb, ws, bs = _fit_v21_ridge(
            Xs_tr, r5z[tr_mask], r10z[tr_mask], r20z[tr_mask], dd5z[tr_mask], dd10z[tr_mask],
            sw_all[tr_mask], prof, l2_alpha=ridge_l2,
        )
        oos_lin_b[va_mask] = Xs_va @ wb + bb
        oos_lin_s[va_mask] = Xs_va @ ws + bs

        nets = _fit_v21_mlp_gpu(
            Xs_tr, dates[tr_mask], slugs[tr_mask],
            ret1[tr_mask], ret5[tr_mask], ret10[tr_mask], ret20[tr_mask],
            r5z[tr_mask], r10z[tr_mask], r20z[tr_mask], dd5z[tr_mask], dd10z[tr_mask],
            sw_all[tr_mask], prof,
            n_seeds=5, hidden1=mlp_h1, hidden2=mlp_h2,
            epochs=100, lr=2.2e-3, weight_decay=mlp_wd, dropout=mlp_drop, device_str=device_str,
        )
        mb, mbsd, ms, mssd = _eval_mlp_bag(Xs_va, nets)
        oos_mlp_b[va_mask] = mb
        oos_mlp_b_sd[va_mask] = mbsd
        oos_mlp_s[va_mask] = ms
        oos_mlp_s_sd[va_mask] = mssd

        fold_models_raw[fk] = {
            "train_before": val_start, "mu": mu, "sd": sd,
            "w_b": wb, "b_b": bb, "w_s": ws, "b_s": bs, "nets": nets,
        }
        print(f"  [v21-fold] {arch_name:26s} {fk} done (tr={int(np.sum(tr_mask))}, va={int(np.sum(va_mask))})", flush=True)

    # Arena: compare v1, v2.0, and all v2.1 blends across allowed threshold profiles
    arena: list[dict[str, Any]] = []
    allowed_th = prof["allowed_thresholds"]

    if v1_arch is not None:
        v1_b, v1_s = _infer_saved_model_oos(v1_arch, X_full, dates, arch_name)
        for th_tag, bq, sq in allowed_th:
            ev = _eval_scores_money(v1_b, v1_s, dates, slugs, is_target, closes, ret5, buy_q=bq, sell_q=sq)
            arena.append({"source": "v1", "family": v1_arch["selected_family"], "th_tag": th_tag, "buy_q": bq, "sell_q": sq, "eval": ev})

    if v20_arch is not None:
        v20_b, v20_s = _infer_saved_model_oos(v20_arch, X_full, dates, arch_name)
        for th_tag, bq, sq in allowed_th:
            ev = _eval_scores_money(v20_b, v20_s, dates, slugs, is_target, closes, ret5, buy_q=bq, sell_q=sq)
            arena.append({"source": "v2.0", "family": v20_arch["selected_family"], "th_tag": th_tag, "buy_q": bq, "sell_q": sq, "eval": ev})

    v21_blends = [
        ("v21_ridge", 1.0, 0.0),
        ("v21_hybrid_70_30", 0.70, 0.15),
        ("v21_hybrid_50_50", 0.50, 0.20),
        ("v21_hybrid_30_70", 0.30, 0.25),
        ("v21_mlp_pnl", 0.0, 0.25),
    ]
    for cname, a_lin, lcb in v21_blends:
        b_sc = a_lin * oos_lin_b + (1.0 - a_lin) * (oos_mlp_b - lcb * oos_mlp_b_sd)
        s_sc = a_lin * oos_lin_s + (1.0 - a_lin) * (oos_mlp_s - lcb * oos_mlp_s_sd)
        for th_tag, bq, sq in allowed_th:
            ev = _eval_scores_money(b_sc, s_sc, dates, slugs, is_target, closes, ret5, buy_q=bq, sell_q=sq)
            arena.append({
                "source": "v2.1", "family": cname, "alpha": a_lin, "lcb": lcb,
                "th_tag": th_tag, "buy_q": bq, "sell_q": sq, "eval": ev,
            })

    arena.sort(key=lambda x: x["eval"]["money_score"], reverse=True)
    champ = arena[0]

    # Build final portable champion payload
    if champ["source"] == "v1":
        portable = json.loads(json.dumps(v1_arch))
        portable["loss_version"] = "v1_hit_selected_by_money"
    elif champ["source"] == "v2.0":
        portable = json.loads(json.dumps(v20_arch))
        portable["loss_version"] = "v2.0_ev_pnl_close"
    else:
        sel_alpha, sel_lcb = float(champ["alpha"]), float(champ["lcb"])
        mu_fin, sd_fin = _standardize_fit(X_cur)
        Xs_fin = (X_cur - mu_fin) / sd_fin
        wb_fin, bb_fin, ws_fin, bs_fin = _fit_v21_ridge(
            Xs_fin, r5z, r10z, r20z, dd5z, dd10z, sw_all, prof, l2_alpha=ridge_l2,
        )
        nets_fin = (
            _fit_v21_mlp_gpu(
                Xs_fin, dates, slugs, ret1, ret5, ret10, ret20,
                r5z, r10z, r20z, dd5z, dd10z, sw_all, prof,
                n_seeds=5, hidden1=mlp_h1, hidden2=mlp_h2,
                epochs=100, lr=2.2e-3, weight_decay=mlp_wd, dropout=mlp_drop, device_str=device_str,
            )
            if sel_alpha < 0.999
            else []
        )

        def _rlist(arr: np.ndarray) -> Any:
            return np.round(arr.astype(np.float64), 4).tolist()

        def _pack(mu_f, sd_f, wb_f, bb_f, ws_f, bs_f, nets_f, tb):
            return {
                "train_before": tb,
                "scaler_mean": _rlist(mu_f), "scaler_std": _rlist(sd_f),
                "ridge_buy_w": _rlist(wb_f), "ridge_buy_b": round(float(bb_f), 4),
                "ridge_sell_w": _rlist(ws_f), "ridge_sell_b": round(float(bs_f), 4),
                "mlp_nets": [{
                    "W1": _rlist(nt["W1"]), "b1": _rlist(nt["b1"]),
                    "W2": _rlist(nt["W2"]), "b2": _rlist(nt["b2"]),
                    "W3": _rlist(nt["W3"]), "b3": _rlist(nt["b3"]),
                    "buy_mu": round(float(nt["buy_mu"]), 4), "buy_sd": round(float(nt["buy_sd"]), 4),
                    "sell_mu": round(float(nt["sell_mu"]), 4), "sell_sd": round(float(nt["sell_sd"]), 4),
                } for nt in (nets_f if sel_alpha < 0.999 else [])],
            }

        max_td = max(tdates5.tolist()) if len(tdates5) else "2026-12-21"
        pf_dict = {
            fk: _pack(fm["mu"], fm["sd"], fm["w_b"], fm["b_b"], fm["w_s"], fm["b_s"], fm["nets"], fm["train_before"])
            for fk, fm in fold_models_raw.items()
        }
        pf_dict["live"] = _pack(mu_fin, sd_fin, wb_fin, bb_fin, ws_fin, bs_fin, nets_fin, max_td)

        portable = {
            "archetype": arch_name,
            "label": arch_meta["label"],
            "short_label": arch_meta["short_label"],
            "selected_family": champ["family"],
            "loss_version": f"v2.1_{prof['style']}",
            "alpha_linear": round(sel_alpha, 3),
            "lcb_lambda": round(sel_lcb, 3),
            "live_after": max_td,
            "feature_names": curated_cols,
            "feature_indices": col_indices,
            "folds": pf_dict,
        }

    # Attach optimal per-archetype causal quantile thresholds for Python & JS parity
    portable["hf_buy_q"] = float(champ["buy_q"])
    portable["hf_sell_q"] = float(champ["sell_q"])
    portable["lf_buy_q"] = round(min(0.95, float(champ["buy_q"]) + 0.08), 2)
    portable["lf_sell_q"] = round(min(0.97, float(champ["sell_q"]) + 0.04), 2)
    portable["champion_source"] = champ["source"]
    portable["oos_ev_summary"] = {
        "n_obs": champ["eval"]["n_obs"],
        "ic_ret5_close": champ["eval"]["ic_ret5_close"],
        "money_score": champ["eval"]["money_score"],
        "swing_pooled": champ["eval"]["swing_pooled"],
        "b2s_mean": champ["eval"]["b2s_mean"],
    }

    # Preserve v1_oos_summary compatibility if present in v1_arch
    if v1_arch and "oos_summary" in v1_arch and "oos_summary" not in portable:
        portable["oos_summary"] = v1_arch["oos_summary"]
    if v1_arch and "top_factors" in v1_arch and "top_factors" not in portable:
        portable["top_factors"] = v1_arch["top_factors"]

    # Compact leaderboard for report
    def _slim(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "source": item["source"], "family": item["family"],
            "th_tag": item["th_tag"], "buy_q": item["buy_q"], "sell_q": item["sell_q"],
            "money_score": item["eval"]["money_score"],
            "ic_ret5_close": item["eval"]["ic_ret5_close"],
            "swing_pooled": item["eval"]["swing_pooled"],
            "b2s_mean": item["eval"]["b2s_mean"],
        }

    v1_std = next((x for x in arena if x["source"] == "v1" and x["th_tag"] == "q85_88"), None)
    report = {
        "archetype": arch_name,
        "loss_profile": prof["style"],
        "champion": {**_slim(champ), "per_stock": champ["eval"]["per_stock"]},
        "v1_std_baseline": ({**_slim(v1_std), "per_stock": v1_std["eval"]["per_stock"]} if v1_std else None),
        "top_10_arena": [_slim(x) for x in arena[:10]],
        "elapsed_sec": round(time.time() - t0, 2),
    }

    sw = champ["eval"]["swing_pooled"]
    b2 = champ["eval"]["b2s_mean"]
    v1s = ""
    if v1_std:
        sw1, b21 = v1_std["eval"]["swing_pooled"], v1_std["eval"]["b2s_mean"]
        v1s = f" | v1_std: 5d={sw1['ev_pct']:+.2f}%(PF={sw1['pf']:.2f}) B2S={b21['mean_cagr_pct']:+.1f}%(Sh={b21['mean_sharpe']:+.2f})"
    print(
        f"[CHAMP] {arch_name:26s} | WIN={champ['source']}:{champ['family']:16s}({champ['th_tag']}) | "
        f"5d={sw['ev_pct']:+.2f}%(alp={sw['alpha_pct']:+.2f}%,PF={sw['pf']:.2f}) | "
        f"B2S={b2['mean_cagr_pct']:+.1f}%(Sh={b2['mean_sharpe']:+.2f},BH={b2['mean_bh_cagr_pct']:+.1f}%)"
        f"{v1s} | {report['elapsed_sec']}s",
        flush=True,
    )
    return portable, report


def run_v21_training(
    dataset_path: Path,
    v1_path: Path | None,
    v20_path: Path | None,
    out_model_path: Path,
    out_report_path: Path,
    *,
    device_str: str = "auto",
    only_archetypes: list[str] | None = None,
) -> None:
    import torch

    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[gpu] PyTorch {torch.__version__} | device={dev_name} | cuda={torch.cuda.is_available()}", flush=True)

    npz = np.load(dataset_path, allow_pickle=False)
    meta = json.loads(str(npz["meta_json"]))
    data = {k: npz[k] for k in npz.files if k != "meta_json"}

    v1_doc = json.loads(v1_path.read_text(encoding="utf-8")) if (v1_path and v1_path.is_file()) else None
    v20_doc = json.loads(v20_path.read_text(encoding="utf-8")) if (v20_path and v20_path.is_file()) else None

    target_archs = [a for a in ARCHETYPE_ORDER if not only_archetypes or a in only_archetypes]
    models_out, reports_out = {}, {}
    for arch_name in target_archs:
        v1_a = (v1_doc.get("archetypes") or {}).get(arch_name) if v1_doc else None
        v20_a = (v20_doc.get("archetypes") or {}).get(arch_name) if v20_doc else None
        m_obj, r_obj = train_and_select_champion(
            arch_name, data, meta["archetypes"][arch_name], v1_a, v20_a, device_str=device_str,
        )
        models_out[arch_name] = m_obj
        reports_out[arch_name] = r_obj

    final_model = {
        "version": "sector-archetypes-v2.1-money-champion",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trained_on": dev_name,
        "entry_mode": "close",
        "feature_names": list(FEATURE_NAMES),
        "stock_archetype": meta["stock_archetype"],
        "archetypes": models_out,
    }
    final_report = {
        "version": "sector-archetypes-v2.1-money-champion",
        "trained_at": final_model["trained_at"],
        "trained_on": dev_name,
        "entry_mode": "close",
        "fee_round_trip": FEE_RT,
        "archetypes": reports_out,
    }
    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    out_model_path.write_text(json.dumps(final_model, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    out_report_path.parent.mkdir(parents=True, exist_ok=True)
    out_report_path.write_text(json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] champion model  -> {out_model_path} ({out_model_path.stat().st_size / 1024:.1f} KB)", flush=True)
    print(f"[done] champion report -> {out_report_path} ({out_report_path.stat().st_size / 1024:.1f} KB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="v2.1 Multi-Horizon EV+PnL Champion Arena")
    parser.add_argument("--export-dataset", type=Path, default=None)
    parser.add_argument("--train-dataset", type=Path, default=None)
    parser.add_argument("--v1-model", type=Path, default=None)
    parser.add_argument("--v20-model", type=Path, default=None)
    parser.add_argument("--out-model", type=Path, default=ROOT / "artifacts" / "ml_champion" / "sector_archetypes_v21_champion.json")
    parser.add_argument("--out-report", type=Path, default=ROOT / "artifacts" / "ml_champion" / "sector_archetypes_v21_report.json")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--only", type=str, default="", help="Comma-separated archetype names to train")
    args, _ = parser.parse_known_args()

    only_list = [s.strip() for s in args.only.split(",") if s.strip()] or None
    if args.export_dataset is not None:
        export_v21_dataset(args.export_dataset)
    if args.train_dataset is not None:
        run_v21_training(
            args.train_dataset, args.v1_model, args.v20_model,
            args.out_model, args.out_report, device_str=args.device,
            only_archetypes=only_list,
        )


if __name__ == "__main__":
    main()
