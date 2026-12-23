#!/usr/bin/env python3
"""v2 Expected-Value & Joint Buy-to-Sell Differentiable-PnL Trainer for 17 Single Stocks.

Replaces v1's binary `1~5d` touch-hit classification loss with direct money-oriented objectives:
  1. Entry benchmark switched to market close `Close[T]` (`尾盘买`), matching real execution.
  2. Multi-horizon volatility-adjusted net return targets (`ret_5d_close - 0.20%`, `ret_10d_close - 0.20%`,
     `min_dd_5d_close`) with asymmetric downside penalty (penalizing false-positive losses 2.2x harder).
  3. Differentiable 5-Day Swing Net-EV / Downside-Risk Loss (`L_swing`).
  4. Differentiable Joint Buy-to-Sell Long-Only PnL Loss (`L_joint_pnl`) on per-stock chronological
     sequences: `pos_t = sigmoid(2.5 * (buy_sc_t - sell_sc_t))`, maximizing fee-adjusted net return
     `pos_t * ret_1d_t - 0.001 * |pos_t - pos_{t-1}|` + active timing alpha over passive exposure.
  5. Purged & Embargoed Expanding Walk-Forward CV (2022..2026) with strict 10-day embargo
     (`target_date_10d < val_start`), zero future leakage.
  6. OOS model selection strictly by Real Money (5d Net EV + Alpha vs Random + Joint Buy-to-Sell
     CAGR/Sharpe + Profit Factor), NEVER by `1~5d` touch-hit rate.
  7. Exports the EXACT same portable JSON schema (`ridge_buy_w`, `ridge_sell_w`, `mlp_nets`)
     for 1:1 parity in Python (`stock_signals.py`) and Cloudflare Worker JS (`deploy/stock_signals.mjs`),
     plus side-by-side head-to-head comparison against v1 (`sector_archetypes.json`).

Usage:
  1. Export Close-entry dataset locally:
       PYTHONPATH=src python3 scripts/train_sector_archetypes_ev.py \
         --export-dataset artifacts/ml_champion/sector_dataset_ev.npz
  2. Train & audit on Google Colab GPU (L4/A100):
       python3 scripts/train_sector_archetypes_ev.py \
         --train-dataset sector_dataset_ev.npz \
         --v1-model sector_archetypes.json \
         --out-model sector_archetypes_v2_ev.json \
         --out-report sector_archetypes_v2_ev_report.json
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

FEE_RT = 0.0020          # 0.20% round-trip transaction cost (0.10% each side)
FEE_ONE_WAY = 0.0010     # 0.10% one-way cost
HORIZON = 5

FEATURE_NAMES: tuple[str, ...] = (
    "us_comp",
    "tnx_d5_z",
    "tnx_d20_z",
    "dxy_r20_z",
    "hyg_tlt_r20_z",
    "tlt_r20_z",
    "uso_r20_z",
    "cny_r20_z",
    "qqq_spy_r20_z",
    "us_lead_r3_z",
    "us_lead_r20_z",
    "us_short_z20",
    "bench_r5_z",
    "bench_r20_z",
    "div_vs_semi_r5_z",
    "div_vs_semi_r20_z",
    "broad_r5_z",
    "broad_r20_z",
    "broad_vol20_z",
    "huijin_z20",
    "peer_r5_z",
    "peer_lag_5d_z",
    "alpha_sec_20d_z",
    "self_s5",
    "self_s20",
    "self_r60_z",
    "rsi_centered",
    "vol_z20",
    "clv_wick",
    "vwap5_z",
    "tom_flag",
    "div_r20_z",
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
)


# ------------------------------------------------------------------
# 1. Local Dataset Export (exact 32-D pre-open features + Close[T] targets)
# ------------------------------------------------------------------

def export_ev_dataset(out_path: Path) -> None:
    """Export Close-entry multi-horizon return & sequence dataset from `data/forecast.db`."""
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
                "X", "dates", "tdates5", "tdates10", "slugs", "is_target",
                "closes", "opens", "sig20",
                "ret_1d_c", "ret_5d_c", "ret_10d_c", "min_dd_5d_c", "max_up_5d_c",
                "hit_1_5_c", "hit_1_3_c", "hit_c5_c",
                "ret_5d_o", "hit_1_5_o",
            )
        }

        target_slugs = [s for s, a in STOCK_ARCHETYPE.items() if a == arch_name]
        items: list[tuple[dict[str, Any], bool]] = []
        for slug in target_slugs:
            cfg = STOCK_REGISTRY[slug]
            items.append(
                (
                    {
                        "slug": slug,
                        "symbol": cfg["symbol"],
                        "bench": cfg["bench_symbol"],
                        "broad": cfg["broad_symbol"],
                        "us_lead": cfg["us_lead_symbol"],
                        "peers": tuple(cfg["peers"]),
                        "is_hk": cfg["market_type"] == "hk",
                    },
                    True,
                )
            )
        for ps in am["extra_panel_specs"]:
            items.append(({**ps, "is_hk": bool(ps.get("is_hk", False))}, False))

        stock_counts: dict[str, int] = {}
        for spec, is_tgt in items:
            panel = build_symbol_feature_panel(
                rows_by_sym,
                slug=spec["slug"],
                symbol=spec["symbol"],
                bench_symbol=spec["bench"],
                broad_symbol=spec["broad"],
                us_lead_symbol=spec["us_lead"],
                peers=spec["peers"],
                is_hk=spec["is_hk"],
            )
            if panel["n"] == 0:
                continue

            closed = rows_by_sym.get(spec["symbol"]) or []
            c_dates = [r["date"] for r in closed]
            c_closes = [float(r["close"]) for r in closed]
            c_opens = [float(r["open"]) for r in closed]
            date_to_idx = {d: i for i, d in enumerate(c_dates)}
            n_c = len(c_dates)

            # Strictly T-1 shifted daily return std (sigma20)
            c_prev = [float("nan")] + c_closes[:-1]
            r1_p = _log_ret(c_prev, 1)
            sig20_full = [0.025] * n_c
            for i in range(7, n_c):
                rw = [r1_p[j] for j in range(max(2, i - 19), i + 1) if math.isfinite(r1_p[j])]
                if len(rw) >= 5:
                    sig20_full[i] = max(_std_pop(rw), 0.005)

            p_dates = panel["dates"]
            p_X = panel["X"]
            p_h15_o = panel["hit_1_5"]
            p_rc5_o = panel["ret_c5"]
            min_d = spec.get("min_date")

            keep_rows: list[int] = []
            out_td5: list[str] = []
            out_td10: list[str] = []
            out_cl: list[float] = []
            out_op: list[float] = []
            out_s20: list[float] = []
            out_r1: list[float] = []
            out_r5: list[float] = []
            out_r10: list[float] = []
            out_dd5: list[float] = []
            out_up5: list[float] = []
            out_h15c: list[float] = []
            out_h13c: list[float] = []
            out_hc5c: list[float] = []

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
                    td10 = c_dates[idx + 10]
                else:
                    # Fallback to 5d return if within final 6..9 bars of history
                    r10 = r5
                    td10 = c_dates[idx + 5]

                dd5 = min(win5) / b0 - 1.0
                up5 = max(win5) / b0 - 1.0
                up3 = max(win5[:3]) / b0 - 1.0

                keep_rows.append(k_row)
                out_td5.append(c_dates[idx + 5])
                out_td10.append(td10)
                out_cl.append(b0)
                out_op.append(c_opens[idx])
                out_s20.append(sig20_full[idx])
                out_r1.append(r1)
                out_r5.append(r5)
                out_r10.append(r10)
                out_dd5.append(dd5)
                out_up5.append(up5)
                out_h15c.append(1.0 if up5 > 0.0 else 0.0)
                out_h13c.append(1.0 if up3 > 0.0 else 0.0)
                out_hc5c.append(1.0 if r5 > 0.0 else 0.0)

            cnt = len(keep_rows)
            if cnt == 0:
                continue
            kr = np.array(keep_rows, dtype=np.int64)
            stock_counts[spec["slug"]] = cnt
            buckets["X"].append(p_X[kr])
            buckets["dates"].append(p_dates[kr])
            buckets["tdates5"].append(np.array(out_td5, dtype="U10"))
            buckets["tdates10"].append(np.array(out_td10, dtype="U10"))
            buckets["slugs"].append(np.full(cnt, spec["slug"], dtype="U24"))
            buckets["is_target"].append(np.full(cnt, 1 if is_tgt else 0, dtype=np.int8))
            buckets["closes"].append(np.array(out_cl, dtype=np.float32))
            buckets["opens"].append(np.array(out_op, dtype=np.float32))
            buckets["sig20"].append(np.array(out_s20, dtype=np.float32))
            buckets["ret_1d_c"].append(np.array(out_r1, dtype=np.float32))
            buckets["ret_5d_c"].append(np.array(out_r5, dtype=np.float32))
            buckets["ret_10d_c"].append(np.array(out_r10, dtype=np.float32))
            buckets["min_dd_5d_c"].append(np.array(out_dd5, dtype=np.float32))
            buckets["max_up_5d_c"].append(np.array(out_up5, dtype=np.float32))
            buckets["hit_1_5_c"].append(np.array(out_h15c, dtype=np.float32))
            buckets["hit_1_3_c"].append(np.array(out_h13c, dtype=np.float32))
            buckets["hit_c5_c"].append(np.array(out_hc5c, dtype=np.float32))
            buckets["ret_5d_o"].append(p_rc5_o[kr].astype(np.float32))
            buckets["hit_1_5_o"].append(p_h15_o[kr].astype(np.float32))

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
        print(
            f"[export-ev] {arch_name:28s}: {arrays[f'{arch_name}__X'].shape[0]:6d} rows "
            f"({len(target_slugs)} targets + {len(am['extra_panel_specs'])} peers)",
            flush=True,
        )

    arrays["meta_json"] = np.array(json.dumps(meta, ensure_ascii=False))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    print(f"[export-ev] saved -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)", flush=True)


# ------------------------------------------------------------------
# 2. Pure-NumPy EV Ridge + PyTorch GPU Differentiable Joint-PnL MLP
# ------------------------------------------------------------------

def _standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-5, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32)


def _vol_scaled_targets(
    ret5: np.ndarray,
    ret10: np.ndarray,
    dd5: np.ndarray,
    sig20: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute fee-adjusted volatility-scaled return targets (zero hit-rate flags)."""
    s20 = np.maximum(sig20.astype(np.float64), 0.006)
    d5 = math.sqrt(5.0) * s20
    d10 = math.sqrt(10.0) * s20
    r5_net_z = np.clip((ret5.astype(np.float64) - FEE_RT) / d5, -3.2, 3.2).astype(np.float32)
    r10_net_z = np.clip((ret10.astype(np.float64) - FEE_RT) / d10, -3.2, 3.2).astype(np.float32)
    dd5_z = np.clip(dd5.astype(np.float64) / d5, -3.2, 0.5).astype(np.float32)
    # Gross 5d/10d z-returns for sell target (exit before sustained negative drift)
    r5_gross_z = np.clip(ret5.astype(np.float64) / d5, -3.2, 3.2).astype(np.float32)
    return r5_net_z, r10_net_z, dd5_z, r5_gross_z


def _fit_ev_ridge(
    Xs: np.ndarray,
    r5_net_z: np.ndarray,
    r10_net_z: np.ndarray,
    dd5_z: np.ndarray,
    r5_gross_z: np.ndarray,
    sample_w: np.ndarray,
    l2_alpha: float = 160.0,
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Closed-form weighted Ridge optimizing net EV & sustained-drawdown avoidance."""
    # Asymmetric buy utility: penalize downside losses harder than upside gains
    r5_asym = np.where(r5_net_z < 0.0, 1.45 * r5_net_z, r5_net_z)
    r10_asym = np.where(r10_net_z < 0.0, 1.35 * r10_net_z, r10_net_z)
    y_buy = (0.55 * r5_asym + 0.30 * r10_asym + 0.15 * dd5_z).astype(np.float64)
    y_buy = y_buy - np.average(y_buy, weights=sample_w)

    # Sell urgency: high ONLY when both 5d & 10d forward returns are negative / deep drawdown
    # Penalizes false sells during rallies (`r10_net_z > 0`) by shifting target down strongly
    y_sell = -(0.40 * r5_gross_z + 0.45 * r10_net_z + 0.15 * dd5_z).astype(np.float64)
    y_sell = y_sell - np.average(y_sell, weights=sample_w)

    w = sample_w.astype(np.float64)
    Xd = Xs.astype(np.float64)
    Xw = Xd * w[:, None]
    d = Xs.shape[1]
    A = Xw.T @ Xd + float(l2_alpha) * np.eye(d, dtype=np.float64)

    coef_b = np.linalg.solve(A, Xw.T @ y_buy)
    pb = Xd @ coef_b
    pb_sd = max(float(np.std(pb)), 1e-6)
    coef_b = (coef_b / pb_sd).astype(np.float32)
    bias_b = float(-np.mean(Xd @ coef_b))

    coef_s = np.linalg.solve(A, Xw.T @ y_sell)
    ps = Xd @ coef_s
    ps_sd = max(float(np.std(ps)), 1e-6)
    coef_s = (coef_s / ps_sd).astype(np.float32)
    bias_s = float(-np.mean(Xd @ coef_s))

    return coef_b, bias_b, coef_s, bias_s


def _fit_ev_pnl_mlp_gpu(
    Xs_tr: np.ndarray,
    dates_tr: np.ndarray,
    slugs_tr: np.ndarray,
    ret1_tr: np.ndarray,
    ret5_tr: np.ndarray,
    r5_net_z: np.ndarray,
    r10_net_z: np.ndarray,
    dd5_z: np.ndarray,
    r5_gross_z: np.ndarray,
    sample_w: np.ndarray,
    *,
    n_seeds: int = 5,
    hidden1: int = 24,
    hidden2: int = 12,
    epochs: int = 90,
    lr: float = 2.2e-3,
    weight_decay: float = 3.5e-2,
    dropout: float = 0.28,
    w_swing: float = 0.45,
    w_pnl: float = 0.55,
    device_str: str = "auto",
) -> list[dict[str, np.ndarray]]:
    """Train 5-Seed Bagged Multi-Task EV + Differentiable Joint Buy-to-Sell PnL MLP on GPU.

    Exact same forward graph as v1 (`fc1 -> SiLU -> fc2 -> SiLU -> fc3(4)`):
      out[:, 0] = 5d net EV head
      out[:, 1] = 10d net EV head
      out[:, 2] = drawdown-adjusted 5d EV head
      out[:, 3] = joint Sell/Exit urgency head
      buy_sc  = 0.55 * out[:, 0] + 0.30 * out[:, 1] + 0.15 * out[:, 2]
      sell_sc = out[:, 3]
    Zero binary hit-rate BCE loss!
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str
    )

    n_tr, d_in = Xs_tr.shape
    X_t = torch.tensor(np.clip(Xs_tr, -4.0, 4.0), dtype=torch.float32, device=device)
    r5z_t = torch.tensor(r5_net_z, dtype=torch.float32, device=device)
    r10z_t = torch.tensor(r10_net_z, dtype=torch.float32, device=device)
    util5_t = torch.tensor(r5_net_z + 0.50 * dd5_z, dtype=torch.float32, device=device)
    sell_tgt_t = torch.tensor(-(0.40 * r5_gross_z + 0.45 * r10_net_z + 0.15 * dd5_z), dtype=torch.float32, device=device)
    net5_raw_t = torch.tensor(np.clip(ret5_tr - FEE_RT, -0.25, 0.25), dtype=torch.float32, device=device)
    ret1_raw_t = torch.tensor(np.clip(ret1_tr, -0.12, 0.12), dtype=torch.float32, device=device)
    sw_t = torch.tensor(sample_w, dtype=torch.float32, device=device)

    # Pre-build chronological index arrays per stock for Differentiable Joint Buy-to-Sell PnL loss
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
        seed = 20261223 + seed_idx * 131
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        model = CompactEVMLP().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr * 1.4, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

        model.train()
        for ep in range(epochs):
            # Full-panel pass (fast on GPU: 2k..25k rows fits in 1 single forward pass -> clean exact sequence gradients!)
            xb = X_t
            if ep < int(epochs * 0.85):
                xb = xb + 0.06 * torch.randn_like(xb)
            out = model(xb)

            # 1) Asymmetric Multi-Horizon EV Regression Loss (Huber + 2.2x penalty on false-positive losers)
            err0 = F.smooth_l1_loss(out[:, 0], r5z_t, reduction="none", beta=0.75)
            w0 = torch.where((r5z_t < 0.0) & (out[:, 0] > 0.0), 2.2, 1.0)
            err1 = F.smooth_l1_loss(out[:, 1], r10z_t, reduction="none", beta=0.75)
            w1 = torch.where((r10z_t < 0.0) & (out[:, 1] > 0.0), 1.8, 1.0)
            err2 = F.smooth_l1_loss(out[:, 2], util5_t, reduction="none", beta=0.75)
            # Sell head: penalize false sell during positive 10d trend (`r10z_t > 0` & `out[:,3] > 0`)
            err3 = F.smooth_l1_loss(out[:, 3], sell_tgt_t, reduction="none", beta=0.75)
            w3 = torch.where((r10z_t > 0.0) & (out[:, 3] > 0.0), 1.7, 1.0)

            loss_reg = (
                (err0 * w0 * sw_t).mean()
                + 0.65 * (err1 * w1 * sw_t).mean()
                + 0.45 * (err2 * sw_t).mean()
                + 0.60 * (err3 * w3 * sw_t).mean()
            )

            # 2) Differentiable 5-Day Tail-Close Swing Net-EV / Downside Risk Loss
            buy_sc = 0.55 * out[:, 0] + 0.30 * out[:, 1] + 0.15 * out[:, 2]
            sell_sc = out[:, 3]
            # Normalize buy_sc within panel so soft gate temperature stays well-conditioned
            b_mu = buy_sc.mean()
            b_sd = buy_sc.std().clamp_min(0.25)
            b_norm = (buy_sc - b_mu) / b_sd
            g_entry = torch.sigmoid(2.2 * (b_norm - 0.85))  # focuses smoothly on top ~15-20% tail
            gw = g_entry * sw_t
            gw_sum = gw.sum() + 1.0
            ev_sel = (gw * net5_raw_t).sum() / gw_sum
            down_sel = torch.sqrt((gw * F.relu(-net5_raw_t).pow(2)).sum() / gw_sum + 1e-5)
            # Also reward correlation between buy_sc and raw net5_raw_t
            act_reg = 0.30 * (g_entry.mean() - 0.16).pow(2)
            loss_swing = -(ev_sel / (down_sel + 0.012)) + act_reg

            # 3) Differentiable Joint Buy-to-Sell Long-Only PnL Loss (with 0.20% round-trip fee)
            loss_pnl = torch.tensor(0.0, device=device)
            if stock_seqs and w_pnl > 0.0:
                s_mu = sell_sc.mean()
                s_sd = sell_sc.std().clamp_min(0.25)
                s_norm = (sell_sc - s_mu) / s_sd
                # Combined signal: positive when buy_norm > sell_norm
                net_edge = b_norm - s_norm
                pnl_acc = torch.tensor(0.0, device=device)
                for seq_idx, seq_w in zip(stock_seqs, stock_weights):
                    edge_s = net_edge[seq_idx]
                    r1_s = ret1_raw_t[seq_idx]
                    pos_s = torch.sigmoid(2.2 * edge_s)
                    # Turnover penalty on day-to-day position changes
                    turn_s = torch.abs(pos_s[1:] - pos_s[:-1])
                    strat_r = pos_s[:-1] * r1_s[:-1] - FEE_ONE_WAY * turn_s
                    # Active timing alpha vs constant-exposure benchmark of same mean weight
                    pos_cent = pos_s[:-1] - pos_s[:-1].mean().detach()
                    alpha_r = pos_cent * r1_s[:-1] - FEE_ONE_WAY * turn_s
                    sh_tot = strat_r.mean() / (strat_r.std() + 1e-4)
                    sh_alp = alpha_r.mean() / (alpha_r.std() + 1e-4)
                    # Mild penalty against excessive churn
                    seq_obj = -(0.50 * sh_tot + 0.50 * sh_alp) + 0.10 * turn_s.mean()
                    pnl_acc = pnl_acc + (seq_w / sw_seq_sum) * seq_obj
                loss_pnl = pnl_acc

            loss = loss_reg + w_swing * loss_swing + w_pnl * loss_pnl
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
        nets_out.append(
            {
                "W1": sd_dict["fc1.weight"].T,
                "b1": sd_dict["fc1.bias"],
                "W2": sd_dict["fc2.weight"].T,
                "b2": sd_dict["fc2.bias"],
                "W3": sd_dict["fc3.weight"].T,
                "b3": sd_dict["fc3.bias"],
                "buy_mu": np.float32(buy_mu),
                "buy_sd": np.float32(buy_sd),
                "sell_mu": np.float32(sell_mu),
                "sell_sd": np.float32(sell_sd),
            }
        )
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
# 3. Strict Money-First OOS Evaluator (5d Swing + Joint Buy-to-Sell)
# ------------------------------------------------------------------

def _eval_stock_money_metrics(
    dates_s: np.ndarray,
    closes_s: np.ndarray,
    ret5_s: np.ndarray,
    h15_s: np.ndarray,
    buy_flags: np.ndarray,
    sell_flags: np.ndarray,
    oos_mask: np.ndarray,
) -> dict[str, Any]:
    """Compute exact non-overlapping 5d swing EV AND long-only Buy-to-Sell PnL on OOS mask."""
    idx_oos = np.where(oos_mask)[0]
    if len(idx_oos) < 5:
        return {"n_obs": int(len(idx_oos)), "swing": None, "b2s": None, "bh": None}

    # --- A. Non-overlapping 5-day Tail-Close Swing (`Close[T] -> Close[T+5]`, -0.20% fee) ---
    swing_nets: list[float] = []
    swing_h15: list[float] = []
    last_i = -999
    for idx in idx_oos:
        if buy_flags[idx] == 1 and (idx - last_i) >= HORIZON:
            r5 = float(ret5_s[idx])
            if math.isfinite(r5):
                swing_nets.append(r5 - FEE_RT)
                swing_h15.append(float(h15_s[idx]))
                last_i = int(idx)

    # Random baseline over OOS mask
    r5_all = ret5_s[idx_oos]
    r5_all = r5_all[np.isfinite(r5_all)]
    rand_net_ev = float(np.mean(r5_all) - FEE_RT) if len(r5_all) else 0.0
    base_h15 = float(np.mean(h15_s[idx_oos])) if len(idx_oos) else 0.75

    # Years span in OOS
    d0 = str(dates_s[idx_oos[0]])
    d1 = str(dates_s[idx_oos[-1]])
    yr_span = max(0.25, (datetime.fromisoformat(d1) - datetime.fromisoformat(d0)).days / 365.25)

    # Buy & Hold over exact same OOS span
    bh_mult = float(closes_s[idx_oos[-1]] / closes_s[idx_oos[0]]) if closes_s[idx_oos[0]] > 0 else 1.0
    bh_end_wan = 10.0 * bh_mult
    bh_cagr = (bh_mult ** (1.0 / yr_span) - 1.0) * 100.0 if bh_mult > 0 else -100.0

    # Swing summary
    n_sw = len(swing_nets)
    if n_sw > 0:
        arr = np.array(swing_nets, dtype=np.float64)
        ev_pct = float(np.mean(arr) * 100.0)
        alpha_pct = float((np.mean(arr) - rand_net_ev) * 100.0)
        sd_sw = float(np.std(arr, ddof=1)) if n_sw > 1 else 0.0
        t_vs_0 = float(np.mean(arr) / (sd_sw / math.sqrt(n_sw))) if sd_sw > 1e-9 else 0.0
        t_vs_rand = float((np.mean(arr) - rand_net_ev) / (sd_sw / math.sqrt(n_sw))) if sd_sw > 1e-9 else 0.0
        wins = arr[arr > 0.0]
        losses = arr[arr <= 0.0]
        sum_w = float(np.sum(wins))
        sum_l = float(-np.sum(losses))
        pf = (sum_w / sum_l) if sum_l > 1e-9 else (9.99 if sum_w > 0 else 0.0)
        eq = 1.0
        for r in arr:
            eq *= max(0.05, 1.0 + float(r))
        sw_end_wan = 10.0 * eq
        sw_cagr = (eq ** (1.0 / yr_span) - 1.0) * 100.0 if eq > 0 else -100.0
        sw_c5_wr = float(np.mean(arr > 0.0) * 100.0)
        sw_h15_pct = float(np.mean(swing_h15) * 100.0)
    else:
        ev_pct, alpha_pct, t_vs_0, t_vs_rand, pf = 0.0, -rand_net_ev * 100.0, 0.0, 0.0, 0.0
        sw_end_wan, sw_cagr, sw_c5_wr, sw_h15_pct = 10.0, 0.0, 0.0, 0.0

    # --- B. Long-Only Joint Buy-to-Sell (`买进拿到卖点全清(不做空)`, -0.20% round-trip fee) ---
    in_pos = False
    entry_px = 0.0
    b2s_eq = 1.0
    b2s_trades: list[float] = []
    daily_eq = [1.0]
    hold_days = 0

    prev_c = float(closes_s[idx_oos[0]])
    for idx in idx_oos:
        cur_c = float(closes_s[idx])
        # Mark-to-market daily return if holding from previous day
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

    # Close any open position at last OOS bar for mark-to-market total equity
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
        "bh": {"end_wan": round(bh_end_wan, 2), "cagr_pct": round(bh_cagr, 2)},
        "swing": {
            "trades": n_sw,
            "ev_pct": round(ev_pct, 3),
            "rand_ev_pct": round(rand_net_ev * 100.0, 3),
            "alpha_pct": round(alpha_pct, 3),
            "t_vs_0": round(t_vs_0, 2),
            "t_vs_rand": round(t_vs_rand, 2),
            "c5_wr_pct": round(sw_c5_wr, 1),
            "pf": round(min(pf, 9.99), 2),
            "end_wan": round(sw_end_wan, 2),
            "cagr_pct": round(sw_cagr, 2),
            "h15_pct": round(sw_h15_pct, 1),
            "base_h15_pct": round(base_h15 * 100.0, 1),
            "raw_nets": swing_nets,
        },
        "b2s": {
            "trades": len(b2s_trades),
            "win_rate_pct": round(b2s_wr, 1),
            "end_wan": round(b2s_end_wan, 2),
            "cagr_pct": round(b2s_cagr, 2),
            "excess_vs_bh_cagr": round(b2s_cagr - bh_cagr, 2),
            "sharpe": round(b2s_sharpe, 2),
            "mdd_pct": round(mdd_pct, 1),
            "hold_ratio_pct": round(100.0 * hold_days / max(1, len(idx_oos)), 1),
        },
    }


def _evaluate_archetype_money(
    b_scores: np.ndarray,
    s_scores: np.ndarray,
    dates: np.ndarray,
    slugs: np.ndarray,
    is_target: np.ndarray,
    closes: np.ndarray,
    ret5: np.ndarray,
    h15: np.ndarray,
    *,
    buy_q: float = 0.85,
    sell_q: float = 0.88,
    min_hist: int = 30,
    use_ev_gate: bool = False,
) -> dict[str, Any]:
    """Strictly causal quantile (+ optional causal positive-EV gate) money evaluation on target stocks."""
    n = len(b_scores)
    buy_flag = np.zeros(n, dtype=np.int8)
    sell_flag = np.zeros(n, dtype=np.int8)

    per_stock: dict[str, Any] = {}
    pooled_swing_nets: list[float] = []
    pooled_rand_r5: list[float] = []
    b2s_cagrs: list[float] = []
    b2s_sharpes: list[float] = []
    b2s_excess_bh: list[float] = []
    bh_cagrs: list[float] = []
    sw_cagrs: list[float] = []

    target_slugs = sorted(set(slugs[(is_target == 1) & np.isfinite(b_scores)].tolist()))
    for sl in target_slugs:
        idxs = np.where(slugs == sl)[0]
        order = np.argsort(dates[idxs])
        idxs = idxs[order]

        b_hist: list[float] = []
        s_hist: list[float] = []
        # Strictly resolved past trades (`k <= pos - 5`) for optional causal EV gate
        resolved_b_idx: list[int] = []

        for pos_k, idx in enumerate(idxs):
            bv = float(b_scores[idx])
            sv = float(s_scores[idx])
            if not (math.isfinite(bv) and math.isfinite(sv)):
                continue
            b_hist.append(bv)
            s_hist.append(sv)
            if len(b_hist) >= min_hist:
                th_b = float(np.quantile(b_hist, buy_q))
                th_s = float(np.quantile(s_hist, sell_q))
                ev_ok = True
                if use_ev_gate and len(resolved_b_idx) >= 8:
                    # Check realized net 5d EV of past signals strictly resolved before today
                    past_r = [
                        float(ret5[idxs[pk]]) - FEE_RT
                        for pk in resolved_b_idx
                        if pk + HORIZON <= pos_k and math.isfinite(float(ret5[idxs[pk]]))
                    ]
                    if len(past_r) >= 8 and float(np.mean(past_r)) < -0.002:
                        ev_ok = False
                if bv >= th_b and ev_ok:
                    buy_flag[idx] = 1
                    resolved_b_idx.append(pos_k)
                elif sv >= th_s:
                    sell_flag[idx] = 1

        oos_m = np.isfinite(b_scores[idxs])
        res = _eval_stock_money_metrics(
            dates[idxs], closes[idxs], ret5[idxs], h15[idxs],
            buy_flag[idxs], sell_flag[idxs], oos_m,
        )
        if res["swing"] is not None:
            pooled_swing_nets.extend(res["swing"]["raw_nets"])
            pooled_rand_r5.extend(ret5[idxs][oos_m & np.isfinite(ret5[idxs])].tolist())
            b2s_cagrs.append(res["b2s"]["cagr_pct"])
            b2s_sharpes.append(res["b2s"]["sharpe"])
            b2s_excess_bh.append(res["b2s"]["excess_vs_bh_cagr"])
            bh_cagrs.append(res["bh"]["cagr_pct"])
            sw_cagrs.append(res["swing"]["cagr_pct"])
            # Strip raw_nets before saving into JSON report
            res_clean = {
                **res,
                "swing": {k: v for k, v in res["swing"].items() if k != "raw_nets"},
            }
            per_stock[sl] = res_clean

    # Pooled archetype money summary
    n_sw = len(pooled_swing_nets)
    rand_ev = (float(np.mean(pooled_rand_r5)) - FEE_RT) if pooled_rand_r5 else 0.0
    if n_sw > 0:
        arr = np.array(pooled_swing_nets, dtype=np.float64)
        ev_pct = float(np.mean(arr) * 100.0)
        alpha_pct = float((np.mean(arr) - rand_ev) * 100.0)
        sd_a = float(np.std(arr, ddof=1)) if n_sw > 1 else 0.0
        t0 = float(np.mean(arr) / (sd_a / math.sqrt(n_sw))) if sd_a > 1e-9 else 0.0
        tr = float((np.mean(arr) - rand_ev) / (sd_a / math.sqrt(n_sw))) if sd_a > 1e-9 else 0.0
        sw_sum_w = float(np.sum(arr[arr > 0.0]))
        sw_sum_l = float(-np.sum(arr[arr <= 0.0]))
        pf = (sw_sum_w / sw_sum_l) if sw_sum_l > 1e-9 else (9.99 if sw_sum_w > 0 else 0.0)
        c5_wr = float(np.mean(arr > 0.0) * 100.0)
    else:
        ev_pct, alpha_pct, t0, tr, pf, c5_wr = 0.0, -rand_ev * 100.0, 0.0, 0.0, 0.0, 0.0

    oos_tgt = (is_target == 1) & np.isfinite(b_scores)
    ic_r5 = (
        float(np.corrcoef(b_scores[oos_tgt], ret5[oos_tgt])[0, 1])
        if (np.sum(oos_tgt) > 10 and np.std(b_scores[oos_tgt]) > 1e-8)
        else 0.0
    )

    return {
        "n_obs": int(np.sum(oos_tgt)),
        "ic_ret5_close": round(ic_r5, 4),
        "swing_pooled": {
            "trades": n_sw,
            "ev_pct": round(ev_pct, 3),
            "rand_ev_pct": round(rand_ev * 100.0, 3),
            "alpha_pct": round(alpha_pct, 3),
            "t_vs_0": round(t0, 2),
            "t_vs_rand": round(tr, 2),
            "c5_wr_pct": round(c5_wr, 1),
            "pf": round(min(pf, 9.99), 2),
            "mean_stock_cagr_pct": round(float(np.mean(sw_cagrs)), 2) if sw_cagrs else 0.0,
        },
        "b2s_mean": {
            "mean_cagr_pct": round(float(np.mean(b2s_cagrs)), 2) if b2s_cagrs else 0.0,
            "mean_bh_cagr_pct": round(float(np.mean(bh_cagrs)), 2) if bh_cagrs else 0.0,
            "mean_excess_vs_bh_pct": round(float(np.mean(b2s_excess_bh)), 2) if b2s_excess_bh else 0.0,
            "mean_sharpe": round(float(np.mean(b2s_sharpes)), 2) if b2s_sharpes else 0.0,
        },
        "per_stock": per_stock,
    }


def _eval_v1_model_on_dataset(
    v1_arch_obj: dict[str, Any],
    X_full: np.ndarray,
    dates: np.ndarray,
    slugs: np.ndarray,
    is_target: np.ndarray,
    closes: np.ndarray,
    ret5: np.ndarray,
    h15: np.ndarray,
    arch_name: str,
) -> dict[str, Any]:
    """Evaluate existing v1 `sector_archetypes.json` strictly OOS on the exact same Close-entry rows."""
    n = len(dates)
    b_sc = np.full(n, np.nan, dtype=np.float64)
    s_sc = np.full(n, np.nan, dtype=np.float64)
    idxs_col = v1_arch_obj["feature_indices"]
    X_sub = X_full[:, idxs_col]
    folds = v1_arch_obj["folds"]
    alpha = float(v1_arch_obj.get("alpha_linear", 1.0))
    lcb = float(v1_arch_obj.get("lcb_lambda", 0.0))

    min_oos = "2026-01-01" if arch_name == "hk_ai_tech" else "2022-01-01"

    # Group by fold key for vectorized fast inference
    fold_keys = sorted(k for k in folds.keys() if k != "live")
    for fk in fold_keys:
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
            nets_np = [
                {
                    "W1": np.array(nt["W1"], dtype=np.float64),
                    "b1": np.array(nt["b1"], dtype=np.float64),
                    "W2": np.array(nt["W2"], dtype=np.float64),
                    "b2": np.array(nt["b2"], dtype=np.float64),
                    "W3": np.array(nt["W3"], dtype=np.float64),
                    "b3": np.array(nt["b3"], dtype=np.float64),
                    "buy_mu": float(nt["buy_mu"]),
                    "buy_sd": float(nt["buy_sd"]),
                    "sell_mu": float(nt["sell_mu"]),
                    "sell_sd": float(nt["sell_sd"]),
                }
                for nt in nets_raw
            ]
            mb, mbsd, ms, mssd = _eval_mlp_bag(Xs, nets_np)
            b_sc[m] = alpha * lin_b + (1.0 - alpha) * (mb - lcb * mbsd)
            s_sc[m] = alpha * lin_s + (1.0 - alpha) * (ms - lcb * mssd)
        else:
            b_sc[m] = lin_b
            s_sc[m] = lin_s

    return _evaluate_archetype_money(
        b_sc, s_sc, dates, slugs, is_target, closes, ret5, h15,
        buy_q=0.85, sell_q=0.88, min_hist=30, use_ev_gate=False,
    )


# ------------------------------------------------------------------
# 4. Walk-Forward Training + Money-Driven Selection per Archetype
# ------------------------------------------------------------------

def train_ev_archetype(
    arch_name: str,
    data: dict[str, np.ndarray],
    arch_meta: dict[str, Any],
    v1_arch_obj: dict[str, Any] | None,
    *,
    device_str: str = "auto",
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.time()
    X_full = data[f"{arch_name}__X"]
    dates = data[f"{arch_name}__dates"]
    tdates5 = data[f"{arch_name}__tdates5"]
    tdates10 = data[f"{arch_name}__tdates10"]
    slugs = data[f"{arch_name}__slugs"]
    is_target = data[f"{arch_name}__is_target"]
    closes = data[f"{arch_name}__closes"]
    sig20 = data[f"{arch_name}__sig20"]
    ret1 = data[f"{arch_name}__ret_1d_c"]
    ret5 = data[f"{arch_name}__ret_5d_c"]
    ret10 = data[f"{arch_name}__ret_10d_c"]
    dd5 = data[f"{arch_name}__min_dd_5d_c"]
    h15 = data[f"{arch_name}__hit_1_5_c"]

    curated_cols = arch_meta["curated_features"]
    col_indices = [FEATURE_IDX[c] for c in curated_cols]
    X_cur = X_full[:, col_indices]

    r5_net_z, r10_net_z, dd5_z, r5_gross_z = _vol_scaled_targets(ret5, ret10, dd5, sig20)
    sw_all = np.where(is_target == 1, 1.30, 1.0).astype(np.float32)

    n = len(dates)
    ridge_l2 = 180.0 if n > 8000 else 140.0
    mlp_wd = 3.5e-2 if n > 8000 else 5.0e-2
    mlp_drop = 0.25 if n > 8000 else 0.34
    mlp_h1, mlp_h2 = (24, 12) if n > 8000 else (16, 8)

    if arch_name == "hk_ai_tech":
        fold_specs = [
            ("2026", "2026-01-01", "2026-07-01"),
            ("2026H2", "2026-07-01", "2027-01-01"),
        ]
    else:
        fold_specs = [(str(yr), f"{yr}-01-01", f"{yr + 1}-01-01") for yr in (2022, 2023, 2024, 2025, 2026)]

    oos_lin_b = np.full(n, np.nan, dtype=np.float64)
    oos_lin_s = np.full(n, np.nan, dtype=np.float64)
    oos_mlp_b = np.full(n, np.nan, dtype=np.float64)
    oos_mlp_b_sd = np.full(n, np.nan, dtype=np.float64)
    oos_mlp_s = np.full(n, np.nan, dtype=np.float64)
    oos_mlp_s_sd = np.full(n, np.nan, dtype=np.float64)

    folds_meta: list[dict[str, Any]] = []
    fold_models_raw: dict[str, dict[str, Any]] = {}

    for fold_key, val_start, val_end in fold_specs:
        # Strict 10-day Purged & Embargoed split: ALL 10d labels resolve strictly BEFORE val_start!
        tr_mask = (dates < val_start) & (tdates5 < val_start) & (tdates10 < val_start)
        va_mask = (dates >= val_start) & (dates < val_end)
        if np.sum(tr_mask) < 200 or np.sum(va_mask) == 0:
            continue

        mu, sd = _standardize_fit(X_cur[tr_mask])
        Xs_tr = (X_cur[tr_mask] - mu) / sd
        Xs_va = (X_cur[va_mask] - mu) / sd

        wb, bb, ws, bs = _fit_ev_ridge(
            Xs_tr, r5_net_z[tr_mask], r10_net_z[tr_mask], dd5_z[tr_mask], r5_gross_z[tr_mask],
            sw_all[tr_mask], l2_alpha=ridge_l2,
        )
        oos_lin_b[va_mask] = Xs_va @ wb + bb
        oos_lin_s[va_mask] = Xs_va @ ws + bs

        nets = _fit_ev_pnl_mlp_gpu(
            Xs_tr, dates[tr_mask], slugs[tr_mask],
            ret1[tr_mask], ret5[tr_mask],
            r5_net_z[tr_mask], r10_net_z[tr_mask], dd5_z[tr_mask], r5_gross_z[tr_mask],
            sw_all[tr_mask],
            n_seeds=5, hidden1=mlp_h1, hidden2=mlp_h2,
            epochs=90, lr=2.2e-3, weight_decay=mlp_wd, dropout=mlp_drop,
            w_swing=0.45, w_pnl=0.55, device_str=device_str,
        )
        mb, mbsd, ms, mssd = _eval_mlp_bag(Xs_va, nets)
        oos_mlp_b[va_mask] = mb
        oos_mlp_b_sd[va_mask] = mbsd
        oos_mlp_s[va_mask] = ms
        oos_mlp_s_sd[va_mask] = mssd

        fold_models_raw[fold_key] = {
            "train_before": val_start,
            "mu": mu, "sd": sd,
            "w_b": wb, "b_b": bb, "w_s": ws, "b_s": bs,
            "nets": nets,
        }
        folds_meta.append({
            "fold": fold_key,
            "train_rows": int(np.sum(tr_mask)),
            "val_rows": int(np.sum(va_mask)),
            "val_target_rows": int(np.sum(va_mask & (is_target == 1))),
        })
        print(f"  [ev-fold] {arch_name:26s} {fold_key} done (tr={int(np.sum(tr_mask))}, va={int(np.sum(va_mask))})", flush=True)

    # Evaluate blend candidates strictly on Real-Money OOS metrics (standard q85/q88 AND selective sell q85/q92)
    blend_candidates = [
        ("ev_ridge_only", 1.0, 0.0),
        ("ev_hybrid_70_30", 0.70, 0.15),
        ("ev_hybrid_50_50", 0.50, 0.20),
        ("ev_hybrid_30_70", 0.30, 0.25),
        ("ev_mlp_pnl_only", 0.0, 0.25),
    ]
    eval_table: dict[str, Any] = {}
    best_name = "ev_ridge_only"
    best_obj = -1e9
    best_cfg = (1.0, 0.0)

    for cand_name, a_lin, lcb in blend_candidates:
        b_sc = a_lin * oos_lin_b + (1.0 - a_lin) * (oos_mlp_b - lcb * oos_mlp_b_sd)
        s_sc = a_lin * oos_lin_s + (1.0 - a_lin) * (oos_mlp_s - lcb * oos_mlp_s_sd)
        res = _evaluate_archetype_money(
            b_sc, s_sc, dates, slugs, is_target, closes, ret5, h15,
            buy_q=0.85, sell_q=0.88, min_hist=30, use_ev_gate=False,
        )
        # Also evaluate with higher sell threshold (less churn in uptrends) & causal EV gate
        res_low_churn = _evaluate_archetype_money(
            b_sc, s_sc, dates, slugs, is_target, closes, ret5, h15,
            buy_q=0.85, sell_q=0.93, min_hist=30, use_ev_gate=False,
        )
        res_gated = _evaluate_archetype_money(
            b_sc, s_sc, dates, slugs, is_target, closes, ret5, h15,
            buy_q=0.85, sell_q=0.93, min_hist=30, use_ev_gate=True,
        )
        eval_table[cand_name] = {
            "std_q85_q88": res,
            "low_churn_q85_q93": {
                "swing_pooled": res_low_churn["swing_pooled"],
                "b2s_mean": res_low_churn["b2s_mean"],
                "per_stock": res_low_churn["per_stock"],
            },
            "ev_gated_q85_q93": {
                "swing_pooled": res_gated["swing_pooled"],
                "b2s_mean": res_gated["b2s_mean"],
                "per_stock": res_gated["per_stock"],
            },
        }

        sw = res["swing_pooled"]
        b2s = res["b2s_mean"]
        # Pure Money Selection Objective:
        # 5d Net EV + Alpha vs Random + t-stat + Profit Factor + Joint Buy-to-Sell Sharpe & CAGR
        pf_capped = min(sw["pf"], 3.5)
        obj = (
            18.0 * sw["ev_pct"]
            + 22.0 * sw["alpha_pct"]
            + 4.0 * min(max(sw["t_vs_rand"], -3.0), 4.0)
            + 6.0 * (pf_capped - 1.0)
            + 12.0 * b2s["mean_sharpe"]
            + 0.45 * b2s["mean_cagr_pct"]
            + 30.0 * res["ic_ret5_close"]
        )
        if obj > best_obj:
            best_obj = obj
            best_name = cand_name
            best_cfg = (a_lin, lcb)

    sel_alpha, sel_lcb = best_cfg
    best_oos_std = eval_table[best_name]["std_q85_q88"]
    best_oos_lc = eval_table[best_name]["low_churn_q85_q93"]
    best_oos_gate = eval_table[best_name]["ev_gated_q85_q93"]

    # Evaluate v1 baseline on exact same OOS rows for fair head-to-head comparison
    v1_oos = (
        _eval_v1_model_on_dataset(v1_arch_obj, X_full, dates, slugs, is_target, closes, ret5, h15, arch_name)
        if v1_arch_obj is not None
        else None
    )

    # Refit final production weights on all resolved rows
    mu_fin, sd_fin = _standardize_fit(X_cur)
    Xs_fin = (X_cur - mu_fin) / sd_fin
    wb_fin, bb_fin, ws_fin, bs_fin = _fit_ev_ridge(
        Xs_fin, r5_net_z, r10_net_z, dd5_z, r5_gross_z, sw_all, l2_alpha=ridge_l2,
    )
    nets_fin = (
        _fit_ev_pnl_mlp_gpu(
            Xs_fin, dates, slugs, ret1, ret5,
            r5_net_z, r10_net_z, dd5_z, r5_gross_z, sw_all,
            n_seeds=5, hidden1=mlp_h1, hidden2=mlp_h2,
            epochs=90, lr=2.2e-3, weight_decay=mlp_wd, dropout=mlp_drop,
            w_swing=0.45, w_pnl=0.55, device_str=device_str,
        )
        if sel_alpha < 0.999
        else []
    )

    def _rlist(arr: np.ndarray) -> Any:
        return np.round(arr.astype(np.float64), 4).tolist()

    def _pack_fold(
        mu_f: np.ndarray, sd_f: np.ndarray,
        wb_f: np.ndarray, bb_f: float, ws_f: np.ndarray, bs_f: float,
        nets_f: list[dict[str, np.ndarray]], train_before: str,
    ) -> dict[str, Any]:
        return {
            "train_before": train_before,
            "scaler_mean": _rlist(mu_f),
            "scaler_std": _rlist(sd_f),
            "ridge_buy_w": _rlist(wb_f),
            "ridge_buy_b": round(float(bb_f), 4),
            "ridge_sell_w": _rlist(ws_f),
            "ridge_sell_b": round(float(bs_f), 4),
            "mlp_nets": [
                {
                    "W1": _rlist(nt["W1"]), "b1": _rlist(nt["b1"]),
                    "W2": _rlist(nt["W2"]), "b2": _rlist(nt["b2"]),
                    "W3": _rlist(nt["W3"]), "b3": _rlist(nt["b3"]),
                    "buy_mu": round(float(nt["buy_mu"]), 4),
                    "buy_sd": round(float(nt["buy_sd"]), 4),
                    "sell_mu": round(float(nt["sell_mu"]), 4),
                    "sell_sd": round(float(nt["sell_sd"]), 4),
                }
                for nt in (nets_f if sel_alpha < 0.999 else [])
            ],
        }

    max_td = max(tdates5.tolist()) if len(tdates5) else "2026-12-21"
    packed_folds: dict[str, Any] = {
        fk: _pack_fold(
            fm["mu"], fm["sd"], fm["w_b"], fm["b_b"], fm["w_s"], fm["b_s"],
            fm["nets"], fm["train_before"],
        )
        for fk, fm in fold_models_raw.items()
    }
    packed_folds["live"] = _pack_fold(
        mu_fin, sd_fin, wb_fin, bb_fin, ws_fin, bs_fin, nets_fin, max_td,
    )

    portable_model = {
        "archetype": arch_name,
        "label": arch_meta["label"],
        "short_label": arch_meta["short_label"],
        "selected_family": best_name,
        "loss_version": "v2_ev_joint_pnl_close",
        "alpha_linear": round(sel_alpha, 3),
        "lcb_lambda": round(sel_lcb, 3),
        "live_after": max_td,
        "feature_names": curated_cols,
        "feature_indices": col_indices,
        "folds": packed_folds,
        "oos_ev_summary": {
            "n_obs": best_oos_std["n_obs"],
            "ic_ret5_close": best_oos_std["ic_ret5_close"],
            "swing_pooled": best_oos_std["swing_pooled"],
            "b2s_mean": best_oos_std["b2s_mean"],
        },
    }

    audit_report = {
        "archetype": arch_name,
        "label": arch_meta["label"],
        "total_panel_rows": n,
        "target_slugs": arch_meta["target_slugs"],
        "folds": folds_meta,
        "selected_family": best_name,
        "alpha_linear": sel_alpha,
        "lcb_lambda": sel_lcb,
        "v1_baseline_oos": v1_oos,
        "v2_best_oos_std_q85_q88": best_oos_std,
        "v2_best_oos_low_churn_q85_q93": best_oos_lc,
        "v2_best_oos_ev_gated_q85_q93": best_oos_gate,
        "candidates": {
            k: {
                "std_q85_q88": {
                    "ic_ret5_close": v["std_q85_q88"]["ic_ret5_close"],
                    "swing_pooled": v["std_q85_q88"]["swing_pooled"],
                    "b2s_mean": v["std_q85_q88"]["b2s_mean"],
                },
                "low_churn_q85_q93": {
                    "swing_pooled": v["low_churn_q85_q93"]["swing_pooled"],
                    "b2s_mean": v["low_churn_q85_q93"]["b2s_mean"],
                },
            }
            for k, v in eval_table.items()
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    sw2 = best_oos_std["swing_pooled"]
    b2s2 = best_oos_std["b2s_mean"]
    v1_str = ""
    if v1_oos is not None:
        sw1 = v1_oos["swing_pooled"]
        b2s1 = v1_oos["b2s_mean"]
        v1_str = (
            f" | v1_EV={sw1['ev_pct']:+.2f}%(PF={sw1['pf']:.2f},B2S={b2s1['mean_cagr_pct']:+.1f}%)"
        )
    print(
        f"[v2-ev] {arch_name:26s} | {best_name:16s} | "
        f"v2_EV={sw2['ev_pct']:+.2f}%(alpha={sw2['alpha_pct']:+.2f}%,t={sw2['t_vs_rand']:+.2f},PF={sw2['pf']:.2f}) | "
        f"B2S={b2s2['mean_cagr_pct']:+.1f}%(Sh={b2s2['mean_sharpe']:.2f},BH={b2s2['mean_bh_cagr_pct']:+.1f}%)"
        f"{v1_str} | {audit_report['elapsed_sec']}s",
        flush=True,
    )
    return portable_model, audit_report


def train_ev_from_dataset(
    dataset_path: Path,
    out_model_path: Path,
    out_report_path: Path,
    *,
    v1_model_path: Path | None = None,
    device_str: str = "auto",
) -> None:
    import torch

    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[gpu] PyTorch {torch.__version__} | device={dev_name} | cuda={torch.cuda.is_available()}", flush=True)

    npz = np.load(dataset_path, allow_pickle=False)
    meta = json.loads(str(npz["meta_json"]))
    data = {k: npz[k] for k in npz.files if k != "meta_json"}

    v1_doc = None
    if v1_model_path is not None and v1_model_path.is_file():
        v1_doc = json.loads(v1_model_path.read_text(encoding="utf-8"))
        print(f"[v1] loaded baseline model -> {v1_model_path} ({v1_doc.get('version')})", flush=True)

    models_out: dict[str, Any] = {}
    reports_out: dict[str, Any] = {}
    for arch_name in ARCHETYPE_ORDER:
        v1_arch = (v1_doc.get("archetypes") or {}).get(arch_name) if v1_doc else None
        m_obj, r_obj = train_ev_archetype(
            arch_name, data, meta["archetypes"][arch_name], v1_arch, device_str=device_str,
        )
        models_out[arch_name] = m_obj
        reports_out[arch_name] = r_obj

    final_model_doc = {
        "version": "sector-archetypes-v2.0-ev-pnl-close",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trained_on": dev_name,
        "entry_mode": "close",
        "feature_names": list(FEATURE_NAMES),
        "stock_archetype": meta["stock_archetype"],
        "archetypes": models_out,
    }
    final_report_doc = {
        "version": "sector-archetypes-v2.0-ev-pnl-close",
        "trained_at": final_model_doc["trained_at"],
        "trained_on": dev_name,
        "entry_mode": "close",
        "fee_round_trip": FEE_RT,
        "archetypes": reports_out,
    }

    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    out_model_path.write_text(json.dumps(final_model_doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    out_report_path.parent.mkdir(parents=True, exist_ok=True)
    out_report_path.write_text(json.dumps(final_report_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] v2 model  -> {out_model_path} ({out_model_path.stat().st_size / 1024:.1f} KB)", flush=True)
    print(f"[done] v2 report -> {out_report_path} ({out_report_path.stat().st_size / 1024:.1f} KB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v2 EV + Joint Buy/Sell PnL Sector Models")
    parser.add_argument("--export-dataset", type=Path, default=None)
    parser.add_argument("--train-dataset", type=Path, default=None)
    parser.add_argument("--v1-model", type=Path, default=None)
    parser.add_argument("--out-model", type=Path, default=ROOT / "artifacts" / "ml_champion" / "sector_archetypes_v2_ev.json")
    parser.add_argument("--out-report", type=Path, default=ROOT / "artifacts" / "ml_champion" / "sector_archetypes_v2_ev_report.json")
    parser.add_argument("--device", type=str, default="auto")
    args, _ = parser.parse_known_args()

    if args.export_dataset is not None:
        export_ev_dataset(args.export_dataset)
    if args.train_dataset is not None:
        train_ev_from_dataset(
            args.train_dataset,
            args.out_model,
            args.out_report,
            v1_model_path=args.v1_model,
            device_str=args.device,
        )


if __name__ == "__main__":
    main()
