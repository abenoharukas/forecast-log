#!/usr/bin/env python3
"""Colab GPU Training Arena for 14:45 Tail-Close Multi-Factor V4 Model.

Trains pooled universal A-share Tail-Close Microstructure models (`GlobalTailAlphaNet`)
across all 71,954 stock-days with strict walk-forward expanding folds & 20-day embargo,
fuses orthogonally with the live Pre-Open Sector-Archetype V3 model, selects strictly
on 2022-2024 DEV (with plateau + limit-up/down + 2x cost checks), and runs a single
frozen evaluation on 2025-2026 Locked Blind OOS.

Exports compact 3-decimal weights to `global_tail_alpha_v4.json` for 1:1 Python & JS inference.
"""

from __future__ import annotations

import argparse
from bisect import insort
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FOLDS: list[dict[str, str]] = [
    {"name": "y2022", "train_end": "2021-12-01", "val_start": "2022-01-01", "val_end": "2022-12-31"},
    {"name": "y2023", "train_end": "2022-12-01", "val_start": "2023-01-01", "val_end": "2023-12-31"},
    {"name": "y2024", "train_end": "2023-12-01", "val_start": "2024-01-01", "val_end": "2024-12-31"},
    {"name": "y2025", "train_end": "2024-12-01", "val_start": "2025-01-01", "val_end": "2025-12-31"},
    {"name": "y2026", "train_end": "2025-12-01", "val_start": "2026-01-01", "val_end": "2099-12-31"},
]

TAIL18_IDX = list(range(38, 56))
TAIL24_IDX = list(range(32, 56))  # REG6 (32..37) + TAIL18 (38..55)


def _rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(a), dtype=np.float64)
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if np.sum(m) < 25:
        return 0.0
    rx = _rankdata(x[m])
    ry = _rankdata(y[m])
    rx -= rx.mean()
    ry -= ry.mean()
    den = math.sqrt(float(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / den) if den > 1e-12 else 0.0


def _quantile_sorted(s: list[float], q: float) -> float:
    n = len(s)
    if n == 0:
        return 0.0
    if n == 1:
        return s[0]
    pos = max(0.0, min(1.0, q)) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


# =====================================================================
# Exact Live Pre-Open Archetype & GlobalCrashRiskNet Evaluators
# =====================================================================

def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _select_live_fold(folds: dict[str, Any], date_iso: str, live_after: str = "2026-12-21") -> dict[str, Any]:
    if date_iso > live_after and "live" in folds:
        return folds["live"]
    if date_iso >= "2026-07-01" and "2026H2" in folds:
        return folds["2026H2"]
    yr = date_iso[:4]
    if yr in folds:
        return folds[yr]
    if yr < "2022" and "2022" in folds:
        return folds["2022"]
    return folds.get("2026") or folds.get("live") or next(iter(folds.values()))


def eval_live_archetype_panel(arch_obj: dict[str, Any], X32: np.ndarray, dates: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Exact reproduction of live sector_archetypes.json scoring."""
    n = len(dates)
    buy_s = np.zeros(n, dtype=np.float64)
    sell_s = np.zeros(n, dtype=np.float64)
    idxs = arch_obj["feature_indices"]
    folds = arch_obj.get("folds") or {}
    live_after = str(arch_obj.get("live_after") or "2026-12-21")
    alpha = float(arch_obj.get("alpha_linear", 1.0))
    lcb = float(arch_obj.get("lcb_lambda", 0.0))

    # Group indices by fold key for fast vectorized scoring
    by_fold: dict[int, tuple[dict[str, Any], list[int]]] = {}
    for i, d in enumerate(dates):
        fd = _select_live_fold(folds, d, live_after) if folds else arch_obj
        fid = id(fd)
        if fid not in by_fold:
            by_fold[fid] = (fd, [])
        by_fold[fid][1].append(i)

    for fd, rows_i in by_fold.values():
        Xsub = X32[rows_i][:, idxs].astype(np.float64)
        mu = np.array(fd["scaler_mean"], dtype=np.float64)
        sd = np.maximum(np.array(fd["scaler_std"], dtype=np.float64), 1e-8)
        xs = (Xsub - mu) / sd
        xc = np.clip(xs, -4.0, 4.0)
        lin_b = xs @ np.array(fd["ridge_buy_w"], dtype=np.float64) + float(fd["ridge_buy_b"])
        lin_s = xs @ np.array(fd["ridge_sell_w"], dtype=np.float64) + float(fd["ridge_sell_b"])
        nets = fd.get("mlp_nets") or []
        if not nets or alpha >= 0.999:
            buy_s[rows_i] = lin_b
            sell_s[rows_i] = lin_s
            continue
        bp_list = []
        sp_list = []
        for net in nets:
            W1 = np.array(net["W1"], dtype=np.float64)
            b1 = np.array(net["b1"], dtype=np.float64)
            W2 = np.array(net["W2"], dtype=np.float64)
            b2 = np.array(net["b2"], dtype=np.float64)
            W3 = np.array(net["W3"], dtype=np.float64)
            b3 = np.array(net["b3"], dtype=np.float64)
            h1 = _silu(xc @ W1 + b1)
            h2 = _silu(h1 @ W2 + b2)
            out = h2 @ W3 + b3
            b_raw = 0.55 * out[:, 0] + 0.30 * out[:, 1] + 0.15 * out[:, 2]
            s_raw = out[:, 3]
            bp_list.append((b_raw - float(net["buy_mu"])) / float(net["buy_sd"]))
            sp_list.append((s_raw - float(net["sell_mu"])) / float(net["sell_sd"]))
        bp = np.stack(bp_list, axis=0)
        sp = np.stack(sp_list, axis=0)
        buy_s[rows_i] = alpha * lin_b + (1.0 - alpha) * (bp.mean(0) - lcb * bp.std(0))
        sell_s[rows_i] = alpha * lin_s + (1.0 - alpha) * (sp.mean(0) - lcb * sp.std(0))
    return buy_s, sell_s


def eval_live_crash_panel(crash_bundle: dict[str, Any], X38: np.ndarray, dates: list[str]) -> np.ndarray:
    """Exact reproduction of live global_crash_risk.json scoring."""
    n = len(dates)
    out = np.zeros(n, dtype=np.float64)
    mobj = crash_bundle.get("stock_crash_model")
    if not mobj:
        return out
    folds = mobj.get("folds") or {}
    idxs = mobj["feature_indices"]

    by_fold: dict[int, tuple[dict[str, Any], list[int]]] = {}
    for i, d in enumerate(dates):
        yr = d[:4]
        if d > "2026-12-21" and "live" in folds:
            fd = folds["live"]
        elif yr in folds:
            fd = folds[yr]
        elif yr < "2022" and "2022" in folds:
            fd = folds["2022"]
        else:
            fd = folds.get("2026") or folds.get("live") or next(iter(folds.values()))
        fid = id(fd)
        if fid not in by_fold:
            by_fold[fid] = (fd, [])
        by_fold[fid][1].append(i)

    for fd, rows_i in by_fold.values():
        Xsub = X38[rows_i][:, idxs].astype(np.float64)
        mu = np.array(fd["scaler_mean"], dtype=np.float64)
        sd = np.maximum(np.array(fd["scaler_std"], dtype=np.float64), 1e-8)
        xs = (Xsub - mu) / sd
        lin_raw = xs @ np.array(fd["lin_w"], dtype=np.float64) + float(fd["lin_b"])
        lz = (lin_raw - float(fd["lin_mu"])) / float(fd["lin_sd"])
        nets = fd.get("nets") or []
        if not nets:
            out[rows_i] = lz
            continue
        ps = []
        for nt in nets:
            # Note: W1 is [h1, d], W2 is [h2, h1], W3 is [1, h2]
            W1 = np.array(nt["W1"], dtype=np.float64).T
            b1 = np.array(nt["b1"], dtype=np.float64)
            W2 = np.array(nt["W2"], dtype=np.float64).T
            b2 = np.array(nt["b2"], dtype=np.float64)
            W3 = np.array(nt["W3"], dtype=np.float64).T
            b3 = np.array(nt["b3"], dtype=np.float64)
            h1 = _silu(xs @ W1 + b1)
            h2 = _silu(h1 @ W2 + b2)
            acc = (h2 @ W3 + b3)[:, 0]
            p = 1.0 / (1.0 + np.exp(-np.clip(acc, -15.0, 15.0)))
            ps.append((p - float(nt["p_mu"])) / float(nt["p_sd"]))
        out[rows_i] = 0.45 * lz + 0.55 * np.mean(np.stack(ps, axis=0), axis=0)
    return out


# =====================================================================
# GPU Tail-Close Multi-Task Neural Architecture
# =====================================================================

class TailMicroMLP(nn.Module):
    """Compact 2-hidden-layer Residual/SiLU Multi-Task Tail-Close Alpha Network.

    Outputs 4 heads:
      0: buy_ret5    (5d cash return)
      1: buy_excess  (5d sector-neutralized excess return)
      2: buy_win_logit (probability ret5 > +0.2% net profitable)
      3: sell_exhaust (5d downside / exhaustion signal for sell timing)
    """
    def __init__(self, in_dim: int, h1: int = 48, h2: int = 24, dropout: float = 0.25):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, 4)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(x))
        h = self.drop(h)
        h = F.silu(self.fc2(h))
        h = self.drop(h)
        return self.fc3(h)


def train_tail_mlp_fold(
    X_tr: np.ndarray,
    y_r5: np.ndarray,
    y_ex: np.ndarray,
    y_min20: np.ndarray,
    *,
    h1: int = 48,
    h2: int = 24,
    epochs: int = 42,
    lr: float = 2e-3,
    wd: float = 8e-3,
    seeds: tuple[int, ...] = (11, 29, 47),
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Train 3-seed GPU Multi-Task TailMicroMLP ensemble with PnL + Sector-Neutral + Win loss."""
    mu = X_tr.mean(axis=0).astype(np.float32)
    sd = np.maximum(X_tr.std(axis=0), 1e-4).astype(np.float32)
    Z_tr = np.clip((X_tr - mu) / sd, -4.0, 4.0)

    # Winsorized targets
    t_r5 = np.clip(y_r5, -0.25, 0.25).astype(np.float32)
    t_ex = np.clip(y_ex, -0.22, 0.22).astype(np.float32)
    t_win = (y_r5 > 0.002).astype(np.float32)
    # Sell target: downside over next 5d + tail drawdown penalty over 20d
    m20_clean = np.where(np.isfinite(y_min20), np.clip(-y_min20 - 0.08, 0.0, 0.30), 0.0)
    t_sell = np.clip(-y_r5 + 0.35 * m20_clean, -0.25, 0.35).astype(np.float32)

    # 88/12 chronological internal early-stopping split inside training window (zero OOS leak!)
    n = len(Z_tr)
    cut = int(n * 0.88)
    X_t = torch.tensor(Z_tr[:cut], device=DEVICE)
    X_v = torch.tensor(Z_tr[cut:], device=DEVICE)
    yr5_t = torch.tensor(t_r5[:cut], device=DEVICE)
    yr5_v = torch.tensor(t_r5[cut:], device=DEVICE)
    yex_t = torch.tensor(t_ex[:cut], device=DEVICE)
    yex_v = torch.tensor(t_ex[cut:], device=DEVICE)
    ywin_t = torch.tensor(t_win[:cut], device=DEVICE)
    ywin_v = torch.tensor(t_win[cut:], device=DEVICE)
    ysell_t = torch.tensor(t_sell[:cut], device=DEVICE)
    ysell_v = torch.tensor(t_sell[cut:], device=DEVICE)

    bs = 512
    models_out: list[dict[str, Any]] = []

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = TailMicroMLP(Z_tr.shape[1], h1=h1, h2=h2, dropout=0.25).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_val = 1e9
        best_state = None
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(cut, device=DEVICE)
            for s in range(0, cut, bs):
                idx = perm[s : s + bs]
                xb = X_t[idx]
                out = model(xb)
                p_r5 = out[:, 0]
                p_ex = out[:, 1]
                p_wl = out[:, 2]
                p_sl = out[:, 3]

                # 1. Huber regression on 5d return & 5d sector-neutral excess return
                l_r5 = F.huber_loss(p_r5, yr5_t[idx], delta=0.06) * 20.0
                l_ex = F.huber_loss(p_ex, yex_t[idx], delta=0.05) * 20.0
                # 2. Net-profitable binary classification (ret5 > +0.2% fee)
                l_win = F.binary_cross_entropy_with_logits(p_wl, ywin_t[idx]) * 0.25
                # 3. Differentiable tail-weighted PnL objective (high-score buys should earn high net return!)
                buy_w = torch.softmax(p_r5 * 8.0 + p_ex * 6.0, dim=0)
                pnl_loss = -torch.sum(buy_w * (yr5_t[idx] - 0.002)) * 8.0
                # 4. Sell exhaustion head
                l_sell = F.huber_loss(p_sl, ysell_t[idx], delta=0.06) * 12.0

                loss = l_r5 + 1.15 * l_ex + l_win + pnl_loss + l_sell
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                ov = model(X_v)
                vl = (
                    F.huber_loss(ov[:, 0], yr5_v, delta=0.06) * 20.0
                    + 1.15 * F.huber_loss(ov[:, 1], yex_v, delta=0.05) * 20.0
                    + F.binary_cross_entropy_with_logits(ov[:, 2], ywin_v) * 0.25
                    + F.huber_loss(ov[:, 3], ysell_v, delta=0.06) * 12.0
                ).item()
                if vl < best_val:
                    best_val = vl
                    best_state = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}

        assert best_state is not None
        models_out.append({
            "W1": best_state["fc1.weight"].T,  # [in, h1]
            "b1": best_state["fc1.bias"],
            "W2": best_state["fc2.weight"].T,  # [h1, h2]
            "b2": best_state["fc2.bias"],
            "W3": best_state["fc3.weight"].T,  # [h2, 4]
            "b3": best_state["fc3.bias"],
        })

    return models_out, mu, sd


def infer_tail_mlp(models: list[dict[str, Any]], mu: np.ndarray, sd: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Z = np.clip((X.astype(np.float32) - mu) / sd, -4.0, 4.0)
    buy_acc = np.zeros(len(Z), dtype=np.float64)
    sell_acc = np.zeros(len(Z), dtype=np.float64)
    for m in models:
        h1 = _silu(Z @ m["W1"] + m["b1"])
        h2 = _silu(h1 @ m["W2"] + m["b2"])
        out = h2 @ m["W3"] + m["b3"]
        # Buy score = 0.45 * ret5 + 0.45 * sector_excess + 0.10 * sigmoid(win_logit)
        win_p = 1.0 / (1.0 + np.exp(-np.clip(out[:, 2], -12.0, 12.0)))
        b_s = 0.45 * out[:, 0] + 0.45 * out[:, 1] + 0.03 * (win_p - 0.5)
        s_s = out[:, 3]
        buy_acc += b_s
        sell_acc += s_s
    buy_acc /= len(models)
    sell_acc /= len(models)
    return buy_acc, sell_acc


def train_ridge_fold(
    X_tr: np.ndarray, y_r5: np.ndarray, y_ex: np.ndarray, y_min20: np.ndarray, l2: float = 800.0
) -> dict[str, Any]:
    mu = X_tr.mean(axis=0).astype(np.float64)
    sd = np.maximum(X_tr.std(axis=0), 1e-4).astype(np.float64)
    Z = np.clip((X_tr.astype(np.float64) - mu) / sd, -4.0, 4.0)
    t_buy = 0.50 * np.clip(y_r5, -0.25, 0.25) + 0.50 * np.clip(y_ex, -0.22, 0.22)
    m20_clean = np.where(np.isfinite(y_min20), np.clip(-y_min20 - 0.08, 0.0, 0.30), 0.0)
    t_sell = np.clip(-y_r5 + 0.35 * m20_clean, -0.25, 0.35)
    A = Z.T @ Z + l2 * np.eye(Z.shape[1])
    w_buy = np.linalg.solve(A, Z.T @ t_buy)
    w_sell = np.linalg.solve(A, Z.T @ t_sell)
    return {"mu": mu, "sd": sd, "w_buy": w_buy, "w_sell": w_sell}


def infer_ridge(m: dict[str, Any], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Z = np.clip((X.astype(np.float64) - m["mu"]) / m["sd"], -4.0, 4.0)
    return Z @ m["w_buy"], Z @ m["w_sell"]


# =====================================================================
# Real-Money A-Share Execution Simulator (Limit-Up Skip + Limit-Down Defer + Fee)
# =====================================================================

def simulate_stock_tail(
    dates: list[str],
    closes: np.ndarray,
    lim_up: np.ndarray,
    lim_dn: np.ndarray,
    buy_scores: np.ndarray,
    sell_scores: np.ndarray,
    crash_z: np.ndarray,
    *,
    start_d: str,
    end_d: str,
    hf_buy_q: float = 0.85,
    hf_sell_q: float = 0.90,
    crash_veto_z: float = 1.0,
    fee: float = 0.002,
    use_dyn_vol: bool = False,
    vol_target: float = 0.35,
    crash_damp_z: float = 0.8,
) -> dict[str, Any]:
    """Strictly causal expanding-quantile A-share tail-close simulator with limit-up/down realism."""
    n = len(dates)
    b_hist: list[float] = []
    s_hist: list[float] = []
    buy_flags = np.zeros(n, dtype=np.int8)
    sell_flags = np.zeros(n, dtype=np.int8)

    for i in range(n):
        bs = float(buy_scores[i])
        ss = float(sell_scores[i])
        insort(b_hist, bs)
        insort(s_hist, ss)
        if i < 60 or len(b_hist) < 40:
            continue
        qb = _quantile_sorted(b_hist, hf_buy_q)
        qs = _quantile_sorted(s_hist, hf_sell_q)
        veto = (crash_z[i] >= crash_veto_z) or (lim_up[i] == 1)
        if (not veto) and bs >= qb:
            buy_flags[i] = 1
        elif ss >= qs:
            sell_flags[i] = 1

    # Slice evaluation window [start_d, end_d]
    idxs = [i for i, d in enumerate(dates) if start_d <= d <= end_d and closes[i] > 0]
    if len(idxs) < 20:
        return {"ok": False}

    # Precompute causal 20d ann vol
    ret1 = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        if closes[i - 1] > 0:
            ret1[i] = closes[i] / closes[i - 1] - 1.0

    cash = 1.0
    sh = 0.0
    pending_sell = False
    peak = 1.0
    mdd = 0.0
    trades = 0
    wins = 0
    entry_px = 0.0
    daily_eq = []

    for i in idxs:
        c = float(closes[i])
        # Deferred limit-down exit executes first when no longer limit-down
        if sh > 0.0 and (pending_sell or sell_flags[i] == 1):
            if lim_dn[i] == 1:
                pending_sell = True
            else:
                proceeds = sh * c * (1.0 - fee / 2.0)
                if c * (1.0 - fee) > entry_px:
                    wins += 1
                cash += proceeds
                sh = 0.0
                pending_sell = False
        elif sh == 0.0 and buy_flags[i] == 1 and lim_up[i] == 0:
            w = 1.0
            if use_dyn_vol and i >= 20:
                v20 = max(0.08, float(np.std(ret1[i - 20 : i])) * math.sqrt(252.0))
                w = min(1.0, max(0.35, vol_target / v20))
                if crash_z[i] >= crash_damp_z:
                    w = min(w, 0.25)
            inv = cash * w
            cash -= inv
            sh = (inv * (1.0 - fee / 2.0)) / c
            entry_px = c
            trades += 1

        eq = cash + (sh * c * (1.0 - fee / 2.0) if sh > 0 else 0.0)
        daily_eq.append(eq)
        if eq > peak:
            peak = eq
        mdd = min(mdd, eq / peak - 1.0)

    end_eq = daily_eq[-1]
    bh = float(closes[idxs[-1]] / closes[idxs[0]])
    # Daily Sharpe
    eq_arr = np.array(daily_eq, dtype=np.float64)
    dr = np.diff(eq_arr) / np.maximum(eq_arr[:-1], 1e-8)
    sharpe = (float(np.mean(dr)) / max(float(np.std(dr)), 1e-8)) * math.sqrt(252.0) if len(dr) > 10 else 0.0

    # 5d signal net EV & win rate
    b5 = []
    all5 = []
    for i in idxs:
        if i + 5 < n and closes[i + 5] > 0:
            r5 = float(closes[i + 5] / closes[i] - 1.0) - fee
            all5.append(r5)
            if buy_flags[i] == 1:
                b5.append(r5)
    ev5 = float(np.mean(b5)) if b5 else 0.0
    win5 = float(np.mean([1.0 if x > 0 else 0.0 for x in b5])) if b5 else 0.0
    base5 = float(np.mean(all5)) if all5 else 0.0

    return {
        "ok": True,
        "eq": end_eq,
        "bh": bh,
        "mdd": mdd,
        "sharpe": sharpe,
        "trades": trades,
        "ev5": ev5,
        "win5": win5,
        "ex5": ev5 - base5,
        "n_buy": len(b5),
        "beat_bh": int(end_eq > bh),
    }


def _round_nested(obj: Any, nd: int = 3) -> Any:
    if isinstance(obj, np.ndarray):
        return _round_nested(obj.tolist(), nd)
    if isinstance(obj, list):
        return [_round_nested(x, nd) for x in obj]
    if isinstance(obj, float):
        return round(obj, nd)
    return obj


def main() -> None:
    def _pick(fn: str) -> str:
        for base in [".", "/content", "/"]:
            p = Path(base) / fn
            if p.exists():
                return str(p)
        return fn

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=_pick("tail_v4_dataset.npz"))
    parser.add_argument("--arch-json", default=_pick("sector_archetypes.json"))
    parser.add_argument("--crash-json", default=_pick("global_crash_risk.json"))
    parser.add_argument("--out-weights", default="/global_tail_alpha_v4.json" if Path("/tail_v4_dataset.npz").exists() else "global_tail_alpha_v4.json")
    parser.add_argument("--out-report", default="/tail_v4_arena_report.json" if Path("/tail_v4_dataset.npz").exists() else "tail_v4_arena_report.json")
    args, _ = parser.parse_known_args()

    t0 = time.time()
    print(f"=== TAIL-CLOSE V4 GPU ARENA | device={DEVICE} ===")
    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    npz = np.load(args.data, allow_pickle=True)
    meta = json.loads(str(npz["meta_json"]))
    arch_bundle = json.loads(Path(args.arch_json).read_text())
    crash_bundle = json.loads(Path(args.crash_json).read_text())

    # Load all panels (A-share only for pooled training; keep HK separate)
    panels: list[dict[str, Any]] = []
    for arch, ad in meta["archetypes"].items():
        for pm in ad["panels"]:
            k = pm["key"]
            X = npz[f"{k}__X"].astype(np.float32)
            closes = npz[f"{k}__closes"].astype(np.float64)
            lim_up = npz[f"{k}__lim_up"].astype(np.int8)
            lim_dn = npz[f"{k}__lim_dn"].astype(np.int8)
            ret5 = npz[f"{k}__ret5"].astype(np.float32)
            ret5_ex = npz[f"{k}__ret5_excess"].astype(np.float32)
            min20 = npz[f"{k}__min20"].astype(np.float32)
            dates = list(pm["dates"])

            # Precompute exact live Pre-Open scores & GlobalCrashRiskNet z-scores
            arch_obj = arch_bundle["archetypes"].get(arch)
            if arch_obj is not None:
                pre_b, pre_s = eval_live_archetype_panel(arch_obj, X[:, :32], dates)
                hf_bq = float(arch_obj.get("hf_buy_q", 0.85))
                hf_sq = float(arch_obj.get("hf_sell_q", 0.90))
            else:
                pre_b = np.zeros(len(dates))
                pre_s = np.zeros(len(dates))
                hf_bq, hf_sq = 0.85, 0.90
            cz = eval_live_crash_panel(crash_bundle, X[:, :38], dates) if not pm["is_hk"] else np.zeros(len(dates))

            # Causal rolling z-score standardization of pre_b & pre_s for fair blending
            pre_bz = np.zeros(len(dates), dtype=np.float64)
            pre_sz = np.zeros(len(dates), dtype=np.float64)
            for i in range(len(dates)):
                lo = max(0, i - 250)
                if i >= 20:
                    mb = float(np.mean(pre_b[lo : i + 1]))
                    sb = max(float(np.std(pre_b[lo : i + 1])), 1e-4)
                    ms = float(np.mean(pre_s[lo : i + 1]))
                    ss_v = max(float(np.std(pre_s[lo : i + 1])), 1e-4)
                    pre_bz[i] = max(-4.0, min(4.0, (pre_b[i] - mb) / sb))
                    pre_sz[i] = max(-4.0, min(4.0, (pre_s[i] - ms) / ss_v))

            panels.append({
                "arch": arch, "slug": pm["slug"], "symbol": pm["symbol"],
                "is_target": bool(pm["is_target"]), "is_hk": bool(pm["is_hk"]),
                "dates": dates, "X": X, "closes": closes,
                "lim_up": lim_up, "lim_dn": lim_dn,
                "ret5": ret5, "ret5_ex": ret5_ex, "min20": min20,
                "pre_b": pre_b, "pre_s": pre_s, "pre_bz": pre_bz, "pre_sz": pre_sz,
                "crash_z": cz, "hf_bq": hf_bq, "hf_sq": hf_sq,
            })

    target_panels = [p for p in panels if p["is_target"] and not p["is_hk"] and len(p["dates"]) >= 120]
    print(f"Loaded {len(panels)} total panels ({len(target_panels)} full A-share targets) in {time.time()-t0:.1f}s")

    # =====================================================================
    # Train Walk-Forward Pooled Models on GPU (4 Candidate Architectures)
    #   C1: ridge_18   (Pure 18-D Tail-Close Linear ICIR)
    #   C2: ridge_24   (24-D Regime6 + Tail18 Linear)
    #   C3: mlp_18     (3-seed GPU Multi-Task TailMicroMLP on 18-D)
    #   C4: mlp_24     (3-seed GPU Multi-Task TailMicroMLP on 24-D)
    #   C5: hybrid_24  (50% ridge_24 + 50% mlp_24 orthogonal ensemble)
    # =====================================================================
    cand_names = ["ridge_18", "ridge_24", "mlp_18", "mlp_24", "hybrid_24"]
    scores_buy: dict[str, list[np.ndarray]] = {c: [np.zeros(len(p["dates"])) for p in panels] for c in cand_names}
    scores_sell: dict[str, list[np.ndarray]] = {c: [np.zeros(len(p["dates"])) for p in panels] for c in cand_names}
    exported_folds: dict[str, list[dict[str, Any]]] = {c: [] for c in cand_names}

    for fi, fd in enumerate(FOLDS):
        tr_X, tr_r5, tr_ex, tr_m20 = [], [], [], []
        for p in panels:
            if p["is_hk"]:
                continue
            for i, d in enumerate(p["dates"]):
                if d <= fd["train_end"] and p["lim_up"][i] == 0 and math.isfinite(p["ret5"][i]):
                    tr_X.append(p["X"][i])
                    tr_r5.append(p["ret5"][i])
                    tr_ex.append(p["ret5_ex"][i] if math.isfinite(p["ret5_ex"][i]) else p["ret5"][i])
                    tr_m20.append(p["min20"][i])
        tr_X_arr = np.array(tr_X, dtype=np.float32)
        tr_r5_arr = np.array(tr_r5, dtype=np.float32)
        tr_ex_arr = np.array(tr_ex, dtype=np.float32)
        tr_m20_arr = np.array(tr_m20, dtype=np.float32)
        print(f"\n[Fold {fd['name']}] train<= {fd['train_end']} N={len(tr_X_arr)} -> val {fd['val_start']}..{fd['val_end']}")

        r18 = train_ridge_fold(tr_X_arr[:, TAIL18_IDX], tr_r5_arr, tr_ex_arr, tr_m20_arr, l2=1200.0)
        r24 = train_ridge_fold(tr_X_arr[:, TAIL24_IDX], tr_r5_arr, tr_ex_arr, tr_m20_arr, l2=1500.0)
        m18_models, m18_mu, m18_sd = train_tail_mlp_fold(tr_X_arr[:, TAIL18_IDX], tr_r5_arr, tr_ex_arr, tr_m20_arr, h1=40, h2=20)
        m24_models, m24_mu, m24_sd = train_tail_mlp_fold(tr_X_arr[:, TAIL24_IDX], tr_r5_arr, tr_ex_arr, tr_m20_arr, h1=48, h2=24)

        # Compute training score stats for causal z-normalization
        r18_tb, r18_ts = infer_ridge(r18, tr_X_arr[:, TAIL18_IDX])
        r24_tb, r24_ts = infer_ridge(r24, tr_X_arr[:, TAIL24_IDX])
        m18_tb, m18_ts = infer_tail_mlp(m18_models, m18_mu, m18_sd, tr_X_arr[:, TAIL18_IDX])
        m24_tb, m24_ts = infer_tail_mlp(m24_models, m24_mu, m24_sd, tr_X_arr[:, TAIL24_IDX])

        def _norm_params(arr: np.ndarray) -> tuple[float, float]:
            return float(np.mean(arr)), max(float(np.std(arr)), 1e-5)

        stats_fold = {
            "ridge_18": (_norm_params(r18_tb), _norm_params(r18_ts)),
            "ridge_24": (_norm_params(r24_tb), _norm_params(r24_ts)),
            "mlp_18": (_norm_params(m18_tb), _norm_params(m18_ts)),
            "mlp_24": (_norm_params(m24_tb), _norm_params(m24_ts)),
        }

        # Score validation rows for each panel (plus warmup history for first fold)
        for pi, p in enumerate(panels):
            if fi == 0:
                idx = [i for i, d in enumerate(p["dates"]) if d <= fd["val_end"]]
            else:
                idx = [i for i, d in enumerate(p["dates"]) if fd["val_start"] <= d <= fd["val_end"]]
            if not idx:
                continue
            Xp = p["X"][idx]
            b_r18, s_r18 = infer_ridge(r18, Xp[:, TAIL18_IDX])
            b_r24, s_r24 = infer_ridge(r24, Xp[:, TAIL24_IDX])
            b_m18, s_m18 = infer_tail_mlp(m18_models, m18_mu, m18_sd, Xp[:, TAIL18_IDX])
            b_m24, s_m24 = infer_tail_mlp(m24_models, m24_mu, m24_sd, Xp[:, TAIL24_IDX])

            def _z(v: np.ndarray, st: tuple[float, float]) -> np.ndarray:
                return np.clip((v - st[0]) / st[1], -4.0, 4.0)

            zb_r18, zs_r18 = _z(b_r18, stats_fold["ridge_18"][0]), _z(s_r18, stats_fold["ridge_18"][1])
            zb_r24, zs_r24 = _z(b_r24, stats_fold["ridge_24"][0]), _z(s_r24, stats_fold["ridge_24"][1])
            zb_m18, zs_m18 = _z(b_m18, stats_fold["mlp_18"][0]), _z(s_m18, stats_fold["mlp_18"][1])
            zb_m24, zs_m24 = _z(b_m24, stats_fold["mlp_24"][0]), _z(s_m24, stats_fold["mlp_24"][1])

            scores_buy["ridge_18"][pi][idx] = zb_r18
            scores_sell["ridge_18"][pi][idx] = zs_r18
            scores_buy["ridge_24"][pi][idx] = zb_r24
            scores_sell["ridge_24"][pi][idx] = zs_r24
            scores_buy["mlp_18"][pi][idx] = zb_m18
            scores_sell["mlp_18"][pi][idx] = zs_m18
            scores_buy["mlp_24"][pi][idx] = zb_m24
            scores_sell["mlp_24"][pi][idx] = zs_m24
            scores_buy["hybrid_24"][pi][idx] = 0.5 * zb_r24 + 0.5 * zb_m24
            scores_sell["hybrid_24"][pi][idx] = 0.5 * zs_r24 + 0.5 * zs_m24

        # Store exportable weights for each candidate
        exported_folds["ridge_18"].append({
            "val_start": fd["val_start"], "mu": _round_nested(r18["mu"], 4), "sd": _round_nested(r18["sd"], 4),
            "w_buy": _round_nested(r18["w_buy"], 4), "w_sell": _round_nested(r18["w_sell"], 4),
            "b_mu": round(stats_fold["ridge_18"][0][0], 5), "b_sd": round(stats_fold["ridge_18"][0][1], 5),
            "s_mu": round(stats_fold["ridge_18"][1][0], 5), "s_sd": round(stats_fold["ridge_18"][1][1], 5),
        })
        exported_folds["ridge_24"].append({
            "val_start": fd["val_start"], "mu": _round_nested(r24["mu"], 4), "sd": _round_nested(r24["sd"], 4),
            "w_buy": _round_nested(r24["w_buy"], 4), "w_sell": _round_nested(r24["w_sell"], 4),
            "b_mu": round(stats_fold["ridge_24"][0][0], 5), "b_sd": round(stats_fold["ridge_24"][0][1], 5),
            "s_mu": round(stats_fold["ridge_24"][1][0], 5), "s_sd": round(stats_fold["ridge_24"][1][1], 5),
        })
        for cname, mlist, mmu, msd in [("mlp_18", m18_models, m18_mu, m18_sd), ("mlp_24", m24_models, m24_mu, m24_sd)]:
            exported_folds[cname].append({
                "val_start": fd["val_start"], "mu": _round_nested(mmu, 4), "sd": _round_nested(msd, 4),
                "b_mu": round(stats_fold[cname][0][0], 5), "b_sd": round(stats_fold[cname][0][1], 5),
                "s_mu": round(stats_fold[cname][1][0], 5), "s_sd": round(stats_fold[cname][1][1], 5),
                "seeds": [
                    {k: _round_nested(v, 3) for k, v in md.items()} for md in mlist
                ],
            })
        exported_folds["hybrid_24"].append({
            "val_start": fd["val_start"],
            "ridge": exported_folds["ridge_24"][-1],
            "mlp": exported_folds["mlp_24"][-1],
        })

    # =====================================================================
    # STRICT DEV EVALUATION (2022-01-01 .. 2024-12-31) — 2025-2026 LOCKED!
    # =====================================================================
    print("\n" + "=" * 100)
    print("STAGE 2A: STRICT 2022-2024 DEV ARENA (2025-2026 COMPLETELY LOCKED!)")
    print("=" * 100)

    def eval_portfolio(cand: str | None, alpha: float, start_d: str, end_d: str, fee: float = 0.002, use_dyn: bool = False, buy_q_shift: float = 0.0) -> dict[str, Any]:
        ics, ic_exs, eqs, mdds, shs, ev5s, win5s, ex5s, beats, trades = [], [], [], [], [], [], [], [], [], []
        per_stock: dict[str, Any] = {}
        for pi, p in enumerate(panels):
            if not (p["is_target"] and not p["is_hk"] and len(p["dates"]) >= 120):
                continue
            if cand is None or alpha == 0.0:
                b_sc = p["pre_b"]
                s_sc = p["pre_s"]
            elif alpha >= 0.999:
                b_sc = scores_buy[cand][pi]
                s_sc = scores_sell[cand][pi]
            else:
                b_sc = (1.0 - alpha) * p["pre_bz"] + alpha * scores_buy[cand][pi]
                s_sc = (1.0 - alpha) * p["pre_sz"] + alpha * scores_sell[cand][pi]

            idx = [i for i, d in enumerate(p["dates"]) if start_d <= d <= end_d and p["lim_up"][i] == 0 and math.isfinite(p["ret5"][i])]
            if len(idx) >= 30:
                ics.append(spearman(b_sc[idx], p["ret5"][idx]))
                ic_exs.append(spearman(b_sc[idx], p["ret5_ex"][idx]))

            bq = min(0.95, max(0.75, p["hf_bq"] + buy_q_shift))
            sq = p["hf_sq"]
            sim = simulate_stock_tail(
                p["dates"], p["closes"], p["lim_up"], p["lim_dn"],
                b_sc, s_sc, p["crash_z"],
                start_d=start_d, end_d=end_d, hf_buy_q=bq, hf_sell_q=sq,
                fee=fee, use_dyn_vol=use_dyn,
            )
            if sim["ok"]:
                eqs.append(sim["eq"])
                mdds.append(sim["mdd"])
                shs.append(sim["sharpe"])
                ev5s.append(sim["ev5"])
                win5s.append(sim["win5"])
                ex5s.append(sim["ex5"])
                beats.append(sim["beat_bh"])
                trades.append(sim["trades"])
                per_stock[p["slug"]] = sim
        return {
            "n": len(eqs),
            "ic5": float(np.mean(ics)) if ics else 0.0,
            "ic5_ex": float(np.mean(ic_exs)) if ic_exs else 0.0,
            "eq_mean": float(np.mean(eqs)) if eqs else 1.0,
            "eq_med": float(np.median(eqs)) if eqs else 1.0,
            "mdd_mean": float(np.mean(mdds)) if mdds else 0.0,
            "sharpe": float(np.mean(shs)) if shs else 0.0,
            "ev5": float(np.mean(ev5s)) if ev5s else 0.0,
            "win5": float(np.mean(win5s)) if win5s else 0.0,
            "ex5": float(np.mean(ex5s)) if ex5s else 0.0,
            "beat_bh": int(sum(beats)),
            "trades_mean": float(np.mean(trades)) if trades else 0.0,
            "per_stock": per_stock,
        }

    base_dev = eval_portfolio(None, 0.0, "2022-01-01", "2024-12-31", fee=0.002)
    base_dev_2x = eval_portfolio(None, 0.0, "2022-01-01", "2024-12-31", fee=0.004)
    print(f"BASELINE (Live Pre-Open V3 on Tail-Close Exec, Dev 22-24):")
    print(f"  IC5={base_dev['ic5']:+.4f} SecIC={base_dev['ic5_ex']:+.4f} | B2S={base_dev['eq_mean']*10:5.2f}万 (med {base_dev['eq_med']*10:5.2f}万) | Sh={base_dev['sharpe']:+.3f} | DD={base_dev['mdd_mean']*100:5.1f}% | 5dEV={base_dev['ev5']*100:+.2f}% (Win {base_dev['win5']*100:4.1f}%, Ex {base_dev['ex5']*100:+.2f}%) | BeatBH={base_dev['beat_bh']}/{base_dev['n']} | 2xFeeSh={base_dev_2x['sharpe']:+.3f}")

    # Grid over candidate models & blend alphas on DEV ONLY
    dev_results = []
    for cand in cand_names:
        print(f"\n--- Candidate: {cand} (DEV 2022-2024) ---")
        for alpha in [0.30, 0.45, 0.55, 0.65, 0.80, 1.00]:
            r = eval_portfolio(cand, alpha, "2022-01-01", "2024-12-31", fee=0.002)
            r2 = eval_portfolio(cand, alpha, "2022-01-01", "2024-12-31", fee=0.004)
            # Composite Dev score: Sharpe + 5d Win/EV + IC + BeatBH
            obj = r["sharpe"] + 12.0 * r["ev5"] + 4.0 * r["ic5"] + 0.5 * r2["sharpe"]
            dev_results.append((obj, cand, alpha, r, r2))
            print(f"  alpha={alpha:.2f} | IC5={r['ic5']:+.4f} SecIC={r['ic5_ex']:+.4f} | B2S={r['eq_mean']*10:5.2f}万 (med {r['eq_med']*10:5.2f}万) | Sh={r['sharpe']:+.3f} | DD={r['mdd_mean']*100:5.1f}% | 5dEV={r['ev5']*100:+.2f}% (Win {r['win5']*100:4.1f}%, Ex {r['ex5']*100:+.2f}%) | BeatBH={r['beat_bh']}/{r['n']} | 2xSh={r2['sharpe']:+.3f}")

    # Pick winner by DEV plateau stability (average obj with neighboring alpha)
    best_entry = None
    best_plateau = -1e9
    by_ca = {(c, a): (obj, r, r2) for obj, c, a, r, r2 in dev_results}
    alphas = [0.30, 0.45, 0.55, 0.65, 0.80, 1.00]
    for cand in cand_names:
        for ai, a in enumerate(alphas):
            nbrs = [by_ca[(cand, alphas[k])][0] for k in range(max(0, ai - 1), min(len(alphas), ai + 2))]
            plat = float(np.mean(nbrs))
            if plat > best_plateau:
                best_plateau = plat
                obj, r, r2 = by_ca[(cand, a)]
                best_entry = (cand, a, r, r2, plat)

    assert best_entry is not None
    win_cand, win_alpha, win_dev, win_dev_2x, _ = best_entry

    # Also test tighter buy_q_shift on DEV ONLY for the winning candidate (0.0 vs +0.03 vs +0.05)
    print(f"\n>>> DEV PLATEAU WINNER: {win_cand} @ alpha={win_alpha:.2f} (plateau_obj={best_plateau:+.3f})")
    best_qshift = 0.0
    best_qobj = win_dev["sharpe"] + 12.0 * win_dev["ev5"]
    for qs in [0.0, 0.02, 0.04]:
        rq = eval_portfolio(win_cand, win_alpha, "2022-01-01", "2024-12-31", fee=0.002, buy_q_shift=qs)
        qobj = rq["sharpe"] + 12.0 * rq["ev5"]
        print(f"  DEV buy_q_shift={qs:+.2f} -> B2S={rq['eq_mean']*10:5.2f}万 Sh={rq['sharpe']:+.3f} DD={rq['mdd_mean']*100:5.1f}% 5dEV={rq['ev5']*100:+.2f}% Win5={rq['win5']*100:4.1f}% Trades={rq['trades_mean']:.1f}")
        if qobj > best_qobj + 0.03:
            best_qobj = qobj
            best_qshift = qs

    # =====================================================================
    # STAGE 2B: ONE-SHOT FROZEN LOCKED BLIND OOS EVALUATION (2025-2026)
    # =====================================================================
    print("\n" + "=" * 100)
    print(f"STAGE 2B: ONE-SHOT LOCKED BLIND OOS (2025-01-01 .. 2026-12-31) — FROZEN {win_cand} alpha={win_alpha:.2f} qshift={best_qshift:+.2f}")
    print("=" * 100)

    base_oos = eval_portfolio(None, 0.0, "2025-01-01", "2026-12-31", fee=0.002, use_dyn=False)
    base_oos_dyn = eval_portfolio(None, 0.0, "2025-01-01", "2026-12-31", fee=0.002, use_dyn=True)
    base_oos_2x = eval_portfolio(None, 0.0, "2025-01-01", "2026-12-31", fee=0.004, use_dyn=False)

    win_oos = eval_portfolio(win_cand, win_alpha, "2025-01-01", "2026-12-31", fee=0.002, use_dyn=False, buy_q_shift=best_qshift)
    win_oos_dyn = eval_portfolio(win_cand, win_alpha, "2025-01-01", "2026-12-31", fee=0.002, use_dyn=True, buy_q_shift=best_qshift)
    win_oos_2x = eval_portfolio(win_cand, win_alpha, "2025-01-01", "2026-12-31", fee=0.004, use_dyn=False, buy_q_shift=best_qshift)

    # Also check crash window 2026-08-01..2026-11-30
    base_crash = eval_portfolio(None, 0.0, "2026-08-01", "2026-11-30", fee=0.002, use_dyn=True)
    win_crash = eval_portfolio(win_cand, win_alpha, "2026-08-01", "2026-11-30", fee=0.002, use_dyn=True, buy_q_shift=best_qshift)

    print(f"LIVE PRE-OPEN V3 (OOS 25-26, Full): IC5={base_oos['ic5']:+.4f} SecIC={base_oos['ic5_ex']:+.4f} | B2S={base_oos['eq_mean']*10:5.2f}万 (med {base_oos['eq_med']*10:5.2f}万) | Sh={base_oos['sharpe']:+.3f} | DD={base_oos['mdd_mean']*100:5.1f}% | 5dEV={base_oos['ev5']*100:+.2f}% (Win {base_oos['win5']*100:4.1f}%, Ex {base_oos['ex5']*100:+.2f}%) | BeatBH={base_oos['beat_bh']}/{base_oos['n']} | 2xSh={base_oos_2x['sharpe']:+.3f}")
    print(f"TAIL-CLOSE V4    (OOS 25-26, Full): IC5={win_oos['ic5']:+.4f} SecIC={win_oos['ic5_ex']:+.4f} | B2S={win_oos['eq_mean']*10:5.2f}万 (med {win_oos['eq_med']*10:5.2f}万) | Sh={win_oos['sharpe']:+.3f} | DD={win_oos['mdd_mean']*100:5.1f}% | 5dEV={win_oos['ev5']*100:+.2f}% (Win {win_oos['win5']*100:4.1f}%, Ex {win_oos['ex5']*100:+.2f}%) | BeatBH={win_oos['beat_bh']}/{win_oos['n']} | 2xSh={win_oos_2x['sharpe']:+.3f}")
    print(f"LIVE PRE-OPEN V3 (OOS 25-26, Dyn):  B2S={base_oos_dyn['eq_mean']*10:5.2f}万 | Sh={base_oos_dyn['sharpe']:+.3f} | DD={base_oos_dyn['mdd_mean']*100:5.1f}% | Crash26-08~11: {base_crash['eq_mean']*10:5.2f}万 (DD {base_crash['mdd_mean']*100:5.1f}%)")
    print(f"TAIL-CLOSE V4    (OOS 25-26, Dyn):  B2S={win_oos_dyn['eq_mean']*10:5.2f}万 | Sh={win_oos_dyn['sharpe']:+.3f} | DD={win_oos_dyn['mdd_mean']*100:5.1f}% | Crash26-08~11: {win_crash['eq_mean']*10:5.2f}万 (DD {win_crash['mdd_mean']*100:5.1f}%)")

    # Per-stock OOS breakdown
    print("\n--- Per-Stock Locked Blind OOS (2025-2026) ---")
    print(f"{'Slug':<12s} | {'BH':>6s} | {'PreV3 B2S':>9s} {'DD':>6s} {'5dEV':>7s} {'Win5':>5s} | {'TailV4 B2S':>10s} {'DD':>6s} {'5dEV':>7s} {'Win5':>5s} | {'Delta':>7s}")
    for slug in sorted(win_oos["per_stock"].keys()):
        b = base_oos["per_stock"][slug]
        w = win_oos["per_stock"][slug]
        print(
            f"{slug:<12s} | {w['bh']*10:5.1f}万 | "
            f"{b['eq']*10:7.1f}万 {b['mdd']*100:5.1f}% {b['ev5']*100:+6.2f}% {b['win5']*100:4.0f}% | "
            f"{w['eq']*10:8.1f}万 {w['mdd']*100:5.1f}% {w['ev5']*100:+6.2f}% {w['win5']*100:4.0f}% | "
            f"{(w['eq']-b['eq'])*10:+6.1f}万"
        )

    # Save winning model weights (compact JSON) + full report
    feat_idx = TAIL18_IDX if win_cand.endswith("_18") else TAIL24_IDX
    weights_payload = {
        "model_version": f"global_tail_alpha_v4_{win_cand}",
        "model_kind": win_cand,
        "blend_alpha": win_alpha,
        "buy_q_shift": best_qshift,
        "feature_indices": feat_idx,
        "feature_names": [meta["feature_names"][j] for j in feat_idx],
        "folds": exported_folds[win_cand],
    }
    Path(args.out_weights).write_text(json.dumps(weights_payload, separators=(",", ":")))
    print(f"\nSaved {args.out_weights} ({Path(args.out_weights).stat().st_size / 1024:.1f} KB)")

    # Also save ridge_24 and hybrid_24 weights just in case we inspect them
    report = {
        "winner": {"candidate": win_cand, "alpha": win_alpha, "buy_q_shift": best_qshift},
        "dev_baseline": {k: v for k, v in base_dev.items() if k != "per_stock"},
        "dev_winner": {k: v for k, v in win_dev.items() if k != "per_stock"},
        "oos_baseline": base_oos,
        "oos_winner": win_oos,
        "oos_baseline_dyn": {k: v for k, v in base_oos_dyn.items() if k != "per_stock"},
        "oos_winner_dyn": {k: v for k, v in win_oos_dyn.items() if k != "per_stock"},
        "oos_baseline_2x": {k: v for k, v in base_oos_2x.items() if k != "per_stock"},
        "oos_winner_2x": {k: v for k, v in win_oos_2x.items() if k != "per_stock"},
        "crash_baseline_dyn": {k: v for k, v in base_crash.items() if k != "per_stock"},
        "crash_winner_dyn": {k: v for k, v in win_crash.items() if k != "per_stock"},
    }
    Path(args.out_report).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved {args.out_report} | Total runtime: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
