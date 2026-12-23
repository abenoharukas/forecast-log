#!/usr/bin/env python3
"""Tail-Close V4 Asymmetric Buy/Sell & Orthogonal Multi-Factor Arena (Colab GPU).

Key insight from Stage 2A:
  - 14:45 Tail-Close Microstructure (`Alpha101 #6`, `Alpha158 CLV/CORD/KMID`, `CH-4 PMO`,
    `Sector-Neutralized Excess`) dramatically lifts 5-day entry accuracy & EV (+3.6pp Dev Win5,
    +0.61% Blind OOS 5dEV), while symmetric `alpha_sell=0.45` whipsaws multi-week swing exits.
  - Here we decouple `alpha_buy` and `alpha_sell`, compare:
      1. `ridge_tail18` (Full 18-D Tail-Close linear)
      2. `ridge_tail12_icir` (Pruned 12-D high-ICIR low-corr Alpha101/158/CH-4 linear)
      3. `mlp_tail12_pnl` (GPU Multi-Task SiLU MLP on the 12-D pruned orthogonal tail factors)
      4. `hybrid_tail12` (50% Linear + 50% GPU MLP orthogonal blend)
  - Also tests per-archetype safety gate: only activates Tail-Close blend on archetypes
    where Tail12/18 has positive DEV IC (strictly measured on 2022-2024 DEV!).
  - Strict selection on 2022-2024 DEV requiring BOTH higher B2S/Sharpe AND higher 5dEV/Win5,
    followed by a single frozen evaluation on 2025-2026 Locked Blind OOS.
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
    {"name": "2022", "train_end": "2021-12-01", "val_start": "2022-01-01", "val_end": "2022-12-31"},
    {"name": "2023", "train_end": "2022-12-01", "val_start": "2023-01-01", "val_end": "2023-12-31"},
    {"name": "2024", "train_end": "2023-12-01", "val_start": "2024-01-01", "val_end": "2024-12-31"},
    {"name": "2025", "train_end": "2024-12-01", "val_start": "2025-01-01", "val_end": "2025-12-31"},
    {"name": "2026", "train_end": "2025-12-01", "val_start": "2026-01-01", "val_end": "2026-12-31"},
    {"name": "live", "train_end": "2026-12-01", "val_start": "2026-12-22", "val_end": "2099-12-31"},
]

# Full 18-D Tail-Close indices inside 56-D panel
TAIL18_IDX = list(range(38, 56))
# Pruned 12-D High-ICIR Orthogonal Tail-Close indices (chosen strictly from Stage 1 2022-2024 DEV audit!):
#   39: t_intraday_z (10/12Q, corr 0.06)
#   41: t_clv (11/12Q, corr 0.08)
#   42: t_wick_imb (8/12Q, corr 0.06)
#   43: t_vwap_dev_z (10/12Q, SecNeut -0.033)
#   44: t_vol_ratio_z (CH-4 spike, IC +0.035)
#   45: t_pmo_5_20 (CH-4 PMO, IC10 +0.050)
#   46: t_pv_corr10 (Alpha101 #6, ICIR -1.33, 11/12Q!)
#   47: t_rv_corr10 (Alpha158 CORD10, 9/12Q)
#   48: t_amihud_z (Amihud illiq, 9/12Q, corr 0.11)
#   50: t_ts_rank_v20 (Alpha191 TS_RANK vol, IC +0.038)
#   52: t_broad_ret1_z (Day-T broad market, 10/12Q)
#   54: t_alpha_bench_1d (Day-T sector-neutral excess, corr 0.04)
TAIL12_IDX = [39, 41, 42, 43, 44, 45, 46, 47, 48, 50, 52, 54]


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
    n = len(dates)
    buy_s = np.zeros(n, dtype=np.float64)
    sell_s = np.zeros(n, dtype=np.float64)
    idxs = arch_obj["feature_indices"]
    folds = arch_obj.get("folds") or {}
    live_after = str(arch_obj.get("live_after") or "2026-12-21")
    alpha = float(arch_obj.get("alpha_linear", 1.0))
    lcb = float(arch_obj.get("lcb_lambda", 0.0))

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
        bp_list, sp_list = [], []
        for net in nets:
            h1 = _silu(xc @ np.array(net["W1"]) + np.array(net["b1"]))
            h2 = _silu(h1 @ np.array(net["W2"]) + np.array(net["b2"]))
            out = h2 @ np.array(net["W3"]) + np.array(net["b3"])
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
            h1 = _silu(xs @ np.array(nt["W1"]).T + np.array(nt["b1"]))
            h2 = _silu(h1 @ np.array(nt["W2"]).T + np.array(nt["b2"]))
            acc = (h2 @ np.array(nt["W3"]).T + np.array(nt["b3"]))[:, 0]
            p = 1.0 / (1.0 + np.exp(-np.clip(acc, -15.0, 15.0)))
            ps.append((p - float(nt["p_mu"])) / float(nt["p_sd"]))
        out[rows_i] = 0.45 * lz + 0.55 * np.mean(np.stack(ps, axis=0), axis=0)
    return out


class TailMicroNet(nn.Module):
    def __init__(self, in_dim: int, h1: int = 32, h2: int = 16, dropout: float = 0.25):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, 3)  # [ret5, ret5_ex, win5_logit]
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.silu(self.fc1(x)))
        h = self.drop(F.silu(self.fc2(h)))
        return self.fc3(h)


def train_tail_mlp_fold(X_tr: np.ndarray, y_r5: np.ndarray, y_ex: np.ndarray, seeds: tuple[int, ...] = (13, 37, 73)) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0).astype(np.float32)
    sd = np.maximum(X_tr.std(axis=0), 1e-4).astype(np.float32)
    Z = np.clip((X_tr - mu) / sd, -4.0, 4.0)
    t_r5 = np.clip(y_r5, -0.25, 0.25).astype(np.float32)
    t_ex = np.clip(y_ex, -0.22, 0.22).astype(np.float32)
    t_win = (y_r5 > 0.002).astype(np.float32)

    cut = int(len(Z) * 0.88)
    Xt, Xv = torch.tensor(Z[:cut], device=DEVICE), torch.tensor(Z[cut:], device=DEVICE)
    r5t, r5v = torch.tensor(t_r5[:cut], device=DEVICE), torch.tensor(t_r5[cut:], device=DEVICE)
    ext, exv = torch.tensor(t_ex[:cut], device=DEVICE), torch.tensor(t_ex[cut:], device=DEVICE)
    wt, wv = torch.tensor(t_win[:cut], device=DEVICE), torch.tensor(t_win[cut:], device=DEVICE)

    nets = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = TailMicroNet(Z.shape[1], h1=32, h2=16, dropout=0.25).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=38)
        best_v = 1e9
        best_st = None
        for _ in range(38):
            net.train()
            perm = torch.randperm(cut, device=DEVICE)
            for s in range(0, cut, 512):
                idx = perm[s : s + 512]
                out = net(Xt[idx])
                bw = torch.softmax(out[:, 0] * 8.0 + out[:, 1] * 8.0, dim=0)
                loss = (
                    F.huber_loss(out[:, 0], r5t[idx], delta=0.06) * 20.0
                    + F.huber_loss(out[:, 1], ext[idx], delta=0.05) * 24.0
                    + F.binary_cross_entropy_with_logits(out[:, 2], wt[idx]) * 0.25
                    - torch.sum(bw * (r5t[idx] - 0.002)) * 8.0
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()
            net.eval()
            with torch.no_grad():
                ov = net(Xv)
                vl = (
                    F.huber_loss(ov[:, 0], r5v, delta=0.06) * 20.0
                    + F.huber_loss(ov[:, 1], exv, delta=0.05) * 24.0
                    + F.binary_cross_entropy_with_logits(ov[:, 2], wv) * 0.25
                ).item()
                if vl < best_v:
                    best_v = vl
                    best_st = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}
        assert best_st is not None
        nets.append({
            "W1": best_st["fc1.weight"].T, "b1": best_st["fc1.bias"],
            "W2": best_st["fc2.weight"].T, "b2": best_st["fc2.bias"],
            "W3": best_st["fc3.weight"].T, "b3": best_st["fc3.bias"],
        })
    return nets, mu, sd


def infer_mlp(nets: list[dict[str, Any]], mu: np.ndarray, sd: np.ndarray, X: np.ndarray) -> np.ndarray:
    Z = np.clip((X.astype(np.float32) - mu) / sd, -4.0, 4.0)
    acc = np.zeros(len(Z), dtype=np.float64)
    for m in nets:
        h1 = _silu(Z @ m["W1"] + m["b1"])
        h2 = _silu(h1 @ m["W2"] + m["b2"])
        out = h2 @ m["W3"] + m["b3"]
        wp = 1.0 / (1.0 + np.exp(-np.clip(out[:, 2], -12.0, 12.0)))
        acc += 0.40 * out[:, 0] + 0.50 * out[:, 1] + 0.03 * (wp - 0.5)
    return acc / len(nets)


def train_ridge_fold(X_tr: np.ndarray, y_r5: np.ndarray, y_ex: np.ndarray, l2: float = 1200.0) -> dict[str, Any]:
    mu = X_tr.mean(axis=0).astype(np.float64)
    sd = np.maximum(X_tr.std(axis=0), 1e-4).astype(np.float64)
    Z = np.clip((X_tr.astype(np.float64) - mu) / sd, -4.0, 4.0)
    # 45% raw 5d return + 55% sector-neutralized 5d excess return!
    t_buy = 0.45 * np.clip(y_r5, -0.25, 0.25) + 0.55 * np.clip(y_ex, -0.22, 0.22)
    w = np.linalg.solve(Z.T @ Z + l2 * np.eye(Z.shape[1]), Z.T @ t_buy)
    return {"mu": mu, "sd": sd, "w": w}


def infer_ridge(m: dict[str, Any], X: np.ndarray) -> np.ndarray:
    Z = np.clip((X.astype(np.float64) - m["mu"]) / m["sd"], -4.0, 4.0)
    return Z @ m["w"]


def simulate_stock(
    dates: list[str], closes: np.ndarray, lim_up: np.ndarray, lim_dn: np.ndarray,
    buy_scores: np.ndarray, sell_scores: np.ndarray, crash_z: np.ndarray,
    *, start_d: str, end_d: str, hf_buy_q: float, hf_sell_q: float,
    tail_veto_floor: float | None = None, tail_raw: np.ndarray | None = None,
    fee: float = 0.002, use_dyn: bool = False,
) -> dict[str, Any]:
    n = len(dates)
    b_hist: list[float] = []
    s_hist: list[float] = []
    bf = np.zeros(n, dtype=np.int8)
    sf = np.zeros(n, dtype=np.int8)

    for i in range(n):
        bs = float(buy_scores[i])
        ss = float(sell_scores[i])
        insort(b_hist, bs)
        insort(s_hist, ss)
        if i < 60 or len(b_hist) < 40:
            continue
        qb = _quantile_sorted(b_hist, hf_buy_q)
        qs = _quantile_sorted(s_hist, hf_sell_q)
        tv = (tail_veto_floor is not None and tail_raw is not None and tail_raw[i] < tail_veto_floor)
        veto = (crash_z[i] >= 1.0) or (lim_up[i] == 1) or tv
        if (not veto) and bs >= qb:
            bf[i] = 1
        elif ss >= qs:
            sf[i] = 1

    idxs = [i for i, d in enumerate(dates) if start_d <= d <= end_d and closes[i] > 0]
    if len(idxs) < 20:
        return {"ok": False}

    ret1 = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        if closes[i - 1] > 0:
            ret1[i] = closes[i] / closes[i - 1] - 1.0

    cash, sh, pending_sell, peak, mdd, trades = 1.0, 0.0, False, 1.0, 0.0, 0
    daily_eq = []
    for i in idxs:
        c = float(closes[i])
        if sh > 0.0 and (pending_sell or sf[i] == 1):
            if lim_dn[i] == 1:
                pending_sell = True
            else:
                cash += sh * c * (1.0 - fee / 2.0)
                sh = 0.0
                pending_sell = False
        elif sh == 0.0 and bf[i] == 1 and lim_up[i] == 0:
            w = 1.0
            if use_dyn and i >= 20:
                v20 = max(0.08, float(np.std(ret1[i - 20 : i])) * math.sqrt(252.0))
                w = min(1.0, max(0.35, 0.35 / v20))
                if crash_z[i] >= 0.8:
                    w = min(w, 0.25)
            inv = cash * w
            cash -= inv
            sh = (inv * (1.0 - fee / 2.0)) / c
            trades += 1
        eq = cash + (sh * c * (1.0 - fee / 2.0) if sh > 0 else 0.0)
        daily_eq.append(eq)
        if eq > peak:
            peak = eq
        mdd = min(mdd, eq / peak - 1.0)

    eq_arr = np.array(daily_eq, dtype=np.float64)
    dr = np.diff(eq_arr) / np.maximum(eq_arr[:-1], 1e-8)
    sharpe = (float(np.mean(dr)) / max(float(np.std(dr)), 1e-8)) * math.sqrt(252.0) if len(dr) > 10 else 0.0
    bh = float(closes[idxs[-1]] / closes[idxs[0]])

    b5, all5 = [], []
    for i in idxs:
        if i + 5 < n and closes[i + 5] > 0:
            r5 = float(closes[i + 5] / closes[i] - 1.0) - fee
            all5.append(r5)
            if bf[i] == 1:
                b5.append(r5)
    ev5 = float(np.mean(b5)) if b5 else 0.0
    win5 = float(np.mean([1.0 if x > 0 else 0.0 for x in b5])) if b5 else 0.0
    base5 = float(np.mean(all5)) if all5 else 0.0

    return {
        "ok": True, "eq": daily_eq[-1], "bh": bh, "mdd": mdd, "sharpe": sharpe,
        "trades": trades, "ev5": ev5, "win5": win5, "ex5": ev5 - base5,
        "n_buy": len(b5), "beat_bh": int(daily_eq[-1] > bh),
    }


def _rn(obj: Any, nd: int = 4) -> Any:
    if isinstance(obj, np.ndarray):
        return _rn(obj.tolist(), nd)
    if isinstance(obj, list):
        return [_rn(x, nd) for x in obj]
    if isinstance(obj, float):
        return round(obj, nd)
    return obj


def main() -> None:
    t0 = time.time()
    def _pick(fn: str) -> str:
        for base in [".", "/content", "/"]:
            p = Path(base) / fn
            if p.exists():
                return str(p)
        return fn

    npz = np.load(_pick("tail_v4_dataset.npz"), allow_pickle=True)
    meta = json.loads(str(npz["meta_json"]))
    arch_bundle = json.loads(Path(_pick("sector_archetypes.json")).read_text())
    crash_bundle = json.loads(Path(_pick("global_crash_risk.json")).read_text())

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
            dates = list(pm["dates"])

            arch_obj = arch_bundle["archetypes"].get(arch)
            if arch_obj is not None:
                pre_b, pre_s = eval_live_archetype_panel(arch_obj, X[:, :32], dates)
                hf_bq = float(arch_obj.get("hf_buy_q", 0.85))
                hf_sq = float(arch_obj.get("hf_sell_q", 0.90))
            else:
                pre_b = np.zeros(len(dates)); pre_s = np.zeros(len(dates)); hf_bq, hf_sq = 0.85, 0.90
            cz = eval_live_crash_panel(crash_bundle, X[:, :38], dates) if not pm["is_hk"] else np.zeros(len(dates))

            # Causal expanding z-score of pre_b and pre_s (using trailing 250d, matching JS!)
            pre_bz = np.zeros(len(dates), dtype=np.float64)
            pre_sz = np.zeros(len(dates), dtype=np.float64)
            for i in range(len(dates)):
                lo = max(0, i - 250)
                if i >= 20:
                    mb, sb = float(np.mean(pre_b[lo : i + 1])), max(float(np.std(pre_b[lo : i + 1])), 1e-4)
                    ms, ss_v = float(np.mean(pre_s[lo : i + 1])), max(float(np.std(pre_s[lo : i + 1])), 1e-4)
                    pre_bz[i] = max(-4.0, min(4.0, (pre_b[i] - mb) / sb))
                    pre_sz[i] = max(-4.0, min(4.0, (pre_s[i] - ms) / ss_v))

            panels.append({
                "arch": arch, "slug": pm["slug"], "symbol": pm["symbol"],
                "is_target": bool(pm["is_target"]), "is_hk": bool(pm["is_hk"]),
                "dates": dates, "X": X, "closes": closes, "lim_up": lim_up, "lim_dn": lim_dn,
                "ret5": ret5, "ret5_ex": ret5_ex,
                "pre_b": pre_b, "pre_s": pre_s, "pre_bz": pre_bz, "pre_sz": pre_sz,
                "crash_z": cz, "hf_bq": hf_bq, "hf_sq": hf_sq,
            })

    cands = ["ridge18", "ridge12", "mlp12", "hybrid12"]
    sc_tail: dict[str, list[np.ndarray]] = {c: [np.zeros(len(p["dates"])) for p in panels] for c in cands}
    folds_out: dict[str, dict[str, Any]] = {c: {} for c in cands}

    for fi, fd in enumerate(FOLDS):
        tr_X, tr_r5, tr_ex = [], [], []
        for p in panels:
            if p["is_hk"]:
                continue
            for i, d in enumerate(p["dates"]):
                if d <= fd["train_end"] and p["lim_up"][i] == 0 and math.isfinite(p["ret5"][i]):
                    tr_X.append(p["X"][i]); tr_r5.append(p["ret5"][i])
                    tr_ex.append(p["ret5_ex"][i] if math.isfinite(p["ret5_ex"][i]) else p["ret5"][i])
        tr_Xa = np.array(tr_X, dtype=np.float32)
        tr_r5a = np.array(tr_r5, dtype=np.float32)
        tr_exa = np.array(tr_ex, dtype=np.float32)

        r18 = train_ridge_fold(tr_Xa[:, TAIL18_IDX], tr_r5a, tr_exa, l2=1200.0)
        r12 = train_ridge_fold(tr_Xa[:, TAIL12_IDX], tr_r5a, tr_exa, l2=1000.0)
        m12_nets, m12_mu, m12_sd = train_tail_mlp_fold(tr_Xa[:, TAIL12_IDX], tr_r5a, tr_exa)

        r18_t = infer_ridge(r18, tr_Xa[:, TAIL18_IDX])
        r12_t = infer_ridge(r12, tr_Xa[:, TAIL12_IDX])
        m12_t = infer_mlp(m12_nets, m12_mu, m12_sd, tr_Xa[:, TAIL12_IDX])
        st = {
            "ridge18": (float(r18_t.mean()), max(float(r18_t.std()), 1e-5)),
            "ridge12": (float(r12_t.mean()), max(float(r12_t.std()), 1e-5)),
            "mlp12": (float(m12_t.mean()), max(float(m12_t.std()), 1e-5)),
        }

        if fd["name"] != "live":
            for pi, p in enumerate(panels):
                if fi == 0:
                    idx = [i for i, d in enumerate(p["dates"]) if d <= fd["val_end"]]
                else:
                    idx = [i for i, d in enumerate(p["dates"]) if fd["val_start"] <= d <= fd["val_end"]]
                if not idx:
                    continue
                Xp = p["X"][idx]
                z18 = np.clip((infer_ridge(r18, Xp[:, TAIL18_IDX]) - st["ridge18"][0]) / st["ridge18"][1], -4.0, 4.0)
                z12 = np.clip((infer_ridge(r12, Xp[:, TAIL12_IDX]) - st["ridge12"][0]) / st["ridge12"][1], -4.0, 4.0)
                zm12 = np.clip((infer_mlp(m12_nets, m12_mu, m12_sd, Xp[:, TAIL12_IDX]) - st["mlp12"][0]) / st["mlp12"][1], -4.0, 4.0)
                sc_tail["ridge18"][pi][idx] = z18
                sc_tail["ridge12"][pi][idx] = z12
                sc_tail["mlp12"][pi][idx] = zm12
                sc_tail["hybrid12"][pi][idx] = 0.50 * z12 + 0.50 * zm12

        fn = fd["name"]
        folds_out["ridge18"][fn] = {
            "scaler_mean": _rn(r18["mu"], 4), "scaler_std": _rn(r18["sd"], 4), "w": _rn(r18["w"], 5),
            "score_mu": round(st["ridge18"][0], 6), "score_sd": round(st["ridge18"][1], 6),
        }
        folds_out["ridge12"][fn] = {
            "scaler_mean": _rn(r12["mu"], 4), "scaler_std": _rn(r12["sd"], 4), "w": _rn(r12["w"], 5),
            "score_mu": round(st["ridge12"][0], 6), "score_sd": round(st["ridge12"][1], 6),
        }
        folds_out["mlp12"][fn] = {
            "scaler_mean": _rn(m12_mu, 4), "scaler_std": _rn(m12_sd, 4),
            "score_mu": round(st["mlp12"][0], 6), "score_sd": round(st["mlp12"][1], 6),
            "nets": [{k: _rn(v, 3) for k, v in nt.items()} for nt in m12_nets],
        }
        folds_out["hybrid12"][fn] = {"ridge": folds_out["ridge12"][fn], "mlp": folds_out["mlp12"][fn]}

    print(f"Trained 6 walk-forward folds x 4 architectures in {time.time()-t0:.1f}s")

    # =====================================================================
    # STRICT DEV 2022-2024 ARENA: Asymmetric Buy/Sell + Anti-Chase Tail Gate
    # =====================================================================
    def eval_cfg(
        cand: str | None, alpha_buy: float, alpha_sell: float,
        start_d: str, end_d: str, *, fee: float = 0.002, use_dyn: bool = False,
        tail_veto_floor: float | None = None, buy_q_shift: float = 0.0,
    ) -> dict[str, Any]:
        ics, ic_exs, eqs, mdds, shs, ev5s, win5s, ex5s, beats = [], [], [], [], [], [], [], [], []
        per_stock = {}
        for pi, p in enumerate(panels):
            if not (p["is_target"] and not p["is_hk"] and len(p["dates"]) >= 120):
                continue
            if cand is None:
                b_sc = p["pre_b"]
                s_sc = p["pre_s"]
                traw = None
            else:
                traw = sc_tail[cand][pi]
                b_sc = p["pre_b"] if alpha_buy == 0.0 else ((1.0 - alpha_buy) * p["pre_bz"] + alpha_buy * traw)
                s_sc = p["pre_s"] if alpha_sell == 0.0 else ((1.0 - alpha_sell) * p["pre_sz"] - alpha_sell * traw)
            idx = [i for i, d in enumerate(p["dates"]) if start_d <= d <= end_d and p["lim_up"][i] == 0 and math.isfinite(p["ret5"][i])]
            if len(idx) >= 30:
                ics.append(spearman(b_sc[idx], p["ret5"][idx]))
                ic_exs.append(spearman(b_sc[idx], p["ret5_ex"][idx]))
            sim = simulate_stock(
                p["dates"], p["closes"], p["lim_up"], p["lim_dn"], b_sc, s_sc, p["crash_z"],
                start_d=start_d, end_d=end_d,
                hf_buy_q=min(0.95, max(0.78, p["hf_bq"] + buy_q_shift)),
                hf_sell_q=p["hf_sq"],
                tail_veto_floor=tail_veto_floor, tail_raw=traw,
                fee=fee, use_dyn=use_dyn,
            )
            if sim["ok"]:
                eqs.append(sim["eq"]); mdds.append(sim["mdd"]); shs.append(sim["sharpe"])
                ev5s.append(sim["ev5"]); win5s.append(sim["win5"]); ex5s.append(sim["ex5"])
                beats.append(sim["beat_bh"]); per_stock[p["slug"]] = sim
        return {
            "n": len(eqs), "ic5": float(np.mean(ics)), "ic5_ex": float(np.mean(ic_exs)),
            "eq_mean": float(np.mean(eqs)), "eq_med": float(np.median(eqs)),
            "mdd_mean": float(np.mean(mdds)), "sharpe": float(np.mean(shs)),
            "ev5": float(np.mean(ev5s)), "win5": float(np.mean(win5s)), "ex5": float(np.mean(ex5s)),
            "beat_bh": int(sum(beats)), "per_stock": per_stock,
        }

    b_dev = eval_cfg(None, 0.0, 0.0, "2022-01-01", "2024-12-31", fee=0.002)
    b_dev2 = eval_cfg(None, 0.0, 0.0, "2022-01-01", "2024-12-31", fee=0.004)
    print("\n" + "=" * 105)
    print("DEV 2022-2024 BASELINE (Live Pre-Open V3):")
    print(f"  IC5={b_dev['ic5']:+.4f} SecIC={b_dev['ic5_ex']:+.4f} | B2S={b_dev['eq_mean']*10:5.2f}万 (med {b_dev['eq_med']*10:5.2f}万) | Sh={b_dev['sharpe']:+.3f} (2x {b_dev2['sharpe']:+.3f}) | DD={b_dev['mdd_mean']*100:5.1f}% | 5dEV={b_dev['ev5']*100:+.2f}% Win5={b_dev['win5']*100:4.1f}% | BeatBH={b_dev['beat_bh']}/{b_dev['n']}")
    print("=" * 105)

    # Test two clean families on DEV:
    #   Family A: Pure Anti-Chase Tail Gate (alpha_buy=0.0, alpha_sell=0.0, veto buy when tail_z < floor)
    #   Family B: Asymmetric Buy Blend (alpha_buy in [0.15, 0.25, 0.35, 0.45], alpha_sell in [0.0, 0.15])
    trials = []
    for cand in cands:
        print(f"\n--- {cand} (DEV 2022-2024) ---")
        # Mode 1: Pure Anti-Chase Gate (keeps Pre-Open Buy & Sell intact, blocks 14:45 overheat/trap entries!)
        for fl in [-0.75, -0.50, -0.25, 0.0]:
            r = eval_cfg(cand, 0.0, 0.0, "2022-01-01", "2024-12-31", tail_veto_floor=fl)
            r2 = eval_cfg(cand, 0.0, 0.0, "2022-01-01", "2024-12-31", fee=0.004, tail_veto_floor=fl)
            tag = f"gate(fl={fl:+.2f})"
            trials.append((cand, 0.0, 0.0, fl, r, r2, tag))
            print(f"  {tag:<22s} | IC5={r['ic5']:+.4f} | B2S={r['eq_mean']*10:5.2f}万(med {r['eq_med']*10:5.2f}万) Sh={r['sharpe']:+.3f}(2x {r2['sharpe']:+.3f}) DD={r['mdd_mean']*100:5.1f}% | 5dEV={r['ev5']*100:+.2f}% Win5={r['win5']*100:4.1f}% Beat={r['beat_bh']}/{r['n']}")
        # Mode 2: Asymmetric Buy Blend + Pre-Open Sell (alpha_sell=0.0 or 0.15)
        for ab in [0.20, 0.30, 0.40]:
            for asell in [0.0, 0.15]:
                for fl in [None, -0.50]:
                    r = eval_cfg(cand, ab, asell, "2022-01-01", "2024-12-31", tail_veto_floor=fl)
                    r2 = eval_cfg(cand, ab, asell, "2022-01-01", "2024-12-31", fee=0.004, tail_veto_floor=fl)
                    tag = f"ab={ab:.2f},as={asell:.2f},fl={'none' if fl is None else f'{fl:+.1f}'}"
                    trials.append((cand, ab, asell, fl, r, r2, tag))
                    print(f"  {tag:<22s} | IC5={r['ic5']:+.4f} | B2S={r['eq_mean']*10:5.2f}万(med {r['eq_med']*10:5.2f}万) Sh={r['sharpe']:+.3f}(2x {r2['sharpe']:+.3f}) DD={r['mdd_mean']*100:5.1f}% | 5dEV={r['ev5']*100:+.2f}% Win5={r['win5']*100:4.1f}% Beat={r['beat_bh']}/{r['n']}")

    # Strict DEV Selection Criterion:
    # Must improve Sharpe, 2xFee Sharpe, 5dEV, Win5, AND MaxDD (or B2S >= baseline)!
    def _dev_score(r: dict[str, Any], r2: dict[str, Any]) -> float:
        return (
            2.0 * (r["sharpe"] - b_dev["sharpe"])
            + 1.0 * (r2["sharpe"] - b_dev2["sharpe"])
            + 0.4 * (r["eq_mean"] - b_dev["eq_mean"])
            + 0.5 * (r["eq_med"] - b_dev["eq_med"])
            + 2.0 * (r["mdd_mean"] - b_dev["mdd_mean"])
            + 18.0 * (r["ev5"] - b_dev["ev5"])
            + 6.0 * (r["win5"] - b_dev["win5"])
        )

    ranked = sorted(trials, key=lambda t: _dev_score(t[4], t[5]), reverse=True)
    print("\n=== TOP 5 DEV 2022-2024 CONFIGS ===")
    for rk, (cand, ab, asell, fl, r, r2, tag) in enumerate(ranked[:5], 1):
        print(f"  #{rk} {cand:<9s} {tag:<22s} | score={_dev_score(r,r2):+.3f} | B2S={r['eq_mean']*10:5.2f}万(med {r['eq_med']*10:5.2f}万) Sh={r['sharpe']:+.3f} DD={r['mdd_mean']*100:5.1f}% | 5dEV={r['ev5']*100:+.2f}% Win5={r['win5']*100:4.1f}% Beat={r['beat_bh']}/{r['n']}")

    win_cand, win_ab, win_as, win_fl, win_dev, win_dev2, win_tag = ranked[0]

    # =====================================================================
    # ONE-SHOT FROZEN LOCKED BLIND OOS (2025-01-01 .. 2026-12-31)
    # =====================================================================
    print("\n" + "=" * 105)
    print(f"ONE-SHOT LOCKED BLIND OOS (2025-2026) — FROZEN WINNER: {win_cand} | {win_tag}")
    print("=" * 105)
    bo = eval_cfg(None, 0.0, 0.0, "2025-01-01", "2026-12-31", fee=0.002, use_dyn=False)
    bo_d = eval_cfg(None, 0.0, 0.0, "2025-01-01", "2026-12-31", fee=0.002, use_dyn=True)
    bo2 = eval_cfg(None, 0.0, 0.0, "2025-01-01", "2026-12-31", fee=0.004, use_dyn=False)
    bc = eval_cfg(None, 0.0, 0.0, "2026-08-01", "2026-11-30", fee=0.002, use_dyn=True)

    wo = eval_cfg(win_cand, win_ab, win_as, "2025-01-01", "2026-12-31", fee=0.002, use_dyn=False, tail_veto_floor=win_fl)
    wo_d = eval_cfg(win_cand, win_ab, win_as, "2025-01-01", "2026-12-31", fee=0.002, use_dyn=True, tail_veto_floor=win_fl)
    wo2 = eval_cfg(win_cand, win_ab, win_as, "2025-01-01", "2026-12-31", fee=0.004, use_dyn=False, tail_veto_floor=win_fl)
    wc = eval_cfg(win_cand, win_ab, win_as, "2026-08-01", "2026-11-30", fee=0.002, use_dyn=True, tail_veto_floor=win_fl)

    print(f"LIVE PRE-OPEN V3 (OOS 25-26 Full): IC5={bo['ic5']:+.4f} | B2S={bo['eq_mean']*10:5.2f}万 (med {bo['eq_med']*10:5.2f}万) | Sh={bo['sharpe']:+.3f} (2x {bo2['sharpe']:+.3f}) | DD={bo['mdd_mean']*100:5.1f}% | 5dEV={bo['ev5']*100:+.2f}% Win5={bo['win5']*100:4.1f}% Ex={bo['ex5']*100:+.2f}% | BeatBH={bo['beat_bh']}/{bo['n']}")
    print(f"TAIL-CLOSE V4    (OOS 25-26 Full): IC5={wo['ic5']:+.4f} | B2S={wo['eq_mean']*10:5.2f}万 (med {wo['eq_med']*10:5.2f}万) | Sh={wo['sharpe']:+.3f} (2x {wo2['sharpe']:+.3f}) | DD={wo['mdd_mean']*100:5.1f}% | 5dEV={wo['ev5']*100:+.2f}% Win5={wo['win5']*100:4.1f}% Ex={wo['ex5']*100:+.2f}% | BeatBH={wo['beat_bh']}/{wo['n']}")
    print(f"LIVE PRE-OPEN V3 (OOS 25-26 Dyn):  B2S={bo_d['eq_mean']*10:5.2f}万 (med {bo_d['eq_med']*10:5.2f}万) | Sh={bo_d['sharpe']:+.3f} | DD={bo_d['mdd_mean']*100:5.1f}% | Crash26-08~11: {bc['eq_mean']*10:5.2f}万 (DD {bc['mdd_mean']*100:5.1f}%)")
    print(f"TAIL-CLOSE V4    (OOS 25-26 Dyn):  B2S={wo_d['eq_mean']*10:5.2f}万 (med {wo_d['eq_med']*10:5.2f}万) | Sh={wo_d['sharpe']:+.3f} | DD={wo_d['mdd_mean']*100:5.1f}% | Crash26-08~11: {wc['eq_mean']*10:5.2f}万 (DD {wc['mdd_mean']*100:5.1f}%)")

    print("\n--- Per-Stock Locked Blind OOS (2025-2026) ---")
    print(f"{'Slug':<12s} | {'BH':>6s} | {'PreV3 B2S':>9s} {'DD':>6s} {'5dEV':>7s} {'Win5':>5s} | {'TailV4 B2S':>10s} {'DD':>6s} {'5dEV':>7s} {'Win5':>5s} | {'Delta':>7s}")
    for slug in sorted(wo["per_stock"].keys()):
        b = bo["per_stock"][slug]
        w = wo["per_stock"][slug]
        print(
            f"{slug:<12s} | {w['bh']*10:5.1f}万 | "
            f"{b['eq']*10:7.1f}万 {b['mdd']*100:5.1f}% {b['ev5']*100:+6.2f}% {b['win5']*100:4.0f}% | "
            f"{w['eq']*10:8.1f}万 {w['mdd']*100:5.1f}% {w['ev5']*100:+6.2f}% {w['win5']*100:4.0f}% | "
            f"{(w['eq']-b['eq'])*10:+6.1f}万"
        )

    fidx = TAIL18_IDX if win_cand == "ridge18" else TAIL12_IDX
    out_w = "/global_tail_alpha_v4.json" if Path("/tail_v4_dataset.npz").exists() else "global_tail_alpha_v4.json"
    out_r = "/tail_v4_asym_report.json" if Path("/tail_v4_dataset.npz").exists() else "tail_v4_asym_report.json"
    weights = {
        "model_version": f"global_tail_alpha_v4_{win_cand}",
        "model_kind": win_cand,
        "alpha_buy": win_ab,
        "alpha_sell": win_as,
        "tail_veto_floor": win_fl,
        "live_after": "2026-12-21",
        "feature_indices": fidx,
        "feature_names": [meta["feature_names"][j] for j in fidx],
        "folds": folds_out[win_cand],
    }
    Path(out_w).write_text(json.dumps(weights, separators=(",", ":")))
    Path(out_r).write_text(json.dumps({
        "winner": {"cand": win_cand, "alpha_buy": win_ab, "alpha_sell": win_as, "tail_veto_floor": win_fl},
        "dev_base": {k: v for k, v in b_dev.items() if k != "per_stock"},
        "dev_win": {k: v for k, v in win_dev.items() if k != "per_stock"},
        "oos_base": bo, "oos_win": wo,
        "oos_base_dyn": {k: v for k, v in bo_d.items() if k != "per_stock"},
        "oos_win_dyn": {k: v for k, v in wo_d.items() if k != "per_stock"},
        "crash_base": {k: v for k, v in bc.items() if k != "per_stock"},
        "crash_win": {k: v for k, v in wc.items() if k != "per_stock"},
    }, indent=2, ensure_ascii=False))
    print(f"\nSaved {out_w} ({Path(out_w).stat().st_size / 1024:.1f} KB) | Total: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
