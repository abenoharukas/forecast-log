#!/usr/bin/env python3
"""14:45 Tail-Close Multi-Factor V4 Model (Stage 1 IC Audit + Stage 2 Colab GPU Arena).

Combines:
  - Existing 38-D Pre-Open features (32-D macro/sector/peer/price + 6-D Regime/Vol)
  - 18-D Day-T 14:45 Tail-Close Microstructure & Classic Multi-Factor Alpha:
      * Qlib Alpha158 candle/intraday (t_ret1_z, t_intraday_z, t_gap_z, t_clv, t_wick_imb, t_vwap_dev_z)
      * CH-4 Abnormal Turnover PMO & Alpha101/191/158 volume-price (t_vol_ratio_z, t_pmo_5_20,
        t_pv_corr10, t_rv_corr10, t_amihud_z, t_ts_rank_c20, t_ts_rank_v20)
      * Day-T Sector/Peer Cross-Sectional Neutralized Strength (t_bench_ret1_z, t_broad_ret1_z,
        t_peer_ret1_z, t_alpha_bench_1d, t_alpha_peer_5d)
  - Strict A-share 4 Iron Laws:
      1. Forward-adjusted OHLCV, strictly causal at 14:45 Day T (ZERO > T peeking).
      2. A-share limit-up buy skip (+9.5%/+19.5% or one-word board) & limit-down exit deferral.
      3. Sector-neutralized residual target & cross-sectional relative strength features.
      4. Real round-trip cost 0.20% + 2x stress test 0.40% + strict Train / Dev (2022-2024) /
         Locked Blind OOS (2025-2026) isolation.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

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
    "ma20_dist", "ma60_dist", "ma20_slope", "dd60_z", "vol_ratio", "atr20_z",
)
TAIL_18_FEATURES: tuple[str, ...] = (
    "t_ret1_z",          # 38: Day-T close/prev_close log return / sig20
    "t_intraday_z",      # 39: Day-T close/open log return / sig20 (Alpha158 KMID)
    "t_gap_z",           # 40: Day-T open/prev_close log return / sig20
    "t_clv",             # 41: Day-T Close Location Value in [-1, 1]
    "t_wick_imb",        # 42: Day-T (lower_wick - upper_wick) / range (Alpha158 KLOW-KUP)
    "t_vwap_dev_z",      # 43: Day-T close vs 5-day VWAP (incl T) / (sqrt(3)*sig20)
    "t_vol_ratio_z",     # 44: Day-T log(V[T] / mean(V[T-19..T-1])) / 0.65 (CH-4 spike)
    "t_pmo_5_20",        # 45: CH-4 abnormal turnover log(mean(V5)/mean(V20)) / 0.45
    "t_pv_corr10",       # 46: Alpha101 #6 / Alpha158 CORR10: corr(C[T-9..T], logV[T-9..T])
    "t_rv_corr10",       # 47: Alpha158 CORD10: corr(ret1[T-9..T], dlogV[T-9..T])
    "t_amihud_z",        # 48: Amihud illiquidity shock: |ret1[T]|/vol_ratio relative to 20d
    "t_ts_rank_c20",     # 49: Alpha191 TS_RANK(Close, 20) scaled to [-1, 1]
    "t_ts_rank_v20",     # 50: Alpha191 TS_RANK(Vol, 20) scaled to [-1, 1]
    "t_bench_ret1_z",    # 51: Day-T sector ETF 1d return / 0.02
    "t_broad_ret1_z",    # 52: Day-T broad market 1d return / 0.015
    "t_peer_ret1_z",     # 53: Day-T peer basket mean 1d return / 0.025
    "t_alpha_bench_1d",  # 54: Day-T sector-neutralized excess (ret1 - bench_ret1) / sig20
    "t_alpha_peer_5d",   # 55: Incl-T 5d peer-neutralized excess (r5_T - peer_r5_T) / (sqrt(5)*sig20)
)
FEATURE_NAMES_56: tuple[str, ...] = BASE_32_FEATURES + REGIME_6_FEATURES + TAIL_18_FEATURES
FIDX56: dict[str, int] = {k: i for i, k in enumerate(FEATURE_NAMES_56)}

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


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _safe_corr(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 4:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = 0.0
    vy = 0.0
    cov = 0.0
    for i in range(n):
        dx = xs[i] - mx
        dy = ys[i] - my
        vx += dx * dx
        vy += dy * dy
        cov += dx * dy
    if vx <= 1e-12 or vy <= 1e-12:
        return 0.0
    return _clip(cov / math.sqrt(vx * vy), -1.0, 1.0)


def _ts_rank_scaled(arr: list[float]) -> float:
    """Alpha191 TS_RANK of last element in window, scaled to [-1, +1]."""
    n = len(arr)
    if n < 3:
        return 0.0
    cur = arr[-1]
    less = 0
    eq = 0
    for v in arr:
        if v < cur:
            less += 1
        elif v == cur:
            eq += 1
    rk = (less + 0.5 * max(eq - 1, 0)) / max(n - 1, 1)
    return _clip(2.0 * rk - 1.0, -1.0, 1.0)


def _limit_pct_for_symbol(sym: str) -> float | None:
    if not (sym.endswith(".SS") or sym.endswith(".SZ")):
        return None
    if sym.startswith("000001"):
        return None
    code = sym.split(".")[0]
    if code.startswith(("300", "301", "688", "689")):
        return 0.195
    return 0.095


def compute_tail18_for_rows(
    rows: list[dict[str, Any]],
    bench_c_incl: list[float],
    broad_c_incl: list[float],
    peer_cs_incl: list[list[float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly Day-T 14:45 causal 18-D Tail-Close features + limit flags.

    All aligned benchmark/broad/peer series MUST use `strict_before=False` (`<= T`).
    Returns: (X_tail18 [n, 18], limit_up [n], limit_down [n]).
    """
    n = len(rows)
    out = np.zeros((n, 18), dtype=np.float32)
    lim_up = np.zeros(n, dtype=np.int8)
    lim_dn = np.zeros(n, dtype=np.int8)

    opens = [float(r["open"]) if r.get("open") else float(r["close"]) for r in rows]
    highs = [float(r["high"]) if r.get("high") else float(r["close"]) for r in rows]
    lows = [float(r["low"]) if r.get("low") else float(r["close"]) for r in rows]
    closes = [float(r["close"]) for r in rows]
    vols = [max(0.0, float(r.get("volume") or 0.0)) for r in rows]
    sym = str(rows[0].get("symbol") or "") if rows else ""
    lim_pct = _limit_pct_for_symbol(sym)

    ret1 = [0.0] * n
    logv = [math.log(v + 1.0) if v > 0 else float("nan") for v in vols]
    dlogv = [0.0] * n
    for i in range(1, n):
        if closes[i - 1] > 0 and closes[i] > 0:
            r1 = closes[i] / closes[i - 1] - 1.0
            ret1[i] = math.log(closes[i] / closes[i - 1])
            if lim_pct is not None:
                is_one_word = (highs[i] <= lows[i] * 1.0005)
                if r1 >= lim_pct or (is_one_word and r1 > 0.04):
                    lim_up[i] = 1
                if r1 <= -lim_pct or (is_one_word and r1 < -0.04):
                    lim_dn[i] = 1
        if math.isfinite(logv[i]) and math.isfinite(logv[i - 1]):
            dlogv[i] = logv[i] - logv[i - 1]

    amihud = [0.0] * n
    for i in range(20, n):
        # Strictly <= T-1 vol baseline + Day T vol
        v_prev = [vols[j] for j in range(i - 20, i) if vols[j] > 0]
        mv20 = sum(v_prev) / len(v_prev) if v_prev else 0.0
        vrat = (vols[i] / mv20) if (mv20 > 0 and vols[i] > 0) else 1.0
        amihud[i] = abs(ret1[i]) / max(vrat, 0.25)

    for i in range(25, n):
        c_i = closes[i]
        o_i = opens[i] if opens[i] > 0 else c_i
        h_i = highs[i] if highs[i] > 0 else c_i
        l_i = lows[i] if lows[i] > 0 else c_i
        c_prev = closes[i - 1]
        if c_i <= 0 or c_prev <= 0:
            continue

        # 20d volatility using T-20..T-1 (strictly causal)
        rw = ret1[i - 20 : i]
        sig20 = max(float(np.std(rw)), 0.008)

        # 0..2: Day-T return, intraday body, overnight gap
        f0 = _clip(math.log(c_i / c_prev) / sig20, -3.5, 3.5)
        f1 = _clip(math.log(c_i / o_i) / sig20, -3.5, 3.5)
        f2 = _clip(math.log(o_i / c_prev) / sig20, -3.5, 3.5)

        # 3..4: Day-T CLV & wick imbalance (Alpha158)
        rng = max(h_i - l_i, 1e-6 * c_i)
        f3 = _clip(((c_i - l_i) - (h_i - c_i)) / rng, -1.0, 1.0)
        lwick = max(0.0, min(o_i, c_i) - l_i) / rng
        uwick = max(0.0, h_i - max(o_i, c_i)) / rng
        f4 = _clip(lwick - uwick, -1.0, 1.0)

        # 5: 5d VWAP deviation including Day T
        num = 0.0
        den = 0.0
        for j in range(i - 4, i + 1):
            if closes[j] > 0 and vols[j] > 0:
                tp = (highs[j] + lows[j] + 2.0 * closes[j]) / 4.0
                num += tp * vols[j]
                den += vols[j]
        if den > 0 and num > 0:
            vw5 = num / den
            f5 = _clip(math.log(c_i / vw5) / (math.sqrt(3.0) * sig20), -3.5, 3.5)
        else:
            f5 = 0.0

        # 6..7: CH-4 Abnormal turnover spike & 5d/20d PMO
        v_prev20 = [vols[j] for j in range(i - 20, i) if vols[j] > 0]
        v_inc5 = [vols[j] for j in range(i - 4, i + 1) if vols[j] > 0]
        v_inc20 = [vols[j] for j in range(i - 19, i + 1) if vols[j] > 0]
        if v_prev20 and vols[i] > 0:
            f6 = _clip(math.log(vols[i] / (sum(v_prev20) / len(v_prev20))) / 0.65, -3.5, 3.5)
        else:
            f6 = 0.0
        if v_inc5 and v_inc20:
            m5 = sum(v_inc5) / len(v_inc5)
            m20 = sum(v_inc20) / len(v_inc20)
            f7 = _clip(math.log(m5 / max(m20, 1e-6)) / 0.45, -3.5, 3.5)
        else:
            f7 = 0.0

        # 8..9: Alpha101 #6 CORR(C, logV, 10) & Alpha158 CORD(ret1, dlogV, 10)
        c10 = closes[i - 9 : i + 1]
        lv10 = [logv[j] for j in range(i - 9, i + 1)]
        if all(math.isfinite(x) for x in lv10):
            f8 = _safe_corr(c10, lv10)
            f9 = _safe_corr(ret1[i - 9 : i + 1], dlogv[i - 9 : i + 1])
        else:
            f8, f9 = 0.0, 0.0

        # 10: Amihud illiquidity shock relative to trailing 20d
        am_prev = amihud[i - 20 : i]
        am_m = sum(am_prev) / len(am_prev)
        am_s = max(float(np.std(am_prev)), 0.005)
        f10 = _clip((amihud[i] - am_m) / am_s, -3.5, 3.5)

        # 11..12: Alpha191 TS_RANK(Close, 20) & TS_RANK(Vol, 20)
        f11 = _ts_rank_scaled(closes[i - 19 : i + 1])
        f12 = _ts_rank_scaled(vols[i - 19 : i + 1]) if vols[i] > 0 else 0.0

        # 13..15: Day-T Sector ETF, Broad Market, Peer Basket 1d return
        br1 = math.log(bench_c_incl[i] / bench_c_incl[i - 1]) if (
            math.isfinite(bench_c_incl[i]) and math.isfinite(bench_c_incl[i - 1])
            and bench_c_incl[i] > 0 and bench_c_incl[i - 1] > 0
        ) else float("nan")
        bd1 = math.log(broad_c_incl[i] / broad_c_incl[i - 1]) if (
            math.isfinite(broad_c_incl[i]) and math.isfinite(broad_c_incl[i - 1])
            and broad_c_incl[i] > 0 and broad_c_incl[i - 1] > 0
        ) else float("nan")
        pr1_list = []
        pr5_list = []
        for pc in peer_cs_incl:
            if math.isfinite(pc[i]) and math.isfinite(pc[i - 1]) and pc[i] > 0 and pc[i - 1] > 0:
                pr1_list.append(math.log(pc[i] / pc[i - 1]))
            if i >= 5 and math.isfinite(pc[i]) and math.isfinite(pc[i - 5]) and pc[i] > 0 and pc[i - 5] > 0:
                pr5_list.append(math.log(pc[i] / pc[i - 5]))
        pr1 = sum(pr1_list) / len(pr1_list) if pr1_list else float("nan")
        pr5 = sum(pr5_list) / len(pr5_list) if pr5_list else float("nan")

        f13 = _clip(br1 / 0.02, -3.5, 3.5) if math.isfinite(br1) else 0.0
        f14 = _clip(bd1 / 0.015, -3.5, 3.5) if math.isfinite(bd1) else 0.0
        f15 = _clip(pr1 / 0.025, -3.5, 3.5) if math.isfinite(pr1) else 0.0

        # 16..17: Day-T Sector-Neutralized Excess & 5d Peer-Neutralized Residual
        f16 = _clip((ret1[i] - br1) / sig20, -3.5, 3.5) if math.isfinite(br1) else 0.0
        r5_incl = math.log(c_i / closes[i - 5]) if closes[i - 5] > 0 else float("nan")
        f17 = _clip((r5_incl - pr5) / (math.sqrt(5.0) * sig20), -3.5, 3.5) if (math.isfinite(r5_incl) and math.isfinite(pr5)) else 0.0

        out[i] = (
            f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17
        )

    return out, lim_up, lim_dn


def export_tail_v4_dataset(out_path: Path) -> dict[str, Any]:
    """Export 56-D Tail-Close dataset for all 7 stock archetypes + extra panel peers."""
    from forecast_log.db import get_series
    from forecast_log.stock_signals import (
        STOCK_REGISTRY,
        _align_closed_rows,
        _closed_rows_from_series,
        all_required_stock_symbols,
    )
    from train_sector_archetypes import (
        ARCHETYPE_META,
        STOCK_ARCHETYPE,
        build_symbol_feature_panel,
    )
    from train_v3_multistrat_risk import _compute_regime6_for_rows

    syms = set(all_required_stock_symbols()) | {
        "USO", "TLT", "CNY=X", "510880.SS", "512480.SS", "515880.SS",
        "512170.SS", "510300.SS", "AAPL", "QQQ", "SPY", "SOXX", "000001.SS",
        "159915.SZ", "DX-Y.NYB", "HYG", "^TNX", "^VIX", "FXI", "ASHR",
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
        ser = get_series(ROOT, sym)
        rows = _closed_rows_from_series(ser) if ser else []
        if rows:
            for r in rows:
                r["symbol"] = sym
            rows_by_sym[sym] = rows

    def _build_panel_56(
        slug: str, symbol: str, bench: str, broad: str, us_lead: str,
        peers: tuple[str, ...], is_hk: bool, is_target: bool,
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
        n = int(base.get("n", 0))
        if n < 60:
            return None
        rows = rows_by_sym[symbol]
        all_dates = [r["date"] for r in rows]
        ords = [int(r["ord"]) for r in rows]
        reg6_all = _compute_regime6_for_rows(rows)
        bench_c_incl, _, _, _ = _align_closed_rows(all_dates, ords, rows_by_sym.get(bench) or [], strict_before=False)
        broad_c_incl, _, _, _ = _align_closed_rows(all_dates, ords, rows_by_sym.get(broad) or [], strict_before=False)
        peer_cs_incl = [
            _align_closed_rows(all_dates, ords, rows_by_sym.get(ps) or [], strict_before=False)[0]
            for ps in peers
        ]
        tail18_all, lim_up_all, lim_dn_all = compute_tail18_for_rows(rows, bench_c_incl, broad_c_incl, peer_cs_incl)

        # Align strictly to base["dates"] (which trims initial warmup rows)
        d2idx = {d: i for i, d in enumerate(all_dates)}
        base_dates = list(base["dates"])
        keep_idx = [d2idx[d] for d in base_dates]
        m = len(keep_idx)

        all_closes = np.array([float(r["close"]) for r in rows], dtype=np.float64)
        all_highs = np.array([float(r["high"]) if r.get("high") else float(r["close"]) for r in rows], dtype=np.float64)
        all_lows = np.array([float(r["low"]) if r.get("low") else float(r["close"]) for r in rows], dtype=np.float64)
        n_all = len(rows)

        X56 = np.concatenate([base["X"].astype(np.float32), reg6_all[keep_idx], tail18_all[keep_idx]], axis=1)
        closes = all_closes[keep_idx]
        lim_up = lim_up_all[keep_idx]
        lim_dn = lim_dn_all[keep_idx]

        # Tail-Close Targets (entry = Close[T], exit = Close[T+5], Close[T+10], Close[T+20])
        ret5 = np.full(m, np.nan, dtype=np.float32)
        ret5_excess = np.full(m, np.nan, dtype=np.float32)
        ret10 = np.full(m, np.nan, dtype=np.float32)
        ret20 = np.full(m, np.nan, dtype=np.float32)
        peak5 = np.full(m, np.nan, dtype=np.float32)
        min20 = np.full(m, np.nan, dtype=np.float32)
        for pos, i in enumerate(keep_idx):
            c0 = all_closes[i]
            if c0 <= 0:
                continue
            if i + 5 < n_all and all_closes[i + 5] > 0:
                r5 = all_closes[i + 5] / c0 - 1.0
                ret5[pos] = float(r5)
                if math.isfinite(bench_c_incl[i]) and math.isfinite(bench_c_incl[i + 5]) and bench_c_incl[i] > 0:
                    ret5_excess[pos] = float(r5 - (bench_c_incl[i + 5] / bench_c_incl[i] - 1.0))
                else:
                    ret5_excess[pos] = float(r5)
                peak5[pos] = float(np.max(all_highs[i + 1 : i + 6]) / c0 - 1.0)
            if i + 10 < n_all and all_closes[i + 10] > 0:
                ret10[pos] = float(all_closes[i + 10] / c0 - 1.0)
            if i + 20 < n_all and all_closes[i + 20] > 0:
                ret20[pos] = float(all_closes[i + 20] / c0 - 1.0)
                min20[pos] = float(np.min(all_lows[i + 1 : i + 21]) / c0 - 1.0)

        return {
            "slug": slug,
            "symbol": symbol,
            "is_target": is_target,
            "is_hk": is_hk,
            "n": m,
            "dates": base_dates,
            "closes": closes.astype(np.float32),
            "X": X56,
            "lim_up": lim_up,
            "lim_dn": lim_dn,
            "ret5": ret5,
            "ret5_excess": ret5_excess,
            "ret10": ret10,
            "ret20": ret20,
            "peak5": peak5,
            "min20": min20,
        }

    bundle: dict[str, Any] = {"feature_names": list(FEATURE_NAMES_56), "archetypes": {}}
    total_rows = 0
    for arch in STOCK_ARCHETYPES:
        am = ARCHETYPE_META[arch]
        target_slugs = [s for s, a in STOCK_ARCHETYPE.items() if a == arch]
        panels: list[dict[str, Any]] = []
        seen_syms: set[str] = set()
        for slug in target_slugs:
            cfg = STOCK_REGISTRY[slug]
            sym = cfg["symbol"]
            seen_syms.add(sym)
            p = _build_panel_56(
                slug, sym, cfg["bench_symbol"], cfg["broad_symbol"], cfg["us_lead_symbol"],
                tuple(cfg["peers"]), bool(cfg.get("is_hk")), True,
            )
            if p:
                panels.append(p)
                total_rows += p["n"]
        for ps in am["extra_panel_specs"]:
            sym = ps["symbol"]
            if sym in seen_syms:
                continue
            seen_syms.add(sym)
            p = _build_panel_56(
                f"peer_{sym}", sym, ps["bench"], ps["broad"], ps["us_lead"],
                tuple(ps["peers"]), bool(ps.get("is_hk", False)), False,
            )
            if p:
                panels.append(p)
                total_rows += p["n"]
        bundle["archetypes"][arch] = {
            "label": am["label"],
            "curated_features": list(am["curated_features"]) + list(REGIME_6_FEATURES) + list(TAIL_18_FEATURES),
            "panels": panels,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Save compact npz for Colab upload
    arrays: dict[str, Any] = {}
    meta: dict[str, Any] = {"feature_names": list(FEATURE_NAMES_56), "archetypes": {}}
    for arch, ad in bundle["archetypes"].items():
        pmetas = []
        for idx, p in enumerate(ad["panels"]):
            key = f"{arch}__{idx}"
            arrays[f"{key}__X"] = p["X"]
            arrays[f"{key}__closes"] = p["closes"]
            arrays[f"{key}__lim_up"] = p["lim_up"]
            arrays[f"{key}__lim_dn"] = p["lim_dn"]
            arrays[f"{key}__ret5"] = p["ret5"]
            arrays[f"{key}__ret5_excess"] = p["ret5_excess"]
            arrays[f"{key}__ret10"] = p["ret10"]
            arrays[f"{key}__ret20"] = p["ret20"]
            arrays[f"{key}__peak5"] = p["peak5"]
            arrays[f"{key}__min20"] = p["min20"]
            pmetas.append({
                "key": key, "slug": p["slug"], "symbol": p["symbol"],
                "is_target": p["is_target"], "is_hk": p["is_hk"],
                "n": p["n"], "dates": p["dates"],
            })
        meta["archetypes"][arch] = {
            "label": ad["label"],
            "curated_features": ad["curated_features"],
            "panels": pmetas,
        }
    arrays["meta_json"] = np.array(json.dumps(meta, ensure_ascii=False))
    np.savez_compressed(out_path, **arrays)
    print(f"Exported Tail-Close V4 56-D dataset -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, {total_rows} rows)")
    return bundle


def _rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(a), dtype=np.float64)
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if np.sum(m) < 30:
        return 0.0
    rx = _rankdata(x[m])
    ry = _rankdata(y[m])
    rx -= rx.mean()
    ry -= ry.mean()
    den = math.sqrt(float(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / den) if den > 1e-12 else 0.0


def run_stage1_ic_audit(bundle: dict[str, Any]) -> None:
    """Stage 1 Single-Factor RankIC / ICIR / Sector-Neutral IC audit strictly on 2022-2024 DEV!"""
    print("\n" + "=" * 95)
    print("STAGE 1 SINGLE-FACTOR AUDIT (STRICTLY 2022-01-01 .. 2024-12-31 DEV — 2025-2026 LOCKED!)")
    print("=" * 95)

    # Collect target A-share panels in DEV (excluding limit-up days where buy is unreachable)
    rows_X = []
    rows_y5 = []
    rows_y5ex = []
    rows_y10 = []
    rows_q = []  # quarter bucket for ICIR
    for arch, ad in bundle["archetypes"].items():
        if arch == "hk_ai_tech":
            continue
        for p in ad["panels"]:
            if not p["is_target"]:
                continue
            X = p["X"]
            for i, d in enumerate(p["dates"]):
                if not ("2022-01-01" <= d <= "2024-12-31"):
                    continue
                if p["lim_up"][i] == 1:
                    continue
                if not math.isfinite(p["ret5"][i]):
                    continue
                rows_X.append(X[i])
                rows_y5.append(p["ret5"][i])
                rows_y5ex.append(p["ret5_excess"][i])
                rows_y10.append(p["ret10"][i] if math.isfinite(p["ret10"][i]) else np.nan)
                rows_q.append(d[:4] + "-Q" + str((int(d[5:7]) - 1) // 3 + 1))

    X_dev = np.array(rows_X, dtype=np.float64)
    y5 = np.array(rows_y5, dtype=np.float64)
    y5ex = np.array(rows_y5ex, dtype=np.float64)
    y10 = np.array(rows_y10, dtype=np.float64)
    qs = sorted(set(rows_q))
    q_arr = np.array(rows_q)

    print(f"Dev A-share tradable target samples: N={len(X_dev)} across {len(qs)} quarters (limit-up skipped)")

    stats = []
    for j, name in enumerate(FEATURE_NAMES_56):
        col = X_dev[:, j]
        ic5 = _spearman(col, y5)
        ic5_ex = _spearman(col, y5ex)
        ic10 = _spearman(col, y10)
        q_ics = [_spearman(col[q_arr == q], y5[q_arr == q]) for q in qs]
        q_mean = float(np.mean(q_ics))
        q_std = max(float(np.std(q_ics)), 1e-6)
        icir = q_mean / q_std
        pos_q = sum(1 for v in q_ics if (v > 0 if ic5 >= 0 else v < 0))
        grp = "TAIL18" if j >= 38 else ("REG6" if j >= 32 else "BASE32")
        stats.append((abs(ic5), name, grp, ic5, ic5_ex, ic10, icir, pos_q, len(qs), j))

    stats.sort(reverse=True)
    print(f"\n{'Rank':>4s} {'Feature':<20s} {'Group':<6s} | {'RankIC(5d)':>10s} {'SecNeutIC':>10s} {'IC(10d)':>8s} {'Q-ICIR':>8s} {'Consistency':>11s}")
    print("-" * 86)
    for rk, (_, name, grp, ic5, ic5_ex, ic10, icir, pos_q, nq, _) in enumerate(stats[:30], 1):
        star = " ★" if grp == "TAIL18" else ""
        print(f"{rk:4d} {name:<20s} {grp:<6s} | {ic5:+10.4f} {ic5_ex:+10.4f} {ic10:+8.4f} {icir:+8.2f} {pos_q:2d}/{nq} ({pos_q/nq*100:4.0f}%){star}")

    # Show ALL 18 TAIL features specifically
    print("\n--- ALL 18 DAY-T TAIL-CLOSE FEATURES (Dev 2022-2024) ---")
    tail_stats = [s for s in stats if s[2] == "TAIL18"]
    for rk, (_, name, grp, ic5, ic5_ex, ic10, icir, pos_q, nq, j) in enumerate(tail_stats, 1):
        # Max abs correlation with BASE32+REG6
        corrs = [abs(float(np.corrcoef(X_dev[:, j], X_dev[:, k])[0, 1])) for k in range(38) if np.std(X_dev[:, k]) > 1e-8]
        max_c = max(corrs) if corrs else 0.0
        print(f"{rk:2d}. {name:<18s} | IC5={ic5:+.4f} SecNeut={ic5_ex:+.4f} IC10={ic10:+.4f} ICIR={icir:+.2f} Q={pos_q:2d}/{nq} | maxCorr(PreOpen)={max_c:.2f}")

    # Per-archetype IC comparison: best pre-open linear vs best tail-close linear on DEV
    print("\n--- DEV 2022-2024: Simple Ridge Walk-Forward Preview (Pre-Open 38-D vs Tail-Close 56-D) ---")
    for arch in STOCK_ARCHETYPES:
        if arch == "hk_ai_tech":
            continue
        ad = bundle["archetypes"][arch]
        tr_X, tr_y, dv_X, dv_y, dv_yex = [], [], [], [], []
        for p in ad["panels"]:
            for i, d in enumerate(p["dates"]):
                if p["lim_up"][i] == 1 or not math.isfinite(p["ret5"][i]):
                    continue
                if d <= "2021-12-15":
                    tr_X.append(p["X"][i]); tr_y.append(p["ret5"][i])
                elif p["is_target"] and "2022-01-01" <= d <= "2024-12-31":
                    dv_X.append(p["X"][i]); dv_y.append(p["ret5"][i]); dv_yex.append(p["ret5_excess"][i])
        if len(tr_X) < 100 or len(dv_X) < 50:
            continue
        tr_X = np.array(tr_X); tr_y = np.clip(np.array(tr_y), -0.25, 0.25)
        dv_X = np.array(dv_X); dv_y = np.array(dv_y); dv_yex = np.array(dv_yex)
        res = []
        for label, cols in [("Pre38", slice(0, 38)), ("Tail18", slice(38, 56)), ("All56", slice(0, 56))]:
            Xtr = tr_X[:, cols]; Xdv = dv_X[:, cols]
            mu = Xtr.mean(0); sd = np.maximum(Xtr.std(0), 1e-4)
            Ztr = (Xtr - mu) / sd; Zdv = (Xdv - mu) / sd
            w = np.linalg.solve(Ztr.T @ Ztr + 300.0 * np.eye(Ztr.shape[1]), Ztr.T @ tr_y)
            pred = Zdv @ w
            ic = _spearman(pred, dv_y)
            ic_ex = _spearman(pred, dv_yex)
            top = dv_y[pred >= np.quantile(pred, 0.85)]
            res.append(f"{label}: IC={ic:+.4f} SecIC={ic_ex:+.4f} Top15%={top.mean()*100:+.2f}%")
        print(f"  {arch:<28s} | " + " | ".join(res))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["audit", "export"], default="audit")
    parser.add_argument("--out", default="artifacts/ml_champion/tail_v4_dataset.npz")
    args, _ = parser.parse_known_args()
    out_p = ROOT / args.out
    bundle = export_tail_v4_dataset(out_p)
    if args.mode == "audit":
        run_stage1_ic_audit(bundle)


if __name__ == "__main__":
    main()
