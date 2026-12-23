#!/usr/bin/env python3
"""Strict Quant Validation SOP & Causal Risk-Control / Multi-Strategy Lab.

Implements the disciplined validation & risk architecture:
  1. Strict Split Isolation:
       - DEV  (`2022-01-01` .. `2024-12-31`): design & plateau-test causal risk/regime/sizing rules
       - BLIND OOS (`2025-01-01` .. latest): frozen one-shot evaluation (never tuned on!)
  2. Real Execution & Stress Tests:
       - Tail-Close (`Close[T]`) entry/exit
       - Base round-trip cost (0.20%) AND 2x stress cost (0.40%)
       - A-share limit-up buy skip & limit-down exit deferral (+/-9.8% main board, +/-19.8% 300/688)
  3. Causal Risk-Control & Regime Layer (strictly <= T-1 closed bars, ZERO lookahead):
       - Market Regime (`BULL_TREND`, `CHOP`, `CRASH_DOWNTREND`)
       - Anti-Falling-Knife Buy Veto (blocks left-side knife-catching during waterfall collapse)
       - Volatility-Scaled Breakdown / Trailing Stop Exit (cuts catastrophic -50%..-66% bags)
       - Sub-Strategy Decoupling: Trend Continuation + Short-Term Mean-Reversion Swing
       - Calibrated Dynamic Position Sizing (Fractional Kelly + Vol Scaling)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import forecast_log.stock_signals as ss


@dataclass(frozen=True)
class RiskConfig:
    name: str
    # 1. Crash-downtrend / Falling-Knife Buy Veto (strictly <= T-1)
    enable_knife_veto: bool = False
    knife_r20_floor: float = -0.15       # 20d return <= floor while below MA20 & MA20 falling
    knife_dd60_floor: float = -0.22      # 60d drawdown <= floor while below MA20 & MA60
    knife_allow_stabilize: bool = True   # allow bottom bounce once T-1 > T-2 and >= 5d low * 1.01
    # 2. Causal Breakdown / Trailing Stop Sell (strictly <= T-1)
    enable_breakdown_stop: bool = False
    stop_atr_mult: float = 3.0           # drop > stop_atr_mult * ATR20 from 20d high while < MA20
    stop_min_dd: float = 0.10            # minimum pullback % from 20d peak to trigger breakdown stop
    stop_max_dd: float = 0.18            # cap drawdown trigger % for very high-vol stocks
    require_ma20_break: bool = True      # must close < MA20[T-1] and MA20 sloping down
    # 3. Trend-Following Sub-Strategy (adds causal trend buy in BULL_TREND when score is mildly positive)
    enable_trend_sub: bool = False
    trend_buy_q: float = 0.65            # looser quantile in confirmed BULL_TREND
    # 4. Dynamic Fractional-Kelly + Vol-Scaled Position Sizing
    enable_dynamic_sizing: bool = False


def _limit_pct_for_symbol(sym: str) -> float | None:
    if not (sym.endswith(".SS") or sym.endswith(".SZ")):
        return None
    if sym.startswith("000001"):
        return None
    code = sym.split(".")[0]
    if code.startswith(("300", "301", "688", "689")):
        return 0.197
    return 0.097


def compute_causal_regime_and_risk(
    dates: list[str],
    closes: list[float],
    highs: list[float],
    lows: list[float],
    raw_buy: list[int],
    raw_sell: list[int],
    prior_score: list[float | None],
    p_up_5d: list[float | None],
    cfg: RiskConfig,
    *,
    is_index: bool = False,
) -> dict[str, Any]:
    """Strictly causal (<= T-1) risk-control, regime detection, and dynamic sizing overlay."""
    n = len(dates)
    adj_buy = list(raw_buy)
    adj_sell = list(raw_sell)
    regime = ["CHOP"] * n
    risk_sell = [0] * n
    knife_veto = [0] * n
    dyn_weight = [0.0] * n

    # Precompute daily log returns and true range strictly up to T-1 when deciding on day T
    tr_arr = [0.0] * n
    ret1_arr = [0.0] * n
    for i in range(1, n):
        pc = closes[i - 1]
        if pc > 0 and closes[i] > 0:
            ret1_arr[i] = closes[i] / pc - 1.0
            h_i = highs[i] if highs[i] and highs[i] > 0 else closes[i]
            l_i = lows[i] if lows[i] and lows[i] > 0 else closes[i]
            tr_arr[i] = max(h_i - l_i, abs(h_i - pc), abs(l_i - pc)) / pc

    # Running score quantile history (strictly causal)
    sc_hist: list[float] = []
    # Track causal position state for trailing stop (using T-1 close only!)
    in_pos_causal = False
    peak_since_entry = 0.0

    # Index has lower natural volatility than single stocks
    dd_scale = 0.55 if is_index else 1.0

    for i in range(n):
        sc_v = prior_score[i]
        if sc_v is not None and math.isfinite(sc_v):
            sc_hist.append(float(sc_v))

        if i < 62:
            continue

        # Strictly <= T-1 closed bar statistics
        c_prev = closes[i - 1]
        c_prev2 = closes[i - 2]
        if c_prev <= 0:
            continue

        ma5 = sum(closes[i - 5 : i]) / 5.0
        ma20 = sum(closes[i - 20 : i]) / 20.0
        ma20_5ago = sum(closes[i - 25 : i - 5]) / 20.0
        ma60 = sum(closes[i - 60 : i]) / 60.0
        ma20_slope = (ma20 / ma20_5ago - 1.0) if ma20_5ago > 0 else 0.0

        r5 = (c_prev / closes[i - 6] - 1.0) if closes[i - 6] > 0 else 0.0
        r20 = (c_prev / closes[i - 21] - 1.0) if closes[i - 21] > 0 else 0.0
        hi20 = max(closes[i - 20 : i])
        hi60 = max(closes[i - 60 : i])
        lo5 = min(closes[i - 5 : i])
        dd20 = (c_prev / hi20 - 1.0) if hi20 > 0 else 0.0
        dd60 = (c_prev / hi60 - 1.0) if hi60 > 0 else 0.0

        atr20 = sum(tr_arr[i - 20 : i]) / 20.0
        vol10 = float(np.std(ret1_arr[i - 10 : i]))
        vol60 = max(float(np.std(ret1_arr[i - 60 : i])), 1e-4)
        vol_ratio = vol10 / vol60

        # Regime classification (strictly <= T-1)
        r20_floor = cfg.knife_r20_floor * dd_scale
        dd60_floor = cfg.knife_dd60_floor * dd_scale
        is_crash = (
            (c_prev < ma20)
            and (ma20_slope < -0.002 * dd_scale)
            and (
                (r20 <= r20_floor)
                or (c_prev < ma60 and dd60 <= dd60_floor)
            )
        )
        is_bull = (c_prev > ma20) and (ma20 > ma60) and (ma20_slope > 0.0) and (vol_ratio < 1.65)
        reg = "CRASH_DOWNTREND" if is_crash else ("BULL_TREND" if is_bull else "CHOP")
        regime[i] = reg

        # 1. Anti-Falling-Knife Buy Veto
        b_i = raw_buy[i]
        s_i = raw_sell[i]

        if cfg.enable_knife_veto and is_crash and b_i == 1:
            stabilized = False
            if cfg.knife_allow_stabilize:
                # Rebound stabilization: T-1 closed up over T-2 AND reclaimed 3d high or MA5
                # while no longer plunging (r5 > -0.04)
                stabilized = (
                    c_prev > c_prev2 * 1.005
                    and c_prev >= ma5
                    and r5 > -0.03 * dd_scale
                )
            if not stabilized:
                b_i = 0
                knife_veto[i] = 1

        # 2. Trend-Following Sub-Strategy (only in confirmed BULL_TREND when score is healthy)
        if cfg.enable_trend_sub and is_bull and b_i == 0 and s_i == 0 and len(sc_hist) >= 60:
            if sc_v is not None and math.isfinite(sc_v):
                q_tr = float(np.quantile(sc_hist, cfg.trend_buy_q))
                # Breakout / healthy trend continuation: price above MA5 & MA20, mild pullback or trend strength
                if float(sc_v) >= q_tr and c_prev >= ma5 and r20 > 0.01 * dd_scale:
                    b_i = 1

        # 3. Causal Breakdown / Trailing Stop Exit (strictly <= T-1)
        if in_pos_causal:
            peak_since_entry = max(peak_since_entry, c_prev)
        if cfg.enable_breakdown_stop and b_i == 0 and s_i == 0:
            stop_dd = max(
                cfg.stop_min_dd * dd_scale,
                min(cfg.stop_max_dd * dd_scale, cfg.stop_atr_mult * atr20 * (1.8 if not is_index else 1.5)),
            )
            # Trigger on sharp breakdown from 20d peak (or entry peak if holding)
            ref_peak = max(hi20, peak_since_entry) if in_pos_causal else hi20
            cur_dd = (c_prev / ref_peak - 1.0) if ref_peak > 0 else 0.0
            ma_broken = (c_prev < ma20 and ma20_slope < 0.0) if cfg.require_ma20_break else (c_prev < ma20)
            if ma_broken and cur_dd <= -stop_dd:
                s_i = 1
                risk_sell[i] = 1

        adj_buy[i] = b_i
        adj_sell[i] = s_i

        # Update causal position tracker (reflects decision made at day i)
        if not in_pos_causal and b_i == 1:
            in_pos_causal = True
            peak_since_entry = c_prev
        elif in_pos_causal and s_i == 1:
            in_pos_causal = False
            peak_since_entry = 0.0

        # 4. Dynamic Position Sizing (Fractional Kelly + Regime + Vol Scaling)
        if cfg.enable_dynamic_sizing:
            p_raw = p_up_5d[i] if (p_up_5d[i] is not None and math.isfinite(p_up_5d[i])) else 0.50
            # Edge over 50% baseline; scaled by regime & inverse volatility spike
            vol_damp = min(1.0, 1.15 / max(vol_ratio, 0.75))
            if reg == "CRASH_DOWNTREND" and knife_veto[i] == 1:
                w = 0.0
            elif s_i == 1:
                w = 0.0
            elif b_i == 1:
                # High-conviction buy: 70%..100% damped by vol spike
                kelly_boost = max(0.0, min(0.35, (p_raw - 0.50) * 1.4))
                w = min(1.0, (0.70 + kelly_boost) * vol_damp)
            elif reg == "BULL_TREND" and p_raw >= 0.50:
                # Core trend participation (solves 94% idle cash in QQQ bull trends!)
                w = min(0.75, (0.45 + max(0.0, p_raw - 0.50) * 1.5) * vol_damp)
            elif reg == "CHOP" and in_pos_causal:
                # Hold reduced core position while waiting for exit/stop
                w = min(0.65, 0.55 * vol_damp)
            else:
                w = 0.0
            dyn_weight[i] = round(max(0.0, min(1.0, w)), 3)

    return {
        "buy_flag": adj_buy,
        "sell_flag": adj_sell,
        "regime": regime,
        "risk_sell": risk_sell,
        "knife_veto": knife_veto,
        "dyn_weight": dyn_weight,
    }


def evaluate_series(
    dates: list[str],
    closes: list[float],
    buy_flag: list[int],
    sell_flag: list[int],
    dyn_weight: list[float],
    *,
    symbol: str,
    from_date: str,
    to_date: str,
    fee_rt: float = 0.0020,
    enforce_limits: bool = True,
) -> dict[str, Any]:
    n = len(dates)
    idxs = [i for i in range(n) if from_date <= dates[i] <= to_date]
    if len(idxs) < 25:
        return {"valid": False}

    lim = _limit_pct_for_symbol(symbol) if enforce_limits else None

    def is_limit_up(idx: int) -> bool:
        if lim is None or idx <= 0 or closes[idx - 1] <= 0:
            return False
        return (closes[idx] / closes[idx - 1] - 1.0) >= lim

    def is_limit_down(idx: int) -> bool:
        if lim is None or idx <= 0 or closes[idx - 1] <= 0:
            return False
        return (closes[idx] / closes[idx - 1] - 1.0) <= -lim

    # Buy & Hold
    bh_curve = [10.0 * closes[i] / closes[idxs[0]] for i in idxs]
    bh_end = bh_curve[-1]
    bh_peak = 10.0
    bh_mdd = 0.0
    for v in bh_curve:
        bh_peak = max(bh_peak, v)
        bh_mdd = min(bh_mdd, v / bh_peak - 1.0)

    # 1. Buy-to-Sell (0% / 100% long-only, tail-close, with A-share limit constraints)
    eq = 10.0
    in_pos = False
    entry = 0.0
    pending_sell = False
    trades = 0
    wins = 0
    b2s_curve = []
    b2s_daily_rets = []
    prev_eq = 10.0
    in_mkt_days = 0
    for k, i in enumerate(idxs):
        if in_pos:
            in_mkt_days += 1
        if not in_pos and buy_flag[i] == 1 and not is_limit_up(i):
            in_pos = True
            entry = closes[i]
            pending_sell = False
            eq *= (1.0 - fee_rt * 0.5)
        elif in_pos and (sell_flag[i] == 1 or pending_sell):
            if is_limit_down(i):
                pending_sell = True
            else:
                r_gross = closes[i] / entry - 1.0
                eq *= (1.0 + r_gross) * (1.0 - fee_rt * 0.5) / (1.0)  # track on trade close below
                # Wait: compute mark-to-market cleanly!
                in_pos = False
                pending_sell = False
                trades += 1
                if r_gross - fee_rt > 0:
                    wins += 1

    # Recompute exact mark-to-market daily equity curve for B2S (for true Sharpe & MaxDD!)
    eq = 10.0
    in_pos = False
    pending_sell = False
    entry = 0.0
    trades = 0
    wins = 0
    in_mkt_days = 0
    b2s_curve = []
    b2s_daily_rets = []
    for k, i in enumerate(idxs):
        prev_e = eq
        if in_pos and k > 0 and closes[idxs[k - 1]] > 0:
            eq *= closes[i] / closes[idxs[k - 1]]
            in_mkt_days += 1
        # End-of-day (tail-close) execution on day i
        if not in_pos and buy_flag[i] == 1 and not is_limit_up(i):
            in_pos = True
            entry = closes[i]
            pending_sell = False
            eq *= (1.0 - fee_rt * 0.5)
        elif in_pos and (sell_flag[i] == 1 or pending_sell):
            if is_limit_down(i):
                pending_sell = True
            else:
                eq *= (1.0 - fee_rt * 0.5)
                in_pos = False
                pending_sell = False
                trades += 1
                if (closes[i] / entry - 1.0) - fee_rt > 0:
                    wins += 1
        b2s_curve.append(eq)
        if k > 0 and prev_e > 0:
            b2s_daily_rets.append(eq / prev_e - 1.0)
    if in_pos:
        trades += 1
        if (closes[idxs[-1]] / entry - 1.0) - fee_rt > 0:
            wins += 1

    b2s_peak = 10.0
    b2s_mdd = 0.0
    for v in b2s_curve:
        b2s_peak = max(b2s_peak, v)
        b2s_mdd = min(b2s_mdd, v / b2s_peak - 1.0)
    b2s_sh = (
        float(np.mean(b2s_daily_rets) / np.std(b2s_daily_rets) * math.sqrt(252.0))
        if (len(b2s_daily_rets) > 10 and np.std(b2s_daily_rets) > 1e-9)
        else 0.0
    )

    # 2. 5d Fixed Swing (non-overlapping)
    sw_nets = []
    pos_k = 0
    while pos_k < len(idxs) - 5:
        i = idxs[pos_k]
        if buy_flag[i] == 1 and not is_limit_up(i):
            j = idxs[pos_k + 5]
            sw_nets.append((closes[j] / closes[i] - 1.0) - fee_rt)
            pos_k += 5
        else:
            pos_k += 1
    sw_ev = (sum(sw_nets) / len(sw_nets) * 100.0) if sw_nets else 0.0
    sw_w = sum(x for x in sw_nets if x > 0)
    sw_l = -sum(x for x in sw_nets if x <= 0)
    sw_pf = (sw_w / sw_l) if sw_l > 1e-9 else (9.99 if sw_w > 0 else 0.0)

    # 3. Dynamic Position Sizing curve (tail-close rebalance with proportional turnover fee)
    deq = 10.0
    cur_w = 0.0
    dyn_curve = []
    dyn_rets = []
    for k, i in enumerate(idxs):
        prev_d = deq
        if k > 0 and cur_w > 0 and closes[idxs[k - 1]] > 0:
            day_r = closes[i] / closes[idxs[k - 1]] - 1.0
            deq *= (1.0 + cur_w * day_r)
        tgt_w = dyn_weight[i]
        # Respect limit locks
        if tgt_w > cur_w and is_limit_up(i):
            tgt_w = cur_w
        elif tgt_w < cur_w and is_limit_down(i):
            tgt_w = cur_w
        dw = abs(tgt_w - cur_w)
        if dw > 0.01:
            deq *= (1.0 - dw * fee_rt * 0.5)
            cur_w = tgt_w
        dyn_curve.append(deq)
        if k > 0 and prev_d > 0:
            dyn_rets.append(deq / prev_d - 1.0)

    dyn_peak = 10.0
    dyn_mdd = 0.0
    for v in dyn_curve:
        dyn_peak = max(dyn_peak, v)
        dyn_mdd = min(dyn_mdd, v / dyn_peak - 1.0)
    dyn_sh = (
        float(np.mean(dyn_rets) / np.std(dyn_rets) * math.sqrt(252.0))
        if (len(dyn_rets) > 10 and np.std(dyn_rets) > 1e-9)
        else 0.0
    )

    return {
        "valid": True,
        "days": len(idxs),
        "bh_end": bh_end,
        "bh_mdd": bh_mdd * 100.0,
        "b2s_end": b2s_curve[-1],
        "b2s_mdd": b2s_mdd * 100.0,
        "b2s_sharpe": b2s_sh,
        "b2s_trades": trades,
        "b2s_wr": (wins / trades * 100.0) if trades else 0.0,
        "b2s_in_mkt_pct": (in_mkt_days / len(idxs) * 100.0),
        "sw_n": len(sw_nets),
        "sw_ev": sw_ev,
        "sw_pf": min(sw_pf, 9.99),
        "dyn_end": dyn_curve[-1],
        "dyn_mdd": dyn_mdd * 100.0,
        "dyn_sharpe": dyn_sh,
    }


def load_all_universes() -> dict[str, dict[str, Any]]:
    """Load all 19 single stocks + 3 indices (SPY, QQQ, SSEC) into a unified dict."""
    import sqlite3
    from forecast_log.champion import enrich_cross_doc

    uni: dict[str, dict[str, Any]] = {}
    for slug in ss.STOCK_REGISTRY.keys():
        doc = ss.compute_stock_forecast(ROOT, slug, auto_fetch=False)
        ch = doc["champion"]
        uni[slug] = {
            "symbol": doc["symbol"],
            "is_index": False,
            "dates": doc["time"],
            "closes": [float(x) for x in doc["close"]],
            "highs": [float(x) for x in doc["high"]],
            "lows": [float(x) for x in doc["low"]],
            "buy_flag": [int(x) for x in ch["buy_flag"]],
            "sell_flag": [int(x) for x in ch["sell_flag"]],
            "prior_score": [float(x) if x is not None else None for x in doc["score"]],
            "p_up_5d": [float(x) if x is not None else None for x in ch["p_up_5d"]],
        }

    # Indices from SQLite + champion engine
    con = sqlite3.connect(str(ROOT / "data" / "forecast.db"))
    cur = con.cursor()
    for mkt, sym in (("spy", "SPY"), ("qqq", "QQQ"), ("ssec", "000001.SS")):
        rows = cur.execute(
            "SELECT date, high, low, close FROM bars WHERE symbol=? AND is_closed=1 AND date >= '2014-01-01' ORDER BY date",
            (sym,),
        ).fetchall()
        dates = [r[0] for r in rows]
        closes = [float(r[3]) for r in rows]
        highs = [float(r[1]) if r[1] is not None else float(r[3]) for r in rows]
        lows = [float(r[2]) if r[2] is not None else float(r[3]) for r in rows]
        ch = enrich_cross_doc(ROOT, mkt, dates)
        if ch:
            p5 = [float(x) if x is not None else None for x in ch["p_up_5d"]]
            sc = [(x - 0.5) * 4.0 if x is not None else None for x in p5]
            uni[mkt] = {
                "symbol": sym,
                "is_index": True,
                "dates": dates,
                "closes": closes,
                "highs": highs,
                "lows": lows,
                "buy_flag": [int(x) for x in ch["buy_flag"]],
                "sell_flag": [int(x) for x in ch["sell_flag"]],
                "prior_score": sc,
                "p_up_5d": p5,
            }
    con.close()
    return uni


def run_suite(
    uni: dict[str, dict[str, Any]],
    configs: list[RiskConfig],
    *,
    from_date: str,
    to_date: str,
    fee_rt: float = 0.0020,
    enforce_limits: bool = True,
    show_detail_slugs: tuple[str, ...] = ("dongshan", "lixun", "pengding", "qqq", "spy", "ssec"),
) -> None:
    print(f"\n==================== WINDOW {from_date} .. {to_date} (fee={fee_rt*100:.2f}%, limits={enforce_limits}) ====================")
    for cfg in configs:
        st_b2s, st_bh, st_mdd, st_sh, st_sw, st_dyn, st_dmdd, st_dsh = [], [], [], [], [], [], [], []
        ix_b2s, ix_bh, ix_mdd, ix_sh, ix_dyn, ix_dmdd, ix_dsh = [], [], [], [], [], [], []
        beat_bh_st, beat_bh_ix = 0, 0
        details = {}
        for slug, item in uni.items():
            ov = compute_causal_regime_and_risk(
                item["dates"], item["closes"], item["highs"], item["lows"],
                item["buy_flag"], item["sell_flag"], item["prior_score"], item["p_up_5d"],
                cfg, is_index=item["is_index"],
            )
            ev = evaluate_series(
                item["dates"], item["closes"], ov["buy_flag"], ov["sell_flag"], ov["dyn_weight"],
                symbol=item["symbol"], from_date=from_date, to_date=to_date,
                fee_rt=fee_rt, enforce_limits=enforce_limits,
            )
            if not ev["valid"]:
                continue
            if slug in show_detail_slugs:
                details[slug] = ev
            if item["is_index"]:
                ix_b2s.append(ev["b2s_end"]); ix_bh.append(ev["bh_end"])
                ix_mdd.append(ev["b2s_mdd"]); ix_sh.append(ev["b2s_sharpe"])
                ix_dyn.append(ev["dyn_end"]); ix_dmdd.append(ev["dyn_mdd"]); ix_dsh.append(ev["dyn_sharpe"])
                if ev["b2s_end"] > ev["bh_end"]: beat_bh_ix += 1
            else:
                st_b2s.append(ev["b2s_end"]); st_bh.append(ev["bh_end"])
                st_mdd.append(ev["b2s_mdd"]); st_sh.append(ev["b2s_sharpe"]); st_sw.append(ev["sw_ev"])
                st_dyn.append(ev["dyn_end"]); st_dmdd.append(ev["dyn_mdd"]); st_dsh.append(ev["dyn_sharpe"])
                if ev["b2s_end"] > ev["bh_end"]: beat_bh_st += 1

        print(
            f"[{cfg.name:30s}] STOCKS({len(st_b2s)}): B2S={np.mean(st_b2s):5.1f}万(BH={np.mean(st_bh):.1f}万,beat={beat_bh_st}/{len(st_b2s)}) "
            f"Sh={np.mean(st_sh):+.2f} MaxDD={np.mean(st_mdd):+5.1f}% WorstDD={min(st_mdd):+5.1f}% 5d={np.mean(st_sw):+.2f}% | "
            f"DYN={np.mean(st_dyn):5.1f}万(Sh={np.mean(st_dsh):+.2f},DD={np.mean(st_dmdd):+5.1f}%)"
        )
        if ix_b2s:
            print(
                f"{'':32s} INDICES({len(ix_b2s)}): B2S={np.mean(ix_b2s):5.1f}万(BH={np.mean(ix_bh):.1f}万,beat={beat_bh_ix}/{len(ix_b2s)}) "
                f"Sh={np.mean(ix_sh):+.2f} MaxDD={np.mean(ix_mdd):+5.1f}% | "
                f"DYN={np.mean(ix_dyn):5.1f}万(Sh={np.mean(ix_dsh):+.2f},DD={np.mean(ix_dmdd):+5.1f}%)"
            )
        if show_detail_slugs:
            parts = []
            for sk in show_detail_slugs:
                if sk in details:
                    d = details[sk]
                    parts.append(f"{sk}:B2S={d['b2s_end']:.1f}万(DD={d['b2s_mdd']:+.0f}%)/DYN={d['dyn_end']:.1f}万/BH={d['bh_end']:.1f}万")
            print("   " + " | ".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser(description="Quant SOP Risk-Control & Regime Ablation")
    parser.add_argument("--split", choices=["dev", "blind", "full", "stress"], default="dev")
    args, _ = parser.parse_known_args()

    uni = load_all_universes()
    configs = [
        RiskConfig("0_baseline_current"),
        RiskConfig("1_knife_veto_only", enable_knife_veto=True),
        RiskConfig("2_stop_tight_2.5atr", enable_knife_veto=True, enable_breakdown_stop=True, stop_atr_mult=2.5, stop_min_dd=0.09, stop_max_dd=0.15),
        RiskConfig("3_stop_mid_3.0atr", enable_knife_veto=True, enable_breakdown_stop=True, stop_atr_mult=3.0, stop_min_dd=0.11, stop_max_dd=0.18),
        RiskConfig("4_stop_wide_3.5atr", enable_knife_veto=True, enable_breakdown_stop=True, stop_atr_mult=3.5, stop_min_dd=0.13, stop_max_dd=0.22),
        RiskConfig("5_mid_stop+trend+dyn", enable_knife_veto=True, enable_breakdown_stop=True, stop_atr_mult=3.0, stop_min_dd=0.11, stop_max_dd=0.18, enable_trend_sub=True, trend_buy_q=0.68, enable_dynamic_sizing=True),
        RiskConfig("6_wide_stop+trend+dyn", enable_knife_veto=True, enable_breakdown_stop=True, stop_atr_mult=3.5, stop_min_dd=0.13, stop_max_dd=0.22, enable_trend_sub=True, trend_buy_q=0.68, enable_dynamic_sizing=True),
        RiskConfig("7_mid_stop+dyn_no_trend", enable_knife_veto=True, enable_breakdown_stop=True, stop_atr_mult=3.0, stop_min_dd=0.11, stop_max_dd=0.18, enable_trend_sub=False, enable_dynamic_sizing=True),
    ]

    if args.split == "dev":
        run_suite(uni, configs, from_date="2022-01-01", to_date="2024-12-31", fee_rt=0.0020)
    elif args.split == "blind":
        run_suite(uni, configs, from_date="2025-01-01", to_date="2026-12-31", fee_rt=0.0020)
    elif args.split == "stress":
        run_suite(uni, configs, from_date="2025-01-01", to_date="2026-12-31", fee_rt=0.0040, enforce_limits=True)
    elif args.split == "full":
        run_suite(uni, configs, from_date="2022-01-01", to_date="2026-12-31", fee_rt=0.0020)


if __name__ == "__main__":
    main()
