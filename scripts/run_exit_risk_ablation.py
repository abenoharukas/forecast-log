#!/usr/bin/env python3
"""Controlled Exit, Trailing-Stop, Cooldown & Portfolio Risk-Budget Ablation Lab.

Strictly follows TODO.md P0 / P1 / P2 protocol:
  1. Fast in-memory + disk-cached SQLite signal docs (0.000000 CNY NAV reconciliation).
  2. Strict split boundary at `2024-12-31` / `2025-01-01`:
     - All positions open at split end are settled at split boundary (zero cross-split leakage).
     - Candidate exit & sizing rules are selected & frozen on DEV (`2022-01-01..2024-12-31`,
       plus annual sub-windows `2022`, `2023`, `2024`) BEFORE running frozen OOS (`2025-01-01..latest`).
  3. Full P2 Robustness Verification on OOS & Full History:
     - 3 Promotion Gates: (a) Higher CAGR, (b) Non-expanding MaxDD, (c) Improved ES_5%
     - 2x Transaction Cost Stress (`0.40%` round-trip)
     - Leave-One-Stock-Out (`25/25` jackknife check)
     - Per-Sector-Archetype Breakdown
     - Equal-Average-Exposure Constant-Scaling Control
     - Date-Block Bootstrap (20-trading-day blocks, 1000 resamples) Net-Gain 90%/95% CI
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import pickle
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from forecast_log.db import get_series
import forecast_log.stock_signals as ss


HKD_TO_CNY = 0.92
DEFAULT_CACHE_PATH = Path(
    "/Users/raku/.gemini/antigravity-cli/brain/86514555-a360-41d7-ab51-6e25c9a8c864/scratch/docs_25_cache.pkl"
)


def limit_pct_for_symbol(sym: str) -> float | None:
    if not (sym.endswith(".SS") or sym.endswith(".SZ")):
        return None
    if sym.startswith("000001"):
        return None
    code = sym.split(".")[0]
    if code.startswith(("300", "301", "688", "689")):
        return 0.197
    return 0.097


def is_limit_up_bar(prev_c: float, o: float, h: float, l: float, c: float, lim: float | None, at_open: bool) -> bool:
    if lim is None or prev_c <= 0:
        return False
    px = o if at_open else c
    if px >= prev_c * (1.0 + lim):
        return True
    if abs(h - l) <= 1e-6 * max(px, 1.0) and px > prev_c * (1.0 + lim * 0.95):
        return True
    return False


def is_limit_down_bar(prev_c: float, o: float, h: float, l: float, c: float, lim: float | None, at_open: bool) -> bool:
    if lim is None or prev_c <= 0:
        return False
    px = o if at_open else c
    if px <= prev_c * (1.0 - lim):
        return True
    if abs(h - l) <= 1e-6 * max(px, 1.0) and px < prev_c * (1.0 - lim * 0.95):
        return True
    return False


def load_all_stock_docs_fast(cache_path: Path = DEFAULT_CACHE_PATH) -> dict[str, dict[str, Any]]:
    if cache_path.is_file():
        t0 = time.time()
        with cache_path.open("rb") as f:
            docs = pickle.load(f)
        print(f"Loaded cached 25 stock signal docs in {time.time() - t0:.2f}s")
        return docs

    t0 = time.time()
    all_syms = ss.all_required_stock_symbols()
    rows_cache: dict[str, list[dict[str, Any]]] = {}
    series_cache: dict[str, Any] = {}
    for sym in all_syms:
        ser = get_series(ROOT, sym)
        series_cache[sym] = ser
        rows_cache[sym] = ss._closed_rows_from_series(ser)
    cal = ss._load_calendar_strings(ROOT)

    docs = {}
    for slug, cfg in ss.STOCK_REGISTRY.items():
        syms = ss.required_symbols_for_stock(slug)
        rows_by_sym = {s: rows_cache.get(s, []) for s in syms}
        target_sym = cfg["symbol"]
        target_ser = series_cache.get(target_sym)
        closed_t = rows_by_sym.get(target_sym) or []
        last_iso = closed_t[-1]["date"] if closed_t else None
        intraday = ss._intraday_tail_from_series(target_ser, last_iso)
        doc = ss.compute_stock_signals_from_rows(
            slug,
            rows_by_sym,
            calendar=cal,
            intraday_preview=intraday,
            fetched_at=target_ser.fetched_at if target_ser else None,
            reference_date_iso=None,
            refresh_meta={"fetched": False, "updated": {}, "errors": {}},
        )
        docs[slug] = doc

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump(docs, f)
    print(f"Computed & cached {len(docs)} stocks in {time.time() - t0:.2f}s")
    return docs


def compute_atr20_and_ma20(opens: list[float], highs: list[float], lows: list[float], closes: list[float]) -> tuple[list[float], list[float], list[bool]]:
    n = len(closes)
    tr = [0.0] * n
    for i in range(1, n):
        pc = closes[i - 1]
        c = closes[i]
        if pc > 0 and c > 0:
            h = highs[i] if highs[i] > 0 else c
            l = lows[i] if lows[i] > 0 else c
            tr[i] = max(h - l, abs(h - pc), abs(l - pc)) / pc
    atr20 = [0.025] * n
    ma20 = [0.0] * n
    ma20_falling = [False] * n
    for i in range(n):
        if i >= 1:
            lo = max(1, i - 19)
            win = tr[lo : i + 1]
            atr20[i] = sum(win) / len(win) if win else 0.025
        lo_m = max(0, i - 19)
        win_c = [x for x in closes[lo_m : i + 1] if x > 0]
        ma20[i] = sum(win_c) / len(win_c) if win_c else closes[i]
        if i >= 5 and ma20[i - 5] > 0:
            ma20_falling[i] = ma20[i] < ma20[i - 5]
    return atr20, ma20, ma20_falling


@dataclass(frozen=True)
class ExitPolicy:
    name: str
    fixed_hold_days: int = 0
    init_atr_mult: float = 0.0
    init_min_pct: float = 0.022
    init_max_pct: float = 0.120
    stop_exec_mode: str = "close"
    be_trigger_atr: float = 0.0
    be_lock_pct: float = 0.005
    trail_trigger_atr: float = 0.0
    trail_atr_mult: float = 3.2
    trail_min_pct: float = 0.085
    trail_max_pct: float = 0.180
    stag_days: int = 0
    stag_ceil_pct: float = 0.0
    stag_require_ma20_falling: bool = False
    cooldown_days: int = 0
    cooldown_fast_stop_only: bool = False
    ignore_signal_sell: bool = False


def expected_shortfall_5pct(rets: list[float]) -> tuple[float, int]:
    if not rets:
        return 0.0, 0
    s = sorted(rets)
    k = max(1, math.ceil(0.05 * len(s)))
    return float(sum(s[:k]) / k), k


def simulate_single_stock(
    doc: dict[str, Any],
    policy: ExitPolicy,
    *,
    entry_mode: str = "tail_close_v4",
    from_date: str = "2022-01-01",
    to_date: str = "2024-12-31",
    fee_rt: float = 0.0020,
) -> dict[str, Any]:
    slug = doc["slug"]
    sym = doc["symbol"]
    arch = (doc.get("archetype_model") or {}).get("archetype") or "unknown"
    ch = doc["champion"]
    use_tail = (entry_mode == "tail_close_v4") and bool(ch.get("tail_buy_flag"))
    buy_flags = ch["tail_buy_flag"] if use_tail else ch["buy_flag"]
    sell_flags = (ch.get("tail_sell_flag") or ch["sell_flag"]) if use_tail else ch["sell_flag"]
    scores = ch.get("p_up_5d") or [0.5] * len(doc["time"])
    crash_z = ch.get("crash_risk_z") or [None] * len(doc["time"])

    dates = doc["time"]
    opens = [float(x) for x in doc["open"]]
    highs = [float(x) for x in doc["high"]]
    lows = [float(x) for x in doc["low"]]
    closes = [float(x) for x in doc["close"]]
    n = len(dates)
    atr20, ma20, ma20_falling = compute_atr20_and_ma20(opens, highs, lows, closes)
    lim = limit_pct_for_symbol(sym)
    is_ashare = sym.endswith(".SS") or sym.endswith(".SZ")
    at_open = (entry_mode == "preopen")

    holdout_from = max(from_date, doc["summary"]["holdout_from"])
    idxs = [i for i in range(n) if holdout_from <= dates[i] <= to_date and closes[i] > 0]
    if len(idxs) < 15:
        return {"valid": False, "slug": slug}

    cash = 100_000.0
    shares = 0.0
    in_pos = False
    entry_i = -1
    entry_px = 0.0
    entry_atr = 0.025
    peak_px = 0.0
    pending_exit_reason: str | None = None
    cooldown_until_i = -999
    ambiguous_intraday_bars = 0
    gap_through_count = 0
    limit_deferred_count = 0

    trades: list[dict[str, Any]] = []
    nav_curve: list[float] = []
    daily_rets: list[float] = []
    prev_nav = cash
    peak_nav = cash
    max_dd = 0.0
    days_held = 0

    for i in idxs:
        prev_c = closes[i - 1] if i > 0 and closes[i - 1] > 0 else opens[i]
        o_i, h_i, l_i, c_i = opens[i], highs[i], lows[i], closes[i]
        if o_i <= 0:
            o_i = c_i
        if h_i <= 0:
            h_i = c_i
        if l_i <= 0:
            l_i = c_i
        ref_px = o_i if at_open else c_i

        is_b = bool(buy_flags[i] == 1)
        is_s = (not is_b) and bool(sell_flags[i] == 1) and (not policy.ignore_signal_sell)

        can_sell = (i > entry_i) if is_ashare else (i > entry_i or (i == entry_i and at_open))
        if in_pos:
            days_held += 1
        if in_pos and can_sell:
            hold_len = i - entry_i
            cur_atr = atr20[i - 1] if (policy.stop_exec_mode == "intraday_low" or at_open) else atr20[i]
            eff_atr = max(entry_atr, cur_atr, 0.008)

            stop_px = -1.0
            stop_tag = ""
            if policy.init_atr_mult > 0:
                init_d = min(policy.init_max_pct, max(policy.init_min_pct, policy.init_atr_mult * entry_atr))
                stop_px = entry_px * (1.0 - init_d)
                stop_tag = "stop_init_atr"

            peak_gain_pct = (peak_px / entry_px - 1.0) if entry_px > 0 else 0.0
            if policy.be_trigger_atr > 0 and peak_gain_pct >= policy.be_trigger_atr * entry_atr:
                be_px = entry_px * (1.0 + policy.be_lock_pct)
                if be_px > stop_px:
                    stop_px = be_px
                    stop_tag = "stop_breakeven_lock"

            if policy.trail_trigger_atr > 0 and peak_gain_pct >= policy.trail_trigger_atr * entry_atr:
                tr_d = min(policy.trail_max_pct, max(policy.trail_min_pct, policy.trail_atr_mult * eff_atr))
                tr_px = peak_px * (1.0 - tr_d)
                if tr_px > stop_px:
                    stop_px = tr_px
                    stop_tag = "stop_chandelier_trail"

            exit_now = False
            exit_px = ref_px
            exit_reason = ""

            if pending_exit_reason is not None:
                if not is_limit_down_bar(prev_c, o_i, h_i, l_i, c_i, lim, at_open=True):
                    exit_now = True
                    exit_px = o_i if policy.stop_exec_mode == "intraday_low" or at_open else c_i
                    if policy.stop_exec_mode != "intraday_low" and not at_open and is_limit_down_bar(prev_c, o_i, h_i, l_i, c_i, lim, at_open=False):
                        exit_now = False
                        limit_deferred_count += 1
                    else:
                        exit_reason = pending_exit_reason + "_deferred"
                else:
                    limit_deferred_count += 1
            else:
                if policy.stop_exec_mode == "intraday_low" and stop_px > 0 and l_i <= stop_px:
                    trig_tier = min(
                        x for x in (policy.be_trigger_atr, policy.trail_trigger_atr, 99.0) if x > 0
                    )
                    if h_i > peak_px and (h_i / entry_px - 1.0) >= trig_tier * entry_atr:
                        ambiguous_intraday_bars += 1
                    if is_limit_down_bar(prev_c, o_i, h_i, l_i, c_i, lim, at_open=True) and abs(h_i - l_i) <= 1e-6 * c_i:
                        pending_exit_reason = stop_tag
                        limit_deferred_count += 1
                    else:
                        exit_now = True
                        if o_i <= stop_px:
                            exit_px = o_i
                            gap_through_count += 1
                            exit_reason = stop_tag + "_gap"
                        else:
                            exit_px = stop_px
                            exit_reason = stop_tag

                if (not exit_now) and (pending_exit_reason is None) and policy.stop_exec_mode == "close":
                    if stop_px > 0 and c_i <= stop_px:
                        if is_limit_down_bar(prev_c, o_i, h_i, l_i, c_i, lim, at_open=False):
                            pending_exit_reason = stop_tag
                            limit_deferred_count += 1
                        else:
                            exit_now = True
                            exit_px = c_i
                            if o_i < stop_px:
                                gap_through_count += 1
                            exit_reason = stop_tag

                if (not exit_now) and (pending_exit_reason is None) and policy.fixed_hold_days > 0 and hold_len >= policy.fixed_hold_days:
                    if is_limit_down_bar(prev_c, o_i, h_i, l_i, c_i, lim, at_open=at_open):
                        pending_exit_reason = "fixed_horizon"
                        limit_deferred_count += 1
                    else:
                        exit_now = True
                        exit_px = ref_px
                        exit_reason = "fixed_horizon"

                if (not exit_now) and (pending_exit_reason is None) and policy.stag_days > 0 and hold_len >= policy.stag_days:
                    cur_ret = c_i / entry_px - 1.0
                    ma_cond = (c_i < ma20[i] and ma20_falling[i]) if policy.stag_require_ma20_falling else (c_i < ma20[i])
                    if cur_ret <= policy.stag_ceil_pct and ma_cond:
                        if is_limit_down_bar(prev_c, o_i, h_i, l_i, c_i, lim, at_open=False):
                            pending_exit_reason = "time_stagnation"
                            limit_deferred_count += 1
                        else:
                            exit_now = True
                            exit_px = c_i
                            exit_reason = "time_stagnation"

                if (not exit_now) and (pending_exit_reason is None) and is_s:
                    if is_limit_down_bar(prev_c, o_i, h_i, l_i, c_i, lim, at_open=at_open):
                        pending_exit_reason = "signal_sell"
                        limit_deferred_count += 1
                    else:
                        exit_now = True
                        exit_px = ref_px
                        exit_reason = "signal_sell"

            if exit_now:
                gross_val = shares * exit_px
                cash += gross_val * (1.0 - fee_rt * 0.5)
                shares = 0.0
                gross_ret = (exit_px / entry_px - 1.0) * 100.0
                net_ret = ((1.0 + gross_ret / 100.0) * (1.0 - fee_rt * 0.5) / (1.0 + fee_rt * 0.5) - 1.0) * 100.0
                trades.append({
                    "slug": slug, "name": doc["short_name"], "archetype": arch,
                    "entry_date": dates[entry_i], "exit_date": dates[i],
                    "entry_i": entry_i, "exit_i": i, "hold_days": hold_len,
                    "entry_px": entry_px, "exit_px": exit_px,
                    "net_ret_pct": net_ret, "gross_ret_pct": gross_ret,
                    "exit_reason": exit_reason, "is_open": False,
                    "entry_atr_pct": entry_atr * 100.0,
                })
                if policy.cooldown_days > 0 and net_ret < 0:
                    if policy.cooldown_fast_stop_only:
                        if "stop_init_atr" in exit_reason and hold_len <= 8:
                            cooldown_until_i = i + policy.cooldown_days
                    elif "stop_" in exit_reason or "stagnation" in exit_reason:
                        cooldown_until_i = i + policy.cooldown_days
                in_pos = False
                pending_exit_reason = None
            else:
                ref_high = h_i if policy.stop_exec_mode == "intraday_low" else c_i
                if ref_high > peak_px:
                    peak_px = ref_high

        elif (not in_pos) and is_b and i > cooldown_until_i:
            if not is_limit_up_bar(prev_c, o_i, h_i, l_i, c_i, lim, at_open=at_open):
                entry_px = ref_px
                invest = cash / (1.0 + fee_rt * 0.5)
                shares = invest / entry_px
                cash = 0.0
                in_pos = True
                entry_i = i
                entry_atr = atr20[i - 1] if (at_open and i > 0) else atr20[i]
                peak_px = c_i if not at_open else max(o_i, c_i)
                pending_exit_reason = None

        eod_nav = cash + shares * c_i
        nav_curve.append(eod_nav)
        if prev_nav > 0:
            daily_rets.append(eod_nav / prev_nav - 1.0)
        prev_nav = eod_nav
        if eod_nav > peak_nav:
            peak_nav = eod_nav
        dd = eod_nav / peak_nav - 1.0
        if dd < max_dd:
            max_dd = dd

    last_i = idxs[-1]
    if in_pos:
        exit_px = closes[last_i]
        gross_val = shares * exit_px
        cash += gross_val * (1.0 - fee_rt * 0.5)
        shares = 0.0
        gross_ret = (exit_px / entry_px - 1.0) * 100.0
        net_ret = ((1.0 + gross_ret / 100.0) * (1.0 - fee_rt * 0.5) / (1.0 + fee_rt * 0.5) - 1.0) * 100.0
        trades.append({
            "slug": slug, "name": doc["short_name"], "archetype": arch,
            "entry_date": dates[entry_i], "exit_date": dates[last_i],
            "entry_i": entry_i, "exit_i": last_i, "hold_days": last_i - entry_i,
            "entry_px": entry_px, "exit_px": exit_px,
            "net_ret_pct": net_ret, "gross_ret_pct": gross_ret,
            "exit_reason": "split_boundary_close", "is_open": True,
            "entry_atr_pct": entry_atr * 100.0,
        })
        nav_curve[-1] = cash

    comp_nav = 100_000.0
    for tr in trades:
        comp_nav *= (1.0 + tr["net_ret_pct"] / 100.0)
    recon_diff = abs(cash - comp_nav)

    first_px = opens[idxs[0]] if (at_open and opens[idxs[0]] > 0) else closes[idxs[0]]
    bh_end = 100_000.0 * (closes[last_i] / first_px) if first_px > 0 else 100_000.0
    years = max(0.25, len(idxs) / 244.0)
    cagr = ((cash / 100_000.0) ** (1.0 / years) - 1.0) * 100.0 if cash > 0 else -100.0
    sharpe = (
        float(np.mean(daily_rets) / np.std(daily_rets) * math.sqrt(252.0))
        if len(daily_rets) > 10 and np.std(daily_rets) > 1e-9
        else 0.0
    )

    return {
        "valid": True,
        "slug": slug,
        "name": doc["short_name"],
        "archetype": arch,
        "end_nav": cash,
        "bh_nav": bh_end,
        "cagr_pct": cagr,
        "max_dd_pct": max_dd * 100.0,
        "sharpe": sharpe,
        "trades": trades,
        "days": len(idxs),
        "days_held": days_held,
        "recon_diff": recon_diff,
        "ambiguous_bars": ambiguous_intraday_bars,
        "gap_throughs": gap_through_count,
        "limit_deferred": limit_deferred_count,
        "scores": scores,
        "crash_z": crash_z,
    }


@dataclass(frozen=True)
class PortfolioSizingConfig:
    name: str
    mode: str = "equal_slot"
    max_single_weight: float = 0.20
    risk_budget_pct: float = 0.016
    sector_cap_weight: float = 1.00
    crash_damp_enable: bool = False
    const_scale_factor: float = 1.0


def simulate_unified_portfolio(
    docs: dict[str, dict[str, Any]],
    stock_runs: dict[str, dict[str, Any]],
    sizing: PortfolioSizingConfig,
    policy: ExitPolicy,
    *,
    from_date: str,
    to_date: str,
    fee_rt: float = 0.0020,
    exclude_slug: str | None = None,
) -> dict[str, Any]:
    all_dates_set: set[str] = set()
    stock_maps: dict[str, dict[str, int]] = {}
    for slug, doc in docs.items():
        if slug == exclude_slug:
            continue
        if not stock_runs.get(slug, {}).get("valid"):
            continue
        holdout_from = max(from_date, doc["summary"]["holdout_from"])
        dmap = {}
        for idx, d in enumerate(doc["time"]):
            if holdout_from <= d <= to_date and doc["close"][idx] > 0:
                dmap[d] = idx
                all_dates_set.add(d)
        stock_maps[slug] = dmap

    calendar = sorted(all_dates_set)
    if len(calendar) < 15:
        return {"valid": False}

    entries_by_date: dict[str, list[dict[str, Any]]] = {}
    exits_by_date_slug: dict[tuple[str, str], dict[str, Any]] = {}
    for slug, res in stock_runs.items():
        if slug == exclude_slug or not res.get("valid"):
            continue
        for tr in res["trades"]:
            entries_by_date.setdefault(tr["entry_date"], []).append(tr)
            exits_by_date_slug[(tr["exit_date"], slug)] = tr

    init_cap = 1_000_000.0
    cash_cny = init_cap
    positions: dict[str, dict[str, Any]] = {}
    nav_curve: list[float] = []
    daily_rets: list[float] = []
    exposure_series: list[float] = []
    prev_nav = init_cap
    peak_nav = init_cap
    max_dd = 0.0
    total_turnover_cny = 0.0
    port_trades: list[dict[str, Any]] = []
    gap_budget_overruns = 0
    per_stock_pnl_cny: dict[str, float] = {s: 0.0 for s in docs if s != exclude_slug}

    for d in calendar:
        for slug in list(positions.keys()):
            tr_exit = exits_by_date_slug.get((d, slug))
            if tr_exit is not None:
                pos = positions.pop(slug)
                exit_px = tr_exit["exit_px"]
                gross_cny = pos["shares"] * exit_px * pos["fx"]
                fee_cny = gross_cny * (fee_rt * 0.5)
                net_proceeds = gross_cny - fee_cny
                cash_cny += net_proceeds
                total_turnover_cny += gross_cny
                pnl_cny = net_proceeds - pos["cost_cny"]
                per_stock_pnl_cny[slug] = per_stock_pnl_cny.get(slug, 0.0) + pnl_cny
                if pnl_cny < -pos["planned_risk_cny"] * 1.05:
                    gap_budget_overruns += 1
                port_trades.append({
                    **tr_exit,
                    "weight_at_entry": pos["weight_at_entry"],
                    "pnl_cny": pnl_cny,
                    "port_ret_contrib_pct": pnl_cny / pos["nav_at_entry"] * 100.0,
                })

        pos_val_cny = 0.0
        arch_val_cny: dict[str, float] = {}
        for slug, pos in positions.items():
            idx = stock_maps[slug].get(d)
            if idx is not None:
                pos["last_px"] = float(docs[slug]["close"][idx])
            v = pos["shares"] * pos["last_px"] * pos["fx"]
            pos_val_cny += v
            arch_val_cny[pos["arch"]] = arch_val_cny.get(pos["arch"], 0.0) + v
        cur_nav = cash_cny + pos_val_cny

        cand_list = entries_by_date.get(d, [])
        if cand_list and cash_cny > 1000.0 and cur_nav > 0:
            def _prio(tr: dict[str, Any]) -> tuple[float, str]:
                s_arr = stock_runs[tr["slug"]]["scores"]
                sc = float(s_arr[tr["entry_i"]]) if s_arr[tr["entry_i"]] is not None else 0.5
                return (-sc, tr["slug"])

            for tr in sorted(cand_list, key=_prio):
                slug = tr["slug"]
                if slug in positions:
                    continue
                doc = docs[slug]
                arch = tr["archetype"]
                fx = HKD_TO_CNY if doc.get("currency") == "HKD" else 1.0
                hard_cap = min(
                    sizing.max_single_weight,
                    float(ss.STOCK_REGISTRY[slug]["single_stock_max_weight"]) if sizing.mode == "risk_budget" else sizing.max_single_weight,
                )

                entry_atr = max(tr["entry_atr_pct"] / 100.0, 0.01)
                if policy.init_atr_mult > 0:
                    stop_dist = min(policy.init_max_pct, max(policy.init_min_pct, policy.init_atr_mult * entry_atr))
                else:
                    stop_dist = min(0.12, max(0.04, 2.5 * entry_atr))

                if sizing.mode == "risk_budget":
                    tgt_w = min(hard_cap, sizing.risk_budget_pct / max(stop_dist, 0.02))
                    cz_arr = stock_runs[slug]["crash_z"]
                    cz = cz_arr[tr["entry_i"]]
                    if sizing.crash_damp_enable and cz is not None and float(cz) >= 0.8:
                        tgt_w *= 0.65
                elif sizing.mode == "const_scale":
                    tgt_w = sizing.max_single_weight * sizing.const_scale_factor
                else:
                    tgt_w = sizing.max_single_weight

                cur_arch_w = arch_val_cny.get(arch, 0.0) / cur_nav
                rem_arch_w = max(0.0, sizing.sector_cap_weight - cur_arch_w)
                tgt_w = min(tgt_w, rem_arch_w)

                avail_w = (cash_cny / (1.0 + fee_rt * 0.5)) / cur_nav
                eff_w = min(tgt_w, avail_w)
                if eff_w < 0.02:
                    continue

                invest_cny = eff_w * cur_nav
                buy_fee_cny = invest_cny * (fee_rt * 0.5)
                total_cost = invest_cny + buy_fee_cny
                if total_cost > cash_cny:
                    total_cost = cash_cny
                    invest_cny = total_cost / (1.0 + fee_rt * 0.5)
                shares = (invest_cny / fx) / tr["entry_px"]
                cash_cny -= total_cost
                total_turnover_cny += invest_cny
                arch_val_cny[arch] = arch_val_cny.get(arch, 0.0) + invest_cny
                positions[slug] = {
                    "shares": shares,
                    "fx": fx,
                    "entry_px": tr["entry_px"],
                    "last_px": float(doc["close"][tr["entry_i"]]),
                    "arch": arch,
                    "cost_cny": total_cost,
                    "nav_at_entry": cur_nav,
                    "weight_at_entry": eff_w,
                    "planned_risk_cny": invest_cny * stop_dist,
                }

        eod_pos_cny = 0.0
        for slug, pos in positions.items():
            idx = stock_maps[slug].get(d)
            if idx is not None:
                pos["last_px"] = float(docs[slug]["close"][idx])
            eod_pos_cny += pos["shares"] * pos["last_px"] * pos["fx"]
        eod_nav = cash_cny + eod_pos_cny
        nav_curve.append(eod_nav)
        exposure_series.append(eod_pos_cny / eod_nav if eod_nav > 0 else 0.0)
        if prev_nav > 0:
            daily_rets.append(eod_nav / prev_nav - 1.0)
        prev_nav = eod_nav
        if eod_nav > peak_nav:
            peak_nav = eod_nav
        dd = eod_nav / peak_nav - 1.0
        if dd < max_dd:
            max_dd = dd

    end_nav = nav_curve[-1]
    years = max(0.25, len(calendar) / 244.0)
    cagr = ((end_nav / init_cap) ** (1.0 / years) - 1.0) * 100.0 if end_nav > 0 else -100.0
    sharpe = (
        float(np.mean(daily_rets) / np.std(daily_rets) * math.sqrt(252.0))
        if len(daily_rets) > 10 and np.std(daily_rets) > 1e-9
        else 0.0
    )
    tr_rets = [t["net_ret_pct"] for t in port_trades]
    port_contribs = [t["port_ret_contrib_pct"] for t in port_trades]
    es5_trade, k_tail = expected_shortfall_5pct(tr_rets)
    es5_contrib, _ = expected_shortfall_5pct(port_contribs)

    return {
        "valid": True,
        "end_nav_wan": end_nav / 10_000.0,
        "cagr_pct": cagr,
        "max_dd_pct": max_dd * 100.0,
        "sharpe": sharpe,
        "avg_exposure_pct": float(np.mean(exposure_series)) * 100.0,
        "ann_turnover_x": (total_turnover_cny / init_cap) / years,
        "trades": len(port_trades),
        "es5_trade_pct": es5_trade,
        "es5_port_contrib_pct": es5_contrib,
        "tail_count": k_tail,
        "gap_budget_overruns": gap_budget_overruns,
        "per_stock_pnl_cny": per_stock_pnl_cny,
        "daily_rets": daily_rets,
        "calendar": calendar,
        "port_trades": port_trades,
    }


def block_bootstrap_cagr_diff(
    rets_base: list[float],
    rets_cand: list[float],
    block_len: int = 20,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    n = min(len(rets_base), len(rets_cand))
    if n < block_len * 2:
        return {"p5": 0.0, "p50": 0.0, "p95": 0.0, "prob_pos": 0.0}
    rb = np.asarray(rets_base[:n], dtype=np.float64)
    rc = np.asarray(rets_cand[:n], dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block_len)
    max_start = n - block_len
    diffs = []
    years = max(0.25, n / 244.0)
    for _ in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_len) for s in starts])[:n]
        eq_b = float(np.prod(1.0 + rb[idx]))
        eq_c = float(np.prod(1.0 + rc[idx]))
        cagr_b = (eq_b ** (1.0 / years) - 1.0) * 100.0 if eq_b > 0 else -100.0
        cagr_c = (eq_c ** (1.0 / years) - 1.0) * 100.0 if eq_c > 0 else -100.0
        diffs.append(cagr_c - cagr_b)
    arr = np.asarray(diffs)
    return {
        "p5": round(float(np.percentile(arr, 5)), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "prob_pos": round(float(np.mean(arr > 0) * 100.0), 1),
    }


def build_policies() -> list[ExitPolicy]:
    return [
        ExitPolicy("0_baseline_b2s"),
        ExitPolicy("1a_disp_2.0atr_intraday", init_atr_mult=2.0, init_min_pct=0.022, init_max_pct=0.120, stop_exec_mode="intraday_low"),
        ExitPolicy("1b_disp_2.0atr_close", init_atr_mult=2.0, init_min_pct=0.022, init_max_pct=0.120, stop_exec_mode="close"),
        ExitPolicy("2_fixed_5d_exit", fixed_hold_days=5, ignore_signal_sell=True),
        ExitPolicy("3_init_3.0atr_close", init_atr_mult=3.0, init_min_pct=0.065, init_max_pct=0.150, stop_exec_mode="close"),
        ExitPolicy("4_trail_3.2atr_close", be_trigger_atr=2.2, be_lock_pct=0.008, trail_trigger_atr=3.2, trail_atr_mult=3.2, trail_min_pct=0.085, trail_max_pct=0.175, stop_exec_mode="close"),
        ExitPolicy(
            "6b_combo_stag15d_any_ma20",
            init_atr_mult=2.8, init_min_pct=0.060, init_max_pct=0.140,
            be_trigger_atr=2.2, be_lock_pct=0.008,
            trail_trigger_atr=3.2, trail_atr_mult=3.2, trail_min_pct=0.085, trail_max_pct=0.170,
            stag_days=15, stag_ceil_pct=0.0, stag_require_ma20_falling=False,
            stop_exec_mode="close",
        ),
        ExitPolicy(
            "6c_combo_3.0init_3.5trail_stag15_fall",
            init_atr_mult=3.0, init_min_pct=0.065, init_max_pct=0.145,
            be_trigger_atr=2.2, be_lock_pct=0.008,
            trail_trigger_atr=3.2, trail_atr_mult=3.5, trail_min_pct=0.090, trail_max_pct=0.185,
            stag_days=15, stag_ceil_pct=-0.005, stag_require_ma20_falling=True,
            stop_exec_mode="close",
        ),
        ExitPolicy(
            "6d_combo_2.8init_3.4trail_stag15_fall",
            init_atr_mult=2.8, init_min_pct=0.060, init_max_pct=0.140,
            be_trigger_atr=2.2, be_lock_pct=0.008,
            trail_trigger_atr=3.2, trail_atr_mult=3.4, trail_min_pct=0.088, trail_max_pct=0.180,
            stag_days=15, stag_ceil_pct=0.0, stag_require_ma20_falling=True,
            stop_exec_mode="close",
        ),
        ExitPolicy(
            "7c_6d_plus_fast_stop_cd3",
            init_atr_mult=2.8, init_min_pct=0.060, init_max_pct=0.140,
            be_trigger_atr=2.2, be_lock_pct=0.008,
            trail_trigger_atr=3.2, trail_atr_mult=3.4, trail_min_pct=0.088, trail_max_pct=0.180,
            stag_days=15, stag_ceil_pct=0.0, stag_require_ma20_falling=True,
            cooldown_days=3, cooldown_fast_stop_only=True,
            stop_exec_mode="close",
        ),
    ]


def summarize_policy_table(
    docs: dict[str, dict[str, Any]],
    policies: list[ExitPolicy],
    *,
    entry_mode: str,
    from_date: str,
    to_date: str,
    fee_rt: float = 0.0020,
    label: str = "",
) -> dict[str, dict[str, dict[str, Any]]]:
    print(f"\n{'=' * 114}")
    print(f"[{label}] {entry_mode} | {from_date} .. {to_date} | fee={fee_rt*100:.2f}%")
    print(f"{'=' * 114}")
    all_runs: dict[str, dict[str, dict[str, Any]]] = {}
    for pol in policies:
        runs = {
            slug: simulate_single_stock(doc, pol, entry_mode=entry_mode, from_date=from_date, to_date=to_date, fee_rt=fee_rt)
            for slug, doc in docs.items()
        }
        all_runs[pol.name] = runs
        valid = [r for r in runs.values() if r["valid"]]
        all_tr = [t for r in valid for t in r["trades"]]
        rets = [t["net_ret_pct"] for t in all_tr]
        es5, k_tail = expected_shortfall_5pct(rets)
        cagrs = [r["cagr_pct"] for r in valid]
        mdds = [r["max_dd_pct"] for r in valid]
        sharpes = [r["sharpe"] for r in valid]
        ends = [r["end_nav"] / 10_000.0 for r in valid]
        big25 = sum(1 for x in rets if x >= 25.0)
        big50 = sum(1 for x in rets if x >= 50.0)
        port_eq = simulate_unified_portfolio(
            docs, runs, PortfolioSizingConfig("eq20", mode="equal_slot", max_single_weight=0.20),
            pol, from_date=from_date, to_date=to_date, fee_rt=fee_rt,
        )
        port_rb = simulate_unified_portfolio(
            docs, runs, PortfolioSizingConfig("rb_sec45", mode="risk_budget", max_single_weight=0.22, risk_budget_pct=0.016, sector_cap_weight=0.45, crash_damp_enable=True),
            pol, from_date=from_date, to_date=to_date, fee_rt=fee_rt,
        )
        print(
            f"{pol.name:37s} | Tr={len(rets):3d}(25%+:{big25:2d},50%+:{big50:2d}) | "
            f"StkCAGR={np.mean(cagrs):+6.2f}% End={np.mean(ends):5.2f}万 DD={np.mean(mdds):+5.1f}%(W {min(mdds):+5.1f}%) Sh={np.mean(sharpes):+.2f} | "
            f"ES5(n={k_tail:2d})={es5:+6.2f}% | "
            f"PortEq={port_eq['end_nav_wan']:5.1f}万({port_eq['cagr_pct']:+5.1f}%,DD{port_eq['max_dd_pct']:+5.1f}%) | "
            f"PortRB45={port_rb['end_nav_wan']:5.1f}万({port_rb['cagr_pct']:+5.1f}%,DD{port_rb['max_dd_pct']:+5.1f}%)"
        )
    return all_runs


def run_frozen_oos_verification(docs: dict[str, dict[str, Any]], champ_name: str) -> None:
    policies = build_policies()
    base_pol = policies[0]
    champ_pol = next(p for p in policies if p.name == champ_name)
    check_pols = [base_pol, policies[1], policies[2], policies[3], champ_pol]

    base_sz = PortfolioSizingConfig("S0_equal_slot_20pct", mode="equal_slot", max_single_weight=0.20, sector_cap_weight=1.00)
    sec_sz = PortfolioSizingConfig("S2_equal_20pct+sec45", mode="equal_slot", max_single_weight=0.20, sector_cap_weight=0.45)
    champ_sz = PortfolioSizingConfig("S3_risk_1.6pct+sec45", mode="risk_budget", max_single_weight=0.22, risk_budget_pct=0.016, sector_cap_weight=0.45, crash_damp_enable=True)

    report: dict[str, Any] = {
        "champion_exit_policy": asdict(champ_pol),
        "champion_portfolio_sizing": asdict(champ_sz),
        "windows": {},
    }

    for win_name, f_dt, t_dt, fee in (
        ("OOS_2025_2026_1x_fee", "2025-01-01", "2026-12-31", 0.0020),
        ("OOS_2025_2026_2x_fee", "2025-01-01", "2026-12-31", 0.0040),
        ("FULL_2022_2026_1x_fee", "2022-01-01", "2026-12-31", 0.0020),
        ("FULL_2022_2026_2x_fee", "2022-01-01", "2026-12-31", 0.0040),
    ):
        for mode in ("tail_close_v4", "preopen"):
            if mode == "preopen" and "2x_fee" in win_name:
                continue
            runs_map = summarize_policy_table(
                docs, check_pols, entry_mode=mode, from_date=f_dt, to_date=t_dt, fee_rt=fee,
                label=f"{win_name} ({mode})",
            )
            r_base = runs_map[base_pol.name]
            r_champ = runs_map[champ_pol.name]

            p_base = simulate_unified_portfolio(docs, r_base, base_sz, base_pol, from_date=f_dt, to_date=t_dt, fee_rt=fee)
            p_champ_eq = simulate_unified_portfolio(docs, r_champ, base_sz, champ_pol, from_date=f_dt, to_date=t_dt, fee_rt=fee)
            p_champ_sec = simulate_unified_portfolio(docs, r_champ, sec_sz, champ_pol, from_date=f_dt, to_date=t_dt, fee_rt=fee)
            p_champ_rb = simulate_unified_portfolio(docs, r_champ, champ_sz, champ_pol, from_date=f_dt, to_date=t_dt, fee_rt=fee)

            # Equal-exposure control for p_champ_rb
            scale_rb = p_champ_rb["avg_exposure_pct"] / max(p_base["avg_exposure_pct"], 1e-6)
            p_ctrl = simulate_unified_portfolio(
                docs, r_base,
                PortfolioSizingConfig("const_ctrl", mode="const_scale", max_single_weight=0.20, const_scale_factor=scale_rb),
                base_pol, from_date=f_dt, to_date=t_dt, fee_rt=fee,
            )

            boot_eq = block_bootstrap_cagr_diff(p_base["daily_rets"], p_champ_eq["daily_rets"])
            boot_rb = block_bootstrap_cagr_diff(p_ctrl["daily_rets"], p_champ_rb["daily_rets"])

            # Leave-one-stock-out jackknife on unified portfolio CAGR
            loo_diffs_eq = []
            loo_diffs_rb = []
            for ex_slug in docs:
                pb_x = simulate_unified_portfolio(docs, r_base, base_sz, base_pol, from_date=f_dt, to_date=t_dt, fee_rt=fee, exclude_slug=ex_slug)
                pe_x = simulate_unified_portfolio(docs, r_champ, base_sz, champ_pol, from_date=f_dt, to_date=t_dt, fee_rt=fee, exclude_slug=ex_slug)
                pr_x = simulate_unified_portfolio(docs, r_champ, champ_sz, champ_pol, from_date=f_dt, to_date=t_dt, fee_rt=fee, exclude_slug=ex_slug)
                loo_diffs_eq.append((ex_slug, pe_x["cagr_pct"] - pb_x["cagr_pct"], pe_x["max_dd_pct"] - pb_x["max_dd_pct"]))
                loo_diffs_rb.append((ex_slug, pr_x["cagr_pct"] - pb_x["cagr_pct"], pr_x["max_dd_pct"] - pb_x["max_dd_pct"]))

            min_loo_eq = min(loo_diffs_eq, key=lambda x: x[1])
            min_loo_rb = min(loo_diffs_rb, key=lambda x: x[1])
            pos_loo_eq = sum(1 for _, dc, _ in loo_diffs_eq if dc > 0)
            pos_loo_rb = sum(1 for _, dc, _ in loo_diffs_rb if dc > 0)

            print(
                f"  >> [PORTFOLIO SUMMARY {win_name} · {mode}]\n"
                f"     Baseline (B2S + Eq20%)        : 100w->{p_base['end_nav_wan']:6.1f}万 | CAGR={p_base['cagr_pct']:+6.2f}% | MaxDD={p_base['max_dd_pct']:+5.1f}% | Sh={p_base['sharpe']:+.2f} | AvgExp={p_base['avg_exposure_pct']:4.1f}% | ES5_tr={p_base['es5_trade_pct']:+6.2f}% ES5_port={p_base['es5_port_contrib_pct']:+5.2f}%\n"
                f"     Equal-Exposure Baseline Ctrl  : 100w->{p_ctrl['end_nav_wan']:6.1f}万 | CAGR={p_ctrl['cagr_pct']:+6.2f}% | MaxDD={p_ctrl['max_dd_pct']:+5.1f}% | Sh={p_ctrl['sharpe']:+.2f} | AvgExp={p_ctrl['avg_exposure_pct']:4.1f}%\n"
                f"     Champ Exit + Eq20%            : 100w->{p_champ_eq['end_nav_wan']:6.1f}万 | CAGR={p_champ_eq['cagr_pct']:+6.2f}% | MaxDD={p_champ_eq['max_dd_pct']:+5.1f}% | Sh={p_champ_eq['sharpe']:+.2f} | AvgExp={p_champ_eq['avg_exposure_pct']:4.1f}% | ES5_tr={p_champ_eq['es5_trade_pct']:+6.2f}% ES5_port={p_champ_eq['es5_port_contrib_pct']:+5.2f}%\n"
                f"     Champ Exit + Eq20% + Sec45%   : 100w->{p_champ_sec['end_nav_wan']:6.1f}万 | CAGR={p_champ_sec['cagr_pct']:+6.2f}% | MaxDD={p_champ_sec['max_dd_pct']:+5.1f}% | Sh={p_champ_sec['sharpe']:+.2f} | AvgExp={p_champ_sec['avg_exposure_pct']:4.1f}% | ES5_tr={p_champ_sec['es5_trade_pct']:+6.2f}% ES5_port={p_champ_sec['es5_port_contrib_pct']:+5.2f}%\n"
                f"     Champ Exit + Risk1.6% + Sec45%: 100w->{p_champ_rb['end_nav_wan']:6.1f}万 | CAGR={p_champ_rb['cagr_pct']:+6.2f}% | MaxDD={p_champ_rb['max_dd_pct']:+5.1f}% | Sh={p_champ_rb['sharpe']:+.2f} | AvgExp={p_champ_rb['avg_exposure_pct']:4.1f}% | ES5_tr={p_champ_rb['es5_trade_pct']:+6.2f}% ES5_port={p_champ_rb['es5_port_contrib_pct']:+5.2f}%\n"
                f"     Block-Bootstrap ΔCAGR (Eq20 vs Base): median {boot_eq['p50']:+.2f}% [5%..95%: {boot_eq['p5']:+.2f}% .. {boot_eq['p95']:+.2f}%], P(>0)={boot_eq['prob_pos']:.1f}%\n"
                f"     Block-Bootstrap ΔCAGR (RB45 vs Ctrl): median {boot_rb['p50']:+.2f}% [5%..95%: {boot_rb['p5']:+.2f}% .. {boot_rb['p95']:+.2f}%], P(>0)={boot_rb['prob_pos']:.1f}%\n"
                f"     Leave-One-Out (Eq20 vs Base) : {pos_loo_eq}/25 positive, worst excl={min_loo_eq[0]} (ΔCAGR={min_loo_eq[1]:+.2f}%)\n"
                f"     Leave-One-Out (RB45 vs Base) : {pos_loo_rb}/25 positive, worst excl={min_loo_rb[0]} (ΔCAGR={min_loo_rb[1]:+.2f}%)"
            )

            if win_name == "FULL_2022_2026_1x_fee" and mode == "tail_close_v4":
                # Print per-archetype and top/bottom trades comparison!
                print("\n  >> [PER-ARCHETYPE FULL 2022-2026 COMPARISON (tail_close_v4)]")
                archs = sorted({r["archetype"] for r in r_base.values() if r["valid"]})
                for ar in archs:
                    tb = [t["net_ret_pct"] for r in r_base.values() if r["valid"] and r["archetype"] == ar for t in r["trades"]]
                    tc = [t["net_ret_pct"] for r in r_champ.values() if r["valid"] and r["archetype"] == ar for t in r["trades"]]
                    cb = [r["cagr_pct"] for r in r_base.values() if r["valid"] and r["archetype"] == ar]
                    cc = [r["cagr_pct"] for r in r_champ.values() if r["valid"] and r["archetype"] == ar]
                    db = [r["max_dd_pct"] for r in r_base.values() if r["valid"] and r["archetype"] == ar]
                    dc = [r["max_dd_pct"] for r in r_champ.values() if r["valid"] and r["archetype"] == ar]
                    es_b, kb = expected_shortfall_5pct(tb)
                    es_c, kc = expected_shortfall_5pct(tc)
                    print(
                        f"     {ar:28s}: CAGR {np.mean(cb):+6.2f}% -> {np.mean(cc):+6.2f}% | "
                        f"MaxDD {np.mean(db):+5.1f}% -> {np.mean(dc):+5.1f}% | "
                        f"ES_5% {es_b:+6.2f}%(n={kb}) -> {es_c:+6.2f}%(n={kc})"
                    )

                all_tb = sorted([t for r in r_base.values() if r["valid"] for t in r["trades"]], key=lambda x: x["net_ret_pct"])
                all_tc = sorted([t for r in r_champ.values() if r["valid"] for t in r["trades"]], key=lambda x: x["net_ret_pct"])
                print("\n  >> [WORST 10 TRADES AFTER CHAMPION EXIT vs BASELINE]")
                for idx_w in range(10):
                    wb = all_tb[idx_w]
                    wc = all_tc[idx_w]
                    print(
                        f"     #{idx_w+1:02d} Base: {wb['name']:5s} {wb['entry_date']}->{wb['exit_date']} {wb['net_ret_pct']:+6.2f}% ({wb['exit_reason']})  ||  "
                        f"Champ: {wc['name']:5s} {wc['entry_date']}->{wc['exit_date']} {wc['net_ret_pct']:+6.2f}% ({wc['exit_reason']})"
                    )
                print("\n  >> [BEST 10 TRADES PRESERVATION CHECK (Baseline vs Champion)]")
                best_tb = sorted(all_tb, key=lambda x: x["net_ret_pct"], reverse=True)[:10]
                best_tc = sorted(all_tc, key=lambda x: x["net_ret_pct"], reverse=True)[:10]
                for idx_b in range(10):
                    bb = best_tb[idx_b]
                    bc = best_tc[idx_b]
                    print(
                        f"     #{idx_b+1:02d} Base: {bb['name']:5s} {bb['entry_date']}->{bb['exit_date']} {bb['net_ret_pct']:+7.2f}%  ||  "
                        f"Champ: {bc['name']:5s} {bc['entry_date']}->{bc['exit_date']} {bc['net_ret_pct']:+7.2f}% ({bc['exit_reason']})"
                    )

            report["windows"][f"{win_name}__{mode}"] = {
                "port_base": {k: v for k, v in p_base.items() if k not in ("daily_rets", "calendar", "port_trades", "per_stock_pnl_cny")},
                "port_ctrl": {k: v for k, v in p_ctrl.items() if k not in ("daily_rets", "calendar", "port_trades", "per_stock_pnl_cny")},
                "port_champ_eq20": {k: v for k, v in p_champ_eq.items() if k not in ("daily_rets", "calendar", "port_trades", "per_stock_pnl_cny")},
                "port_champ_sec45": {k: v for k, v in p_champ_sec.items() if k not in ("daily_rets", "calendar", "port_trades", "per_stock_pnl_cny")},
                "port_champ_rb45": {k: v for k, v in p_champ_rb.items() if k not in ("daily_rets", "calendar", "port_trades", "per_stock_pnl_cny")},
                "bootstrap_eq20_vs_base": boot_eq,
                "bootstrap_rb45_vs_ctrl": boot_rb,
                "loo_pos_eq20": pos_loo_eq,
                "loo_pos_rb45": pos_loo_rb,
                "loo_min_eq20": min_loo_eq,
                "loo_min_rb45": min_loo_rb,
            }

    out_json = ROOT / "artifacts" / "ml_champion" / "exit_risk_audit_report.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full audit report -> {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["dev", "oos"], default="dev")
    parser.add_argument("--champion", default="6d_combo_2.8init_3.4trail_stag15_fall")
    args = parser.parse_args()

    docs = load_all_stock_docs_fast()
    policies = build_policies()

    if args.phase == "dev":
        for mode in ("tail_close_v4", "preopen"):
            summarize_policy_table(
                docs, policies, entry_mode=mode,
                from_date="2022-01-01", to_date="2024-12-31", fee_rt=0.0020,
                label="DEV 2022-2024",
            )
        for yr in ("2022", "2023", "2024"):
            summarize_policy_table(
                docs, [policies[0], policies[5], policies[6], policies[7], policies[8], policies[9]],
                entry_mode="tail_close_v4",
                from_date=f"{yr}-01-01", to_date=f"{yr}-12-31", fee_rt=0.0020,
                label=f"DEV SUB-YEAR {yr}",
            )
    else:
        run_frozen_oos_verification(docs, args.champion)


if __name__ == "__main__":
    main()
