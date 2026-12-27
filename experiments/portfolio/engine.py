"""Single-stock ledger and shared-capital portfolio for entry/exit/sizing comparisons."""
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import forecast_log.stock_signals as ss
from forecast_log.execution import is_limit_down_bar, is_limit_up_bar, limit_pct_for_symbol
from experiments.inputs import closed_docs as load_all_stock_docs_fast
from experiments.entry.catalog import entry_catalog
from experiments.exit.catalog import ExitPolicy, exit_catalog
from experiments.sizing.catalog import PortfolioSizingConfig, sizing_catalog

HKD_TO_CNY = 0.92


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
    entry = entry_catalog()[entry_mode]
    buy_flags, sell_flags = entry.signals(ch)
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
    at_open = entry.price == "open"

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

            simple = policy.simple_exit(entry_px, prev_c if at_open else c_i, c_i, hold_len, at_open, fee_rt)
            if policy.profit_first:
                # Profit and expiry are checked at the close even for open entries.
                if pending_exit_reason or simple:
                    if is_limit_down_bar(prev_c, o_i, h_i, l_i, c_i, lim, at_open=False):
                        pending_exit_reason = pending_exit_reason or simple
                        limit_deferred_count += 1
                    else:
                        exit_now = True
                        exit_px = c_i
                        exit_reason = pending_exit_reason + "_deferred" if pending_exit_reason else simple
            elif pending_exit_reason is not None:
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

                if (not exit_now) and (pending_exit_reason is None) and (is_s or simple):
                    if is_limit_down_bar(prev_c, o_i, h_i, l_i, c_i, lim, at_open=at_open):
                        pending_exit_reason = simple or "signal_sell"
                        limit_deferred_count += 1
                    else:
                        exit_now = True
                        exit_px = ref_px
                        exit_reason = simple or "signal_sell"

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

                crash = stock_runs[slug]["crash_z"][tr["entry_i"]] if sizing.mode == "risk_budget" else None
                tgt_w = sizing.weight(hard_cap, stop_dist, crash)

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
