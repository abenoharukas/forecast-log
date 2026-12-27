#!/usr/bin/env python3
"""Shared historical close-price simulation. Not a 14:45 execution model."""
from __future__ import annotations

import json
import math
from pathlib import Path
import pickle
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from forecast_log.execution import is_limit_down_bar, is_limit_up_bar, limit_pct_for_symbol
from experiments.inputs import closed_docs
from .catalog import RotationVariant, catalog
import forecast_log.stock_signals as ss


HKD_TO_CNY = 0.92
CACHE_PATH = ROOT / "artifacts" / "ml_champion" / "docs_25_rotation_cache.pkl"

ROTATION_GROUP_LABELS = ss.ROTATION_GROUP_LABELS
ROTATION_GROUPS = ss.ROTATION_GROUPS


def load_docs_cached(cache_path: Path = CACHE_PATH):
    """Explicit historical replay only. Never silently regenerate the original input."""
    import hashlib
    raw = cache_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "038c278461eeae64e000e67c2df13b5878fbadd7df1fda513413b4520fb54692":
        raise ValueError("Historical snapshot mismatch")
    return pickle.loads(raw)


def compute_stock_technicals(doc: dict[str, Any]) -> dict[str, list[Any]]:
    opens = [float(x) for x in doc["open"]]
    highs = [float(x) for x in doc["high"]]
    lows = [float(x) for x in doc["low"]]
    closes = [float(x) for x in doc["close"]]
    vols = [float(x) if x is not None else 0.0 for x in (doc.get("volume") or [0.0] * len(closes))]
    n = len(closes)

    tr = [0.0] * n
    for i in range(1, n):
        pc, c = closes[i - 1], closes[i]
        if pc > 0 and c > 0:
            h = highs[i] if highs[i] > 0 else c
            l = lows[i] if lows[i] > 0 else c
            tr[i] = max(h - l, abs(h - pc), abs(l - pc)) / pc

    atr20 = [0.025] * n
    ma20 = [0.0] * n
    ma20_falling = [False] * n
    ret20: list[float | None] = [None] * n
    ret60: list[float | None] = [None] * n
    vol_ratio = [1.0] * n

    for i in range(n):
        if i >= 1:
            lo = max(1, i - 19)
            win = tr[lo : i + 1]
            atr20[i] = sum(win) / len(win) if win else 0.025
        lo_m = max(0, i - 19)
        wc = [x for x in closes[lo_m : i + 1] if x > 0]
        ma20[i] = sum(wc) / len(wc) if wc else closes[i]
        if i >= 5 and ma20[i - 5] > 0:
            ma20_falling[i] = ma20[i] < ma20[i - 5]
        if i >= 20 and closes[i - 20] > 0 and closes[i] > 0:
            ret20[i] = closes[i] / closes[i - 20] - 1.0
        if i >= 60 and closes[i - 60] > 0 and closes[i] > 0:
            ret60[i] = closes[i] / closes[i - 60] - 1.0
        if i >= 20:
            pv = [v for v in vols[i - 20 : i] if v > 0]
            if pv and vols[i] > 0:
                vol_ratio[i] = vols[i] / (sum(pv) / len(pv))

    return {
        "atr20": atr20,
        "ma20": ma20,
        "ma20_falling": ma20_falling,
        "ret20": ret20,
        "ret60": ret60,
        "vol_ratio": vol_ratio,
    }


def build_point_in_time_sector_states(
    docs: dict[str, dict[str, Any]],
    techs: dict[str, dict[str, list[Any]]],
) -> tuple[list[str], dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    """Compute strictly point-in-time (<= T) daily sector metrics and per-stock roles.

    Returns:
      calendar: sorted trading dates across universe
      sector_state[(date, group)]: dict(ret20, ret60, breadth20, rs_rank, rs_total, is_turn, n_stocks)
      stock_state[(date, slug)]: dict(group, rs_rank, rs_total, breadth20, ret20, ret60, is_turn, role, is_breakout)
    """
    date_set: set[str] = set()
    dmaps: dict[str, dict[str, int]] = {}
    for slug, doc in docs.items():
        dm = {}
        for i, d in enumerate(doc["time"]):
            if doc["close"][i] and float(doc["close"][i]) > 0:
                dm[d] = i
                date_set.add(d)
        dmaps[slug] = dm

    calendar = sorted(date_set)
    groups = list(ROTATION_GROUP_LABELS.keys())
    group_slugs: dict[str, list[str]] = {g: [] for g in groups}
    for slug in docs:
        g = ROTATION_GROUPS.get(slug, "def_other")
        group_slugs.setdefault(g, []).append(slug)

    # Track prior ret20 history per group for turn detection (20D cooldown)
    ret20_hist: dict[str, list[float | None]] = {g: [] for g in groups}
    last_turn_t: dict[str, int] = {g: -999 for g in groups}

    sector_state: dict[tuple[str, str], dict[str, Any]] = {}
    stock_state: dict[tuple[str, str], dict[str, Any]] = {}

    for t_idx, d in enumerate(calendar):
        raw_g: dict[str, dict[str, Any]] = {}
        for g in groups:
            r20s: list[float] = []
            r60s: list[float] = []
            above_ma = 0
            n_ma = 0
            per_stk_r20: list[tuple[str, float]] = []
            for slug in group_slugs.get(g, []):
                i = dmaps[slug].get(d)
                if i is None:
                    continue
                c = float(docs[slug]["close"][i])
                ma = techs[slug]["ma20"][i]
                if ma > 0:
                    n_ma += 1
                    if c > ma:
                        above_ma += 1
                r20 = techs[slug]["ret20"][i]
                r60 = techs[slug]["ret60"][i]
                if r20 is not None:
                    r20s.append(r20)
                    per_stk_r20.append((slug, r20))
                if r60 is not None:
                    r60s.append(r60)

            s_r20 = float(np.mean(r20s)) if r20s else None
            s_r60 = float(np.mean(r60s)) if r60s else None
            breadth = (above_ma / n_ma) if n_ma > 0 else 0.5

            hist = ret20_hist[g]
            prev_r20 = hist[-1] if hist else None
            is_turn = False
            if s_r20 is not None and prev_r20 is not None and prev_r20 < 0.0 and s_r20 >= 0.0:
                recent = [x for x in hist[-10:] if x is not None]
                if recent and min(recent) <= -0.03 and (t_idx - last_turn_t[g]) >= 20:
                    is_turn = True
                    last_turn_t[g] = t_idx
            hist.append(s_r20)

            raw_g[g] = {
                "ret20": s_r20,
                "ret60": s_r60,
                "breadth20": breadth,
                "is_turn": is_turn,
                "n_stocks": n_ma,
                "per_stk_r20": per_stk_r20,
            }

        # Rank groups by ret20 descending (groups without ret20 placed last)
        ranked = sorted(
            [g for g in groups if raw_g[g]["n_stocks"] > 0],
            key=lambda g: (raw_g[g]["ret20"] is None, -(raw_g[g]["ret20"] or -999.0), g),
        )
        rs_total = len(ranked)
        rank_map = {g: idx + 1 for idx, g in enumerate(ranked)}

        for g in ranked:
            info = raw_g[g]
            rk = rank_map[g]
            sector_state[(d, g)] = {
                "ret20": info["ret20"],
                "ret60": info["ret60"],
                "breadth20": info["breadth20"],
                "rs_rank": rk,
                "rs_total": rs_total,
                "is_turn": info["is_turn"],
                "n_stocks": info["n_stocks"],
            }
            sorted_stk = sorted(info["per_stk_r20"], key=lambda x: (-x[1], x[0]))
            leader_slug = sorted_stk[0][0] if len(sorted_stk) >= 2 else None
            laggard_slug = sorted_stk[-1][0] if len(sorted_stk) >= 2 else None

            for slug in group_slugs.get(g, []):
                i = dmaps[slug].get(d)
                if i is None:
                    continue
                doc = docs[slug]
                o = float(doc["open"][i]) if doc["open"][i] else float(doc["close"][i])
                c = float(doc["close"][i])
                ma = techs[slug]["ma20"][i]
                vr = techs[slug]["vol_ratio"][i]
                is_bo = (c > o) and (vr >= 1.3) and (ma > 0 and c > ma)
                if is_bo:
                    role = "breakout"
                elif slug == leader_slug:
                    role = "leader"
                elif slug == laggard_slug:
                    role = "laggard"
                else:
                    role = "mid"
                stock_state[(d, slug)] = {
                    "group": g,
                    "rs_rank": rk,
                    "rs_total": rs_total,
                    "breadth20": info["breadth20"],
                    "ret20": info["ret20"],
                    "ret60": info["ret60"],
                    "is_turn": info["is_turn"],
                    "role": role,
                    "is_breakout": is_bo,
                }

    return calendar, sector_state, stock_state


def simulate_portfolio_with_rotation(
    docs: dict[str, dict[str, Any]],
    techs: dict[str, dict[str, list[Any]]],
    stock_state: dict[tuple[str, str], dict[str, Any]],
    variant: RotationVariant,
    *,
    from_date: str,
    to_date: str,
    fee_rt: float = 0.0020,
    exclude_slug: str | None = None,
    use_tail: bool = True,
) -> dict[str, Any]:
    """Unified 1,000,000 CNY portfolio simulation with strict T+1, limits & rotation."""
    pol = ss.ADAPTIVE_EXIT_POLICY
    risk_budget_pct = float(pol.get("risk_budget_pct", 1.6)) / 100.0
    sector_cap_w = float(pol.get("sector_cap_pct", 45.0)) / 100.0
    div_disable_stag = bool(pol.get("dividend_disable_stagnation", True))

    date_set: set[str] = set()
    dmaps: dict[str, dict[str, int]] = {}
    for slug, doc in docs.items():
        if slug == exclude_slug:
            continue
        dm = {}
        for i, d in enumerate(doc["time"]):
            if from_date <= d <= to_date and doc["close"][i] and float(doc["close"][i]) > 0:
                dm[d] = i
                date_set.add(d)
        dmaps[slug] = dm

    calendar = sorted(date_set)
    if len(calendar) < 10:
        return {"valid": False}

    init_cap = 1_000_000.0
    cash_cny = init_cap
    positions: dict[str, dict[str, Any]] = {}
    nav_curve: list[float] = []
    daily_rets: list[float] = []
    exp_series: list[float] = []
    prev_nav = init_cap
    peak_nav = init_cap
    max_dd = 0.0
    trades: list[dict[str, Any]] = []
    total_turnover = 0.0

    for d in calendar:
        # 1) Mark-to-market & evaluate exits for existing positions (strict T+1)
        for slug in list(positions.keys()):
            pos = positions[slug]
            i = dmaps[slug].get(d)
            if i is None:
                continue
            doc = docs[slug]
            o_i = float(doc["open"][i]) if doc["open"][i] else float(doc["close"][i])
            h_i = float(doc["high"][i]) if doc["high"][i] else float(doc["close"][i])
            l_i = float(doc["low"][i]) if doc["low"][i] else float(doc["close"][i])
            c_i = float(doc["close"][i])
            prev_c = float(doc["close"][i - 1]) if i > 0 and doc["close"][i - 1] else o_i
            pos["last_px"] = c_i
            lim = limit_pct_for_symbol(doc["symbol"])
            is_ashare = doc["symbol"].endswith(".SS") or doc["symbol"].endswith(".SZ")
            if is_ashare and d <= pos["entry_date"]:
                if c_i > pos["peak_px"]:
                    pos["peak_px"] = c_i
                continue

            ch = doc["champion"]
            buy_arr = ch["tail_buy_flag"] if (use_tail and ch.get("tail_buy_flag")) else ch["buy_flag"]
            sell_arr = (ch.get("tail_sell_flag") or ch["sell_flag"]) if (use_tail and ch.get("tail_buy_flag")) else ch["sell_flag"]
            reg_arr = ch.get("regime_code") or []
            reg = reg_arr[i] if i < len(reg_arr) else "normal"
            is_bear = (reg == "bear")
            is_b = bool(buy_arr[i] == 1)
            is_s = (not is_b) and bool(sell_arr[i] == 1)

            atr_now = techs[slug]["atr20"][i]
            eff_atr = max(pos["entry_atr"], atr_now, 0.008)
            ma20 = techs[slug]["ma20"][i]
            ma20_falling = techs[slug]["ma20_falling"][i]

            st = stock_state.get((d, slug))
            in_top_k = True if st is None else (st["rs_rank"] <= variant.top_k)
            breadth = 0.5 if st is None else st["breadth20"]

            is_weak_hold = variant.weak_hold(st["rs_rank"] if st else 1, breadth)

            # Base regime parameters matching stock_signals.py ADAPTIVE_EXIT_POLICY
            init_mult = float(pol["bear_init_stop_atr_mult"] if is_bear else pol["init_stop_atr_mult"])
            init_min = float(pol["bear_init_stop_min_pct"] if is_bear else pol["init_stop_min_pct"]) / 100.0
            init_max = float(pol["bear_init_stop_max_pct"] if is_bear else pol["init_stop_max_pct"]) / 100.0
            be_trig = float(pol["bear_be_trigger_atr_mult"] if is_bear else pol["be_trigger_atr_mult"])
            be_lock = float(pol["be_lock_pct"]) / 100.0
            tr_trig = float(pol["bear_trail_trigger_atr_mult"] if is_bear else pol["trail_trigger_atr_mult"])
            tr_mult = float(pol["bear_trail_atr_mult"] if is_bear else pol["trail_atr_mult"])
            tr_min = float(pol["bear_trail_min_pct"] if is_bear else pol["trail_min_pct"]) / 100.0
            tr_max = float(pol["bear_trail_max_pct"] if is_bear else pol["trail_max_pct"]) / 100.0
            stag_days = int(pol["bear_stagnation_days"] if is_bear else pol["stagnation_days"])

            # Soft rotation tightening when holding in a weakening sector
            t_mult = variant.tighten_mult if is_weak_hold else 1.0
            init_d = min(init_max * t_mult, max(init_min * t_mult, init_mult * t_mult * pos["entry_atr"]))
            stop_px = pos["entry_px"] * (1.0 - init_d)
            stop_tag = "stop_init_atr"

            peak_gain = pos["peak_px"] / pos["entry_px"] - 1.0
            if peak_gain >= be_trig * pos["entry_atr"]:
                be_px = pos["entry_px"] * (1.0 + be_lock)
                if be_px > stop_px:
                    stop_px = be_px
                    stop_tag = "stop_breakeven_lock"
            if peak_gain >= tr_trig * pos["entry_atr"]:
                tr_d = min(tr_max * t_mult, max(tr_min * t_mult, tr_mult * t_mult * eff_atr))
                tr_px = pos["peak_px"] * (1.0 - tr_d)
                if tr_px > stop_px:
                    stop_px = tr_px
                    stop_tag = "stop_chandelier_trail"

            # Optional 1-time partial trim for soft rotation
            if (
                variant.mode == "soft"
                and variant.trim_fraction > 0
                and is_weak_hold
                and not pos["trimmed"]
                and not is_limit_down_bar(prev_c, o_i, h_i, l_i, c_i, lim, at_open=False)
            ):
                trim_sh = pos["shares"] * variant.trim_fraction
                gross_cny = trim_sh * c_i * pos["fx"]
                fee_cny = gross_cny * (fee_rt * 0.5)
                cash_cny += gross_cny - fee_cny
                total_turnover += gross_cny
                pos["shares"] -= trim_sh
                pos["cost_cny"] *= (1.0 - variant.trim_fraction)
                pos["trimmed"] = True
                net_r = ((c_i / pos["entry_px"]) * (1.0 - fee_rt * 0.5) / (1.0 + fee_rt * 0.5) - 1.0) * 100.0
                trades.append({"slug": slug, "ret_pct": net_r, "reason": "soft_rot_trim50"})

            exit_reason: str | None = None
            hold_len = i - pos["entry_i"]
            if pos["pending_exit"] is not None:
                if not is_limit_down_bar(prev_c, o_i, h_i, l_i, c_i, lim, at_open=False):
                    exit_reason = pos["pending_exit"] + "_deferred"
            else:
                if variant.mode == "hard" and not in_top_k:
                    exit_reason = "hard_rot_drop_top2"
                elif c_i <= stop_px:
                    exit_reason = stop_tag
                elif (
                    stag_days > 0
                    and hold_len >= stag_days
                    and not (div_disable_stag and slug == "changjiang")
                    and (c_i / pos["entry_px"] - 1.0) <= 0.0
                    and c_i < ma20
                    and ma20_falling
                ):
                    exit_reason = "time_stagnation"
                elif is_s:
                    exit_reason = "signal_sell"

            if exit_reason is not None:
                if is_limit_down_bar(prev_c, o_i, h_i, l_i, c_i, lim, at_open=False):
                    pos["pending_exit"] = exit_reason.replace("_deferred", "")
                else:
                    gross_cny = pos["shares"] * c_i * pos["fx"]
                    fee_cny = gross_cny * (fee_rt * 0.5)
                    cash_cny += gross_cny - fee_cny
                    total_turnover += gross_cny
                    net_r = ((c_i / pos["entry_px"]) * (1.0 - fee_rt * 0.5) / (1.0 + fee_rt * 0.5) - 1.0) * 100.0
                    trades.append({"slug": slug, "ret_pct": net_r, "reason": exit_reason})
                    positions.pop(slug)
                    continue

            if c_i > pos["peak_px"]:
                pos["peak_px"] = c_i

        # 2) Compute current NAV & group exposure
        pos_val_cny = 0.0
        grp_val_cny: dict[str, float] = {}
        for slug, pos in positions.items():
            v = pos["shares"] * pos["last_px"] * pos["fx"]
            pos_val_cny += v
            g = ROTATION_GROUPS.get(slug, "def_other")
            grp_val_cny[g] = grp_val_cny.get(g, 0.0) + v
        cur_nav = cash_cny + pos_val_cny

        # 3) Candidate new entries
        if cash_cny > 1000.0 and cur_nav > 0:
            cands: list[tuple[tuple[int, float, str], str, int, float]] = []
            for slug, doc in docs.items():
                if slug == exclude_slug or slug in positions:
                    continue
                i = dmaps[slug].get(d)
                if i is None:
                    continue
                ch = doc["champion"]
                buy_arr = ch["tail_buy_flag"] if (use_tail and ch.get("tail_buy_flag")) else ch["buy_flag"]
                if buy_arr[i] != 1:
                    continue
                o_i = float(doc["open"][i]) if doc["open"][i] else float(doc["close"][i])
                h_i = float(doc["high"][i]) if doc["high"][i] else float(doc["close"][i])
                l_i = float(doc["low"][i]) if doc["low"][i] else float(doc["close"][i])
                c_i = float(doc["close"][i])
                prev_c = float(doc["close"][i - 1]) if i > 0 and doc["close"][i - 1] else o_i
                lim = limit_pct_for_symbol(doc["symbol"])
                if is_limit_up_bar(prev_c, o_i, h_i, l_i, c_i, lim, at_open=False):
                    continue

                st = stock_state.get((d, slug))
                rk = 99 if st is None else st["rs_rank"]
                breadth = 0.5 if st is None else st["breadth20"]
                r60 = 0.0 if (st is None or st["ret60"] is None) else st["ret60"]
                is_turn = False if st is None else st["is_turn"]
                role = "mid" if st is None else st["role"]

                size_mult = variant.entry_size(rk, breadth, r60)
                if not size_mult:
                    continue

                # Priority key
                sc_arr = ch.get("p_up_5d") or []
                sc = float(sc_arr[i]) if (i < len(sc_arr) and sc_arr[i] is not None) else 0.5
                turn_prio = 0
                if variant.prefer_turn_role:
                    if is_turn and role in ("breakout", "leader"):
                        turn_prio = -2
                    elif rk <= variant.top_k and role in ("breakout", "leader"):
                        turn_prio = -1
                    elif role == "laggard":
                        turn_prio = 1
                cands.append(((turn_prio, -sc, slug), slug, i, size_mult))

            for _, slug, i, size_mult in sorted(cands, key=lambda x: x[0]):
                doc = docs[slug]
                c_i = float(doc["close"][i])
                fx = HKD_TO_CNY if doc.get("currency") == "HKD" else 1.0
                atr_i = max(techs[slug]["atr20"][i], 0.01)
                stop_d = min(float(pol["init_stop_max_pct"]) / 100.0, max(float(pol["init_stop_min_pct"]) / 100.0, float(pol["init_stop_atr_mult"]) * atr_i))
                hard_cap = float(ss.STOCK_REGISTRY[slug]["single_stock_max_weight"])
                tgt_w = min(hard_cap, risk_budget_pct / max(stop_d, 0.02)) * size_mult

                g = ROTATION_GROUPS.get(slug, "def_other")
                rem_grp_w = max(0.0, sector_cap_w - grp_val_cny.get(g, 0.0) / cur_nav)
                tgt_w = min(tgt_w, rem_grp_w)
                avail_w = (cash_cny / (1.0 + fee_rt * 0.5)) / cur_nav
                eff_w = min(tgt_w, avail_w)
                if eff_w < 0.02:
                    continue

                invest_cny = eff_w * cur_nav
                buy_fee = invest_cny * (fee_rt * 0.5)
                total_cost = invest_cny + buy_fee
                if total_cost > cash_cny:
                    total_cost = cash_cny
                    invest_cny = total_cost / (1.0 + fee_rt * 0.5)
                shares = (invest_cny / fx) / c_i
                cash_cny -= total_cost
                total_turnover += invest_cny
                grp_val_cny[g] = grp_val_cny.get(g, 0.0) + invest_cny
                positions[slug] = {
                    "shares": shares,
                    "fx": fx,
                    "entry_px": c_i,
                    "last_px": c_i,
                    "entry_date": d,
                    "entry_i": i,
                    "entry_atr": atr_i,
                    "peak_px": c_i,
                    "cost_cny": total_cost,
                    "pending_exit": None,
                    "trimmed": variant.half_on_hold and size_mult < 1,
                }

        # 4) End-of-day NAV
        eod_pos = sum(p["shares"] * p["last_px"] * p["fx"] for p in positions.values())
        eod_nav = cash_cny + eod_pos
        nav_curve.append(eod_nav)
        exp_series.append(eod_pos / eod_nav if eod_nav > 0 else 0.0)
        if prev_nav > 0:
            daily_rets.append(eod_nav / prev_nav - 1.0)
        prev_nav = eod_nav
        if eod_nav > peak_nav:
            peak_nav = eod_nav
        dd = eod_nav / peak_nav - 1.0
        if dd < max_dd:
            max_dd = dd

    end_nav = nav_curve[-1]
    years = max(0.05, len(calendar) / 244.0)
    tot_ret = (end_nav / init_cap - 1.0) * 100.0
    cagr = ((end_nav / init_cap) ** (1.0 / years) - 1.0) * 100.0 if end_nav > 0 else -100.0
    sharpe = (
        float(np.mean(daily_rets) / np.std(daily_rets) * math.sqrt(252.0))
        if len(daily_rets) > 10 and np.std(daily_rets) > 1e-9
        else 0.0
    )
    wins = sum(1 for t in trades if t["ret_pct"] > 0)
    wr = (wins / len(trades) * 100.0) if trades else 0.0
    return {
        "valid": True,
        "end_nav_wan": end_nav / 10_000.0,
        "tot_ret_pct": tot_ret,
        "cagr_pct": cagr,
        "max_dd_pct": max_dd * 100.0,
        "sharpe": sharpe,
        "avg_exp_pct": float(np.mean(exp_series)) * 100.0,
        "trades": len(trades),
        "win_rate_pct": wr,
        "ann_turnover_x": (total_turnover / init_cap) / years,
    }


def legacy_report(docs) -> None:
    techs = {slug: compute_stock_technicals(doc) for slug, doc in docs.items()}
    cal, sec_states, stk_states = build_point_in_time_sector_states(docs, techs)
    last_dt = cal[-1]
    print(f"Calendar: {cal[0]} .. {last_dt} ({len(cal)} days)")

    # Print sample latest sector snapshot
    print("\n=== Latest Sector Rotation Snapshot (" + last_dt + ") ===")
    for g in ROTATION_GROUP_LABELS:
        st = sec_states.get((last_dt, g))
        if st:
            r20 = f"{st['ret20']*100:+.2f}%" if st["ret20"] is not None else "n/a"
            r60 = f"{st['ret60']*100:+.2f}%" if st["ret60"] is not None else "n/a"
            print(
                f"  {g:10s} ({ROTATION_GROUP_LABELS[g]}) | RS {st['rs_rank']}/{st['rs_total']} | "
                f"ret20={r20} ret60={r60} | breadth20={st['breadth20']*100:.1f}% | turn={st['is_turn']}"
            )

    entries = catalog()
    variants = [entries[name][1] for name in (
        "A_baseline", "B_hard_rot", "C1_soft_blk_t30_or", "C2_soft_half_t35_or",
        "C3_soft_blk_trim50", "C4_soft_blk_t25_and", "C5_soft_half_t30_and",
    )]

    windows = [
        ("2020-2026", "2020-01-01", last_dt),
        ("2020-2023", "2020-01-01", "2023-12-31"),
        ("2024-2026", "2024-01-01", last_dt),
        ("1Y", "2025-12-25", last_dt),
        ("6M", "2026-06-25", last_dt),
        ("3M", "2026-09-25", last_dt),
    ]

    results: dict[str, dict[str, Any]] = {}
    for w_name, f_dt, t_dt in windows:
        print(f"\n{'=' * 116}")
        print(f"WINDOW: {w_name} ({f_dt} .. {t_dt}) | fee=0.20% round-trip | 100万 CNY Unified Portfolio")
        print(f"{'=' * 116}")
        results[w_name] = {}
        for v in variants:
            res = simulate_portfolio_with_rotation(
                docs, techs, stk_states, v, from_date=f_dt, to_date=t_dt, fee_rt=0.0020
            )
            results[w_name][v.name] = res
            if not res["valid"]:
                print(f"  {v.name:22s} | INVALID (too few days)")
                continue
            print(
                f"  {v.name:22s} | NAV={res['end_nav_wan']:6.1f}万 | Ret={res['tot_ret_pct']:+7.2f}% | "
                f"CAGR={res['cagr_pct']:+6.2f}% | MaxDD={res['max_dd_pct']:+6.2f}% | Sh={res['sharpe']:+.2f} | "
                f"Exp={res['avg_exp_pct']:4.1f}% | Tr={res['trades']:3d}(WR {res['win_rate_pct']:4.1f}%)"
            )

    # Check Promotion Criteria for each C variant vs A_baseline
    print(f"\n{'=' * 116}")
    print("PROMOTION CRITERIA CHECK (vs A_baseline)")
    print(f"{'=' * 116}")
    for v in variants[2:]:
        a_full = results["2020-2026"]["A_baseline"]
        c_full = results["2020-2026"][v.name]
        cagr_ratio = (c_full["cagr_pct"] / a_full["cagr_pct"]) if a_full["cagr_pct"] > 0 else 0.0
        sh_ok = c_full["sharpe"] >= a_full["sharpe"]
        short_checks = []
        for sw in ("1Y", "6M", "3M"):
            ra = results[sw]["A_baseline"]
            rc = results[sw][v.name]
            dd_cut = (1.0 - abs(rc["max_dd_pct"]) / max(abs(ra["max_dd_pct"]), 1e-6)) * 100.0
            ret_ok = rc["tot_ret_pct"] >= ra["tot_ret_pct"]
            short_checks.append((sw, dd_cut, ret_ok, ra["max_dd_pct"], rc["max_dd_pct"], ra["tot_ret_pct"], rc["tot_ret_pct"]))
        sc_str = " | ".join(
            f"{sw}: DDcut={dc:+.1f}%({am:+.1f}->{cm:+.1f}%) Ret={ar:+.1f}->{cr:+.1f}%({'OK' if ro else 'NO'})"
            for sw, dc, ro, am, cm, ar, cr in short_checks
        )
        print(f"  {v.name:22s} | 7Y CAGR_keep={cagr_ratio*100:5.1f}% | Sh {a_full['sharpe']:+.2f}->{c_full['sharpe']:+.2f}({'OK' if sh_ok else 'NO'}) | {sc_str}")

    # 2x fee stress & Leave-One-Out for best candidate (by composite score)
    best_v = max(
        variants[2:],
        key=lambda v: (
            results["2020-2026"][v.name]["sharpe"]
            + 0.01 * results["1Y"][v.name]["tot_ret_pct"]
            + 0.01 * results["6M"][v.name]["tot_ret_pct"]
            + 0.01 * results["3M"][v.name]["tot_ret_pct"]
        ),
    )
    print(f"\n{'=' * 116}")
    print(f"ROBUSTNESS CHECK FOR TOP CANDIDATE: {best_v.name} (2x fee 0.40% + Leave-One-Out 2020-2026)")
    print(f"{'=' * 116}")
    for sw, f_dt, t_dt in (("2020-2026", "2020-01-01", last_dt), ("1Y", "2025-12-25", last_dt), ("6M", "2026-06-25", last_dt)):
        ra2 = simulate_portfolio_with_rotation(docs, techs, stk_states, variants[0], from_date=f_dt, to_date=t_dt, fee_rt=0.0040)
        rc2 = simulate_portfolio_with_rotation(docs, techs, stk_states, best_v, from_date=f_dt, to_date=t_dt, fee_rt=0.0040)
        print(
            f"  2xFee {sw:9s} | A: CAGR={ra2['cagr_pct']:+6.2f}% Ret={ra2['tot_ret_pct']:+7.2f}% DD={ra2['max_dd_pct']:+6.2f}% Sh={ra2['sharpe']:+.2f} || "
            f"C: CAGR={rc2['cagr_pct']:+6.2f}% Ret={rc2['tot_ret_pct']:+7.2f}% DD={rc2['max_dd_pct']:+6.2f}% Sh={rc2['sharpe']:+.2f}"
        )

    loo_sh_pos = 0
    loo_dd_pos = 0
    worst_sh_diff = (None, 999.0)
    for ex_slug in docs:
        ra_x = simulate_portfolio_with_rotation(docs, techs, stk_states, variants[0], from_date="2020-01-01", to_date=last_dt, fee_rt=0.0020, exclude_slug=ex_slug)
        rc_x = simulate_portfolio_with_rotation(docs, techs, stk_states, best_v, from_date="2020-01-01", to_date=last_dt, fee_rt=0.0020, exclude_slug=ex_slug)
        dsh = rc_x["sharpe"] - ra_x["sharpe"]
        if dsh >= 0:
            loo_sh_pos += 1
        if rc_x["max_dd_pct"] >= ra_x["max_dd_pct"]:
            loo_dd_pos += 1
        if dsh < worst_sh_diff[1]:
            worst_sh_diff = (ex_slug, dsh)
    print(f"  LOO 2020-2026 ({best_v.name} vs A): Sharpe>={loo_sh_pos}/25 | MaxDD better/eq={loo_dd_pos}/25 | worst ΔSh={worst_sh_diff[0]} ({worst_sh_diff[1]:+.3f})")

    out_path = ROOT / "artifacts" / "ml_champion" / "rotation_runs" / "legacy.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")
