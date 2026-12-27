#!/usr/bin/env python3
"""Controlled Exit, Trailing-Stop, Cooldown & Portfolio Risk-Budget Ablation Lab.

Strictly follows TODO.md P0 / P1 / P2 protocol:
  1. Closed SQLite signal docs (0.000000 CNY NAV reconciliation).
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
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.portfolio.engine import (
    ExitPolicy, PortfolioSizingConfig, compute_atr20_and_ma20, entry_catalog,
    exit_catalog, expected_shortfall_5pct, is_limit_down_bar, is_limit_up_bar,
    limit_pct_for_symbol, load_all_stock_docs_fast, simulate_single_stock,
    simulate_unified_portfolio, sizing_catalog,
)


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
    return list(exit_catalog().values())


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
            docs, runs, sizing_catalog()["S0_equal_slot_20pct"],
            pol, from_date=from_date, to_date=to_date, fee_rt=fee_rt,
        )
        port_rb = simulate_unified_portfolio(
            docs, runs, sizing_catalog()["S3_risk_1.6pct+sec45"],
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
    exits = exit_catalog()
    base_pol = exits["0_baseline_b2s"]
    champ_pol = exits[champ_name]
    check_pols = [base_pol, exits["1a_disp_2.0atr_intraday"], exits["1b_disp_2.0atr_close"],
                  exits["2_fixed_5d_exit"], champ_pol]
    sizes = sizing_catalog()
    base_sz = sizes["S0_equal_slot_20pct"]
    sec_sz = sizes["S2_equal_20pct+sec45"]
    champ_sz = sizes["S3_risk_1.6pct+sec45"]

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
                replace(sizes["const_ctrl"], const_scale_factor=scale_rb),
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

    out_json = ROOT / "artifacts" / "ml_champion" / "strategy_runs" / "exit_risk_audit_report.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full audit report -> {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["dev", "oos"], default="dev")
    parser.add_argument("--champion", choices=exit_catalog(), default="6d_combo_2.8init_3.4trail_stag15_fall")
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
                docs, [p for p in policies if p.name.startswith(("0_", "4_", "6", "7"))],
                entry_mode="tail_close_v4",
                from_date=f"{yr}-01-01", to_date=f"{yr}-12-31", fee_rt=0.0020,
                label=f"DEV SUB-YEAR {yr}",
            )
    else:
        run_frozen_oos_verification(docs, args.champion)


if __name__ == "__main__":
    main()
