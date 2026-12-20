#!/usr/bin/env python3
"""Inspect V6.0 Kronos High-Frequency + V4 Sniper pure-NumPy ensemble benchmarks and live pre-open signals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

V6_REPORT_PATH = ROOT / "artifacts" / "ml_champion" / "v6_kronos_report.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=("all", "ssec", "qqq", "spy"), default="all")
    parser.add_argument("--period", choices=("2015_2026", "2020_2026"), default="2015_2026")
    args = parser.parse_args()

    from forecast_log.champion import champion_status_payload

    live_doc = champion_status_payload(ROOT)
    mkts = ("spy", "qqq", "ssec") if args.market == "all" else (args.market,)
    labels = {
        "spy": "S&P 500 (SPY)",
        "qqq": "Nasdaq-100 ETF (QQQ)",
        "ssec": "A-Share Shanghai Composite (000001.SS)",
    }

    if V6_REPORT_PATH.is_file():
        v5 = json.loads(V6_REPORT_PATH.read_text(encoding="utf-8"))
        print(f"=== {v5['version']} ({v5['generated_at']}) ===")
        print(f"Validation: {v5['validation_protocol']}\n")
        for m in mkts:
            st = v5["markets"][m][args.period]
            oos_m = live_doc.get("markets", {}).get(m, {}).get("oos_metrics", {})
            print(f"[{labels[m]} — {args.period.replace('_', '-')} OOS (n={st['n_days']}, Base 5d↑={st['base_up_5d_pct']:.2f}%)]")
            print(
                f"  High-Frequency V6.2 BUY : n={st['buy_n']} ({st['buy_per_year']:.1f}/yr) | "
                f"5d Hit {st['buy_hit_5d_pct']:.2f}% | d3/d5 Hit {st['buy_hit_d3d5_pct']:.2f}% | "
                f"Avg 5d {st['buy_avg_ret5_pct']:+.3f}%  (vs V3 {st['v3_baseline_buy_hit_5d_pct']:.2f}%)"
            )
            print(
                f"  High-Frequency V6.2 SELL: n={st['sell_n']} | "
                f"5d Hit {st['sell_hit_5d_pct']:.2f}% | d3/d5 Hit {st['sell_hit_d3d5_pct']:.2f}% | "
                f"Avg 5d Short {st['sell_avg_short_ret5_pct']:+.3f}%"
            )
            print(
                f"  High-Frequency Combined: n={st['combined_n']} | "
                f"5d Hit {st['combined_hit_5d_pct']:.2f}% | d3/d5 Hit {st['combined_hit_d3d5_pct']:.2f}%"
            )
            if args.period == "2015_2026" and oos_m.get("sniper_buy_n"):
                print(
                    f"  Low-Frequency  V4 BUY  : n={oos_m['sniper_buy_n']} | "
                    f"5d Hit {oos_m['sniper_buy_hit_5d']*100:.2f}% | "
                    f"d3/d5 Hit {oos_m['sniper_buy_hit_d3d5']*100:.2f}% | "
                    f"Avg 5d {oos_m['sniper_buy_avg_ret5_pct']:+.3f}%"
                )
            print()

    print("=== Live Pure-NumPy Pre-Open Signals ===")
    print(f"{'Market':<8} {'LatestClosed':<13} {'HighFreq':<10} {'LowFreq':<10} {'P(5d↑)':<9} {'P(TP 5d)':<9} {'HF BuyThr':<10}")
    for m in mkts:
        m_info = live_doc.get("markets", {}).get(m)
        if not m_info:
            continue
        ptp = m_info.get("p_tp_5d")
        ptp_str = f"{ptp:.4f}" if ptp is not None else "—"
        print(
            f"{m.upper():<8} {str(m_info.get('latest_closed_date') or '—'):<13} "
            f"{m_info['high_freq_signal']:<10} {m_info['low_freq_signal']:<10} "
            f"{m_info['p_up_5d']:<9.4f} {ptp_str:<9} {m_info.get('thr_buy_hf', 0.0):<10.4f}"
        )


if __name__ == "__main__":
    main()
