#!/usr/bin/env python3
"""Inspect V3 Champion GPU Ensemble benchmarks and live pre-open signals (zero external deps)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
REPORT_PATH = ROOT / "artifacts" / "ml_champion" / "v3_champion_report.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=("all", "ssec", "qqq", "spy"), default="all")
    parser.add_argument("--period", choices=("2015_2026", "2020_2026"), default="2015_2026")
    args = parser.parse_args()

    if not REPORT_PATH.is_file():
        from forecast_log.champion import champion_status_payload

        live_doc = champion_status_payload(ROOT)
        print("=== V3 Champion Pure-NumPy Runtime (Live Status) ===\n")
        for m, m_info in live_doc.get("markets", {}).items():
            if args.market != "all" and m != args.market:
                continue
            print(f"[{m.upper()}] date={m_info['latest_closed_date']} signal={m_info['signal']} "
                  f"P(5d↑)={m_info['p_up_5d']:.4f} P(3d↑)={m_info['p_up_3d']:.4f} "
                  f"OOS_AUC(2020+)={m_info['oos_metrics'].get('auc_2020')}")
        return

    doc = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    print(f"=== {doc['version']} | Trained on {doc['device']} ({doc['generated_at']}) ===\n")

    mkts = ("ssec", "qqq", "spy") if args.market == "all" else (args.market,)
    labels = {"ssec": "A-Share 000001.SS (SSEC)", "qqq": "Nasdaq-100 (QQQ)", "spy": "S&P 500 (SPY)"}

    for m in mkts:
        st = doc["markets"][m][args.period]
        v9 = st["vs_full_9switch_buy"]
        vs = st["vs_full_sell"]
        t88 = st["ex_ante_tiers"].get("ex_ante_top_12pct (thr88)", {})
        print(f"[{labels[m]} — {args.period.replace('_', '-')} OOS (n={st['n_days']})]")
        print(f"  Base Rate: {st['base_rate_pct']:.2f}% (avg 5d: {st['base_avg_ret5_pct']:+.3f}%)")
        print(f"  All-Day OOS AUC: {st['champion_auc']:.4f} | Brier: {st['champion_brier']:.4f}")
        print(f"  Ex-Ante BUY (thr88, n={t88.get('n')}): Hit {t88.get('hit_pct')}% | Avg 5d {t88.get('avg_ret5_pct'):+.3f}%")
        if v9.get("ai_gated_hit_pct") is not None:
            print(
                f"  AI-Gated High-Conviction BUY (n={v9['ai_gated_top65pct_n']}): "
                f"Hit {v9['ai_gated_hit_pct']}% | Avg 5d {v9['ai_gated_avg_ret5_pct']:+.3f}% "
                f"(vs 9-switch rule {v9['rule_hit_pct']}% / {v9['rule_avg_ret5_pct']:+.3f}%)"
            )
        print(
            f"  Matched-N SELL (n={vs['rule_n']}): "
            f"Hit {vs['champion_same_n_sell_hit_pct']}% | Avg 5d Short {vs['champion_same_n_short_ret5_pct']:+.3f}% "
            f"(vs rule {vs['rule_sell_hit_pct']}% / {vs['rule_short_ret5_pct']:+.3f}%)\n"
        )

    print("=== Latest Pre-Open Signals ===")
    print(f"{'Market':<8} {'Date':<12} {'Signal':<12} {'P(Up 5d)':<10} {'P(Up 3d)':<10} {'FiLM-Trans':<11} {'BuyThr88':<10} {'SellThr05':<10}")
    for row in doc["latest_forecasts"]:
        if args.market != "all" and row["market"] != args.market:
            continue
        print(
            f"{row['market']:<8} {row['date']:<12} {row['signal']:<12} "
            f"{row['p_up_5d']:<10.4f} {row['p_up_3d']:<10.4f} {row['p_film_transformer']:<11.4f} "
            f"{row['thr_buy_88']:<10.4f} {row['thr_sell_05']:<10.4f}"
        )


if __name__ == "__main__":
    main()
