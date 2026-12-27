"""Compare selected entry, exit and sizing policies against common closed data."""
import argparse
from dataclasses import asdict
from datetime import date, datetime, timezone
import json
from pathlib import Path

from . import engine as lab

ROOT = Path(__file__).resolve().parents[2]


def run(args, docs, exits, sizes):
    first = args.start.isoformat()
    last = min(max(d["time"][-1] for d in docs.values()), args.end.isoformat())
    if first > last:
        raise ValueError("No trading days in range")
    opts = dict(from_date=first, to_date=last, fee_rt=args.fee)
    report = dict(**opts, universe=sorted(docs), input="closed bars", comparisons=[])
    for entry in args.entry:
        for name in args.exit:
            policy = exits[name]
            runs = {k: lab.simulate_single_stock(d, policy, entry_mode=entry, **opts)
                    for k, d in docs.items()}
            for key in args.sizing:
                size = sizes[key]
                result = lab.simulate_unified_portfolio(docs, runs, size, policy, **opts)
                if not result["valid"]:
                    raise ValueError("No valid portfolio, check date range and minimum 15 sessions")
                trades = result["port_trades"]
                closed = [t for t in trades if not t["is_open"]]
                metrics = {k: v for k, v in result.items() if k not in
                           ("calendar", "daily_rets", "port_trades", "per_stock_pnl_cny")}
                metrics.update(realized=len(closed), wins=sum(t["pnl_cny"] > 0 for t in closed),
                               largest_win_cny=max([0]+[t["pnl_cny"] for t in closed]))
                report["comparisons"].append(dict(entry=entry, exit=asdict(policy),
                                                   sizing=asdict(size), metrics=metrics))
                print(entry, name, key, f"NAV={metrics['end_nav_wan']:.2f}万",
                      f"DD={metrics['max_dd_pct']:.2f}%")
    return report


def main():
    exits, sizes = lab.exit_catalog(), lab.sizing_catalog()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("list", "run"))
    parser.add_argument("--entry", nargs="+", choices=lab.entry_catalog(), default=["tail_close_v4"])
    parser.add_argument("--exit", nargs="+", choices=exits, default=["0_baseline_b2s"])
    parser.add_argument("--sizing", nargs="+", choices=sizes, default=["S0_equal_slot_20pct"])
    parser.add_argument("--start", type=date.fromisoformat, default=date(2022, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date.max)
    parser.add_argument("--fee", type=float, choices=(.002, .004), default=.002)
    args = parser.parse_args()
    if args.command == "list":
        print("entry", *lab.entry_catalog())
        print("exit", *exits)
        print("sizing", *sizes)
        return
    result = run(args, lab.load_all_stock_docs_fast(), exits, sizes)
    folder = ROOT / "artifacts/ml_champion/strategy_runs"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
