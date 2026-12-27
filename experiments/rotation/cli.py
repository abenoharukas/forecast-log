"""Select application configuration or run an isolated rotation experiment."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json

from .catalog import BASE, RUNTIME, catalog, runtime_config


def main(argv=None):
    entries = catalog()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    commands.add_parser("check")
    commands.add_parser("activate").add_argument("name", choices=entries)
    for command in ("run", "legacy"):
        sub = commands.add_parser(command)
        sub.add_argument("--snapshot", action="store_true", help="use pinned Dec 25 local cache")
        if command == "run":
            sub.add_argument("names", nargs="+", choices=entries)
            sub.add_argument("--start", default="2020-01-01", type=iso_date)
            sub.add_argument("--end", type=iso_date)
            sub.add_argument("--fee", type=float, choices=[0.002, 0.004], default=0.002)
    args = parser.parse_args(argv)
    if args.command == "activate":
        try:
            config = runtime_config(args.name)
        except ValueError as e:
            parser.error(str(e))
        temp = RUNTIME.with_suffix(".json.tmp")
        temp.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
        temp.replace(RUNTIME)
        print(f"Selected {args.name} in {RUNTIME}. Restart local processes to reload.")
        return
    current = json.loads(RUNTIME.read_text())
    active = current["policy"]["rot_policy_version"]
    if args.command == "list":
        for name, (kind, _) in entries.items():
            print("*" if active == name else " ", kind.ljust(10), name)
        return
    if current != runtime_config(active):
        parser.error(f"Configuration drift. Review changes, then activate {active} again.")
    if args.command == "check":
        print(f"OK: {active}, {len(entries)} strategies")
        return

    from . import engine
    if args.snapshot and not engine.CACHE_PATH.exists():
        parser.error("Local historical cache missing. Omit --snapshot for a fresh run.")
    docs = engine.load_docs_cached() if args.snapshot else engine.closed_docs()
    if args.command == "legacy":
        engine.legacy_report(docs)
        return
    techs = {key: engine.compute_stock_technicals(doc) for key, doc in docs.items()}
    calendar, _, states = engine.build_point_in_time_sector_states(docs, techs)
    end = min(args.end or calendar[-1], calendar[-1])
    dates = [d for d in calendar if args.start <= d <= end]
    if len(dates) < 10:
        parser.error("Need at least 10 sessions in range")
    report = dict(start=dates[0], end=dates[-1], fee=args.fee, sessions=len(dates),
                  input="legacy snapshot (includes previews)" if args.snapshot else "closed bars",
                  execution="same-close approximation", runtime=current, strategies={})
    for name in args.names:
        v = entries[name][1]
        result = engine.simulate_portfolio_with_rotation(
            docs, techs, states, v, from_date=dates[0], to_date=dates[-1], fee_rt=args.fee)
        report["strategies"][name] = dict(settings=asdict(v), result=result)
        print(name, result)
    out = BASE.parents[1] / "artifacts/ml_champion/rotation_runs"
    out.mkdir(exist_ok=True, parents=True)
    path = out / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(path)


def iso_date(value):
    return datetime.strptime(value, "%Y-%m-%d").date().isoformat()
