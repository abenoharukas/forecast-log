"""Replay the temporary Dec 27 experiments against the exact local Dec 25 input."""
from itertools import product
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np

from .. import engine
from .historical_filter import apply_filter


def replay(filtered):
    docs = engine.load_docs_cached()
    if filtered and apply_filter(docs) != 28:
        raise ValueError("Unexpected historical veto count")
    tech = {k: engine.compute_stock_technicals(x) for k, x in docs.items()}
    _, _, states = engine.build_point_in_time_sector_states(docs, tech)
    lag = {(b, k): states[a, k] for k, x in docs.items()
           for a, b in zip(x["time"], x["time"][1:]) if (a, k) in states}

    def run(state, variant, start):
        return engine.simulate_portfolio_with_rotation(
            docs, tech, state, variant, from_date=start, to_date="2026-12-24")

    lines = []
    for a, b, p in product(range(2), repeat=3):
        variant = engine.RotationVariant(
            "test", "soft", weak_entry_action="half", weak_breadth_entry=.35 if a else -99,
            weak_ret60_entry=-.1 if a else -99, hold_weak_mode="and",
            tighten_mult=.7 if b else 1, prefer_turn_role=bool(p))
        for tag, state in (("T", states), ("lag", lag)):
            row = [str(a), str(b), str(p), tag]
            for start in ("2020-01-01", "2024-01-01", "2025-12-25", "2026-06-25", "2026-09-25"):
                result = run(state, variant, start)
                field = "cagr_pct" if start == "2020-01-01" else "tot_ret_pct"
                row.extend(str(round(result[f], 2)) for f in (field, "max_dd_pct", "sharpe"))
                row.append("|")
            lines.append(" ".join(row))

    rng = random.Random(42)
    original = engine.ROTATION_GROUPS
    values = list(original.values())
    results = []
    for i in range(31):
        if i:
            rng.shuffle(values)
        with patch.object(engine, "ROTATION_GROUPS", dict(zip(original, values))):
            _, _, state = engine.build_point_in_time_sector_states(docs, tech)
        variant = engine.RotationVariant("half", "soft", weak_entry_action="half")
        result = run(state, variant, "2020-01-01")
        results.append([result[f] for f in ("cagr_pct", "max_dd_pct", "sharpe", "avg_exp_pct")])
    shuffled = np.array(results[1:])
    lines.append(f"{results[0]} {np.median(shuffled, axis=0)} {np.sum(shuffled >= results[0], axis=0)}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    for filtered, name in ((False, "rotation.txt"), (True, "filtered.txt")):
        if replay(filtered) != Path(__file__).with_name(name).read_text():
            raise SystemExit(f"Mismatch: {name}")
        print(f"OK: {name}")
