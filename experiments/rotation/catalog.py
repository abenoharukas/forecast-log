"""File-based rotation strategies. No backtest or market data needed for selection."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
RUNTIME = BASE.parents[1] / "src/forecast_log/rotation.json"


@dataclass(frozen=True)
class RotationVariant:
    name: str
    mode: str  # "none" | "hard" | "soft"
    top_k: int = 2
    weak_breadth_entry: float = 0.35
    weak_ret60_entry: float = -0.10
    weak_entry_action: str = "block"  # "block" | "half"
    hold_weak_mode: str = "or"  # "or" | "and"  (rank>top_k OR/AND breadth<hold_breadth)
    hold_breadth_thr: float = 0.50
    tighten_mult: float = 1.0  # e.g. 0.70 tightens stop/trail by 30%
    trim_fraction: float = 0.0  # e.g. 0.50 trims 50% once on entering weak hold state
    prefer_turn_role: bool = False
    half_on_hold: bool = False

    def weak_hold(self, rank: int, breadth: float) -> bool:
        if self.mode != "soft":
            return False
        low, thin = rank > self.top_k, breadth < self.hold_breadth_thr
        return (low or thin) if self.hold_weak_mode == "or" else (low and thin)

    def entry_size(self, rank: int, breadth: float, ret60: float) -> float:
        if self.mode == "hard":
            return float(rank <= self.top_k)
        weak = rank > self.top_k and (breadth < self.weak_breadth_entry or ret60 < self.weak_ret60_entry)
        if self.mode == "soft" and (weak or (self.half_on_hold and self.weak_hold(rank, breadth))):
            return 0.0 if self.weak_entry_action == "block" else 0.5
        return 1.0


def catalog():
    entries = {}
    for path in sorted((BASE / "strategies").glob("*/strategy.json")):
        raw = json.loads(path.read_text())
        kind = raw.pop("kind")
        v = RotationVariant(path.parent.name, **raw)
        if (kind not in ("control", "research", "runtime") or v.mode not in ("none", "soft", "hard")
                or v.weak_entry_action not in ("block", "half") or v.hold_weak_mode not in ("or", "and")
                or type(v.top_k) is not int or v.top_k < 1
                or type(v.half_on_hold) is not bool or type(v.prefer_turn_role) is not bool
                or not 0 < v.tighten_mult <= 1 or not 0 <= v.trim_fraction < 1
                or not 0 <= v.weak_breadth_entry <= 1 or not 0 <= v.hold_breadth_thr <= 1
                or not math.isfinite(v.weak_ret60_entry)):
            raise ValueError(f"Invalid strategy: {path}")
        entries[v.name] = (kind, v)
    return entries


def runtime_config(name):
    kind, v = catalog()[name]
    # The current browser only supports half entries and one half trim.
    if not (kind == "runtime" and v.mode == "soft" and v.half_on_hold
            and v.weak_entry_action == "half" and v.hold_weak_mode == "and"
            and not v.prefer_turn_role and v.trim_fraction == 0.5 and v.tighten_mult == 0.7
            or kind == "control" and v.mode == "none"):
        raise ValueError(f"{name} is not supported by the application")
    groups = json.loads((BASE / "groups.json").read_text())
    if not set(groups["groups"].values()) <= groups["labels"].keys():
        raise ValueError("Unknown rotation group")
    return dict(**groups, policy=dict(
        rot_enabled=v.mode != "none", rot_policy_version=name, rot_top_k=v.top_k,
        rot_weak_breadth_entry=v.weak_breadth_entry, rot_weak_ret60_entry=v.weak_ret60_entry,
        rot_hold_weak_breadth=v.hold_breadth_thr, rot_tighten_mult=v.tighten_mult,
        rot_trim_fraction=v.trim_fraction,
    ))
