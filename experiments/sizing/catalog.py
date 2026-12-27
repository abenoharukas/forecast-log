from dataclasses import dataclass
from pathlib import Path

from experiments.registry import discover


@dataclass(frozen=True)
class PortfolioSizingConfig:
    name: str
    mode: str = "equal_slot"
    max_single_weight: float = 0.20
    risk_budget_pct: float = 0.016
    sector_cap_weight: float = 1.00
    crash_damp_enable: bool = False
    const_scale_factor: float = 1.0

    def __post_init__(self):
        if self.mode not in ("equal_slot", "risk_budget", "const_scale"):
            raise ValueError(self.mode)
        for value in (self.max_single_weight, self.risk_budget_pct, self.sector_cap_weight):
            if not 0 < value <= 1:
                raise ValueError(self.name)
        if not 0 <= self.const_scale_factor < float("inf"):
            raise ValueError(self.name)

    def weight(self, hard_cap, stop_dist, crash):
        if self.mode == "risk_budget":
            weight = min(hard_cap, self.risk_budget_pct / max(stop_dist, 0.02))
            if self.crash_damp_enable and crash is not None and float(crash) >= 0.8:
                weight *= 0.65
            return weight
        if self.mode == "const_scale":
            return self.max_single_weight * self.const_scale_factor
        return self.max_single_weight


def sizing_catalog():
    return discover(Path(__file__), PortfolioSizingConfig)
