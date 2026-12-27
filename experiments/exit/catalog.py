from dataclasses import dataclass
from functools import cached_property
from importlib import import_module
from pathlib import Path

from experiments.registry import discover


@dataclass(frozen=True, slots=True)
class ExitBar:
    entry: float
    check: float
    age: int
    at_open: bool
    fee: float


@dataclass(frozen=True)
class ExitPolicy:
    name: str
    fixed_hold_days: int = 0
    init_atr_mult: float = 0.0
    init_min_pct: float = 0.022
    init_max_pct: float = 0.120
    stop_exec_mode: str = "close"
    be_trigger_atr: float = 0.0
    be_lock_pct: float = 0.005
    trail_trigger_atr: float = 0.0
    trail_atr_mult: float = 3.2
    trail_min_pct: float = 0.085
    trail_max_pct: float = 0.180
    stag_days: int = 0
    stag_ceil_pct: float = 0.0
    stag_require_ma20_falling: bool = False
    cooldown_days: int = 0
    cooldown_fast_stop_only: bool = False
    ignore_signal_sell: bool = False
    quick_cut_pct: float | None = None
    profit_first: bool = False
    rule: str | None = None

    def __post_init__(self):
        if self.stop_exec_mode not in ("close", "intraday_low"):
            raise ValueError(self.stop_exec_mode)
        if min(self.fixed_hold_days, self.stag_days, self.cooldown_days) < 0:
            raise ValueError(self.name)
        if self.quick_cut_pct is not None and not -100 < self.quick_cut_pct <= 0:
            raise ValueError(self.name)

        if self.rule is not None:
            if not self.rule.isidentifier() or not Path(__file__).with_name("strategies").joinpath(
                self.rule, "rule.py"
            ).is_file():
                raise ValueError(f"Unknown exit rule {self.rule}")

    @cached_property
    def decide(self):
        if self.rule is None:
            return None
        return import_module(f".strategies.{self.rule}.rule", __package__).decide

    def simple_exit(self, entry, check, close, age, at_open, fee):
        if self.decide is None:
            return None
        price = close if self.profit_first else check
        return self.decide(self, ExitBar(entry, price, age, at_open, fee))


def exit_catalog():
    return discover(Path(__file__), ExitPolicy)
