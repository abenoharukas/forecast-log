from dataclasses import dataclass
from pathlib import Path

from experiments.registry import discover


@dataclass(frozen=True)
class EntryPolicy:
    name: str
    price: str
    buy: str
    sell: str

    def __post_init__(self):
        if self.price not in ("open", "close") or not self.buy or not self.sell:
            raise ValueError(self.name)

    def signals(self, champion):
        if not champion.get(self.buy):
            if self.buy != "tail_buy_flag":
                raise ValueError(f"Missing {self.buy}")
            return champion["buy_flag"], champion["sell_flag"]
        return champion[self.buy], champion.get(self.sell) or champion["sell_flag"]


def entry_catalog():
    return discover(Path(__file__), EntryPolicy)
