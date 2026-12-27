"""Add a fixed deadline to the unlimited first-profit rule."""
from ..UR.rule import decide as first_profit


def decide(policy, bar):
    profit = first_profit(policy, bar)
    if profit:
        return profit
    if bar.age + int(bar.at_open) >= policy.fixed_hold_days:
        return "fixed_horizon"
    return None
