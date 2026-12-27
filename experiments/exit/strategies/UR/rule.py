"""Exit at the first close that covers both transaction fees."""


def decide(policy, bar):
    if bar.check * (1 - bar.fee / 2) > bar.entry * (1 + bar.fee / 2):
        return "first_profit"
    return None
