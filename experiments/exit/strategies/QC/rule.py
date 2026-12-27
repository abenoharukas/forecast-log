"""Exit below entry or at the configured negative threshold."""


def decide(policy, bar):
    cut = policy.quick_cut_pct
    if cut is None:
        raise ValueError("QC requires quick_cut_pct")
    triggered = bar.check < bar.entry if cut == 0 else bar.check <= bar.entry * (1 + cut / 100)
    return "quick_cut" if triggered else None
