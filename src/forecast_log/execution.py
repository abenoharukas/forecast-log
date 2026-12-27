"""Daily-bar execution thresholds shared by stock research scripts."""

def limit_pct_for_symbol(sym: str) -> float | None:
    if not (sym.endswith(".SS") or sym.endswith(".SZ")):
        return None
    if sym == "000001.SS":
        return None
    code = sym.split(".")[0]
    if code.startswith(("300", "301", "688", "689")):
        return 0.197
    return 0.097


def is_limit_up_bar(prev_c: float, o: float, h: float, l: float, c: float, lim: float | None, at_open: bool = False) -> bool:
    if lim is None or prev_c <= 0:
        return False
    px = o if at_open else c
    if px >= prev_c * (1.0 + lim):
        return True
    if not at_open and abs(h - l) <= 1e-6 * max(px, 1.0) and px > prev_c * (1.0 + lim * 0.95):
        return True
    return False


def is_limit_down_bar(prev_c: float, o: float, h: float, l: float, c: float, lim: float | None, at_open: bool = False) -> bool:
    if lim is None or prev_c <= 0:
        return False
    px = o if at_open else c
    if px <= prev_c * (1.0 - lim):
        return True
    if not at_open and abs(h - l) <= 1e-6 * max(px, 1.0) and px < prev_c * (1.0 - lim * 0.95):
        return True
    return False
