"""新闻关键字表：一个概念一条正则，桶分两边。

放在 `src/` 而不是 `experiments/`，因为 `daily.py` 每天要算一遍并写进记录，而
`experiments/news_keywords.py` 要拿同一张表做历史检验。同一张表，两处使用——否则量和
上线用的不是同一个东西。

表窄是故意的：宽正则（比如 `\\bbank\\b`）几乎每天都命中，测出来永远等于基率，等于没测。
"""

from __future__ import annotations

import re

LEXICON: dict[str, str] = {
    "fed": r"\bfed\b|federal reserve|fomc",
    "rate hike": r"raise rates|rate hike|hike rates|tighten",
    "rate cut": r"cut rates|rate cut|easing|stimulus",
    "inflation": r"inflation|consumer prices",
    "recession": r"recession|downturn|slowdown",
    "tariff": r"tariff|trade war|trade dispute",
    "jobs": r"unemployment|payrolls|jobless|jobs report|job cuts",
    "gdp": r"\bgdp\b|economic growth",
    "oil": r"oil price|crude|opec|barrel",
    "dollar": r"dollar|currency market",
    "bond yields": r"bond yield|treasury yield|yields",
    "stocks up": r"record high|shares (rise|surge|gain)|rally|stocks (rise|jump|climb)",
    "stocks down": r"sell-?off|plunge|slump|crash|tumble|stocks (fall|drop|slide)",
    "earnings": r"earnings|profit warning|quarterly results",
    "ipo": r"\bipo\b|initial public offering",
    "bankruptcy": r"bankrupt|insolven|default",
    "china": r"\bchina\b|beijing|pboc",
    "europe": r"\becb\b|eurozone|european central bank",
    "geopolitics": r"sanction|invasion|missile|air ?strike|military operation|\bwar\b",
    "trade deal": r"trade deal|trade agreement|exports|imports",
    "crypto": r"bitcoin|crypto|blockchain",
    "housing": r"housing|home sales|mortgage",
    "banks": r"\bbank\b|banking crisis|lender",
    "election": r"election|referendum|vote",
}

RISK_OFF = ("geopolitics", "recession", "bankruptcy", "tariff", "stocks down", "banks")
RISK_ON = ("rate cut", "stocks up", "trade deal", "housing")

COMPILED = {name: re.compile(pattern, re.I) for name, pattern in LEXICON.items()}


def scan(titles: list[str]) -> dict:
    """当天标题 → 四大定价偏差被迫交易机制扫描 + 兼容历史关键字桶。

    升级说明（2026-12-19）：
    - 先通过 `inefficiency.filter_actionable_titles` 剔除无催化剂的事后股评、纯币圈行情与百科社会杂讯；
    - 统计四大真实定价偏差家族（被迫成交、反应不足、微观结构失衡、波动率风控调仓），仅当命中明确被迫交易机制时
      才置 `mechanism_watch = True`，彻底告别以往每天见到 `bank`/`stocks fall` 就误报风险预警的高噪模式；
    - 保留 `hits` / `risk_off_hits` / `risk_on_hits` / `tone` 字段以兼容既有测试与历史快照。
    """
    from forecast_log.inefficiency import scan_forced_mechanisms

    mech = scan_forced_mechanisms(titles)
    text = " ".join(titles)
    hits = [name for name, pattern in COMPILED.items() if pattern.search(text)]
    off = [name for name in hits if name in RISK_OFF]
    on = [name for name in hits if name in RISK_ON]
    return {
        "items": len(titles),
        "hits": hits,
        "risk_off_hits": off,
        "risk_on_hits": on,
        "tone": round((len(on) - len(off)) / max(len(titles), 1), 4),
        "kept_items": mech["kept_titles"],
        "noise_filtered": mech["noise_filtered"],
        "noise_ratio": mech["noise_ratio"],
        "actionable": mech["actionable"],
        "primary_family": mech["primary_family"],
        "primary_family_cn": mech["primary_family_cn"],
        "active_families": mech["active_families"],
        "active_families_cn": mech["active_families_cn"],
        "forced_actor": mech["forced_actor"],
        "verify_metric": mech["verify_metric"],
        "family_evidence": mech["family_evidence"],
        "mechanism_watch": bool(mech["actionable"] and len(mech["active_families"]) >= 1),
    }
