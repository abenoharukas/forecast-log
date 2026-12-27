"""Major historical events feed for the chart date-axis markers (`GET /api/major-events`).

Focuses strictly on real-world macro, geopolitical, monetary policy, and systemic shock events
(wars & military conflicts, Fed/central-bank rate hikes & cuts, trade wars/tariffs, banking
crises, oil/energy shocks, and pandemics) — excluding routine daily stock-index recaps and
non-macro noise.

Combines:
1. Curated landmark macro/geopolitical/monetary milestones (2001–2026)
2. Thematically filtered `artifacts/news_labels.jsonl` + `artifacts/news_ab/*qwen*/*.json`
3. Thematically filtered `artifacts/surprise.jsonl` + `artifacts/surprise/*.json`
4. `data/events.json` (FOMC / CPI / NFP calendar tags)
5. Market daily bars from SQLite `bars` (1-day return context + exact trading-day snapping)
"""

from __future__ import annotations

from bisect import bisect_left
from datetime import date
import json
import math
import re
from pathlib import Path
from typing import Any

from forecast_log import events, surprise
from forecast_log.db import get_series

MARKET_SYMBOL = {
    "ndx": "^NDX",
    "spy": "SPY",
    "qqq": "QQQ",
    "ssec": "000001.SS",
    "minimax": "0100.HK",
    "changjiang": "600900.SS",
    "xiangnong": "300475.SZ",
    "haiguang": "688041.SS",
    "changxin": "688825.SS",
    "jushi": "600176.SS",
    "shuguang": "603019.SS",
    "hudian": "002463.SZ",
    "tongfu": "002156.SZ",
    "baiwei": "688525.SS",
    "zhaoshang": "601872.SS",
    "zhaoyi": "603986.SS",
    "dongshan": "002384.SZ",
    "lixun": "002475.SZ",
    "pengding": "002938.SZ",
    "shenghong": "300476.SZ",
    "jiuan": "002432.SZ",
    "jingce": "300567.SZ",
    "changdian": "600584.SS",
    "saiwei": "300456.SZ",
    "changshan": "000158.SZ",
    "wangsu": "300017.SZ",
    "sanhua": "002050.SZ",
    "guojifucai": "301526.SZ",
    "fenghua": "000636.SZ",
}

# Curated landmark global macro / war / Fed rate-cycle / crisis milestones so long-horizon
# zooms always surface genuine macro turning points (even before news_labels starts in 2013).
LANDMARK_EVENTS: tuple[dict[str, Any], ...] = (
    {
        "date": "2001-09-11",
        "category": "war",
        "tone": "bearish",
        "score": 1.18,
        "title": "September 11 attacks; U.S. markets shut for four sessions",
        "note": "Major geopolitical shock triggering emergency Fed rate cuts and War in Afghanistan.",
    },
    {
        "date": "2003-03-20",
        "category": "war",
        "tone": "mixed",
        "score": 1.10,
        "title": "U.S.-led coalition launches invasion of Iraq",
        "note": "Start of the Iraq War; oil and equity risk premia reprice sharply.",
    },
    {
        "date": "2004-06-30",
        "category": "rate_hike",
        "tone": "bearish",
        "score": 1.02,
        "title": "Federal Reserve begins rate-hike cycle (+25bp to 1.25%)",
        "note": "First of 17 consecutive 25bp FOMC hikes taking Fed Funds from 1.00% to 5.25%.",
    },
    {
        "date": "2007-09-18",
        "category": "rate_cut",
        "tone": "bullish",
        "score": 1.06,
        "title": "Federal Reserve cuts rates by 50bp to 4.75% amid subprime stress",
        "note": "First rate cut of the Global Financial Crisis easing cycle.",
    },
    {
        "date": "2008-09-15",
        "category": "crisis",
        "tone": "bearish",
        "score": 1.20,
        "title": "Lehman Brothers files for Chapter 11 bankruptcy",
        "note": "Global Financial Crisis peak; credit markets freeze worldwide.",
    },
    {
        "date": "2008-12-16",
        "category": "rate_cut",
        "tone": "bullish",
        "score": 1.14,
        "title": "Federal Reserve slashes target rate to 0.00%–0.25% zero lower bound",
        "note": "Historic ZIRP launch alongside quantitative easing (QE1).",
    },
    {
        "date": "2011-08-05",
        "category": "crisis",
        "tone": "bearish",
        "score": 1.09,
        "title": "S&P downgrades U.S. sovereign credit rating from AAA to AA+",
        "note": "First-ever U.S. credit downgrade during debt-ceiling standoff and Eurozone debt crisis.",
    },
    {
        "date": "2012-07-26",
        "category": "monetary",
        "tone": "bullish",
        "score": 1.04,
        "title": "ECB President Draghi pledges 'whatever it takes' to save the euro",
        "note": "Turning point in the European sovereign debt crisis.",
    },
    {
        "date": "2015-12-16",
        "category": "rate_hike",
        "tone": "mixed",
        "score": 1.06,
        "title": "Federal Reserve lifts off from zero (+25bp to 0.25%–0.50%)",
        "note": "First U.S. interest rate hike in nearly a decade since 2006.",
    },
    {
        "date": "2016-06-24",
        "category": "crisis",
        "tone": "bearish",
        "score": 1.07,
        "title": "United Kingdom votes to leave the European Union (Brexit)",
        "note": "Global FX and equity shock as GBP plunges to a 31-year low.",
    },
    {
        "date": "2018-03-22",
        "category": "tariff",
        "tone": "bearish",
        "score": 1.05,
        "title": "U.S. announces Section 301 tariffs on $50B–$60B of Chinese imports",
        "note": "Opening salvo of the U.S.-China trade war.",
    },
    {
        "date": "2019-07-31",
        "category": "rate_cut",
        "tone": "bullish",
        "score": 1.03,
        "title": "Federal Reserve cuts interest rates by 25bp, first cut since 2008",
        "note": "Mid-cycle policy pivot amid trade-war growth slowdown.",
    },
    {
        "date": "2020-03-09",
        "category": "oil",
        "tone": "bearish",
        "score": 1.12,
        "title": "Saudi-Russia oil price war erupts; crude plunges over 25%",
        "note": "Saudi Arabia slashes official selling prices after OPEC+ talks collapse.",
    },
    {
        "date": "2020-03-11",
        "category": "pandemic",
        "tone": "bearish",
        "score": 1.19,
        "title": "WHO declares COVID-19 a global pandemic",
        "note": "Worldwide lockdowns and travel restrictions trigger historic economic contraction.",
    },
    {
        "date": "2020-03-15",
        "category": "rate_cut",
        "tone": "bullish",
        "score": 1.17,
        "title": "Federal Reserve delivers emergency 100bp cut to 0.00%–0.25% and $700B QE",
        "note": "Sunday emergency FOMC action to backstop global dollar liquidity.",
    },
    {
        "date": "2022-02-24",
        "category": "war",
        "tone": "bearish",
        "score": 1.19,
        "title": "Russia launches full-scale invasion of Ukraine",
        "note": "Major European war triggers Western sanctions and energy/grain price surge.",
    },
    {
        "date": "2022-03-16",
        "category": "rate_hike",
        "tone": "bearish",
        "score": 1.11,
        "title": "Federal Reserve begins aggressive rate-hike cycle (+25bp)",
        "note": "First hike since 2018 to combat four-decade high inflation.",
    },
    {
        "date": "2022-06-15",
        "category": "rate_hike",
        "tone": "bearish",
        "score": 1.15,
        "title": "Federal Reserve hikes interest rates by 75bp, largest since 1994",
        "note": "Accelerated tightening following hotter-than-expected 8.6% U.S. CPI.",
    },
    {
        "date": "2023-03-10",
        "category": "crisis",
        "tone": "bearish",
        "score": 1.14,
        "title": "Silicon Valley Bank collapses; second-largest U.S. bank failure",
        "note": "Regional banking crisis forces emergency Fed BTFP liquidity backstop.",
    },
    {
        "date": "2023-07-26",
        "category": "rate_hike",
        "tone": "mixed",
        "score": 1.05,
        "title": "Federal Reserve raises rates to 5.25%–5.50%, 22-year peak",
        "note": "Final hike of the 2022–2023 tightening cycle.",
    },
    {
        "date": "2023-10-07",
        "category": "war",
        "tone": "bearish",
        "score": 1.14,
        "title": "Hamas attacks Israel; Middle East war erupts",
        "note": "Escalation raises regional conflict and oil supply disruption risks.",
    },
    {
        "date": "2024-03-19",
        "category": "rate_hike",
        "tone": "mixed",
        "score": 1.05,
        "title": "Bank of Japan ends negative interest rates with first hike in 17 years",
        "note": "BOJ exits YCC and lifts short-term policy rate from -0.1% to 0.0%–0.1%.",
    },
    {
        "date": "2024-07-31",
        "category": "rate_hike",
        "tone": "bearish",
        "score": 1.08,
        "title": "Bank of Japan hikes policy rate to 0.25%, sparking yen carry unwind",
        "note": "Hawkish BOJ surprise fuels sharp global equity and FX volatility.",
    },
    {
        "date": "2024-09-18",
        "category": "rate_cut",
        "tone": "bullish",
        "score": 1.15,
        "title": "Federal Reserve pivots with jumbo 50bp rate cut to 4.75%–5.00%",
        "note": "First Fed rate cut in four years, initiating the 2024–2025 easing cycle.",
    },
    {
        "date": "2025-04-02",
        "category": "tariff",
        "tone": "bearish",
        "score": 1.17,
        "title": "U.S. unveils sweeping 'Liberation Day' global reciprocal tariffs",
        "note": "Broad baseline and country-specific tariffs spark global trade shock.",
    },
    {
        "date": "2025-04-09",
        "category": "tariff",
        "tone": "bullish",
        "score": 1.15,
        "title": "U.S. pauses most reciprocal tariffs for 90 days while raising China rate",
        "note": "Historic relief rally across U.S. equities following tariff pause.",
    },
)

# Regex classifiers for real-world macro/geopolitical/policy themes
_RE_RATE_HIKE = re.compile(
    r"\b(rate hike|raises? (?:its |benchmark |key |interest )?rates?|hikes? (?:its |interest )?rates?|"
    r"tightening cycle|ends? negative (?:interest )?rates?|hawkish|lifts? (?:its |interest )?rates?)\b",
    re.I,
)
_RE_RATE_CUT = re.compile(
    r"\b(rate cut|cuts? (?:its |benchmark |key |interest )?rates?|lowers? (?:its |interest )?rates?|"
    r"slashes? (?:its |interest )?rates?|emergency cut|easing cycle|quantitative easing)\b",
    re.I,
)
_RE_MONETARY = re.compile(
    r"\b(federal reserve|fomc|ecb|european central bank|bank of japan|boj|bank of england|pboc|"
    r"reserve bank of australia|central bank|powell|yellen|draghi|bernanke|interest rate|monetary policy)\b",
    re.I,
)
_RE_WAR = re.compile(
    r"\b(war\b|invad(?:es?|ed|ing)|invasion|airstrikes?|missile|strikes? on|naval blockade|"
    r"strait of hormuz|ceasefire|nuclear|sanctions|nato|iran|israel|hamas|hezbollah|houthi|"
    r"ukraine|russia|taiwan|military|troops|combat|tanker|blockade|offensive|shelling)\b",
    re.I,
)
_RE_TARIFF = re.compile(
    r"\b(tariff|tariffs|trade war|export controls?|embargo|retaliatory duties|customs duties|trade deal)\b",
    re.I,
)
_RE_CRISIS = re.compile(
    r"\b(bankruptcy|collapse|bank failure|bailout|default|credit rating|downgrade|sovereign debt|"
    r"liquidity crisis|banking crisis|lehman|silicon valley bank|credit suisse|brexit|recession)\b",
    re.I,
)
_RE_OIL = re.compile(
    r"\b(crude oil|brent crude|wti|opec|oil price|oil tanker|oil pipeline|energy crisis|natural gas|"
    r"per barrel|commodity|copper|gold price)\b",
    re.I,
)
_RE_PANDEMIC = re.compile(
    r"\b(pandemic|covid-19|coronavirus|lockdown|world health organization)\b",
    re.I,
)
_RE_INFLATION = re.compile(
    r"\b(inflation|consumer price index|\bcpi\b|ppi|stagflation|hyperinflation)\b",
    re.I,
)

# Headlines that only describe stock-index price moves without an underlying macro/war/policy event
_RE_PURE_PRICE_MOVE = re.compile(
    r"^(the )?(dow jones|s&p 500|s&p futures|nasdaq|wall street|stock markets?|global stock|japan'?s nikkei|"
    r"u\.s\. stocks|shares|equities)\b.*(falls?|drops?|plunges?|sheds?|rises?|surges?|rallies|closes?|enters? (?:a )?(?:bear|correction))",
    re.I,
)

# Localized/non-macro noise to reject from geopolitical feed (local terror/crime with no global macro link)
_RE_LOCAL_NOISE = re.compile(
    r"\b(mosque|church|school shooting|suicide (?:car )?bombing|impeachment|extramarital|resigns as (?:chief executive|ceo)|"
    r"accounting fraud|local police|abyie|abyei|kohat|shabwah|paraguayan|world cup|olympics|earthquake|hurricane|typhoon)\b",
    re.I,
)

# Macro-relevant countries/chokepoints for war/geopolitics filtering
_RE_GLOBAL_GEO = re.compile(
    r"\b(united states|u\.s\.|china|russia|ukraine|iran|israel|gaza|taiwan|north korea|nato|european union|eu\b|"
    r"saudi|opec|hormuz|red sea|bab al-mandab|suez|strait|tanker|oil|pipeline|sanctions|nuclear|ceasefire|tariff)\b",
    re.I,
)

THEME_BONUS = {
    "war": 0.16,
    "rate_hike": 0.18,
    "rate_cut": 0.18,
    "tariff": 0.15,
    "crisis": 0.15,
    "oil": 0.14,
    "pandemic": 0.16,
    "monetary": 0.13,
    "inflation": 0.10,
}

_CACHE: dict[str, tuple[tuple[float, float, float], dict[str, Any]]] = {}


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _load_news_labels_map(root: Path) -> dict[str, dict[str, Any]]:
    from forecast_log.db import load_news_labels

    out: dict[str, dict[str, Any]] = {}
    db_rows = load_news_labels(root, prompt_version="news-label-v1")
    if db_rows:
        for r in db_rows:
            if r["model"] == "deepseek-chat":
                out[r["as_of"]] = {"as_of": r["as_of"], **r["label"]}
        for r in db_rows:
            if "qwen" in r["model"] and r["as_of"] not in out:
                out[r["as_of"]] = {"as_of": r["as_of"], **r["label"]}
        return out
    return out


def _load_surprise_map(root: Path) -> dict[str, dict[str, Any]]:
    return dict(surprise.load(root))


def _snap_to_trading_day(trading_dates: list[str], target: str) -> str | None:
    """Map an event date (possibly weekend/holiday) to the nearest trading bar on the chart."""
    if not trading_dates:
        return None
    if target < trading_dates[0]:
        return None
    idx = bisect_left(trading_dates, target)
    if idx < len(trading_dates):
        cand = trading_dates[idx]
        if cand == target:
            return cand
        try:
            delta = (date.fromisoformat(cand) - date.fromisoformat(target)).days
            if delta <= 6:
                return cand
        except ValueError:
            return cand
    if idx > 0:
        prev = trading_dates[idx - 1]
        try:
            delta = (date.fromisoformat(target) - date.fromisoformat(prev)).days
            if delta <= 4:
                return prev
        except ValueError:
            pass
    return None


def _clean_text(text: str) -> str:
    return " ".join(str(text or "").strip().split())


def _classify_macro_theme(title: str, note: str, raw_cat: str) -> str | None:
    """Classify an event into a strict macro/geopolitical/policy theme, or None to exclude."""
    blob = f"{title} {note}".strip()
    if _RE_LOCAL_NOISE.search(blob):
        return None

    # Rate hikes / cuts & central bank policy take top precedence
    if _RE_RATE_HIKE.search(blob):
        return "rate_hike"
    if _RE_RATE_CUT.search(blob):
        return "rate_cut"

    # Reject pure stock-index recap headlines unless tied to an explicit macro/war/policy catalyst
    is_pure_price = bool(_RE_PURE_PRICE_MOVE.search(title))
    has_catalyst = bool(
        _RE_MONETARY.search(blob)
        or _RE_WAR.search(blob)
        or _RE_TARIFF.search(blob)
        or _RE_CRISIS.search(blob)
        or _RE_OIL.search(blob)
        or _RE_PANDEMIC.search(blob)
    )
    if is_pure_price and not has_catalyst:
        return None

    if _RE_TARIFF.search(blob) or raw_cat == "trade":
        return "tariff"
    if _RE_OIL.search(blob):
        return "oil"
    if _RE_PANDEMIC.search(blob):
        return "pandemic"
    if _RE_MONETARY.search(blob) or raw_cat in ("monetary", "monetary_policy"):
        return "monetary"
    if _RE_WAR.search(blob) or raw_cat == "geopolitics":
        # Require global macro/strategic actor or energy chokepoint so local skirmishes don't crowd the axis
        if _RE_GLOBAL_GEO.search(blob):
            return "war"
        return None
    if _RE_CRISIS.search(blob) or raw_cat == "credit":
        if _RE_CRISIS.search(blob):
            return "crisis"
        return None
    if _RE_INFLATION.search(blob) or raw_cat == "inflation":
        return "inflation"

    return None


def load_major_events(root: Path, market: str = "spy") -> dict[str, Any]:
    """Return scored major macro/geopolitical/policy events snapped to the target market's trading days."""
    mkt = market if market in MARKET_SYMBOL else "spy"
    symbol = MARKET_SYMBOL[mkt]

    sig = (0.0, 0.0, _mtime(root / "data" / "forecast.db"))
    cached = _CACHE.get(mkt)
    if cached and cached[0] == sig:
        return cached[1]

    labels_map = _load_news_labels_map(root)
    surprise_map = _load_surprise_map(root)

    # Macro calendar tags by ISO date
    cal = events.load(root) or {}
    macro_by_day: dict[str, list[str]] = {}
    for key in ("fomc", "cpi", "nfp"):
        for d in cal.get(key) or []:
            macro_by_day.setdefault(d.isoformat(), []).append(key.upper())

    # Trading dates & 1-day returns for the requested market
    series = get_series(root, symbol)
    trading_dates: list[str] = []
    ret1d_by_day: dict[str, float] = {}
    if series and series.bars:
        prev_close: float | None = None
        for b in series.bars:
            iso = b.date.isoformat()
            trading_dates.append(iso)
            c = float(b.close)
            if prev_close and prev_close > 0 and math.isfinite(c) and math.isfinite(prev_close):
                ret1d_by_day[iso] = (c / prev_close) - 1.0
            prev_close = c

    # Prefer company-specific news stored in SQLite `news` table when available
    from forecast_log.company_news import COMPANY_NEWS_CONFIG, load_company_events

    if mkt in COMPANY_NEWS_CONFIG:
        company_items = load_company_events(root, mkt, trading_dates, ret1d_by_day)
        if company_items:
            payload = {
                "ok": True,
                "market": mkt,
                "symbol": symbol,
                "scope": "company",
                "count": len(company_items),
                "items": company_items,
            }
            _CACHE[mkt] = (sig, payload)
            return payload

    items: list[dict[str, Any]] = []
    landmark_bar_dates: set[str] = set()

    # 1. Seed curated landmark macro/war/rate-cycle milestones
    for lm in LANDMARK_EVENTS:
        bar_day = _snap_to_trading_day(trading_dates, lm["date"])
        if not bar_day:
            continue
        ret1d = ret1d_by_day.get(bar_day)
        macro_tags = macro_by_day.get(lm["date"]) or macro_by_day.get(bar_day) or []
        landmark_bar_dates.add(bar_day)
        items.append(
            {
                "date": lm["date"],
                "bar_date": bar_day,
                "score": lm["score"],
                "tone": lm["tone"],
                "category": lm["category"],
                "title": lm["title"],
                "note": lm["note"],
                "ret_1d": round(ret1d * 100.0, 2) if ret1d is not None else None,
                "severity": 0.95,
                "surprise": "strong",
                "macro": macro_tags,
            }
        )

    # 2. Merge thematically filtered dynamic events from news_labels & surprise
    all_days = sorted(set(labels_map.keys()) | set(surprise_map.keys()))
    for day in all_days:
        bar_day = _snap_to_trading_day(trading_dates, day)
        if not bar_day:
            continue

        nl = labels_map.get(day)
        sp = surprise_map.get(day)

        sp_level = str(sp.get("surprise") or "none").lower() if sp else "none"
        sp_dir = str(sp.get("direction") or "ambiguous").lower() if sp else "ambiguous"
        sp_cat = str(sp.get("category") or "").lower() if sp else ""
        sp_ev = _clean_text(sp.get("evidence") or "") if sp else ""

        nl_sev = float(nl.get("severity") or 0.0) if nl else None
        nl_nov = float(nl.get("novelty") or 0.0) if nl else None
        nl_reg = str(nl.get("regime") or "neutral").lower() if nl else "neutral"
        nl_note = _clean_text(nl.get("note") or "") if nl else ""
        nl_events = nl.get("events") if (nl and isinstance(nl.get("events"), list)) else []

        top_nl_ev = None
        if nl_events:
            # Prefer macro/geopolitical/monetary/trade/credit events over generic markets/other
            def _ev_rank(e: dict[str, Any]) -> tuple[int, float]:
                t = str(e.get("type") or "").lower()
                pri = 1 if t in ("monetary_policy", "geopolitics", "trade", "credit", "inflation") else 0
                return (pri, float(e.get("severity") or 0.0))

            top_nl_ev = max(nl_events, key=_ev_rank)

        surprise_val = 1.0 if sp_level == "strong" else 0.45 if sp_level == "mild" else 0.0
        severity = nl_sev if nl_sev is not None else (0.75 if sp_level == "strong" else 0.40 if sp_level == "mild" else 0.0)
        novelty = nl_nov if nl_nov is not None else (0.65 if sp_level == "strong" else 0.35 if sp_level == "mild" else 0.0)

        ret1d = ret1d_by_day.get(bar_day)
        abs_ret = abs(ret1d) if ret1d is not None else 0.0
        market_shock = min(1.0, abs_ret / 0.045)

        keep = (
            sp_level == "strong"
            or severity >= 0.60
            or (severity >= 0.45 and abs_ret >= 0.018)
            or (sp_level == "mild" and abs_ret >= 0.020)
        )
        if not keep:
            continue

        nl_ev_text = _clean_text(top_nl_ev.get("evidence") or "") if top_nl_ev else ""
        if sp_level == "strong" and sp_ev:
            title = sp_ev
        elif nl_ev_text and (not sp_ev or (top_nl_ev and float(top_nl_ev.get("severity") or 0.0) >= 0.6)):
            title = nl_ev_text
        else:
            title = sp_ev or nl_ev_text or nl_note
        if not title:
            continue

        note = nl_note if (nl_note and nl_note.lower() != title.lower()) else ""
        nl_cat = str(top_nl_ev.get("type") or "").lower() if top_nl_ev else ""
        raw_cat = sp_cat if (sp_cat and sp_cat != "other") else (nl_cat or sp_cat or "other")

        theme = _classify_macro_theme(title, note, raw_cat)
        if not theme:
            continue

        bonus = THEME_BONUS.get(theme, 0.08)
        score = round(0.38 * severity + 0.25 * surprise_val + 0.12 * novelty + 0.15 * market_shock + bonus, 3)

        if sp_dir == "bearish":
            tone = "bearish"
        elif sp_dir == "bullish":
            tone = "bullish"
        elif nl_reg == "risk_off":
            tone = "bearish"
        elif nl_reg == "risk_on":
            tone = "bullish"
        else:
            tone = "mixed"

        macro_tags = macro_by_day.get(day) or macro_by_day.get(bar_day) or []

        # Avoid duplicating the exact same day if a landmark already covers it with higher score
        if bar_day in landmark_bar_dates and score < 0.95:
            continue

        items.append(
            {
                "date": day,
                "bar_date": bar_day,
                "score": score,
                "tone": tone,
                "category": theme,
                "title": title[:180],
                "note": note[:180],
                "ret_1d": round(ret1d * 100.0, 2) if ret1d is not None else None,
                "severity": round(severity, 2),
                "surprise": sp_level,
                "macro": macro_tags,
            }
        )

    # Sort by score desc when deduplicating so landmarks win on identical bar_date + title
    items.sort(key=lambda x: (-float(x["score"]), x["date"]))
    seen: set[tuple[str, str]] = set()
    deduped: list[dict[str, Any]] = []
    for it in items:
        k = (it["bar_date"], it["title"].lower())
        if k in seen:
            continue
        seen.add(k)
        deduped.append(it)

    deduped.sort(key=lambda x: x["date"])

    payload = {
        "ok": True,
        "market": mkt,
        "symbol": symbol,
        "count": len(deduped),
        "items": deduped,
    }
    _CACHE[mkt] = (sig, payload)
    return payload
