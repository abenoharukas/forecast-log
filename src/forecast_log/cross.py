"""跨资产风险偏好（严格开盘前 5 因子）：五个因子同时偏多时，指数自当日开盘起 5 个交易日内更容易走高。

五个因子（严格只用交易日 T 开盘前已收盘的前值，即 bar.date < T，零盘中/盘后未来函数）：

    10 年期美债收益率 20 日变化   下行 → 偏多（中期贴现率趋势）
    10 年期美债收益率 5 日变化    下行 → 偏多（短期利率冲击）
    美元 20 日涨跌                走弱 → 偏多
    信用 HYG/TLT 20 日涨跌        走强 → 偏多
    VIX 相对一年中位              偏高 → 偏多

每个因子做扩张 z 分数（只用当天开盘前已知历史），五个等权平均，得到复合分数。

打点规则三个日历事件都用上（日历由 LLM 拉，`data/events.json`）：

    加：复合分数 >= 当天之前所有历史的 90 分位
    加：离下一次 CPI <= 3 天，且分数 >= 历史中位
    加：离下一次 NFP 在 3 到 7 天之间，且分数 >= 历史中位
    减：FOMC 决议当天不打点（那天市场在等结果，方向最随机）

成交口径：信号在交易日 T **开盘前**成立，可直接在 T 日 **开盘**成交，所以入场价与比较基准 = T 日开盘价，
窗口 = T 日起 5 个交易日收盘（T..T+4），第 3 个交易日收盘（T+2）与第 5 个交易日收盘（T+4）对比开盘入场价。
"""

from __future__ import annotations

import json

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from forecast_log import daily, events
from forecast_log.bars import Series, load_series
from forecast_log.stats import expanding_z

HORIZON = 5
QUANTILE = 0.90
SELL_QUANTILE = 0.10
MIN_HISTORY = 252
TNX_SURGE_5D_BP = 0.15       # 10Y 美债 5 日急升 >= +15bp（长端国债冲击，必选否决）
SHY_HIKE_20D_RET = -0.005    # 1-3Y 短债 SHY 20 日跌 <= -0.5%（约 +25bp 加息/紧缩定价，否决）
SHY_CUT_20D_RET = 0.005      # 1-3Y 短债 SHY 20 日涨 >= +0.5%（约 -25bp 降息/宽松定价，补多）
OIL_SURGE_20D_RET = 0.12     # 原油 USO 20 日大涨 >= +12%（能源通胀冲击，否决）
GOLD_SURGE_20D_RET = 0.08    # 黄金 GC=F 20 日大涨 >= +8%（贵金属避险/通胀压力，否决）
SKEW_TAIL_THRESHOLD = 145.0  # Cboe SKEW >= 145（机构重度买远端暴跌 Put 保护，买入否决）
SHORT_RESONANCE_Z20 = 0.5    # 反向 ETF 名义做空成交占比 Z20 >= +0.5（卖出放量共振确认）
SHORT_SQUEEZE_Z20 = 1.5      # 反向 ETF 名义做空成交占比 Z20 >= +1.5（买入逼空燃料，保留不否决）

# fetch 用：这五个因子背后的行情，以及备用（广度、黄金、利率、原油、大宗商品、反向做空 ETF 与期权偏度）
CROSS_SYMBOLS = (
    "^TNX",
    "DX-Y.NYB",
    "HYG",
    "TLT",
    "SPY",
    "RSP",
    "GC=F",
    "^VIX",
    "^VIX3M",
    "^SKEW",
    "^FVX",
    "SHY",
    "USO",
    "DBC",
    "SH",
    "SDS",
    "PSQ",
    "QID",
)

FACTORS = (
    ("^TNX", "diff20", -1.0),
    ("^TNX", "diff5", -1.0),
    ("DX-Y.NYB", "ret20", -1.0),
    ("HYG/TLT", "ret20", 1.0),
    ("^VIX", "offset", 1.0),
)


def _aligned(dates: np.ndarray, series: Series, *, strict_before: bool = True) -> np.ndarray:
    """对齐跨资产行情。

    默认 `strict_before=True`（严格开盘前口径）：交易日 T 只取严格早于 T 且已收盘的最新收盘价
    （`bar.date < T`），杜绝盘中未收盘价或当日盘后价泄漏到开盘前信号中。
    """
    out = np.full(len(dates), np.nan)
    closed_bars = [(np.datetime64(bar.date), bar.close) for bar in series.bars if bar.is_closed]
    bars = closed_bars if closed_bars else [(np.datetime64(bar.date), bar.close) for bar in series.bars]
    pointer, last = 0, np.nan
    for position, day in enumerate(dates):
        if strict_before:
            while pointer < len(bars) and bars[pointer][0] < day:
                last = bars[pointer][1]
                pointer += 1
        else:
            while pointer < len(bars) and bars[pointer][0] <= day:
                last = bars[pointer][1]
                pointer += 1
        out[position] = last
    return out


def _prices(root: Path, symbol: str, dates: np.ndarray, *, strict_before: bool = True) -> np.ndarray:
    if "/" in symbol:
        left, right = symbol.split("/")
        return _aligned(dates, load_series(root, left), strict_before=strict_before) / _aligned(
            dates, load_series(root, right), strict_before=strict_before
        )
    return _aligned(dates, load_series(root, symbol), strict_before=strict_before)


def _leg(values: np.ndarray, how: str) -> np.ndarray:
    out = np.full(len(values), np.nan)
    if how == "ret20":
        out[20:] = np.log(values[20:]) - np.log(values[:-20])
    elif how == "diff20":
        out[20:] = values[20:] - values[:-20]
    elif how == "diff5":
        out[5:] = values[5:] - values[:-5]
    elif how == "offset":
        for i in range(252, len(values)):
            window = values[i - 251 : i + 1]
            if np.all(np.isfinite(window)):
                out[i] = np.log(values[i] / np.median(window))
    else:
        raise ValueError(how)
    return out


def rolling_log_z20(ratios: np.ndarray) -> np.ndarray:
    """对正值比例序列计算 20 日滚动对数 Z 分数（总体标准差 ddof=0）。"""
    n = len(ratios)
    out = np.full(n, np.nan)
    if n < 20:
        return out
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.where(ratios > 0, np.log(ratios), np.nan)
    for i in range(19, n):
        win = logs[i - 19 : i + 1]
        if np.all(np.isfinite(win)):
            std = float(np.std(win))
            if std > 0:
                out[i] = (float(logs[i]) - float(np.mean(win))) / std
    return out


def short_positioning_history(
    root: Path, mode: str = "us"
) -> tuple[list[date], np.ndarray, np.ndarray]:
    """计算美股反向做空 ETF 杠杆加权名义成交额占比及其 20 日滚动对数 Z 分数（仅取已收盘日线）。

    - mode="spy": (DV_SH + 2 * DV_SDS) / DV_SPY
    - mode="qqq": (DV_PSQ + 2 * DV_QID) / DV_QQQ
    - mode="us" : (DV_SH + 2 * DV_SDS + DV_PSQ + 2 * DV_QID) / (DV_SPY + DV_QQQ)
    """
    from forecast_log.db import get_series

    needed = (
        ("SH", "SDS", "SPY")
        if mode == "spy"
        else ("PSQ", "QID", "QQQ")
        if mode == "qqq"
        else ("SH", "SDS", "PSQ", "QID", "SPY", "QQQ")
    )
    dv_maps: dict[str, dict[date, float]] = {}
    for sym in needed:
        series = get_series(root, sym)
        if series is None or not series.bars:
            return [], np.array([]), np.array([])
        dv_maps[sym] = {
            bar.date: float(bar.close) * float(bar.volume)
            for bar in series.bars
            if bar.is_closed and bar.volume is not None and bar.volume > 0 and bar.close > 0
        }
        if not dv_maps[sym]:
            return [], np.array([]), np.array([])

    common_days = sorted(set.intersection(*(set(m.keys()) for m in dv_maps.values())))
    if not common_days:
        return [], np.array([]), np.array([])

    ratios = np.empty(len(common_days), dtype=float)
    for idx, d in enumerate(common_days):
        if mode == "spy":
            num = dv_maps["SH"][d] + 2.0 * dv_maps["SDS"][d]
            den = dv_maps["SPY"][d]
        elif mode == "qqq":
            num = dv_maps["PSQ"][d] + 2.0 * dv_maps["QID"][d]
            den = dv_maps["QQQ"][d]
        else:
            num = (
                dv_maps["SH"][d]
                + 2.0 * dv_maps["SDS"][d]
                + dv_maps["PSQ"][d]
                + 2.0 * dv_maps["QID"][d]
            )
            den = dv_maps["SPY"][d] + dv_maps["QQQ"][d]
        ratios[idx] = num / den if den > 0 else np.nan

    return common_days, ratios, rolling_log_z20(ratios)


def _align_dated_array(
    target_dates: np.ndarray,
    src_days: list[date],
    values: np.ndarray,
    *,
    strict_before: bool = True,
) -> np.ndarray:
    out = np.full(len(target_dates), np.nan)
    if not src_days or len(values) == 0:
        return out
    src_np = np.array([np.datetime64(d) for d in src_days])
    pointer = 0
    last = np.nan
    for pos, day in enumerate(target_dates):
        if strict_before:
            while pointer < len(src_np) and src_np[pointer] < day:
                last = float(values[pointer])
                pointer += 1
        else:
            while pointer < len(src_np) and src_np[pointer] <= day:
                last = float(values[pointer])
                pointer += 1
        out[pos] = last
    return out


def composite(root: Path, series: Series, factors=FACTORS) -> np.ndarray:
    """复合分数（5 因子，严格开盘前口径）。五个因子缺一个就是 NaN，不糊弄。

    `factors` 可换：换一组跨资产因子，标准化和取平均的方式不动。
    """
    dates = np.array([np.datetime64(bar.date) for bar in series.bars])
    parts = []
    for symbol, how, sign in factors:
        raw = _leg(_prices(root, symbol, dates, strict_before=True), how)
        parts.append(sign * expanding_z(raw))
    stacked = np.column_stack(parts)
    return np.where(np.isnan(stacked).any(axis=1), np.nan, stacked.mean(axis=1))


def _vendor_name(slug: str) -> str:
    """给页面上的人话名字：deepseek-flash → DeepSeek · flash。"""
    head, _, tail = slug.partition("-")
    pretty = {"deepseek": "DeepSeek", "qwen": "Qwen"}.get(head.split(".")[0], head)
    if head.startswith("qwen"):
        pretty = "Qwen"
        tail = head[len("qwen") :].lstrip(".") + (f"-{tail}" if tail else "")
    return f"{pretty} · {tail}" if tail else pretty


def _news_providers(root: Path, dates: list[str]) -> tuple[dict[str, list[int]], list[dict]]:
    """每个读过新闻的模型（从 SQLite `news_labels` 表读取），各自一列否决位。

    没标过的日子一律记 0（不否决），并把覆盖区间写进 `note`，页面上看得见。
    加这一列不改变 `flag`：默认选中的仍是原来那一个 `news_bearish`。
    """
    from forecast_log.db import load_news_labels

    by_model: dict[str, dict[str, float]] = {}
    for row in load_news_labels(root, prompt_version="news-label-v1"):
        slug = row["model"]
        if slug.startswith("deepseek"):
            # DeepSeek 已由全量的 news_bearish (deepseek-chat) 代表，避免列表中重复出现两个 DeepSeek
            continue
        by_model.setdefault(slug, {})[row["as_of"]] = float(row["label"].get("severity", 0.0))

    if not by_model:
        base = root / "artifacts" / "news_ab"
        if base.is_dir():
            for folder in sorted(path for path in base.iterdir() if path.is_dir()):
                if folder.name.startswith("deepseek"):
                    continue
                for path in folder.glob("????-??-??.json"):
                    try:
                        record = json.loads(path.read_text())
                    except json.JSONDecodeError:
                        continue
                    by_model.setdefault(folder.name, {})[record["as_of"]] = float(
                        record.get("label", {}).get("severity", 0.0)
                    )

    columns: dict[str, list[int]] = {}
    contexts: list[dict] = []
    for slug in sorted(by_model):
        labels = by_model[slug]
        if not labels:
            continue
        key = f"news_{slug}"
        columns[key] = [1 if labels.get(day, 0.0) >= 0.6 else 0 for day in dates]
        ordered = sorted(labels)
        contexts.append(
            {
                "key": key,
                "label": f"News score — {_vendor_name(slug)}",
                "kind": "veto",
                "note": (
                    f"severity ≥ 0.6 on a labeled day removes that day's signal; "
                    f"{len(labels)} of {len(dates)} days labeled ({ordered[0]} → {ordered[-1]}), "
                    f"unlabeled days never veto"
                ),
                "group": "news",
                "group_label": "News source",
                "available_from": ordered[0],
            }
        )
    return columns, contexts


@dataclass(frozen=True)
class Call:
    date: str
    close: float
    score: float
    threshold: float
    flag: int
    outcome: int | None
    target: str | None
    open: float | None = None
    high: float | None = None
    low: float | None = None
    volume: int | None = None
    # 真正能成交的那个价：信号成立之后第一个交易日的开盘价。
    entry: float | None = None
    entry_at: str | None = None
    # 第 3 根、第 5 根收盘。判定只看这两个数，不看「期间任意一根」。
    base_close: float | None = None   # 信号那天收盘，颜色的比较基准
    close3: float | None = None       # 信号后第 3 天收盘
    close5: float | None = None       # 信号后第 5 天收盘
    # `hit3` = 第 3 天收盘高于买入价（绿）。`outcome` = 第 5 天收盘高于买入价（绿 + 黄）。
    hit3: int | None = None
    # 窗口里最高的那根收盘（页面读数用），和它落在哪天。`outcome` 就是「它比入场价高」。
    peak: float | None = None
    peak_at: str | None = None
    # 价格侧（四个因子 + 日历）自己的结论。`flag` 是再叠加新闻否决之后的结果。
    price_only: int = 0
    news_veto: int = 0
    # 对称卖出信号：复合分数 ≤ 历史 10 分位（非 FOMC 决议日、无强利多意外）
    sell_threshold: float = 0.0
    sell_flag: int = 0
    sell_composite: int = 0
    # 逐列的信息源标签：页面上的勾选框直接对应这些列，任意组合都能在前端重算。
    composite: int = 0     # 复合分数 ≥ 90 分位
    cal_cpi: int = 0       # CPI 前 3 天且分数 ≥ 中位
    cal_nfp: int = 0       # NFP 前 3-7 天且分数 ≥ 中位
    fomc_day: int = 0      # 决议当天（否决条件）
    news_bearish: int = 0  # LLM：强利空意外（否决条件）
    news_bullish: int = 0  # LLM：强利多意外（加分条件）
    riskoff_hits: int = 0  # 正则：risk-off 概念命中数（可选否决）
    is_closed: int = 1     # 该交易日行情是否已正式收盘（0=盘中未收盘，1=已收盘）


CPI_WINDOW = 3        # 离 CPI 几天内算「临近」
NFP_WINDOW = (3, 7)   # NFP 的窗口是 3 到 7 天，0-2 天在 2015 年前低于基率


def _calendar_distance(root: Path, dates: list[str]) -> dict[str, np.ndarray] | None:
    """LLM 拉来的日历，没有文件就返回 None（退化成只有 90 分位那条线）。"""
    calendar = events.load(root)
    if not calendar:
        return None
    days = [date.fromisoformat(day) for day in dates]
    out = {}
    for key, event_days in calendar.items():
        out[key] = np.array([events.days_to_next(event_days, day) for day in days])
    return out


# 页面上的勾选框清单。加一个信息源 = 在 components 里加一列 + 在这里加一条，
# 前端不用改：它按 kind 决定这一列是「触发」「否决」还是「加分」。
CONTEXTS: list[dict] = [
    {
        "key": "composite",
        "label": "Cross-asset composite (5 factors · pre-open)",
        "kind": "trigger",
        "required": True,          # 基础条件：关掉它就没有任何信号，界面锁死
        "note": "pre-open z-score of 10Y yield (20d & 5d), dollar, HYG/TLT credit, VIX; signal above 90th pct",
        "available_from": None,
    },
    {
        "key": "cal_cpi",
        "label": "CPI window (3 days before)",
        "kind": "trigger",
        "note": "score at or above the median within 3 days of a CPI release",
        "available_from": "2011-01-01",
    },
    {
        "key": "cal_nfp",
        "label": "NFP window (3-7 days before)",
        "kind": "trigger",
        "note": "score at or above the median 3-7 days before payrolls",
        "available_from": "2011-01-01",
    },
    {
        "key": "fomc_day",
        "label": "FOMC decision day",
        "kind": "veto",
        "note": "no signal on the day the Fed decides",
        "available_from": "2011-01-01",
    },
    {
        "key": "news_bearish",
        "label": "News score — DeepSeek",
        "kind": "veto",
        "note": "one LLM read per day; a strong bearish surprise removes that day's signal (deepseek-chat)",
        "available_from": "2002-01-01",
        "group": "news",
        "group_label": "News source",
    },
    {
        "key": "news_bullish",
        "label": "News score — Strong bullish surprise",
        "kind": "boost",
        "note": "LLM reads a strong bullish surprise; adds a signal when price triggers did not fire",
        "available_from": "2002-01-01",
    },
    {
        "key": "riskoff_hits",
        "label": "Keyword scan — Risk-off headlines (≥ 2)",
        "kind": "veto",
        "threshold": 2,
        "note": "regex scan hits 2 or more risk-off concepts in daily headlines",
        "available_from": "2002-01-01",
    },
]


def _news_labels(root: Path) -> tuple[dict[str, dict], dict]:
    """从 SQLite `news_labels` 表读取新闻意外度标注（`surprise-v1`）。"""
    labels: dict[str, dict] = {}
    provenance: dict = {"source": None, "days": 0, "veto_days": 0}

    from forecast_log import surprise as surprise_module

    loaded = surprise_module.load(root)
    if loaded:
        for day, label in loaded.items():
            labels[day] = {
                "surprise": label.get("surprise", "none"),
                "direction": label.get("direction", "ambiguous"),
                "prompt_version": label.get("prompt_version", "surprise-v1"),
                "model": label.get("model", "deepseek-chat"),
            }
        provenance.update(source="forecast.db:news_labels (LLM: surprise x direction)", days=len(labels))
    provenance["veto_days"] = sum(
        1 for label in labels.values() if label["surprise"] == "strong" and label["direction"] == "bearish"
    )
    return labels, provenance


def _keyword_features(root: Path, dates: list[str]) -> dict[str, int]:
    """每天标题里命中的 risk-off 概念数。优先读 SQLite `news` 表，兼容回退到旧 JSON 目录。"""
    from forecast_log.db import load_news_titles_by_day
    from forecast_log.keywords import scan

    wanted = set(dates)
    out: dict[str, int] = {}

    db_titles = load_news_titles_by_day(root, dates)
    for day, titles in db_titles.items():
        if titles:
            out[day] = len(scan(titles)["risk_off_hits"])

    news_dir = root / "data" / "news"
    if news_dir.is_dir():
        for path in news_dir.glob("????-??-??.json"):
            if path.stem not in wanted or path.stem in out:
                continue
            try:
                record = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            titles = [document.get("title", "") for document in record.get("documents", [])]
            if titles:
                out[path.stem] = len(scan(titles)["risk_off_hits"])
    return out


def calls(root: Path, series: Series, target: Series | None = None) -> list[Call]:
    """Signals from `series`'s calendar; outcomes from `target`'s prices when given.

    The composite, the calendar triggers and the news veto never read the price of
    the thing being predicted, so passing another instrument as `target` keeps every
    `flag` bit-for-bit and only re-scores the entries and exits. That is what makes
    the QQQ page a fair check of the same signalling rule.
    """
    dates = [bar.date.isoformat() for bar in series.bars]
    n = len(dates)
    scores = composite(root, series)
    if target is None:
        closes = np.array([bar.close for bar in series.bars], dtype=float)
        opens = np.array(
            [np.nan if bar.open is None else bar.open for bar in series.bars], dtype=float
        )
        highs = np.array(
            [np.nan if bar.high is None else bar.high for bar in series.bars], dtype=float
        )
        lows = np.array(
            [np.nan if bar.low is None else bar.low for bar in series.bars], dtype=float
        )
        volumes = [bar.volume for bar in series.bars]
        closed_flags = [1 if bar.is_closed else 0 for bar in series.bars]
    else:
        # 精确按日期取价：缺的那天就是「测不了」，不拿前一天的收盘顶替。
        def _num(val: float | None) -> float:
            return np.nan if val is None else float(val)

        price = {
            bar.date.isoformat(): (bar.open, bar.high, bar.low, bar.close, bar.volume)
            for bar in target.bars
        }
        target_closed = {bar.date.isoformat(): bool(bar.is_closed) for bar in target.bars}
        opens = np.array([_num(price.get(day, (None,) * 5)[0]) for day in dates], dtype=float)
        highs = np.array([_num(price.get(day, (None,) * 5)[1]) for day in dates], dtype=float)
        lows = np.array([_num(price.get(day, (None,) * 5)[2]) for day in dates], dtype=float)
        closes = np.array([_num(price.get(day, (None,) * 5)[3]) for day in dates], dtype=float)
        volumes = [price.get(day, (None,) * 5)[4] for day in dates]
        closed_flags = [
            1 if (bar.is_closed and target_closed.get(bar.date.isoformat(), True)) else 0
            for bar in series.bars
        ]
    calendar = _calendar_distance(root, dates)
    news, _ = _news_labels(root)
    keyword_features = _keyword_features(root, dates)
    # 严格开盘前口径：交易日 T 的信号在 T 开盘前成立（因子全部取 T-1 已收盘，新闻取 T-1），
    # 实盘可直接在 T 日开盘（opens[i]）入场，窗口为 T..T+4 共 5 个交易日收盘。
    entry = np.full(n, np.nan)
    entry_at: list[str | None] = [None] * n
    peak = np.full(n, np.nan)
    peak_at: list[str | None] = [None] * n
    close3 = np.full(n, np.nan)
    close5 = np.full(n, np.nan)
    base_close = np.full(n, np.nan)
    for i in range(n - HORIZON + 1):
        window = closes[i : i + HORIZON]
        if not np.isfinite(opens[i]) or not np.all(np.isfinite(window)):
            continue
        entry[i] = opens[i]
        entry_at[i] = dates[i]
        base_close[i] = opens[i]
        close3[i] = closes[i + 2]
        close5[i] = closes[i + HORIZON - 1]
        offset = int(np.argmax(window))
        peak[i] = window[offset]
        peak_at[i] = dates[i + offset]
    tnx_pre = _aligned(np.array([np.datetime64(d) for d in dates]), load_series(root, "^TNX"), strict_before=True)
    tnx_d5 = _leg(tnx_pre, "diff5")
    out = []
    for i in range(n):
        if np.isnan(scores[i]) or i < MIN_HISTORY:
            continue
        history = scores[: i + 1]
        history = history[~np.isnan(history)]
        if history.size < MIN_HISTORY:
            continue
        threshold = float(np.quantile(history, QUANTILE))
        sell_threshold = float(np.quantile(history, SELL_QUANTILE))
        middle = float(np.quantile(history, 0.50))
        # ---- 逐列标签：新闻严格取前一个交易日（T-1），确保开盘前已知
        news_day = dates[i - 1] if i > 0 else dates[i]
        label = news.get(news_day) or {}
        bearish = int(label.get("surprise") == "strong" and label.get("direction") == "bearish")
        bullish = int(label.get("surprise") == "strong" and label.get("direction") == "bullish")
        if calendar is None:
            cal_cpi = cal_nfp = fomc_day = 0
        else:
            above_middle = scores[i] >= middle
            low, high = NFP_WINDOW
            cal_cpi = int(above_middle and calendar["cpi"][i] <= CPI_WINDOW)
            cal_nfp = int(above_middle and low <= calendar["nfp"][i] <= high)
            fomc_day = int(calendar["fomc"][i] == 0)
        composite_flag = int(scores[i] >= threshold)
        sell_composite_flag = int(scores[i] <= sell_threshold)
        tnx_surge = int(np.isfinite(tnx_d5[i]) and tnx_d5[i] >= TNX_SURGE_5D_BP)

        price_only = int(bool(composite_flag or cal_cpi or cal_nfp) and not fomc_day and not tnx_surge)
        # 默认买入组合 = 复合分数(≥90%) + 日历触发 − FOMC 当天 − 10Y美债5日急升(≥+15bp) − 强利空意外
        flag = int(bool(price_only) and not bearish)
        # 默认卖出组合 = 复合分数(≤10%) − FOMC 当天 − 强利多意外
        sell_flag = int(bool(sell_composite_flag) and not fomc_day and not bullish)
        resolved = np.isfinite(peak[i]) and np.isfinite(entry[i])
        outcome = int(close5[i] > base_close[i]) if resolved else None
        out.append(
            Call(
                date=dates[i],
                open=float(opens[i]) if np.isfinite(opens[i]) else None,
                high=float(highs[i]) if np.isfinite(highs[i]) else None,
                low=float(lows[i]) if np.isfinite(lows[i]) else None,
                close=float(closes[i]),
                volume=volumes[i],
                entry=float(entry[i]) if resolved else None,
                entry_at=entry_at[i],
                base_close=float(base_close[i]) if resolved else None,
                close3=float(close3[i]) if resolved else None,
                close5=float(close5[i]) if resolved else None,
                hit3=int(close3[i] > base_close[i]) if resolved else None,
                score=float(scores[i]),
                threshold=threshold,
                flag=flag,
                outcome=outcome,
                target=dates[i + HORIZON - 1] if resolved else None,
                peak=float(peak[i]) if resolved else None,
                peak_at=peak_at[i],
                price_only=price_only,
                news_veto=int(price_only and not flag),
                sell_threshold=sell_threshold,
                sell_flag=sell_flag,
                sell_composite=sell_composite_flag,
                composite=composite_flag,
                cal_cpi=cal_cpi,
                cal_nfp=cal_nfp,
                fomc_day=fomc_day,
                news_bearish=bearish,
                news_bullish=bullish,
                riskoff_hits=keyword_features.get(news_day, 0),
                is_closed=closed_flags[i],
            )
        )
    return out


def _calendar_provenance(root: Path) -> dict | None:
    path = events.path_of(root)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text())
    return {
        "source": payload.get("source"),
        "model": payload.get("model"),
        "generated_at": payload.get("generated_at"),
        "counts": payload.get("counts"),
        "problems": payload.get("problems"),
        "triggers": ["CPI within 3 days and score >= median", "NFP 3-7 days away and score >= median", "no point on the FOMC decision day"],
    }


def _runtime_context(root: Path) -> dict | None:
    """当日 LLM 读新闻的结果（`forecast-log daily` 写的），没有就没有这一块。

    只做展示和记账：信号由价格侧因子决定，LLM 说偏空不会把信号吞掉，只标成 contested。
    """
    record = daily.load(root)
    if record is None:
        return None
    label = record.get("label") or {}
    news = record.get("news") or {}
    return {
        "as_of": record.get("as_of"),
        "generated_at": record.get("generated_at"),
        "model": record.get("model"),
        "prompt_version": record.get("prompt_version"),
        "tone": label.get("tone"),
        "confidence": label.get("confidence"),
        "drivers": label.get("drivers") or [],
        "note": label.get("note"),
        "headlines_used": news.get("used"),
        "headlines_retrieved": news.get("retrieved"),
        "dropped_after_as_of": news.get("dropped_after_as_of"),
        "source": news.get("source"),
        "errors": news.get("errors") or [],
        "contested": record.get("contested"),
        "keywords": record.get("keywords"),
        "veto_watch": record.get("veto_watch"),
        "cost_usd": (record.get("usage") or {}).get("cost_usd"),
    }


def document(
    root: Path,
    series: Series,
    holdout: str = "2015-01-01",
    instrument: str | None = None,
    target: Series | None = None,
) -> dict:
    """The study for one instrument. The signals never read this instrument's prices.

    The composite is built from the four cross-asset factors only, so swapping the
    target (NDX -> QQQ) leaves `flag` untouched and changes only the outcomes.
    """
    label = instrument or series.symbol
    rows = calls(root, series, target)
    resolved = [row for row in rows if row.outcome is not None]

    def split(rows: list[Call]) -> dict:
        """命中按天拆开：三天内 / 只有第 4–5 天 / 五天都没做到。互斥，加起来是 1。"""
        if not rows:
            return {"hit3": None, "hit45": None, "miss": None}
        three = float(np.mean([1 if row.hit3 == 1 else 0 for row in rows]))
        later = float(np.mean([1 if (row.outcome == 1 and row.hit3 == 0) else 0 for row in rows]))
        return {"hit3": round(three, 4), "hit45": round(later, 4), "miss": round(1 - three - later, 4)}

    def tally(selected: list[Call]) -> dict:
        flagged = [row for row in selected if row.flag]
        held = [row for row in selected if row.date >= holdout]
        held_flag = [row for row in held if row.flag]
        return {
            "n": len(selected),
            "base_rate": round(float(np.mean([row.outcome for row in selected])), 4) if selected else None,
            "flagged": len(flagged),
            "hit": round(float(np.mean([row.outcome for row in flagged])), 4) if flagged else None,
            "holdout_n": len(held),
            "holdout_base_rate": round(float(np.mean([row.outcome for row in held])), 4) if held else None,
            "holdout_flagged": len(held_flag),
            "holdout_hit": round(float(np.mean([row.outcome for row in held_flag])), 4) if held_flag else None,
            # 三天内 / 只有第 4–5 天：信号侧与基率并排，避免只报「五天命中」那个合计数。
            "hit3": split(flagged)["hit3"],
            "hit45": split(flagged)["hit45"],
            "miss": split(flagged)["miss"],
            "base3": split(selected)["hit3"],
            "base45": split(selected)["hit45"],
        }

    def tally_sell(selected: list[Call]) -> dict:
        usable = [r for r in selected if r.base_close is not None and r.close5 is not None]
        def _down5(r: Call) -> int:
            return int(r.close5 < r.base_close)
        def _down3(r: Call) -> int:
            return int(r.close3 is not None and r.close3 < r.base_close)
        def _sell_split(sample: list[Call]) -> dict:
            if not sample:
                return {"hit3": None, "hit45": None, "miss": None}
            three = float(np.mean([_down3(r) for r in sample]))
            later = float(np.mean([1 if (_down5(r) == 1 and _down3(r) == 0) else 0 for r in sample]))
            return {"hit3": round(three, 4), "hit45": round(later, 4), "miss": round(1 - three - later, 4)}
        flagged = [r for r in usable if r.sell_flag]
        held = [r for r in usable if r.date >= holdout]
        held_flag = [r for r in held if r.sell_flag]
        fs = _sell_split(flagged)
        bs = _sell_split(usable)
        return {
            "n": len(usable),
            "base_rate": round(float(np.mean([_down5(r) for r in usable])), 4) if usable else None,
            "flagged": len(flagged),
            "hit": round(float(np.mean([_down5(r) for r in flagged])), 4) if flagged else None,
            "holdout_n": len(held),
            "holdout_base_rate": round(float(np.mean([_down5(r) for r in held])), 4) if held else None,
            "holdout_flagged": len(held_flag),
            "holdout_hit": round(float(np.mean([_down5(r) for r in held_flag])), 4) if held_flag else None,
            "hit3": fs["hit3"],
            "hit45": fs["hit45"],
            "miss": fs["miss"],
            "base3": bs["hit3"],
            "base45": bs["hit45"],
        }

    price_rows = [Call(**{**row.__dict__, "flag": row.price_only}) for row in resolved]
    with_news = tally(resolved)
    price_only = tally(price_rows)
    sell_summary = tally_sell(resolved)
    _, news_provenance = _news_labels(root)
    news_provenance["vetoed_signals"] = sum(row.news_veto for row in resolved)
    # 新闻提供商列（如 Qwen）按严格开盘前口径对齐前一日新闻
    row_dates = [row.date for row in rows]
    prev_row_dates = [row_dates[i - 1] if i > 0 else row_dates[i] for i in range(len(row_dates))]
    news_columns, news_contexts = _news_providers(root, prev_row_dates)

    # 宏观独立上下文（严格开盘前、彼此正交）：
    # - 10Y 长端国债冲击必选否决（^TNX 5d）
    # - 1-3Y 短端利率加息/降息定价（SHY 20d，与 10Y 长端错开）
    # - 原油能源冲击（USO 20d）
    # - 黄金贵金属避险/通胀冲击（GC=F 20d，与原油正交）
    extra_columns: dict[str, list[int]] = {}
    extra_contexts: list[dict] = []
    if rows:
        from forecast_log.bars import has_series

        first_day = rows[0].date
        row_dates_np = np.array([np.datetime64(d) for d in row_dates])
        tnx_pre = _aligned(row_dates_np, load_series(root, "^TNX"), strict_before=True)
        tnx_d5 = _leg(tnx_pre, "diff5")
        scores_arr = np.array([row.score for row in rows], dtype=float)
        tnx_surge_veto = [int(np.isfinite(d5) and d5 >= TNX_SURGE_5D_BP) for d5 in tnx_d5]

        rate_hike_veto = [0] * len(rows)
        rate_cut_boost = [0] * len(rows)
        if has_series(root, "SHY"):
            shy_pre = _aligned(row_dates_np, load_series(root, "SHY"), strict_before=True)
            shy_r20 = _leg(shy_pre, "ret20")
            for idx in range(len(rows)):
                r20 = shy_r20[idx]
                if np.isfinite(r20):
                    if r20 <= SHY_HIKE_20D_RET:
                        rate_hike_veto[idx] = 1
                    if r20 >= SHY_CUT_20D_RET and scores_arr[idx] >= float(np.median(scores_arr[: idx + 1])):
                        rate_cut_boost[idx] = 1

        oil_surge_veto = [0] * len(rows)
        if has_series(root, "USO"):
            uso_pre = _aligned(row_dates_np, load_series(root, "USO"), strict_before=True)
            uso_r20 = _leg(uso_pre, "ret20")
            oil_surge_veto = [int(np.isfinite(v) and v >= OIL_SURGE_20D_RET) for v in uso_r20]

        commodity_surge_veto = [0] * len(rows)
        if has_series(root, "GC=F"):
            gc_pre = _aligned(row_dates_np, load_series(root, "GC=F"), strict_before=True)
            gc_r20 = _leg(gc_pre, "ret20")
            commodity_surge_veto = [int(np.isfinite(v) and v >= GOLD_SURGE_20D_RET) for v in gc_r20]

        skew_tail_veto = [0] * len(rows)
        if has_series(root, "^SKEW"):
            skew_pre = _aligned(row_dates_np, load_series(root, "^SKEW"), strict_before=True)
            skew_tail_veto = [int(np.isfinite(v) and v >= SKEW_TAIL_THRESHOLD) for v in skew_pre]

        short_vol_resonance = [0] * len(rows)
        short_days, _short_ratios, short_z20_hist = short_positioning_history(root, mode="us")
        if short_days:
            short_z20_pre = _align_dated_array(row_dates_np, short_days, short_z20_hist, strict_before=True)
            for idx, z_val in enumerate(short_z20_pre):
                if np.isfinite(z_val):
                    if z_val >= SHORT_SQUEEZE_Z20:
                        short_vol_resonance[idx] = 2
                    elif z_val >= SHORT_RESONANCE_Z20:
                        short_vol_resonance[idx] = 1

        extra_columns["tnx_surge_veto"] = tnx_surge_veto
        extra_columns["rate_hike_veto"] = rate_hike_veto
        extra_columns["rate_cut_boost"] = rate_cut_boost
        extra_columns["oil_surge_veto"] = oil_surge_veto
        extra_columns["commodity_surge_veto"] = commodity_surge_veto
        extra_columns["skew_tail_veto"] = skew_tail_veto
        extra_columns["short_vol_resonance"] = short_vol_resonance
        extra_contexts.extend(
            [
                {
                    "key": "tnx_surge_veto",
                    "label": "US 10Y Treasury pre-open guard (5d ≥ +15bp)",
                    "kind": "veto",
                    "required": True,
                    "note": "基本必选因子：开盘前 10Y 美债收益率 5 日急升 ≥ +15bp 时否决买入（规避长端国债冲击）",
                    "available_from": first_day,
                },
                {
                    "key": "rate_hike_veto",
                    "label": "Fed rate hike pricing (1–3Y SHY 20d ≤ -0.5%)",
                    "kind": "veto",
                    "default": True,
                    "note": "开盘前 1–3Y 短债 SHY 20 日下跌 ≥ 0.5%（约 +25bp 加息定价）时否决买入",
                    "available_from": first_day,
                },
                {
                    "key": "rate_cut_boost",
                    "label": "Fed rate cut pricing (1–3Y SHY 20d ≥ +0.5%)",
                    "kind": "boost",
                    "default": True,
                    "note": "开盘前 1–3Y 短债 SHY 20 日上涨 ≥ 0.5%（约 -25bp 降息定价）且复合分 ≥ 中位时补多",
                    "available_from": first_day,
                },
                {
                    "key": "oil_surge_veto",
                    "label": "Crude oil surge (USO 20d ≥ +12%)",
                    "kind": "veto",
                    "default": True,
                    "note": "开盘前 WTI 原油 USO 20 日大涨 ≥ +12%（能源通胀冲击）时否决买入",
                    "available_from": "2006-05-10",
                },
                {
                    "key": "commodity_surge_veto",
                    "label": "Gold / safe-haven surge (GC=F 20d ≥ +8%)",
                    "kind": "veto",
                    "default": True,
                    "note": "开盘前黄金期货 GC=F 20 日大涨 ≥ +8%（贵金属避险/通胀压力，与原油正交）时否决买入",
                    "available_from": first_day,
                },
                {
                    "key": "skew_tail_veto",
                    "label": "Options tail-risk guard (^SKEW ≥ 145)",
                    "kind": "veto",
                    "default": True,
                    "note": "开盘前 Cboe SKEW ≥ 145（机构重度买远端暴跌 Put 保护）时否决买入",
                    "available_from": first_day,
                },
                {
                    "key": "short_vol_resonance",
                    "label": "Inverse ETF short-volume resonance (Short Z20 ≥ +0.5)",
                    "kind": "sell_confirm",
                    "default": True,
                    "note": "做空放量共振：昨日反向 ETF 名义成交占比 Z20 ≥ +0.5 确认卖出；保留买入侧逼空信号（Z20 ≥ +1.5）不否决",
                    "available_from": "2006-08-10",
                },
            ]
        )

    if target is not None:
        closes_arr = np.array([row.close for row in rows], dtype=float)
        opens_arr = np.array([np.nan if row.open is None else float(row.open) for row in rows], dtype=float)
        below_ma20: list[int] = []
        gap_veto: list[int] = []
        for idx, row in enumerate(rows):
            # 严格开盘前：用截至 T-1 的 20 根收盘判断趋势
            if idx >= 20 and np.all(np.isfinite(closes_arr[idx - 20 : idx])):
                ma20 = float(np.mean(closes_arr[idx - 20 : idx]))
                below_ma20.append(int(closes_arr[idx - 1] < ma20))
            else:
                below_ma20.append(0)
            # 开盘跳空过滤：当日开盘价较前一日收盘高开 > +1.5%
            if idx > 0 and np.isfinite(opens_arr[idx]) and np.isfinite(closes_arr[idx - 1]) and closes_arr[idx - 1] > 0:
                gap_veto.append(int((opens_arr[idx] / closes_arr[idx - 1] - 1.0) > 0.015))
            else:
                gap_veto.append(0)

        prefix = label.lower()
        extra_columns[f"{prefix}_below_ma20"] = below_ma20
        extra_columns[f"{prefix}_gap_veto"] = gap_veto
        first_day = rows[0].date if rows else None
        extra_contexts.extend([
            {
                "key": f"{prefix}_below_ma20",
                "label": f"{label} trend filter — Below 20-day MA (pre-open)",
                "kind": "veto",
                "default": True,
                "note": f"veto signal when {label} prior close is below its 20-session moving average",
                "available_from": first_day,
            },
            {
                "key": f"{prefix}_gap_veto",
                "label": f"{label} open gap > +1.5%",
                "kind": "veto",
                "default": True,
                "note": f"veto entry when {label} opens more than 1.5% above prior close",
                "available_from": first_day,
            },
        ])

    return {
        "instrument": label,
        "question": {
            "horizon": HORIZON,
            "text": (
                f"Pre-open 5-factor cross-asset risk appetite → is the {label} close {HORIZON} sessions "
                "from open above today's open?"
            ),
            "factors": [
                "Factor 1 — 10Y Treasury yield down over 20 sessions (pre-open prior close)",
                "Factor 2 — 10Y Treasury yield down over 5 sessions (pre-open short-term rate shock)",
                "Factor 3 — dollar index weaker over 20 sessions (pre-open prior close)",
                "Factor 4 — credit HYG/TLT stronger over 20 sessions (pre-open prior close)",
                "Factor 5 — VIX above its one-year median (pre-open prior close)",
                "Add: within 3 days before CPI, or 3-7 days before NFP, with the average at or above the median (calendar pulled by the LLM)",
                "Remove: no point on the FOMC decision day",
                "Remove: LLM reads a strong bearish surprise in prior day's news (pre-open news veto)",
            ],
            "rule": (
                f"Average the five strictly pre-open standardised factors (using only closed sessions strictly before day T); "
                f"mark a BUY above the {int(QUANTILE * 100)}th percentile of expanding history, or within 3 days before CPI / "
                "3-7 days before NFP with score ≥ median; no signal on FOMC decision day; and prior-day strong bearish news vetoes BUY. "
                "Because every factor is known before day T opens, entry and basis equal day T's open, compared against the 3rd-session "
                f"(T+2) and {HORIZON}th-session (T+4) closes."
            ),
        },
        "fetched_at": series.fetched_at,
        "first_session": rows[0].date if rows else None,
        "last_session": rows[-1].date if rows else None,
        "calendar": _calendar_provenance(root),
        "news": news_provenance,
        "time": [row.date for row in rows],
        "open": [round(row.open, 2) if row.open is not None else None for row in rows],
        "high": [round(row.high, 2) if row.high is not None else None for row in rows],
        "low": [round(row.low, 2) if row.low is not None else None for row in rows],
        "close": [round(row.close, 2) if np.isfinite(row.close) else None for row in rows],
        "volume": [row.volume for row in rows],
        "entry": [round(row.entry, 2) if row.entry is not None else None for row in rows],
        "entry_at": [row.entry_at for row in rows],
        "base_close": [round(row.base_close, 2) if row.base_close is not None else None for row in rows],
        "close3": [round(row.close3, 2) if row.close3 is not None else None for row in rows],
        "close5": [round(row.close5, 2) if row.close5 is not None else None for row in rows],
        "hit3": [row.hit3 for row in rows],
        "score": [round(row.score, 4) for row in rows],
        "threshold": [round(row.threshold, 4) for row in rows],
        "sell_threshold": [round(row.sell_threshold, 4) for row in rows],
        "flag": [row.flag for row in rows],
        "sell_flag": [row.sell_flag for row in rows],
        "flag_price_only": [row.price_only for row in rows],
        "components": {
            "composite": [row.composite for row in rows],
            "sell_composite": [row.sell_composite for row in rows],
            "cal_cpi": [row.cal_cpi for row in rows],
            "cal_nfp": [row.cal_nfp for row in rows],
            "fomc_day": [row.fomc_day for row in rows],
            "news_bearish": [row.news_bearish for row in rows],
            "news_bullish": [row.news_bullish for row in rows],
            "riskoff_hits": [row.riskoff_hits for row in rows],
            **news_columns,
            **extra_columns,
        },
        "contexts": [
            {**item, "available_from": item.get("available_from") or rows[0].date}
            if item["key"] == "composite"
            else item
            for item in CONTEXTS
        ]
        + news_contexts
        + extra_contexts,
        "news_veto": [row.news_veto for row in rows],
        "outcome": [row.outcome for row in rows],
        "target": [row.target for row in rows],
        "peak": [round(row.peak, 2) if row.peak is not None else None for row in rows],
        "peak_at": [row.peak_at for row in rows],
        "is_closed": [row.is_closed for row in rows],
        "summary": {**with_news, "holdout_from": holdout},
        "summary_price_only": {**price_only, "holdout_from": holdout},
        "summary_sell": {**sell_summary, "holdout_from": holdout},
        "context": _runtime_context(root),
        "latest": {
            "date": rows[-1].date,
            "open": round(rows[-1].open, 2) if rows[-1].open is not None else None,
            "high": round(rows[-1].high, 2) if rows[-1].high is not None else None,
            "low": round(rows[-1].low, 2) if rows[-1].low is not None else None,
            "close": round(rows[-1].close, 2) if np.isfinite(rows[-1].close) else None,
            "volume": rows[-1].volume,
            "score": round(rows[-1].score, 4),
            "threshold": round(rows[-1].threshold, 4),
            "sell_threshold": round(rows[-1].sell_threshold, 4),
            "flag": rows[-1].flag,
            "sell_flag": rows[-1].sell_flag,
            "flag_price_only": rows[-1].price_only,
            "news_veto": bool(rows[-1].news_veto),
            "is_closed": bool(rows[-1].is_closed),
        },
    }


def _instrument_row(doc: dict) -> dict:
    summary = doc["summary"]
    hit, base = summary["hit"], summary["base_rate"]
    held_hit, held_base = summary["holdout_hit"], summary["holdout_base_rate"]
    return {
        "instrument": doc["instrument"],
        "signals": summary["flagged"],
        "precision": hit,
        "base_rate": base,
        "lift": None if hit is None or base is None else round(hit - base, 4),
        "holdout_signals": summary["holdout_flagged"],
        "holdout_precision": held_hit,
        "holdout_base_rate": held_base,
        "holdout_lift": None if held_hit is None or held_base is None else round(held_hit - held_base, 4),
    }


def comparison(primary: dict, other: dict) -> dict:
    """One set of signals, two instruments: precision side by side, plus where they disagree.

    Everything that decides *when* to buy (composite, calendar, news veto) is computed
    without the target's own prices, so the two documents must flag the same sessions.
    `same_flags` says whether that held; if it ever stops holding, the comparison is void.
    """
    if primary["time"] != other["time"]:
        raise ValueError("documents are on different session calendars")
    disagreements = []
    for index, day in enumerate(primary["time"]):
        if not primary["flag"][index]:
            continue
        if primary["outcome"][index] is None or other["outcome"][index] is None:
            continue
        if primary["outcome"][index] == other["outcome"][index]:
            continue
        disagreements.append(
            {
                "date": day,
                "target": primary["target"][index],
                "a_return": round(primary["peak"][index] / primary["entry"][index] - 1, 6),
                "b_return": round(other["peak"][index] / other["entry"][index] - 1, 6),
                "a_hit": primary["outcome"][index],
                "b_hit": other["outcome"][index],
            }
        )
    return {
        "a": primary["instrument"],
        "b": other["instrument"],
        "rows": [_instrument_row(primary), _instrument_row(other)],
        "same_days": primary["time"] == other["time"],
        "same_flags": primary["flag"] == other["flag"],
        "disagreements": disagreements,
    }
