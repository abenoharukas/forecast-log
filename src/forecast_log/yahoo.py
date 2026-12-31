from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from forecast_log.bars import Bar, Series, is_session_closed

CHART = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
RETRY_STATUS = {429, 500, 502, 503, 504}
RETRY_ATTEMPTS = 5
NY = ZoneInfo("America/New_York")
SHANGHAI = ZoneInfo("Asia/Shanghai")
# `range=max` silently returns monthly or quarterly bars. Ask for explicit windows instead.
WINDOW_YEARS = 5
HISTORY_START = date(1985, 1, 1)


def fetch_daily(symbol: str, timeout: float = 60, start: date | None = None) -> Series:
    """Daily OHLCV from the Yahoo chart API. This is the only price source."""
    quoted = urllib.parse.quote(symbol, safe="")
    by_date: dict[date, tuple[float | None, float | None, float | None, float, int | None]] = {}
    if symbol.endswith((".SS", ".SZ")):
        tz_name = "Asia/Shanghai"
    elif symbol.endswith(".HK") or symbol == "^HSI":
        tz_name = "Asia/Hong_Kong"
    else:
        tz_name = "America/New_York"
    cursor = start or HISTORY_START
    # Take the later of NY and Beijing dates so A-share morning sessions are never cut off
    # when New York is still on the previous calendar day.
    stop = max(datetime.now(NY).date(), datetime.now(SHANGHAI).date()) + timedelta(days=2)
    while cursor < stop:
        end = min(_add_years(cursor, WINDOW_YEARS), stop)
        query = (
            CHART.format(symbol=quoted)
            + f"?interval=1d&period1={_unix(cursor)}&period2={_unix(end)}"
        )
        try:
            payload = _load(query, symbol, timeout)
        except _NotYetStarted:
            # The series has not started yet. Later windows still count.
            cursor = end
            continue
        chunk_zone, rows = _read_chart(symbol, payload)
        tz_name = chunk_zone or tz_name
        by_date.update(rows)
        cursor = end
    if not by_date and start is not None:
        # Yahoo futures (e.g. GC=F) occasionally return empty `timestamp` for very narrow
        # holiday-spanning period1..period2 windows; fall back to a 1-month range query.
        fallback_query = CHART.format(symbol=quoted) + "?interval=1d&range=1mo"
        try:
            fb_payload = _load(fallback_query, symbol, timeout)
            fb_zone, fb_rows = _read_chart(symbol, fb_payload)
            tz_name = fb_zone or tz_name
            for day, row in fb_rows.items():
                if day >= start:
                    by_date[day] = row
        except Exception:
            pass
    fetched_at = datetime.now(NY).isoformat(timespec="seconds")
    bars = tuple(
        Bar(
            date=day,
            close=close,
            open=open_,
            high=high,
            low=low,
            volume=volume,
            is_closed=is_session_closed(day, tz_name, fetched_at),
        )
        for day, (open_, high, low, close, volume) in sorted(by_date.items())
    )
    if not bars:
        raise RuntimeError(f"Yahoo returned no closes for {symbol}")
    if start is None:
        _assert_daily(symbol, bars)
    return Series(symbol=symbol, timezone=tz_name, fetched_at=fetched_at, bars=bars)


def fetch_incremental(symbol: str, existing: Series | None, timeout: float = 60) -> Series:
    """只拉取数据库中最早未收盘日期（或最近日期）之后的 K 线并合并，确保未收盘数据被重新拉取并更新收盘状态。"""
    if existing is None or not existing.bars:
        return fetch_daily(symbol, timeout=timeout)
    last_day = existing.bars[-1].date
    unclosed_days = [bar.date for bar in existing.bars if not bar.is_closed]
    anchor_day = min(unclosed_days) if unclosed_days else last_day
    # 往前留 5 天余量，覆盖盘中未收盘重抓、跨日收盘确认或节假日修正
    start = min(anchor_day, last_day) - timedelta(days=5)
    delta = fetch_daily(symbol, timeout=timeout, start=start)
    tz_name = delta.timezone or existing.timezone
    delta_by_date = {bar.date: bar for bar in delta.bars}
    latest_delta_day = delta.bars[-1].date
    merged: dict[date, Bar] = {}
    for bar in existing.bars:
        if bar.date in delta_by_date and (bar.date >= start or not bar.is_closed):
            merged[bar.date] = delta_by_date[bar.date]
        elif (
            not bar.is_closed
            and bar.date < latest_delta_day
            and is_session_closed(bar.date, tz_name, delta.fetched_at)
        ):
            # 兜底：若某条历史临时盘中行在 Yahoo 后续日线中被移除且时间已跨过该交易日，标记完结避免死循环重抓
            merged[bar.date] = Bar(
                date=bar.date,
                close=bar.close,
                open=bar.open,
                high=bar.high,
                low=bar.low,
                volume=bar.volume,
                is_closed=True,
            )
        else:
            merged[bar.date] = bar
    for bar in delta.bars:
        if bar.date >= start or bar.date not in merged or not merged[bar.date].is_closed:
            merged[bar.date] = bar
    bars = tuple(merged[d] for d in sorted(merged))
    _assert_daily(symbol, bars)
    return Series(symbol=symbol, timezone=tz_name, fetched_at=delta.fetched_at, bars=bars)


class _NotYetStarted(Exception):
    pass


def _load(query: str, symbol: str, timeout: float) -> dict:
    """One window, with backoff. Yahoo answers 429 when asked too often."""
    delay = 2.0
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        request = urllib.request.Request(query, headers={"User-Agent": "forecast-log"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", "replace")
            if error.code == 400 and "Data doesn't exist" in body:
                raise _NotYetStarted from error
            if error.code in RETRY_STATUS and attempt < RETRY_ATTEMPTS:
                time.sleep(delay)
                delay *= 2
                continue
            raise RuntimeError(f"Yahoo chart error for {symbol}: {error.code} {body}") from error
        except (urllib.error.URLError, TimeoutError):
            if attempt >= RETRY_ATTEMPTS:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"Yahoo chart error for {symbol}: out of attempts")


def _read_chart(
    symbol: str, payload: dict
) -> tuple[str | None, dict[date, tuple[float | None, float | None, float | None, float, int | None]]]:
    chart = payload["chart"]
    if chart.get("error"):
        raise RuntimeError(f"Yahoo chart error for {symbol}: {chart['error']}")
    result = chart["result"][0]
    meta = result["meta"]
    if meta.get("dataGranularity") not in (None, "1d"):
        raise RuntimeError(f"Yahoo returned {meta.get('dataGranularity')} bars for {symbol}")
    tz_name = meta.get("exchangeTimezoneName") or "America/New_York"
    zone = ZoneInfo(tz_name)
    stamps = result.get("timestamp") or []
    quote = result["indicators"]["quote"][0]
    closes = quote.get("close") or []
    opens = quote.get("open") or [None] * len(stamps)
    highs = quote.get("high") or [None] * len(stamps)
    lows = quote.get("low") or [None] * len(stamps)
    volumes = quote.get("volume") or [None] * len(stamps)
    rows = {}
    for stamp, close, open_, high, low, volume in zip(stamps, closes, opens, highs, lows, volumes):
        if close is None or close <= 0:
            continue
        o_val = None if (open_ is None or open_ <= 0) else round(float(open_), 4)
        h_val = None if (high is None or high <= 0) else round(float(high), 4)
        l_val = None if (low is None or low <= 0) else round(float(low), 4)
        if h_val is not None and l_val is not None and l_val > h_val:
            h_val, l_val = l_val, h_val
        v_val = None if (volume is None or volume < 0) else int(volume)
        rows[datetime.fromtimestamp(int(stamp), zone).date()] = (
            o_val,
            h_val,
            l_val,
            round(float(close), 4),
            v_val,
        )
    return tz_name, rows


def _assert_daily(symbol: str, bars: tuple[Bar, ...]) -> None:
    gaps = sorted((b.date - a.date).days for a, b in zip(bars, bars[1:]))
    if not gaps or gaps[len(gaps) // 2] > 5:
        raise RuntimeError(f"{symbol} bars are not daily")


def _add_years(day: date, years: int) -> date:
    try:
        return day.replace(year=day.year + years)
    except ValueError:
        return day.replace(year=day.year + years, day=28)


def _unix(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp())


_EXTENDED_CACHE: dict[str, tuple[float, dict]] = {}
_EXTENDED_CACHE_TTL = 60.0


def _parse_extended_hours(symbol: str, payload: dict, now_ts: float | None = None) -> dict:
    """Parse Yahoo 1m includePrePost=true chart payload into pre/regular/post session summary."""
    chart = payload.get("chart") or {}
    if chart.get("error"):
        raise RuntimeError(f"Yahoo chart error for {symbol}: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        raise RuntimeError(f"Yahoo returned empty result for {symbol}")
    result = results[0]
    meta = result.get("meta") or {}
    tz_name = meta.get("exchangeTimezoneName") or "America/New_York"
    zone = ZoneInfo(tz_name)
    now_epoch = time.time() if now_ts is None else float(now_ts)

    periods = meta.get("currentTradingPeriod") or {}
    pre_p = periods.get("pre") or {}
    reg_p = periods.get("regular") or {}
    post_p = periods.get("post") or {}

    def _in_period(ts: int, p: dict, inclusive_end: bool = False) -> bool:
        s, e = p.get("start"), p.get("end")
        if s is None or e is None:
            return False
        return (s <= ts <= e) if inclusive_end else (s <= ts < e)

    stamps = result.get("timestamp") or []
    quotes = (result.get("indicators") or {}).get("quote") or [{}]
    quote = quotes[0] if quotes else {}
    closes = quote.get("close") or []
    volumes = quote.get("volume") or [None] * len(stamps)

    # Note: Yahoo `currentTradingPeriod` rolls over to the *next* trading day overnight,
    # while `stamps` still hold the most recent session's 1m bars. Partition bars by
    # NY wall-clock time on the latest bar date so overnight/Asia-daytime reads still work.
    valid_points: list[tuple[int, datetime, float, int]] = []
    for stamp, close, vol in zip(stamps, closes, volumes):
        if stamp is None or close is None or close <= 0:
            continue
        ts = int(stamp)
        dt_ny = datetime.fromtimestamp(ts, zone)
        c_val = round(float(close), 4)
        v_val = int(vol) if (vol is not None and vol >= 0) else 0
        valid_points.append((ts, dt_ny, c_val, v_val))

    latest_bar_date = valid_points[-1][1].date() if valid_points else None
    buckets: dict[str, list[tuple[int, float, int]]] = {"pre": [], "regular": [], "post": []}
    for ts, dt_ny, c_val, v_val in valid_points:
        if dt_ny.date() != latest_bar_date:
            continue
        hm = (dt_ny.hour, dt_ny.minute)
        if (4, 0) <= hm < (9, 30):
            buckets["pre"].append((ts, c_val, v_val))
        elif (9, 30) <= hm < (16, 0):
            buckets["regular"].append((ts, c_val, v_val))
        elif (16, 0) <= hm <= (20, 0):
            buckets["post"].append((ts, c_val, v_val))

    if _in_period(int(now_epoch), pre_p):
        session_phase = "pre"
    elif _in_period(int(now_epoch), reg_p):
        session_phase = "regular"
    elif _in_period(int(now_epoch), post_p, inclusive_end=True):
        session_phase = "post"
    else:
        session_phase = "closed"

    reg_meta = meta.get("regularMarketPrice")
    prev_close = meta.get("chartPreviousClose")
    if buckets["regular"]:
        regular_close = buckets["regular"][-1][1]
        regular_ts = buckets["regular"][-1][0]
    elif reg_meta is not None and float(reg_meta) > 0:
        regular_close = round(float(reg_meta), 4)
        regular_ts = meta.get("regularMarketTime")
    elif prev_close is not None and float(prev_close) > 0:
        regular_close = round(float(prev_close), 4)
        regular_ts = None
    else:
        regular_close = None
        regular_ts = None

    def _summarize(items: list[tuple[int, float, int]]) -> dict | None:
        if not items:
            return None
        last_ts, last_price, _ = items[-1]
        total_vol = sum(v for _, _, v in items)
        dt_et = datetime.fromtimestamp(last_ts, zone)
        dt_bj = dt_et.astimezone(SHANGHAI)
        chg = round(last_price - regular_close, 4) if regular_close else None
        chg_pct = round(last_price / regular_close - 1.0, 6) if regular_close else None
        return {
            "price": last_price,
            "change": chg,
            "change_pct": chg_pct,
            "volume": total_vol,
            "timestamp": last_ts,
            "time_et": dt_et.strftime("%Y-%m-%d %H:%M %Z"),
            "time_bj": dt_bj.strftime("%Y-%m-%d %H:%M BJT"),
        }

    pre_info = _summarize(buckets["pre"])
    post_info = _summarize(buckets["post"])

    # 选择当前最能代表盘前/盘后情绪的报价：
    # - 盘前阶段 -> pre
    # - 盘后或盘后休市阶段 -> 优先 post，没有则退回 pre
    # - 正股盘中 -> regular（同时仍附带 pre 供参考）
    if session_phase == "pre" and pre_info:
        ext_session, ext_info = "pre", pre_info
    elif session_phase in ("post", "closed"):
        if post_info:
            ext_session, ext_info = "post", post_info
        elif pre_info:
            ext_session, ext_info = "pre", pre_info
        else:
            ext_session, ext_info = "none", None
    else:
        ext_session, ext_info = ("regular", None) if session_phase == "regular" else ("none", None)

    ref_ts = (
        (ext_info["timestamp"] if ext_info else None)
        or regular_ts
        or reg_p.get("start")
        or pre_p.get("start")
        or int(now_epoch)
    )
    session_date = datetime.fromtimestamp(int(ref_ts), zone).date().isoformat()

    return {
        "symbol": symbol,
        "timezone": tz_name,
        "session_date": session_date,
        "session_phase": session_phase,
        "regular_close": regular_close,
        "extended_session": ext_session,
        "extended_price": ext_info["price"] if ext_info else None,
        "extended_change": ext_info["change"] if ext_info else None,
        "extended_change_pct": ext_info["change_pct"] if ext_info else None,
        "extended_volume": ext_info["volume"] if ext_info else None,
        "extended_time_et": ext_info["time_et"] if ext_info else None,
        "extended_time_bj": ext_info["time_bj"] if ext_info else None,
        "pre": pre_info,
        "post": post_info,
        "fetched_at": datetime.fromtimestamp(now_epoch, NY).isoformat(timespec="seconds"),
    }


def fetch_extended_hours(
    symbol: str,
    timeout: float = 10.0,
    now_ts: float | None = None,
    force: bool = False,
) -> dict:
    """Fetch latest US pre-market / after-hours quote & phase via Yahoo 1m includePrePost=true."""
    now_mono = time.monotonic()
    if not force:
        cached = _EXTENDED_CACHE.get(symbol)
        if cached and (now_mono - cached[0]) < _EXTENDED_CACHE_TTL:
            return cached[1]
    quoted = urllib.parse.quote(symbol, safe="")
    query = CHART.format(symbol=quoted) + "?interval=1m&range=1d&includePrePost=true"
    payload = _load(query, symbol, timeout)
    parsed = _parse_extended_hours(symbol, payload, now_ts=now_ts)
    _EXTENDED_CACHE[symbol] = (now_mono, parsed)
    return parsed
