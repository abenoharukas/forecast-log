"""同花顺（扶摇 fuyao.aicubes.cn）A 股行情与快讯数据源。

定位：
- 全部 A 股个股（`60xxxx.SS` / `688xxx.SS` / `00xxxx.SZ` / `30xxxx.SZ`）、A 股指数（`000001.SS`、`399001.SZ` 等）
  与场内 ETF（`51xxxx.SS` / `15xxxx.SZ` 等）的优先行情源；若未配置 Key、请求限流或服务端异常，自动降级回 Yahoo Finance。
- A 股实时中文快讯（`tag_id=21103`），补充 `news_feed.py` 的中文资讯覆盖。

口径说明：
- 同花顺个股历史 K 线接口支持近 10 个自然年、前复权（`adjust=forward`）；指数与场内基金历史 K 线支持近 5 个自然年。
- 指数/ETF 冷启动 5 年前历史（2010–2021）仍由 Yahoo 补齐，随后用同花顺覆盖近 5 年日线；个股冷启动直接走同花顺。
- 若个股遇到分红除权导致前复权历史价格整体平移，增量拉取会自动检测重叠收盘价偏移并回刷完整前复权历史，避免拼接断层。
- 上证综指 `000001.SH` 同花顺成交量单位为「股」，而库内 Yahoo 历史口径为「十万股」，入库前按 `round(volume / 100_000)`
  对齐，保证 `national_team_etf_history` 的 20 日滚动对数 Z 分数序列连续。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from forecast_log.agent.env import merged_env
from forecast_log.bars import Bar, Series, is_session_closed, validate_bars

logger = logging.getLogger(__name__)

BASE_URL = "https://fuyao.aicubes.cn"
SHANGHAI = ZoneInfo("Asia/Shanghai")
RETRYABLE_HTTP = {429, 500, 502, 503, 504}
RETRYABLE_CODES = {4001, 5001, 5002, 5003}
RETRY_ATTEMPTS = 3
SSEC_VOLUME_SCALE = 100_000.0  # 同花顺股数 -> 库内上证历史十万股口径
MAX_HISTORY_YEARS = 5
MAX_STOCK_HISTORY_YEARS = 10

# 本地 symbol -> (资产域, 同花顺 thscode)（显式映射，其他 6 位 .SS/.SZ 代码由 resolve_fuyao_spec 自动识别）
FUYAO_SYMBOL_MAP: dict[str, tuple[str, str]] = {
    "000001.SS": ("index", "000001.SH"),
    "000300.SS": ("index", "000300.SH"),
    "399001.SZ": ("index", "399001.SZ"),
    "399006.SZ": ("index", "399006.SZ"),
    "510300.SS": ("etf", "510300.SH"),
    "510050.SS": ("etf", "510050.SH"),
    "510500.SS": ("etf", "510500.SH"),
    "159919.SZ": ("etf", "159919.SZ"),
    "510880.SS": ("etf", "510880.SH"),
    "512480.SS": ("etf", "512480.SH"),
    "515880.SS": ("etf", "515880.SH"),
    "512170.SS": ("etf", "512170.SH"),
    "512720.SS": ("etf", "512720.SH"),
    "515700.SS": ("etf", "515700.SH"),
    "159915.SZ": ("etf", "159915.SZ"),
    "159732.SZ": ("etf", "159732.SZ"),
}


class FuyaoError(RuntimeError):
    """同花顺扶摇接口调用失败。"""


def resolve_api_key(root: Path | None = None) -> str:
    """从 `.env` + 环境变量读取 `FUYAO_API_KEY`（兼容 `HITHINK_FINANCE_API_KEY`）。"""
    env = merged_env(root) if root is not None else os.environ
    for name in ("FUYAO_API_KEY", "HITHINK_FINANCE_API_KEY"):
        val = (env.get(name) or "").strip()
        if val:
            return val
    return ""


def has_api_key(root: Path | None = None) -> bool:
    return bool(resolve_api_key(root))


def resolve_fuyao_spec(symbol: str) -> tuple[str, str] | None:
    """将本地 Yahoo 风格 A 股代码映射为 `(kind, thscode)`；非 A 股返回 None。"""
    if symbol in FUYAO_SYMBOL_MAP:
        return FUYAO_SYMBOL_MAP[symbol]
    if "." not in symbol:
        return None
    code, suffix = symbol.rsplit(".", 1)
    if len(code) != 6 or not code.isdigit():
        return None
    if suffix == "SS":
        if code.startswith(("51", "56", "58")):
            return ("etf", f"{code}.SH")
        if code.startswith("000"):
            return ("index", f"{code}.SH")
        if code.startswith(("60", "688", "689")):
            return ("stock", f"{code}.SH")
    elif suffix == "SZ":
        if code.startswith(("15", "16")):
            return ("etf", f"{code}.SZ")
        if code.startswith("399"):
            return ("index", f"{code}.SZ")
        if code.startswith(("00", "30")):
            return ("stock", f"{code}.SZ")
    return None


def is_fuyao_symbol(symbol: str) -> bool:
    return resolve_fuyao_spec(symbol) is not None


def _get_json(path: str, params: dict[str, Any], api_key: str, timeout: float = 20.0) -> dict[str, Any]:
    query = urllib.parse.urlencode(params)
    url = f"{BASE_URL}{path}?{query}" if query else f"{BASE_URL}{path}"
    req = urllib.request.Request(
        url,
        headers={
            "X-api-key": api_key,
            "Accept": "application/json",
            "User-Agent": "forecast-log/1.0",
        },
    )
    last_exc: Exception | None = None
    for attempt in range(RETRY_ATTEMPTS):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:200]
            last_exc = FuyaoError(f"HTTP {exc.code} on {path}: {body}")
            if exc.code in RETRYABLE_HTTP and attempt + 1 < RETRY_ATTEMPTS:
                time.sleep(0.5 * (2**attempt))
                continue
            raise last_exc from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_exc = FuyaoError(f"Request failed on {path}: {exc}")
            if attempt + 1 < RETRY_ATTEMPTS:
                time.sleep(0.5 * (2**attempt))
                continue
            raise last_exc from exc

        code = payload.get("code")
        if code == 0:
            return payload
        msg = payload.get("message") or "unknown error"
        last_exc = FuyaoError(f"Fuyao code={code} on {path}: {msg}")
        if code in RETRYABLE_CODES and attempt + 1 < RETRY_ATTEMPTS:
            time.sleep(0.5 * (2**attempt))
            continue
        raise last_exc

    raise last_exc or FuyaoError(f"Fuyao request failed on {path}")


def _to_ms(day: date, end_of_day: bool = False) -> int:
    if end_of_day:
        dt = datetime(day.year, day.month, day.day, 23, 59, 59, tzinfo=SHANGHAI)
    else:
        dt = datetime(day.year, day.month, day.day, 0, 0, 0, tzinfo=SHANGHAI)
    return int(dt.timestamp() * 1000)


def _clamp_history_start(start: date, today_sh: date, max_years: int = MAX_HISTORY_YEARS) -> date:
    """同花顺历史 K 线接口按查询日向前滚动 max_years 年（指数/ETF 5 年，个股 10 年），加 2 天安全余量。"""
    try:
        floor = today_sh.replace(year=today_sh.year - max_years) + timedelta(days=2)
    except ValueError:
        floor = date(today_sh.year - max_years, today_sh.month, 28) + timedelta(days=2)
    return max(start, floor)


def _normalize_volume(kind: str, raw_vol: Any, symbol: str = "") -> int | None:
    if raw_vol is None:
        return None
    try:
        v = float(raw_vol)
    except (TypeError, ValueError):
        return None
    if v < 0:
        return None
    if kind == "index" and symbol in ("", "000001.SS"):
        return max(0, int(round(v / SSEC_VOLUME_SCALE)))
    return int(round(v))


def fetch_daily(
    symbol: str,
    start: date | None = None,
    end: date | None = None,
    root: Path | None = None,
    timeout: float = 20.0,
) -> Series:
    """从同花顺扶摇接口拉取单只 A 股个股、指数或 ETF 的日线 OHLCV。"""
    spec = resolve_fuyao_spec(symbol)
    if spec is None:
        raise ValueError(f"Unsupported Fuyao symbol: {symbol}")
    api_key = resolve_api_key(root)
    if not api_key:
        raise FuyaoError("FUYAO_API_KEY not configured")

    kind, thscode = spec
    now_sh = datetime.now(SHANGHAI)
    today_sh = now_sh.date()
    max_years = MAX_STOCK_HISTORY_YEARS if kind == "stock" else MAX_HISTORY_YEARS
    end_day = end or today_sh
    raw_start = start or (today_sh - timedelta(days=365 * max_years - 5))
    start_day = _clamp_history_start(raw_start, today_sh, max_years=max_years)
    if start_day > end_day:
        start_day = end_day

    start_ms = _to_ms(start_day, end_of_day=False)
    now_ms = int(now_sh.timestamp() * 1000)
    end_ms = _to_ms(end_day, end_of_day=True)
    if end is None:
        # 个股接口若传入未来时间戳会返回 code=5003，统一截断至当前时刻
        end_ms = min(end_ms, now_ms)
    if end_ms < start_ms:
        start_ms = end_ms

    if kind == "stock":
        endpoint = "/api/a-share/prices/historical"
        params: dict[str, Any] = {
            "thscode": thscode,
            "interval": "1d",
            "start": start_ms,
            "end": end_ms,
            "adjust": "forward",
        }
    elif kind == "index":
        endpoint = "/api/a-share-index/prices/historical"
        params = {
            "thscode": thscode,
            "interval": "1d",
            "start": start_ms,
            "end": end_ms,
        }
    else:
        endpoint = "/api/fund/market/historical"
        params = {
            "thscode": thscode,
            "interval": "1d",
            "start": start_ms,
            "end": end_ms,
        }

    payload = _get_json(endpoint, params, api_key=api_key, timeout=timeout)
    items = (payload.get("data") or {}).get("item") or []
    fetched_at = now_sh.isoformat(timespec="seconds")
    by_date: dict[date, Bar] = {}
    for item in items:
        date_ms = item.get("date_ms")
        close = item.get("close_price")
        if date_ms is None or close is None:
            continue
        close_f = round(float(close), 4)
        if close_f <= 0:
            continue
        day = datetime.fromtimestamp(float(date_ms) / 1000.0, tz=SHANGHAI).date()
        open_p = item.get("open_price")
        high_p = item.get("high_price")
        low_p = item.get("low_price")
        o_val = None if (open_p is None or float(open_p) <= 0) else round(float(open_p), 4)
        h_val = None if (high_p is None or float(high_p) <= 0) else round(float(high_p), 4)
        l_val = None if (low_p is None or float(low_p) <= 0) else round(float(low_p), 4)
        if h_val is not None and l_val is not None and l_val > h_val:
            h_val, l_val = l_val, h_val
        vol = _normalize_volume(kind, item.get("volume"), symbol=symbol)
        by_date[day] = Bar(
            date=day,
            close=close_f,
            open=o_val,
            high=h_val,
            low=l_val,
            volume=vol,
            is_closed=is_session_closed(day, "Asia/Shanghai", fetched_at),
        )

    if not by_date:
        raise FuyaoError(f"Fuyao returned no bars for {symbol} ({thscode})")
    bars = tuple(by_date[d] for d in sorted(by_date))
    validate_bars(bars)
    return Series(symbol=symbol, timezone="Asia/Shanghai", fetched_at=fetched_at, bars=bars)


def fetch_incremental(
    symbol: str,
    existing: Series | None,
    root: Path | None = None,
    timeout: float = 20.0,
    start: date | None = None,
) -> Series:
    """增量拉取同花顺日线并合并到现有序列；若个股前复权重叠日发生除权偏移，自动回刷完整历史。"""
    if existing is None or not existing.bars:
        return fetch_daily(symbol, start=start, root=root, timeout=timeout)

    spec = resolve_fuyao_spec(symbol)
    kind = spec[0] if spec else "etf"
    last_day = existing.bars[-1].date
    unclosed_days = [bar.date for bar in existing.bars if not bar.is_closed]
    anchor_day = min(unclosed_days) if unclosed_days else last_day
    pull_start = min(anchor_day, last_day) - timedelta(days=5)
    delta = fetch_daily(symbol, start=pull_start, root=root, timeout=timeout)

    delta_by_date = {bar.date: bar for bar in delta.bars}

    # 个股前复权分红/除权或首次从不复权 Yahoo 切到同花顺时，重叠已收盘日价格会整体平移；
    # 检测到 >0.2% 偏差立即全量回刷同花顺前复权历史，确保整条序列连续无跳变。
    if kind == "stock":
        needs_full_resync = False
        for old_bar in existing.bars:
            if not old_bar.is_closed:
                continue
            new_bar = delta_by_date.get(old_bar.date)
            if new_bar is not None and new_bar.is_closed and old_bar.close > 0:
                if abs(new_bar.close - old_bar.close) / old_bar.close > 0.002:
                    needs_full_resync = True
                    break
        if needs_full_resync:
            resync_start = start if (start is not None and start < existing.bars[0].date) else existing.bars[0].date
            full_delta = fetch_daily(symbol, start=resync_start, root=root, timeout=max(timeout, 25.0))
            full_first = full_delta.bars[0].date
            merged_full: dict[date, Bar] = {
                b.date: b for b in existing.bars if b.date < full_first
            }
            for b in full_delta.bars:
                merged_full[b.date] = b
            bars_full = tuple(merged_full[d] for d in sorted(merged_full))
            validate_bars(bars_full)
            return Series(
                symbol=symbol,
                timezone="Asia/Shanghai",
                fetched_at=full_delta.fetched_at,
                bars=bars_full,
            )

    latest_delta_day = delta.bars[-1].date
    merged: dict[date, Bar] = {}
    for bar in existing.bars:
        if bar.date in delta_by_date and (bar.date >= pull_start or not bar.is_closed):
            merged[bar.date] = delta_by_date[bar.date]
        elif (
            not bar.is_closed
            and bar.date < latest_delta_day
            and is_session_closed(bar.date, "Asia/Shanghai", delta.fetched_at)
        ):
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
        if bar.date >= pull_start or bar.date not in merged or not merged[bar.date].is_closed:
            merged[bar.date] = bar
    bars = tuple(merged[d] for d in sorted(merged))
    validate_bars(bars)
    return Series(
        symbol=symbol,
        timezone="Asia/Shanghai",
        fetched_at=delta.fetched_at,
        bars=bars,
    )


EASTMONEY_RZRQ_SYMBOL = "CN_RZRQ.EM"
EASTMONEY_RZRQ_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"


def fetch_eastmoney_rzrq_incremental(
    existing: Series | None,
    timeout: float = 15.0,
) -> Series:
    """从东方财富数据中心拉取沪深京两融历史汇总（`RPTA_RZRQ_LSHJ`），落入 `bars` (`CN_RZRQ.EM`)：
    - `close` = 融资余额 `RZYE / 1e8`（单位：亿元，保留 4 位小数）
    - `volume` = 融资买入额 `int(RZMRE / 1e4)`（单位：万元）
    - `is_closed = True`（两融为交易所闭市清算后次晨披露数据，模型端严格按 `T-2` 对齐）
    """
    merged: dict[date, Bar] = {b.date: b for b in existing.bars} if (existing and existing.bars) else {}
    max_pages = 1 if len(merged) >= 500 else 12
    page_size = 40 if max_pages == 1 else 500
    sort_type = -1 if max_pages == 1 else 1
    fetched_at = datetime.now(SHANGHAI).isoformat(timespec="seconds")

    for page in range(1, max_pages + 1):
        qs = urllib.parse.urlencode(
            {
                "reportName": "RPTA_RZRQ_LSHJ",
                "columns": "DIM_DATE,RZYE,RZMRE,RZRQYE",
                "pageNumber": page,
                "pageSize": page_size,
                "sortColumns": "DIM_DATE",
                "sortTypes": sort_type,
            }
        )
        req = urllib.request.Request(
            f"{EASTMONEY_RZRQ_URL}?{qs}",
            headers={"User-Agent": "forecast-log/1.0", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = (payload.get("result") or {}).get("data") or []
        if not rows:
            break
        for row in rows:
            raw_dt = str(row.get("DIM_DATE") or "")[:10]
            rzye = float(row.get("RZYE") or 0.0)
            rzmre = float(row.get("RZMRE") or 0.0)
            if not raw_dt or rzye <= 0:
                continue
            d_obj = date.fromisoformat(raw_dt)
            close_yi = round(rzye / 1e8, 4)
            vol_wan = max(0, int(round(rzmre / 1e4)))
            merged[d_obj] = Bar(
                date=d_obj,
                close=close_yi,
                open=close_yi,
                high=close_yi,
                low=close_yi,
                volume=vol_wan,
                is_closed=True,
            )
        if len(rows) < page_size:
            break

    if not merged:
        raise FuyaoError("EastMoney RPTA_RZRQ_LSHJ returned 0 rows")
    bars = tuple(merged[d] for d in sorted(merged))
    validate_bars(bars)
    return Series(
        symbol=EASTMONEY_RZRQ_SYMBOL,
        timezone="Asia/Shanghai",
        fetched_at=fetched_at,
        bars=bars,
    )


def fetch_market_incremental(
    symbol: str,
    existing: Series | None,
    root: Path | None = None,
    timeout: float = 60.0,
    start: date | None = None,
) -> Series:
    """统一市场增量入口：两融走东财，全部 A 股（个股/指数/ETF）优先走同花顺（有 Key 时），其余走 Yahoo。"""
    if symbol == EASTMONEY_RZRQ_SYMBOL:
        return fetch_eastmoney_rzrq_incremental(existing, timeout=min(timeout, 20.0))

    from forecast_log import yahoo

    spec = resolve_fuyao_spec(symbol)
    if spec is None or not has_api_key(root):
        if (existing is None or not existing.bars) and start is not None:
            return yahoo.fetch_daily(symbol, timeout=timeout, start=start)
        return yahoo.fetch_incremental(symbol, existing, timeout=timeout)

    kind, _ = spec
    if existing is None or not existing.bars:
        if kind == "stock":
            try:
                return fetch_daily(symbol, start=start, root=root, timeout=min(timeout, 25.0))
            except Exception as exc:
                logger.warning("Fuyao stock cold-start failed for %s, falling back to Yahoo: %s", symbol, exc)
                if start is not None:
                    return yahoo.fetch_daily(symbol, timeout=timeout, start=start)
                return yahoo.fetch_incremental(symbol, None, timeout=timeout)
        base = (
            yahoo.fetch_daily(symbol, timeout=timeout, start=start)
            if start is not None
            else yahoo.fetch_incremental(symbol, None, timeout=timeout)
        )
        try:
            return fetch_incremental(symbol, base, root=root, timeout=min(timeout, 20.0), start=start)
        except Exception as exc:
            logger.warning("Fuyao overlay failed for %s, keeping Yahoo series: %s", symbol, exc)
            return base

    try:
        return fetch_incremental(symbol, existing, root=root, timeout=min(timeout, 20.0), start=start)
    except Exception as exc:
        logger.warning("Fuyao incremental failed for %s, falling back to Yahoo: %s", symbol, exc)
        return yahoo.fetch_incremental(symbol, existing, timeout=timeout)


def fetch_news_flash(
    tag_id: int = 21103,
    seq: str = "0",
    root: Path | None = None,
    timeout: float = 10.0,
) -> tuple[list[dict[str, Any]], str]:
    """拉取同花顺 A 股快讯（tag_id=21103），返回 `(docs, error)` 供 `news_feed.py` 聚合落库。"""
    api_key = resolve_api_key(root)
    if not api_key:
        return [], ""

    try:
        payload = _get_json(
            "/api/news/flash/list",
            {"tag_id": tag_id, "seq": seq},
            api_key=api_key,
            timeout=timeout,
        )
    except Exception as exc:
        return [], str(exc)

    items = (payload.get("data") or {}).get("items") or []
    docs: list[dict[str, Any]] = []
    for item in items:
        title = " ".join(str(item.get("title") or "").split())[:400]
        summary = " ".join(str(item.get("summary") or "").split())[:400]
        url = str(item.get("encoded_url") or "").strip()
        ts_ms = item.get("create_time_ms") or item.get("update_time_ms")
        if not title or not url or ts_ms is None:
            continue
        published_at = datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=timezone.utc).isoformat(
            timespec="seconds"
        )
        doc_id = hashlib.sha1(f"fuyao-ashare|{item.get('id') or url}|{title}".encode("utf-8")).hexdigest()[:12]
        domain = url.split("/")[2] if "://" in url else "news.10jqka.com.cn"
        docs.append(
            {
                "id": doc_id,
                "published_at": published_at,
                "title": title,
                "text": summary or title,
                "url": url,
                "domain": domain,
                "source": "fuyao-ashare",
            }
        )
    return docs, ""
