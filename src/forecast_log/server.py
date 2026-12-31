"""Static + live-refresh server that never caches, so a reload always shows the current build.

    forecast-log serve 8731        # 推荐，然后开 http://127.0.0.1:8731/
    python3 serve.py 8731          # 老写法，等价

Exposes `GET/POST /api/refresh` to fetch the latest Yahoo daily bars (including today's
A-share open/intraday bar on Beijing time) and regenerate `artifacts/cross*.json`.
"""

from __future__ import annotations

import argparse
import gzip
import http.server
import ipaddress
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
SHANGHAI = ZoneInfo("Asia/Shanghai")
_SCOPE_LOCKS: dict[str, threading.Lock] = {
    "us": threading.Lock(),
    "ssec": threading.Lock(),
    "core": threading.Lock(),
    "all": threading.Lock(),
}
_REFRESH_LOCK = _SCOPE_LOCKS["core"]
_TIMELINE_LOCK = threading.Lock()
_SIM_RELOAD_LOCK = threading.Lock()
_SIM_MTIME: float = 0.0
_CORE_MTIMES: dict[str, float] = {}
_CORE_MODULES = (
    "forecast_log.cache",
    "forecast_log.yahoo",
    "forecast_log.market_data",
    "forecast_log.features",
    "forecast_log.cross",
    "forecast_log.china",
    "forecast_log.champion",
    "forecast_log.sniper",
    "forecast_log.highfreq",
    "forecast_log.stock_signals",
    "forecast_log.minimax",
    "forecast_log.changjiang",
    "forecast_log.ashare_stocks",
    "forecast_log.artifacts_db",
    "forecast_log.signal_detail",
    "forecast_log.news_feed",
    "forecast_log.commands",
)
INTRADAY_COOLDOWN_SECONDS = 300
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8731


def _ensure_fresh_core_modules() -> None:
    """Hot-reload core signal/API modules in dependency order if edited while `serve` is running."""
    import importlib

    pkg_dir = ROOT / "src" / "forecast_log"
    with _SIM_RELOAD_LOCK:
        changed = False
        for mod_name in _CORE_MODULES:
            short = mod_name.rsplit(".", 1)[-1]
            mod_file = pkg_dir / f"{short}.py"
            mtime = mod_file.stat().st_mtime if mod_file.is_file() else 0.0
            prev = _CORE_MTIMES.get(mod_name)
            if prev is None:
                _CORE_MTIMES[mod_name] = mtime
            elif mtime > prev:
                changed = True
                _CORE_MTIMES[mod_name] = mtime
        if changed:
            for mod_name in _CORE_MODULES:
                mod = sys.modules.get(mod_name)
                if mod is not None:
                    importlib.reload(mod)


def _sim_module():
    """Import `forecast_log.sim` and hot-reload it if `sim.py` changed on disk."""
    import importlib
    import forecast_log.sim as sim_mod

    global _SIM_MTIME
    sim_file = ROOT / "src" / "forecast_log" / "sim.py"
    mtime = sim_file.stat().st_mtime if sim_file.is_file() else 0.0
    with _SIM_RELOAD_LOCK:
        if _SIM_MTIME == 0.0:
            _SIM_MTIME = mtime
        elif mtime > _SIM_MTIME:
            sim_mod = importlib.reload(sim_mod)
            _SIM_MTIME = mtime
    return sim_mod

# 干净的 URL → 实际文件。地址里不带 .html，也不带 /web/ 前缀。
PAGES = {
    "/": "web/points.html",
    "/signals": "web/points.html",
    "/spy": "web/points.html",
    "/qqq": "web/points.html",
    "/a-shares": "web/points.html",
    "/ssec": "web/points.html",
    "/vxn": "web/index.html",
    "/agent": "web/agent.html",
    "/sim": "web/sim.html",
    "/minimax": "web/points.html",
    "/changjiang": "web/points.html",
    "/xiangnong": "web/points.html",
    "/haiguang": "web/points.html",
    "/changxin": "web/points.html",
    "/jushi": "web/points.html",
    "/shuguang": "web/points.html",
    "/hudian": "web/points.html",
    "/tongfu": "web/points.html",
    "/baiwei": "web/points.html",
    "/zhaoshang": "web/points.html",
    "/zhaoyi": "web/points.html",
    "/dongshan": "web/points.html",
    "/lixun": "web/points.html",
    "/pengding": "web/points.html",
    "/shenghong": "web/points.html",
    "/jiuan": "web/points.html",
    "/jingce": "web/points.html",
    "/changdian": "web/points.html",
    "/saiwei": "web/points.html",
    "/changshan": "web/points.html",
    "/wangsu": "web/points.html",
    "/sanhua": "web/points.html",
    "/guojifucai": "web/points.html",
    "/fenghua": "web/points.html",
}

# 路径本身携带市场，前端据此选中标签页
MARKET_PATHS = {
    "/": "spy",
    "/signals": "spy",
    "/spy": "spy",
    "/qqq": "qqq",
    "/a-shares": "ssec",
    "/ssec": "ssec",
    "/minimax": "minimax",
    "/changjiang": "changjiang",
    "/xiangnong": "xiangnong",
    "/haiguang": "haiguang",
    "/changxin": "changxin",
    "/jushi": "jushi",
    "/shuguang": "shuguang",
    "/hudian": "hudian",
    "/tongfu": "tongfu",
    "/baiwei": "baiwei",
    "/zhaoshang": "zhaoshang",
    "/zhaoyi": "zhaoyi",
    "/dongshan": "dongshan",
    "/lixun": "lixun",
    "/pengding": "pengding",
    "/shenghong": "shenghong",
    "/jiuan": "jiuan",
    "/jingce": "jingce",
    "/changdian": "changdian",
    "/saiwei": "saiwei",
    "/changshan": "changshan",
    "/wangsu": "wangsu",
    "/sanhua": "sanhua",
    "/guojifucai": "guojifucai",
    "/fenghua": "fenghua",
}

LEGACY_MARKET = {"ndx": "/spy", "spy": "/spy", "qqq": "/qqq", "ssec": "/a-shares"}

# 旧地址（带 .html / 带 /web/）永久跳转到新地址
LEGACY = {
    "/volatility": "/vxn",
    "/web": "/vxn",
    "/web/index.html": "/vxn",
    "/web/index": "/vxn",
    "/index.html": "/vxn",
    "/web/points": "/spy",
    "/points": "/spy",
    "/ndx": "/spy",
    "/web/qqq.html": "/qqq",
    "/web/qqq": "/qqq",
    "/qqq.html": "/qqq",
    "/web/ssec.html": "/a-shares",
    "/web/ssec": "/a-shares",
    "/ssec.html": "/a-shares",
    "/web/agent.html": "/agent",
    "/agent.html": "/agent",
    "/web/agent": "/agent",
    "/web/sim.html": "/sim",
    "/sim.html": "/sim",
    "/web/sim": "/sim",
    "/web/minimax.html": "/minimax",
    "/minimax.html": "/minimax",
    "/web/minimax": "/minimax",
    "/stocks/minimax": "/minimax",
    "/stocks/0100.hk": "/minimax",
    "/0100.hk": "/minimax",
    "/web/changjiang.html": "/changjiang",
    "/changjiang.html": "/changjiang",
    "/web/changjiang": "/changjiang",
    "/stocks/changjiang": "/changjiang",
    "/stocks/600900": "/changjiang",
    "/stocks/600900.ss": "/changjiang",
    "/600900": "/changjiang",
    "/600900.ss": "/changjiang",
    "/600900.sh": "/changjiang",
    "/web/xiangnong.html": "/xiangnong",
    "/xiangnong.html": "/xiangnong",
    "/web/xiangnong": "/xiangnong",
    "/stocks/xiangnong": "/xiangnong",
    "/stocks/300475": "/xiangnong",
    "/stocks/300475.sz": "/xiangnong",
    "/300475": "/xiangnong",
    "/300475.sz": "/xiangnong",
    "/shannon": "/xiangnong",
    "/web/haiguang.html": "/haiguang",
    "/haiguang.html": "/haiguang",
    "/web/haiguang": "/haiguang",
    "/stocks/haiguang": "/haiguang",
    "/stocks/688041": "/haiguang",
    "/stocks/688041.ss": "/haiguang",
    "/688041": "/haiguang",
    "/688041.ss": "/haiguang",
    "/688041.sh": "/haiguang",
    "/hygon": "/haiguang",
    "/web/changxin.html": "/changxin",
    "/changxin.html": "/changxin",
    "/web/changxin": "/changxin",
    "/stocks/changxin": "/changxin",
    "/stocks/688825": "/changxin",
    "/stocks/688825.ss": "/changxin",
    "/688825": "/changxin",
    "/688825.ss": "/changxin",
    "/688825.sh": "/changxin",
    "/cxmt": "/changxin",
    "/web/jushi.html": "/jushi",
    "/jushi.html": "/jushi",
    "/web/jushi": "/jushi",
    "/stocks/jushi": "/jushi",
    "/stocks/600176": "/jushi",
    "/stocks/600176.ss": "/jushi",
    "/600176": "/jushi",
    "/600176.ss": "/jushi",
    "/600176.sh": "/jushi",
    "/stocks/shuguang": "/shuguang",
    "/stocks/603019": "/shuguang",
    "/stocks/603019.ss": "/shuguang",
    "/603019": "/shuguang",
    "/603019.ss": "/shuguang",
    "/603019.sh": "/shuguang",
    "/sugon": "/shuguang",
    "/stocks/hudian": "/hudian",
    "/stocks/002463": "/hudian",
    "/stocks/002463.sz": "/hudian",
    "/002463": "/hudian",
    "/002463.sz": "/hudian",
    "/wus": "/hudian",
    "/stocks/tongfu": "/tongfu",
    "/stocks/002156": "/tongfu",
    "/stocks/002156.sz": "/tongfu",
    "/002156": "/tongfu",
    "/002156.sz": "/tongfu",
    "/tfme": "/tongfu",
    "/stocks/baiwei": "/baiwei",
    "/stocks/688525": "/baiwei",
    "/stocks/688525.ss": "/baiwei",
    "/688525": "/baiwei",
    "/688525.ss": "/baiwei",
    "/688525.sh": "/baiwei",
    "/biwin": "/baiwei",
    "/stocks/zhaoshang": "/zhaoshang",
    "/stocks/601872": "/zhaoshang",
    "/stocks/601872.ss": "/zhaoshang",
    "/601872": "/zhaoshang",
    "/601872.ss": "/zhaoshang",
    "/601872.sh": "/zhaoshang",
    "/cmes": "/zhaoshang",
    "/stocks/zhaoyi": "/zhaoyi",
    "/stocks/603986": "/zhaoyi",
    "/stocks/603986.ss": "/zhaoyi",
    "/603986": "/zhaoyi",
    "/603986.ss": "/zhaoyi",
    "/603986.sh": "/zhaoyi",
    "/gigadevice": "/zhaoyi",
    "/stocks/dongshan": "/dongshan",
    "/stocks/002384": "/dongshan",
    "/stocks/002384.sz": "/dongshan",
    "/002384": "/dongshan",
    "/002384.sz": "/dongshan",
    "/dsbj": "/dongshan",
    "/stocks/lixun": "/lixun",
    "/stocks/002475": "/lixun",
    "/stocks/002475.sz": "/lixun",
    "/002475": "/lixun",
    "/002475.sz": "/lixun",
    "/luxshare": "/lixun",
    "/lxjm": "/lixun",
    "/stocks/pengding": "/pengding",
    "/stocks/002938": "/pengding",
    "/stocks/002938.sz": "/pengding",
    "/002938": "/pengding",
    "/002938.sz": "/pengding",
    "/avary": "/pengding",
    "/pdkg": "/pengding",
    "/stocks/shenghong": "/shenghong",
    "/stocks/300476": "/shenghong",
    "/stocks/300476.sz": "/shenghong",
    "/300476": "/shenghong",
    "/300476.sz": "/shenghong",
    "/vgt": "/shenghong",
    "/stocks/jiuan": "/jiuan",
    "/stocks/002432": "/jiuan",
    "/stocks/002432.sz": "/jiuan",
    "/002432": "/jiuan",
    "/002432.sz": "/jiuan",
    "/andon": "/jiuan",
    "/stocks/jingce": "/jingce",
    "/stocks/300567": "/jingce",
    "/stocks/300567.sz": "/jingce",
    "/300567": "/jingce",
    "/300567.sz": "/jingce",
    "/stocks/changdian": "/changdian",
    "/stocks/600584": "/changdian",
    "/stocks/600584.ss": "/changdian",
    "/600584": "/changdian",
    "/600584.ss": "/changdian",
    "/600584.sh": "/changdian",
    "/jcet": "/changdian",
    "/stocks/saiwei": "/saiwei",
    "/stocks/300456": "/saiwei",
    "/stocks/300456.sz": "/saiwei",
    "/300456": "/saiwei",
    "/300456.sz": "/saiwei",
    "/silex": "/saiwei",
    "/stocks/changshan": "/changshan",
    "/stocks/000158": "/changshan",
    "/stocks/000158.sz": "/changshan",
    "/000158": "/changshan",
    "/000158.sz": "/changshan",
    "/csbm": "/changshan",
    "/stocks/wangsu": "/wangsu",
    "/stocks/300017": "/wangsu",
    "/stocks/300017.sz": "/wangsu",
    "/300017": "/wangsu",
    "/300017.sz": "/wangsu",
    "/ws": "/wangsu",
    "/stocks/sanhua": "/sanhua",
    "/stocks/002050": "/sanhua",
    "/stocks/002050.sz": "/sanhua",
    "/002050": "/sanhua",
    "/002050.sz": "/sanhua",
    "/shzk": "/sanhua",
    "/stocks/guojifucai": "/guojifucai",
    "/stocks/301526": "/guojifucai",
    "/stocks/301526.sz": "/guojifucai",
    "/301526": "/guojifucai",
    "/301526.sz": "/guojifucai",
    "/cpic": "/guojifucai",
    "/gjfc": "/guojifucai",
    "/stocks/fenghua": "/fenghua",
    "/stocks/000636": "/fenghua",
    "/stocks/000636.sz": "/fenghua",
    "/000636": "/fenghua",
    "/000636.sz": "/fenghua",
    "/fhgk": "/fenghua",
}

# 顶层静态资源：/theme.css → /web/theme.css
ASSET_FILES = {"/theme.css", "/theme.js", "/i18n.js", "/ctxbar.js", "/exit-strategies.js"}
ASSET_DIRS = ("/fonts/", "/vendor/")


def all_refresh_symbols(root: Path = ROOT) -> list[str]:
    """汇总项目中所有行情品种（含信号因子、对照 ETF、A 股、17 只个股及同业、VXN 波动率族及库内全部已有品种）。"""
    from forecast_log.china import CHINA_SYMBOLS
    from forecast_log.commands import COMPARE_SYMBOLS, SYMBOLS
    from forecast_log.cross import CROSS_SYMBOLS
    from forecast_log.db import list_db_symbols
    from forecast_log.features import FEATURE_SYMBOLS
    from forecast_log.stock_signals import all_required_stock_symbols

    return list(
        dict.fromkeys(
            (
                *SYMBOLS,
                *FEATURE_SYMBOLS,
                *CROSS_SYMBOLS,
                *COMPARE_SYMBOLS,
                *CHINA_SYMBOLS,
                *all_required_stock_symbols(),
                *list_db_symbols(root),
            )
        )
    )


def _refresh_timeline_bg(root: Path = ROOT) -> None:
    if not _TIMELINE_LOCK.acquire(blocking=False):
        return
    try:
        from forecast_log.artifacts_db import load_timeline

        load_timeline(root)
    except Exception as exc:
        print(f"后台预热 VXN timeline 缓存失败：{exc}", flush=True)
    finally:
        _TIMELINE_LOCK.release()


def _normalize_refresh_scope(market: str | None) -> str:
    raw = (market or "").strip().lower()
    if raw in ("qqq", "spy", "ndx", "us", "vxn"):
        return "us"
    if raw in ("ssec", "a-shares", "cn"):
        return "ssec"
    if raw == "all":
        return "all"
    return "core"


def _scope_markets(scope: str) -> tuple[str, ...]:
    if scope == "us":
        return ("ndx", "spy", "qqq")
    if scope == "ssec":
        return ("ssec",)
    return ("ndx", "spy", "qqq", "ssec")


def refresh_symbols_for_scope(root: Path = ROOT, market: str | None = None) -> list[str]:
    """按刷新作用域严格隔离品种列表：
    - `us` (`qqq`/`spy`/`ndx`/`vxn`): 仅美股核心指数/ETF 与美股跨资产/波动率因子，绝不碰 A 股与个股
    - `ssec` (`ssec`/`a-shares`): 仅上证与中国侧跨资产 8 标的，复用库内美股历史，绝不重刷美股与 25 只个股
    - `core` (默认无参数): 4 大核心指数/ETF 与跨资产因子（秒级完成，不拖慢为 90 秒全库大刷）
    - `all` (`?market=all`): 显式全库 120 品种（含 25 只个股，供 CLI 离线全量同步）
    """
    scope = _normalize_refresh_scope(market)
    if scope == "all":
        return all_refresh_symbols(root)

    from forecast_log.china import CHINA_SYMBOLS
    from forecast_log.commands import COMPARE_SYMBOLS, SYMBOLS
    from forecast_log.cross import CROSS_SYMBOLS
    from forecast_log.features import FEATURE_SYMBOLS

    if scope == "ssec":
        return list(dict.fromkeys(("000001.SS", *CHINA_SYMBOLS)))
    us_syms = (*SYMBOLS, *COMPARE_SYMBOLS, *FEATURE_SYMBOLS, *CROSS_SYMBOLS)
    if scope == "us":
        return list(dict.fromkeys(us_syms))
    return list(dict.fromkeys((*us_syms, *CHINA_SYMBOLS)))


def _ssec_us_closed_dep_symbols() -> list[str]:
    """上证策略因子按需读取的隔夜已收盘美股依赖（仅在缺最新已收盘美股时级联补齐，美股盘中绝不触发）。"""
    from forecast_log.commands import COMPARE_SYMBOLS
    from forecast_log.cross import CROSS_SYMBOLS

    return list(dict.fromkeys(("^NDX", *COMPARE_SYMBOLS, *CROSS_SYMBOLS)))


def refresh_cross_data(
    sync_timeline: bool = False,
    market: str | None = None,
    *,
    force: bool = True,
    smart_force: bool = False,
    on_event: Any = None,
) -> dict:
    """按作用域并发增量拉取所需品种的未收盘及新增 K 线，仅重算对应作用域的 signals（绝不跨界拖累）。"""
    from forecast_log.artifacts_db import (
        cross_market_status,
        cross_sessions_summary,
    )
    from forecast_log.commands import cross_command
    from forecast_log.db import get_series, symbol_needs_refresh, timezone_for_symbol, unclosed_bars_summary
    from forecast_log.market_data import refresh_symbols

    scope = _normalize_refresh_scope(market)
    target_markets = _scope_markets(scope)
    symbols = refresh_symbols_for_scope(ROOT, market=scope)
    closed_only_syms: set[str] = set()
    if scope == "ssec":
        # 上证因子依赖昨晚已收盘美股：仅当确实缺最新已收盘美股数据时级联补齐 bars，绝不改写美股 signals
        missing_us_deps = [
            sym
            for sym in _ssec_us_closed_dep_symbols()
            if sym not in symbols and symbol_needs_refresh(sym, get_series(ROOT, sym), closed_only=True)
        ]
        symbols = [*symbols, *missing_us_deps]
        closed_only_syms = {s for s in symbols if timezone_for_symbol(s) != "Asia/Shanghai"}
    pre_unclosed_bars = unclosed_bars_summary(ROOT)

    fetch_res = refresh_symbols(
        ROOT,
        symbols,
        force=(force and not smart_force),
        smart_force=smart_force,
        check_stale=(not force and not smart_force),
        closed_only_symbols=frozenset(closed_only_syms),
        timeout=8.0 if not force else 25.0,
        max_workers=12,
        on_event=on_event,
    )
    updated: dict[str, str] = fetch_res["updated"]
    symbol_closed: dict[str, bool] = fetch_res["symbol_closed"]
    errors: dict[str, str] = fetch_res["errors"]
    skipped_closed: list[str] = fetch_res.get("skipped_closed") or []

    need_recompute = (force and not smart_force) or bool(fetch_res["fetched"]) or bool(updated)
    if on_event is not None:
        on_event({"type": "stage", "stage": "compute", "status": "active"})
    t_comp = time.perf_counter()
    if need_recompute:
        cross_command(ROOT, markets=target_markets, include_stocks=(scope == "all"))
    if on_event is not None:
        on_event(
            {
                "type": "stage",
                "stage": "compute",
                "status": "done",
                "cached": not need_recompute,
                "dur_ms": round((time.perf_counter() - t_comp) * 1000.0, 1),
            }
        )

    if need_recompute and scope in ("us", "core", "all"):
        if sync_timeline:
            _refresh_timeline_bg(ROOT)
            timeline_updating = False
        else:
            threading.Thread(target=_refresh_timeline_bg, args=(ROOT,), daemon=True).start()
            timeline_updating = True
    else:
        timeline_updating = False

    post_status = cross_market_status(ROOT)
    post_unclosed_bars = unclosed_bars_summary(ROOT)

    newly_closed_bars: dict[str, list[str]] = {}
    for sym, prev_dates in pre_unclosed_bars.items():
        still = set(post_unclosed_bars.get(sym) or [])
        settled = [d for d in prev_dates if d not in still]
        if settled:
            newly_closed_bars[sym] = settled

    newly_closed = {
        mkt: newly_closed_bars[info["instrument"]]
        for mkt, info in post_status.items()
        if info.get("instrument") in newly_closed_bars
    }
    still_open = {
        mkt: info["unclosed_dates"]
        for mkt, info in post_status.items()
        if info.get("unclosed_dates")
    }

    return {
        "ok": True,
        "scope": scope,
        "refreshed_at": datetime.now(SHANGHAI).isoformat(timespec="seconds"),
        "beijing_date": datetime.now(SHANGHAI).date().isoformat(),
        "sessions": cross_sessions_summary(ROOT),
        "market_status": post_status,
        "symbols_count": len(symbols),
        "updated": updated,
        "symbol_closed": symbol_closed,
        "skipped_closed": skipped_closed,
        "pre_unclosed_bars": pre_unclosed_bars,
        "newly_closed": newly_closed,
        "newly_closed_bars": newly_closed_bars,
        "still_open": still_open,
        "still_open_bars": post_unclosed_bars,
        "timeline_updating": timeline_updating,
        "errors": errors,
    }


def _parse_fetched_dt(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ZoneInfo("America/New_York"))
        return dt
    except Exception:
        return None


def _needs_refresh(
    intraday_cooldown_sec: int = INTRADAY_COOLDOWN_SECONDS,
    market: str | None = None,
    now: datetime | None = None,
) -> bool:
    from datetime import timezone as _tz
    from forecast_log.artifacts_db import cross_fetched_at, cross_market_status, cross_sessions_summary
    from forecast_log.db import expected_last_weekday, refresh_check_summary

    scope = _normalize_refresh_scope(market)
    check_markets = _scope_markets(scope)
    scope_syms = refresh_symbols_for_scope(ROOT, market=scope)
    now_utc = now if now is not None else datetime.now(_tz.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=_tz.utc)

    # 1. 只检查当前作用域内的未收盘行（看美股时绝不被 A 股/个股盘中未收盘行触发刷新！）
    #    跳过近期刚失败、尚在错误冷却期内的品种（如外网无收盘价的 GC=F），避免每次打开都死循环卡住自动刷新。
    from forecast_log.market_data import symbol_in_error_cooldown

    active_syms = (
        None
        if scope == "all"
        else [s for s in scope_syms if not symbol_in_error_cooldown(ROOT, s)]
    )
    check = refresh_check_summary(
        ROOT,
        now=now_utc,
        intraday_cooldown_sec=intraday_cooldown_sec,
        symbols=active_syms,
    )
    if check["needs_refresh"]:
        return True

    # 1b. 若当前作用域的核心市场 bars 与 signals 最新日期不一致（如 Yahoo 已出 ^NDX T 日但 QQQ/SPY 滞留在 T-1），
    #     立即判定需要刷新，避免被 signals.fetched_at 误判为已最新。
    mkt_status = cross_market_status(ROOT)
    sig_sessions = cross_sessions_summary(ROOT)
    for mkt in check_markets:
        bar_last = (mkt_status.get(mkt) or {}).get("last_session")
        sig_last = sig_sessions.get(mkt)
        if not bar_last or not sig_last or bar_last != sig_last:
            return True
    if "ndx" in check_markets:
        ndx_bar_last = (mkt_status.get("ndx") or {}).get("last_session")
        if ndx_bar_last:
            for us_etf in ("qqq", "spy"):
                if us_etf in check_markets and ((mkt_status.get(us_etf) or {}).get("last_session") or "") < ndx_bar_last:
                    return True

    ny_tz = ZoneInfo("America/New_York")
    now_sh = now_utc.astimezone(SHANGHAI)
    now_ny = now_utc.astimezone(ny_tz)

    # 2. 按当前作用域各市场所在时区的开盘/收盘时间点 + 期望最新工作日兜底（15 分钟冷却）检查
    for mkt in check_markets:
        fetched_dt = _parse_fetched_dt(cross_fetched_at(ROOT, mkt))
        if fetched_dt is None:
            return True
        if mkt == "ssec":
            tz_name = "Asia/Shanghai"
            local_now = now_sh
            local_fetched = fetched_dt.astimezone(SHANGHAI)
            open_hm, close_hm = (9, 25), (15, 5)
        else:
            tz_name = "America/New_York"
            local_now = now_ny
            local_fetched = fetched_dt.astimezone(ny_tz)
            open_hm, close_hm = (9, 30), (16, 15)

        if local_fetched.date() < local_now.date():
            if (local_fetched.hour, local_fetched.minute) < close_hm:
                return True
            if local_now.weekday() < 5 and (local_now.hour, local_now.minute) >= open_hm:
                return True
        elif local_fetched.date() == local_now.date():
            if (local_fetched.hour, local_fetched.minute) < close_hm <= (local_now.hour, local_now.minute):
                return True

        # 若最新交易日 bar 仍落后于理论最新工作日（例如收盘后 Yahoo 延迟出数），按 15 分钟冷却自动重试
        bar_last = (mkt_status.get(mkt) or {}).get("last_session") or ""
        exp_day = expected_last_weekday(tz_name, now=now_utc, open_hm=open_hm).isoformat()
        age_sec = (now_utc - fetched_dt.astimezone(_tz.utc)).total_seconds()
        if bar_last < exp_day and age_sec >= 900:
            return True

    # 3. 上证因子按需级联检查：若昨晚已收盘的美股依赖缺失，触发按需补缺（美股盘中绝不触发）
    if scope == "ssec":
        from forecast_log.db import get_series, symbol_needs_refresh

        for dep_sym in _ssec_us_closed_dep_symbols():
            if symbol_needs_refresh(dep_sym, get_series(ROOT, dep_sym), now=now_utc, closed_only=True):
                return True

    return False


def _cached_status() -> dict:
    from forecast_log.artifacts_db import (
        cross_market_status,
        cross_sessions_summary,
    )
    from forecast_log.db import unclosed_bars_summary

    status = cross_market_status(ROOT)
    return {
        "ok": True,
        "cached": True,
        "beijing_date": datetime.now(SHANGHAI).date().isoformat(),
        "sessions": cross_sessions_summary(ROOT),
        "market_status": status,
        "newly_closed": {},
        "still_open": {mkt: info["unclosed_dates"] for mkt, info in status.items() if info.get("unclosed_dates")},
        "still_open_bars": unclosed_bars_summary(ROOT),
    }


class Handler(http.server.SimpleHTTPRequestHandler):
    """Serves the repo root (so /web/*.html and /api/* all resolve)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    def end_headers(self) -> None:
        if getattr(self, "_content_lang", None):
            self.send_header("Content-Language", self._content_lang)
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def _handle_refresh(self, force: bool = False, query: str = "") -> None:
        from urllib.parse import parse_qs

        qs = parse_qs(query)
        market = (qs.get("market") or qs.get("scope") or [""])[0] or None
        scope = _normalize_refresh_scope(market)
        lock = _SCOPE_LOCKS.get(scope, _REFRESH_LOCK)
        with lock:
            try:
                if not force and not _needs_refresh(market=market):
                    payload = _cached_status()
                else:
                    payload = refresh_cross_data(market=market, force=force)
                status = 200
            except Exception as exc:
                payload = {"ok": False, "error": str(exc)}
                status = 500
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _start_ndjson_stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        write_lock = threading.Lock()

        def emit(ev: dict) -> None:
            line = (json.dumps(ev, ensure_ascii=False) + "\n").encode("utf-8")
            with write_lock:
                try:
                    self.wfile.write(line)
                    self.wfile.flush()
                except BrokenPipeError:
                    pass

        return emit

    def _handle_cross_post(self, slug: str, query: str = "") -> None:
        from urllib.parse import parse_qs
        from forecast_log.artifacts_db import load_cross_market, load_cross_market_json_bytes

        qs = parse_qs(query)
        auto_only = (qs.get("auto") or ["0"])[0] == "1" and (qs.get("force") or ["0"])[0] != "1"
        want_stream = (qs.get("stream") or ["0"])[0] == "1"
        scope = _normalize_refresh_scope(slug)
        lock = _SCOPE_LOCKS.get(scope, _REFRESH_LOCK)

        if want_stream:
            emit = self._start_ndjson_stream()
            with lock:
                try:
                    res = refresh_cross_data(
                        market=slug,
                        force=(not auto_only),
                        smart_force=(not auto_only),
                        on_event=emit,
                    )
                    if not res.get("updated"):
                        emit(
                            {
                                "type": "done",
                                "payload": {
                                    "ok": True,
                                    "cached": True,
                                    "market": slug,
                                    "skipped_closed": res.get("skipped_closed") or [],
                                },
                            }
                        )
                        return
                    doc = load_cross_market(ROOT, slug)
                    if doc is None:
                        emit({"type": "done", "payload": {"ok": False, "error": f"no data for {slug}"}})
                    else:
                        emit({"type": "done", "payload": {**doc, "ok": True, "cached": False}})
                except Exception as exc:
                    emit({"type": "done", "payload": {"ok": False, "error": str(exc)}})
            return

        with lock:
            try:
                if auto_only and not _needs_refresh(market=slug):
                    self._send_json({"ok": True, "cached": True, "market": slug}, "cross cached")
                    return
                res = refresh_cross_data(market=slug, force=(not auto_only), smart_force=(not auto_only))
                if not res.get("updated"):
                    self._send_json(
                        {
                            "ok": True,
                            "cached": True,
                            "market": slug,
                            "skipped_closed": res.get("skipped_closed") or [],
                        },
                        "cross cached",
                    )
                    return
                raw = load_cross_market_json_bytes(ROOT, slug)
                self._send_json_bytes(raw, f"no data for {slug}")
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, f"{slug} refresh failed")

    def _handle_stock_post(self, slug: str, query: str = "") -> None:
        from urllib.parse import parse_qs
        from forecast_log.stock_signals import compute_stock_forecast, ensure_stock_bars, stock_stale_symbols

        qs = parse_qs(query)
        auto_only = (qs.get("auto") or ["0"])[0] == "1" and (qs.get("force") or ["0"])[0] != "1"
        want_stream = (qs.get("stream") or ["0"])[0] == "1"

        if want_stream:
            emit = self._start_ndjson_stream()
            try:
                rm = ensure_stock_bars(
                    ROOT,
                    slug,
                    force_refresh=(not auto_only),
                    check_stale=auto_only,
                    on_event=emit,
                )
                if not (rm.get("fetched") or rm.get("updated")):
                    emit({"type": "stage", "stage": "compute", "status": "done", "cached": True, "dur_ms": 0.0})
                    emit(
                        {
                            "type": "done",
                            "payload": {
                                "ok": True,
                                "cached": True,
                                "market": slug,
                                "skipped_closed": rm.get("skipped_closed") or [],
                            },
                        }
                    )
                    return
                doc = compute_stock_forecast(
                    ROOT,
                    slug,
                    auto_fetch=False,
                    check_stale=False,
                    force_refresh=False,
                    on_event=emit,
                )
                doc["refresh_meta"] = rm
                doc["cached"] = False
                emit({"type": "done", "payload": doc})
            except Exception as exc:
                emit({"type": "done", "payload": {"ok": False, "error": str(exc)}})
            return

        try:
            if auto_only:
                if not stock_stale_symbols(ROOT, slug):
                    self._send_json({"ok": True, "cached": True, "market": slug}, "stock cached")
                    return
                rm = ensure_stock_bars(ROOT, slug, force_refresh=False, check_stale=True)
            else:
                rm = ensure_stock_bars(ROOT, slug, force_refresh=True, check_stale=False)
            if not (rm.get("fetched") or rm.get("updated")):
                self._send_json(
                    {
                        "ok": True,
                        "cached": True,
                        "market": slug,
                        "skipped_closed": rm.get("skipped_closed") or [],
                    },
                    "stock cached",
                )
                return
            doc = compute_stock_forecast(ROOT, slug, auto_fetch=False, check_stale=False, force_refresh=False)
            doc["refresh_meta"] = rm
            doc["cached"] = False
        except Exception as exc:
            doc = {"ok": False, "error": str(exc)}
        self._send_json(doc, f"{slug} refresh failed")

    def _handle_news_refresh(self, force: bool = False, query: str = "") -> None:
        from urllib.parse import parse_qs
        from forecast_log.news_feed import refresh_news

        qs = parse_qs(query)
        market = (qs.get("market") or ["ndx"])[0]
        try:
            limit = max(10, min(int((qs.get("limit") or ["50"])[0] or 50), 120))
        except ValueError:
            limit = 50
        try:
            payload = refresh_news(ROOT, force=force, market=market, limit=limit)
            status = 200
        except Exception as exc:
            payload = {"ok": False, "error": str(exc)}
            status = 500
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_redirect(self, location: str, status: int = 301, vary_lang: bool = False) -> None:
        self.send_response(status)
        self.send_header("Location", location)
        if vary_lang:
            self.send_header("Cache-Control", "no-store")
            self.send_header("Vary", "Cookie, Accept-Language")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _detect_lang(self) -> str:
        cookie = self.headers.get("Cookie") or ""
        m = re.search(r"(?:^|;\s*)fc_lang=(zh|en)\b", cookie, re.IGNORECASE)
        if m:
            return m.group(1).lower()
        accept = (self.headers.get("Accept-Language") or "").lower()
        if accept:
            m_zh = re.search(r"\bzh(?:-|\b)", accept)
            m_en = re.search(r"\ben(?:-|\b)", accept)
            if m_en and (not m_zh or m_en.start() < m_zh.start()):
                return "en"
            if m_zh:
                return "zh"
        return "zh"

    def _redirect_localized(self, lang: str, target_path: str, query: str = "") -> None:
        clean_target = f"/{lang}/" if target_path == "/" else f"/{lang}{target_path}"
        if query:
            clean_target = f"{clean_target}?{query}"
        self._send_redirect(clean_target, status=302, vary_lang=True)

    def _serve_file(self, relative: str, query: str, content_lang: str | None = None) -> None:
        self._content_lang = content_lang
        self.path = "/" + relative.lstrip("/") + (f"?{query}" if query else "")
        try:
            super().do_GET()
        finally:
            self._content_lang = None

    def _send_json_bytes(
        self,
        body: bytes | None,
        missing_msg: str,
        *,
        server_timing: str | None = None,
    ) -> None:
        if body is None:
            body = json.dumps({"ok": False, "error": missing_msg}, ensure_ascii=False).encode("utf-8")
            self.send_response(404)
        else:
            self.send_response(200)
        accept_enc = (self.headers.get("Accept-Encoding") or "").lower()
        use_gzip = "gzip" in accept_enc and len(body) >= 2048
        raw_len = len(body)
        payload = gzip.compress(body, compresslevel=4) if use_gzip else body
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        if server_timing:
            self.send_header("Server-Timing", server_timing)
        self.send_header("X-Raw-Bytes", str(raw_len))
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(
        self,
        doc: dict | None,
        missing_msg: str,
        *,
        server_timing: str | None = None,
    ) -> None:
        if doc is None:
            body = None
        else:
            body = json.dumps(doc, ensure_ascii=False).encode("utf-8")
        self._send_json_bytes(body, missing_msg, server_timing=server_timing)

    def do_GET(self) -> None:
        path, _, query = self.path.partition("?")
        if path.startswith("/api/"):
            _ensure_fresh_core_modules()
        if path in ("/api/refresh", "/api/fetch"):
            self._handle_refresh(force="force=1" in query, query=query)
            return

        if path.rstrip("/") == "/api/extended-hours":
            from urllib.parse import parse_qs
            from forecast_log.yahoo import fetch_extended_hours

            qs = parse_qs(query)
            market = (qs.get("market") or ["spy"])[0].lower()
            force = (qs.get("force") or ["0"])[0] == "1"
            us_symbols = {"spy": "SPY", "qqq": "QQQ", "ndx": "QQQ"}
            sym = us_symbols.get(market)
            if not sym:
                self._send_json({"ok": True, "supported": False, "market": market}, "unsupported")
                return
            try:
                ext = fetch_extended_hours(sym, timeout=10.0, force=force)
                self._send_json({"ok": True, "supported": True, "market": market, **ext}, "unavailable")
            except Exception as exc:
                self._send_json({"ok": False, "supported": True, "market": market, "error": str(exc)}, "unavailable")
            return

        if path.rstrip("/") == "/api/news":
            from urllib.parse import parse_qs
            from forecast_log.news_feed import load_news_bundle

            qs = parse_qs(query)
            market = (qs.get("market") or ["ndx"])[0]
            try:
                limit = max(10, min(int((qs.get("limit") or ["50"])[0] or 50), 120))
            except ValueError:
                limit = 50
            self._send_json(load_news_bundle(ROOT, market=market, limit=limit, cached=True), "news unavailable")
            return

        if path.rstrip("/") == "/api/news/refresh":
            self._handle_news_refresh(force="force=1" in query, query=query)
            return

        api = re.fullmatch(r"/api/cross/([a-z-]+)", path.rstrip("/"))
        if api:
            from forecast_log.artifacts_db import load_cross_market_json_bytes

            slug = api.group(1)
            t0 = time.perf_counter()
            raw = load_cross_market_json_bytes(ROOT, slug)
            dur_ms = (time.perf_counter() - t0) * 1000.0
            self._send_json_bytes(
                raw,
                f"no data for {slug}",
                server_timing=f'backend;dur={dur_ms:.1f};desc="cross:{slug}"',
            )
            return

        if path.rstrip("/") == "/api/champion":
            from forecast_log.champion import champion_status_payload

            self._send_json(champion_status_payload(ROOT), "champion model unavailable")
            return

        stock_api = re.fullmatch(r"/api/([a-z0-9.]+)", path.rstrip("/"), re.IGNORECASE)
        if stock_api:
            from forecast_log.stock_signals import compute_stock_forecast_json_bytes, resolve_any_stock_slug

            stock_slug = resolve_any_stock_slug(stock_api.group(1))
            if stock_slug is not None:
                from urllib.parse import parse_qs

                qs = parse_qs(query)
                force_ref = (qs.get("refresh") or qs.get("force") or ["0"])[0] == "1"
                try:
                    t0 = time.perf_counter()
                    raw = compute_stock_forecast_json_bytes(ROOT, stock_slug, auto_fetch=True, force_refresh=force_ref)
                    dur_ms = (time.perf_counter() - t0) * 1000.0
                    self._send_json_bytes(
                        raw,
                        f"{stock_slug} forecast unavailable",
                        server_timing=f'backend;dur={dur_ms:.1f};desc="stock:{stock_slug}"',
                    )
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, str(exc))
                return

        if path.rstrip("/") == "/api/major-events":
            from urllib.parse import parse_qs
            from forecast_log.major_events import load_major_events

            qs = parse_qs(query)
            market = (qs.get("market") or ["ndx"])[0]
            self._send_json(load_major_events(ROOT, market=market), "major events unavailable")
            return

        if path.rstrip("/") == "/api/signal-detail":
            from urllib.parse import parse_qs
            from forecast_log.signal_detail import load_signal_detail

            qs = parse_qs(query)
            market = (qs.get("market") or ["ndx"])[0]
            date_str = (qs.get("date") or [""])[0]
            us_date_str = (qs.get("us_date") or [None])[0]
            fetch_poly = (qs.get("poly") or ["1"])[0] != "0"
            self._send_json(
                load_signal_detail(ROOT, market=market, date_str=date_str, us_date_str=us_date_str, fetch_poly=fetch_poly)
                if date_str
                else None,
                "signal detail unavailable",
            )
            return

        if path.rstrip("/") == "/api/timeline":
            from forecast_log.artifacts_db import load_timeline

            self._send_json(load_timeline(ROOT), "no timeline data in database")
            return

        agent_api = re.fullmatch(r"/api/agent/([a-z0-9_-]+)", path.rstrip("/"))
        if agent_api:
            from forecast_log.artifacts_db import load_agent_eval

            dataset = agent_api.group(1)
            self._send_json(load_agent_eval(ROOT, dataset), f"no agent data for {dataset}")
            return

        if path.rstrip("/") == "/api/chat/threads":
            from urllib.parse import parse_qs
            from forecast_log.db import get_chat_thread, list_chat_threads
            from forecast_log.group_chat import build_market_context

            qs = parse_qs(query)
            market = (qs.get("market") or ["ndx"])[0]
            threads = list_chat_threads(ROOT, market)
            latest_messages = get_chat_thread(ROOT, threads[0]["thread_id"]) if threads else []
            ctx = build_market_context(ROOT, market)
            self._send_json(
                {
                    "ok": True,
                    "market": market,
                    "context": ctx,
                    "threads": threads,
                    "active_thread_id": threads[0]["thread_id"] if threads else None,
                    "messages": latest_messages,
                },
                "chat unavailable",
            )
            return

        if path.rstrip("/") == "/api/chat/messages":
            from urllib.parse import parse_qs
            from forecast_log.db import get_chat_thread

            qs = parse_qs(query)
            tid = (qs.get("thread_id") or [""])[0]
            self._send_json(
                {"ok": True, "thread_id": tid, "messages": get_chat_thread(ROOT, tid) if tid else []},
                "thread not found",
            )
            return

        if path.rstrip("/") == "/api/sim/init":
            from urllib.parse import parse_qs

            sim_mod = _sim_module()
            qs = parse_qs(query)
            market = (qs.get("market") or ["ndx"])[0]
            as_of = (qs.get("as_of") or qs.get("day") or [None])[0]
            try:
                self._send_json(
                    sim_mod.sim_init_payload(ROOT, market=market, as_of_date=as_of),
                    "sim init unavailable",
                )
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, str(exc))
            return

        if path.rstrip("/") == "/api/sim/backtest":
            from urllib.parse import parse_qs

            sim_mod = _sim_module()
            qs = parse_qs(query)
            market = (qs.get("market") or ["ndx"])[0]
            force = (qs.get("force") or ["0"])[0] == "1"
            kinds = (qs.get("kinds") or ["fomc,cpi,nfp"])[0]
            horizon = int((qs.get("horizon") or ["5"])[0] or 5)
            try:
                self._send_json(
                    sim_mod.load_or_run_backtest(ROOT, market=market, force=force, kinds=kinds, horizon=horizon),
                    "backtest unavailable",
                )
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, str(exc))
            return

        clean = path.rstrip("/") or "/"

        # 旧 /web/points.html?market=qqq 也要落到 /{lang}/qqq
        if clean in ("/web/points.html", "/points.html"):
            market = dict(p.split("=", 1) for p in query.split("&") if "=" in p).get("market")
            self._redirect_localized(self._detect_lang(), LEGACY_MARKET.get(market or "", "/spy"))
            return

        # 顶层静态资源，省掉 /web/ 前缀
        if clean in ASSET_FILES or clean.startswith(ASSET_DIRS):
            self._serve_file("web" + clean, query)
            return

        # 解析可选的 /zh/... 或 /en/... 语言前缀
        page_lang = None
        route_path = clean
        lang_match = re.fullmatch(r"/(zh|en)(/.*)?", clean, re.IGNORECASE)
        if lang_match:
            page_lang = lang_match.group(1).lower()
            route_path = (lang_match.group(2) or "/").rstrip("/") or "/"

        if route_path in LEGACY:
            self._redirect_localized(page_lang or self._detect_lang(), LEGACY[route_path], query)
            return

        if route_path in PAGES:
            if not page_lang:
                self._redirect_localized(self._detect_lang(), route_path, query)
                return
            self._serve_file(
                PAGES[route_path],
                query,
                content_lang="zh-CN" if page_lang == "zh" else "en",
            )
            return

        super().do_GET()

    def _handle_chat_run(self) -> None:
        from forecast_log.group_chat import run_group_chat_stream

        try:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            body = json.loads(raw or "{}")
        except Exception as exc:
            self.send_response(400)
            err_bytes = json.dumps({"ok": False, "error": f"invalid JSON: {exc}"}, ensure_ascii=False).encode("utf-8")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(err_bytes)))
            self.end_headers()
            self.wfile.write(err_bytes)
            return

        market = str(body.get("market") or "ndx")
        thread_id = str(body.get("thread_id") or "").strip() or None
        user_message = str(body.get("user_message") or "")
        rounds = int(body.get("rounds") or 3)

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        try:
            for event in run_group_chat_stream(
                ROOT,
                market=market,
                thread_id=thread_id,
                user_message=user_message,
                rounds=rounds,
            ):
                line = (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()
        except BrokenPipeError:
            return
        except Exception as exc:
            try:
                err_line = (json.dumps({"type": "error", "error": str(exc)}, ensure_ascii=False) + "\n").encode("utf-8")
                self.wfile.write(err_line)
                self.wfile.flush()
            except Exception:
                pass

    def _handle_sim_run(self) -> None:
        sim_mod = _sim_module()
        try:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            body = json.loads(raw or "{}")
            payload = sim_mod.run_sim_payload(ROOT, body)
            status = 200
        except Exception as exc:
            payload = {"ok": False, "error": str(exc)}
            status = 400
        out = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def _handle_sim_stream(self) -> None:
        run_sim_stream = _sim_module().run_sim_stream

        try:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            body = json.loads(raw or "{}")
        except Exception as exc:
            self.send_response(400)
            err_bytes = json.dumps({"ok": False, "error": f"invalid JSON: {exc}"}, ensure_ascii=False).encode("utf-8")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(err_bytes)))
            self.end_headers()
            self.wfile.write(err_bytes)
            return

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        try:
            for event in run_sim_stream(ROOT, body):
                line = (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()
        except BrokenPipeError:
            return
        except Exception as exc:
            try:
                err_line = (json.dumps({"type": "error", "error": str(exc)}, ensure_ascii=False) + "\n").encode("utf-8")
                self.wfile.write(err_line)
                self.wfile.flush()
            except Exception:
                pass

    def do_POST(self) -> None:
        path, _, query = self.path.partition("?")
        if path.startswith("/api/"):
            _ensure_fresh_core_modules()
        if path in ("/api/refresh", "/api/fetch"):
            self._handle_refresh(force="force=1" in query, query=query)
            return
        if path.rstrip("/") == "/api/news/refresh":
            self._handle_news_refresh(force="force=1" in query, query=query)
            return
        if path.rstrip("/") == "/api/chat/run":
            self._handle_chat_run()
            return
        if path.rstrip("/") == "/api/sim/run":
            self._handle_sim_run()
            return
        if path.rstrip("/") == "/api/sim/stream":
            self._handle_sim_stream()
            return
        cross_post = re.fullmatch(r"/api/cross/([a-z-]+)", path.rstrip("/"))
        if cross_post:
            self._handle_cross_post(cross_post.group(1), query=query)
            return
        stock_post = re.fullmatch(r"/api/([a-z0-9.]+)", path.rstrip("/"), re.IGNORECASE)
        if stock_post:
            from forecast_log.stock_signals import resolve_any_stock_slug

            stock_slug = resolve_any_stock_slug(stock_post.group(1))
            if stock_slug is not None:
                self._handle_stock_post(stock_slug, query=query)
                return
        self.send_error(405, "Method Not Allowed")

    def log_message(self, *args) -> None:
        pass


class QuietThreadingHTTPServer(http.server.ThreadingHTTPServer):
    """Suppress noisy tracebacks when browsers cancel in-flight requests on reload/navigation."""

    request_queue_size = 64
    allow_reuse_address = True

    def handle_error(self, request, client_address) -> None:
        exc_type = sys.exc_info()[0]
        if exc_type is not None and issubclass(exc_type, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


def _detect_lan_ips() -> list[str]:
    """Return private LAN IPv4 addresses (excluding loopback, link-local, and proxy TUN 198.18/15)."""
    found: list[str] = []

    def _add(raw: str) -> None:
        raw = raw.strip()
        if not raw or raw in found:
            return
        try:
            addr = ipaddress.IPv4Address(raw)
        except ValueError:
            return
        if addr.is_loopback or addr.is_link_local or addr.is_multicast:
            return
        # Skip benchmark/proxy TUN fake-IP pool (198.18.0.0/15, e.g. Clash/Surge utun)
        if addr in ipaddress.IPv4Network("198.18.0.0/15"):
            return
        if addr.is_private:
            found.append(str(addr))

    for iface in ("en0", "en1"):
        try:
            out = subprocess.check_output(
                ["ipconfig", "getifaddr", iface],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.0,
            )
            _add(out)
        except Exception:
            pass

    for probe in ("192.168.1.1", "10.0.0.1", "172.16.0.1", "8.8.8.8"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((probe, 80))
                _add(s.getsockname()[0])
        except OSError:
            pass

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            _add(info[4][0])
    except OSError:
        pass

    return found


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="forecast-log serve", description="本地看板服务（仅启动 HTTP 服务，OHLCV 刷新由前端页面按需发起）")
    parser.add_argument("port", nargs="?", type=int, default=DEFAULT_PORT, help=f"端口，默认 {DEFAULT_PORT}")
    parser.add_argument(
        "--host",
        default=os.environ.get("HOST", DEFAULT_HOST),
        help=f"监听地址，默认 {DEFAULT_HOST}（允许同局域网 IP 访问；仅本机可传 127.0.0.1）",
    )
    args = parser.parse_args(argv)

    try:
        server = QuietThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as exc:
        print(f"端口 {args.port} 起不来（{exc}）。多半是已经跑着一个了：", file=sys.stderr)
        print(f"  lsof -nP -iTCP:{args.port} -sTCP:LISTEN", file=sys.stderr)
        print(f"  kill $(lsof -tiTCP:{args.port} -sTCP:LISTEN)", file=sys.stderr)
        print(f"或者换端口：forecast-log serve {args.port + 1}", file=sys.stderr)
        raise SystemExit(1) from exc

    local_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    print(f"看板已启动（本机）： http://{local_host}:{args.port}/  （信号页 /spy · /qqq · /a-shares；VXN /vxn；政策仿真 /sim；评测 /agent）", flush=True)
    if args.host in ("0.0.0.0", "::", ""):
        lan_ips = _detect_lan_ips()
        if lan_ips:
            lan_urls = " · ".join(f"http://{ip}:{args.port}/" for ip in lan_ips)
            print(f"局域网同网段访问： {lan_urls}", flush=True)
    print("（Ctrl+C 停止）", flush=True)

    def _prewarm_core_caches() -> None:
        try:
            from forecast_log.artifacts_db import load_cross_market_json_bytes
            from forecast_log.news_feed import load_news_bundle

            for mkt in ("spy", "qqq", "ssec"):
                load_cross_market_json_bytes(ROOT, mkt)
            load_news_bundle(ROOT, market="qqq", limit=50, cached=True)
        except Exception:
            pass

    threading.Thread(target=_prewarm_core_caches, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
