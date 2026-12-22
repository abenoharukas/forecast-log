"""A 股核心个股 5 日涨跌盘前预测与历史回测入口（香农芯创、海光信息、长鑫科技、中国巨石）。

委托 `forecast_log.stock_signals` 统一盘前（`< T` 已收盘日线 + `Open[T]` 入场 → `d3 Close[T+2]` / `d5 Close[T+4]`）
跨资产 + 宽基资金流 + T-1 量价 5 日涨跌预测与 8 色命中/猜错历史回测引擎。
"""

from __future__ import annotations

import importlib
from datetime import date
from pathlib import Path
from typing import Any

import forecast_log.stock_signals as _ss

MAX_STALENESS_DAYS = 14
MIN_ACTIVE_FACTORS = 4

STOCK_CONFIGS: dict[str, dict[str, Any]] = {
    k: {
        **v,
        "cn_symbols": v["local_symbols"],
    }
    for k, v in _ss.STOCK_REGISTRY.items()
    if k in ("xiangnong", "haiguang", "changxin", "jushi")
}

SLUG_ALIASES: dict[str, str] = {
    "xiangnong": "xiangnong",
    "shannon": "xiangnong",
    "300475": "xiangnong",
    "300475.sz": "xiangnong",
    "haiguang": "haiguang",
    "hygon": "haiguang",
    "688041": "haiguang",
    "688041.ss": "haiguang",
    "688041.sh": "haiguang",
    "changxin": "changxin",
    "cxmt": "changxin",
    "688825": "changxin",
    "688825.ss": "changxin",
    "688825.sh": "changxin",
    "jushi": "jushi",
    "600176": "jushi",
    "600176.ss": "jushi",
    "600176.sh": "jushi",
}

_SS_MTIME: float = 0.0


def _fresh_ss():
    global _SS_MTIME, _ss
    p = Path(_ss.__file__).resolve()
    mt = p.stat().st_mtime if p.is_file() else 0.0
    if _SS_MTIME == 0.0:
        _SS_MTIME = mt
    elif mt > _SS_MTIME:
        _ss = importlib.reload(_ss)
        _SS_MTIME = mt
    return _ss


def resolve_stock_slug(key: str) -> str | None:
    return SLUG_ALIASES.get(key.strip().lower())


def all_ashare_stock_symbols() -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for slug in ("xiangnong", "haiguang", "changxin", "jushi"):
        for s in _fresh_ss().required_symbols_for_stock(slug):
            seen[s] = None
    return tuple(seen.keys())


def _lockup_veto_at(day: date, cfg: dict[str, Any]) -> bool:
    act, _ = _fresh_ss()._lockup_active_at(day.toordinal(), cfg.get("lockups") or ())
    return act


def ensure_ashare_stock_bars(
    root: Path,
    slug: str,
    *,
    force_refresh: bool = False,
    timeout: float = 25.0,
) -> dict[str, Any]:
    return _fresh_ss().ensure_stock_bars(root, slug, force_refresh=force_refresh, timeout=timeout)


def compute_ashare_stock_forecast(
    root: Path,
    slug_or_code: str,
    *,
    auto_fetch: bool = True,
    force_refresh: bool = False,
    reference_date: date | None = None,
) -> dict[str, Any]:
    slug = resolve_stock_slug(slug_or_code)
    if slug is None:
        raise ValueError(f"Unsupported A-share stock slug: {slug_or_code}")
    return _fresh_ss().compute_stock_forecast(
        root,
        slug,
        auto_fetch=auto_fetch,
        force_refresh=force_refresh,
        reference_date=reference_date,
    )
