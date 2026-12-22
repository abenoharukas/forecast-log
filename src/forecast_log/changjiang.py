"""A 股个股独立预测与历史回测入口：长江电力（600900.SS · 中国长江电力股份有限公司）。

委托 `forecast_log.stock_signals` 统一盘前（`< T` 已收盘日线 + `Open[T]` 入场 → `d3 Close[T+2]` / `d5 Close[T+4]`）
跨资产 + 宽基资金流 + T-1 量价 5 日涨跌预测与 8 色命中/猜错历史回测引擎。
"""

from __future__ import annotations

import importlib
from datetime import date
from pathlib import Path
from typing import Any

import forecast_log.stock_signals as _ss

TARGET_SYMBOL = "600900.SS"
SSE_CODE = "600900"
MAX_STALENESS_DAYS = 14
MIN_ACTIVE_FACTORS = 4
SINGLE_STOCK_MAX_WEIGHT = 0.25
TARGET_PORTFOLIO_VOL = 0.15

CHANGJIANG_CN_SYMBOLS: tuple[str, ...] = (
    "600900.SS",
    "600025.SS",
    "600886.SS",
    "510880.SS",
    "510300.SS",
    "159915.SZ",
    "000001.SS",
)
OPTIONAL_MACRO_SYMBOLS: tuple[str, ...] = ("^TNX", "CNY=X", "TLT", "SPY", "QQQ", "DX-Y.NYB", "HYG", "^VIX")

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


def ensure_changjiang_bars(
    root: Path,
    *,
    force_refresh: bool = False,
    timeout: float = 25.0,
) -> dict[str, Any]:
    return _fresh_ss().ensure_stock_bars(root, "changjiang", force_refresh=force_refresh, timeout=timeout)


def compute_changjiang_forecast(
    root: Path,
    *,
    auto_fetch: bool = True,
    force_refresh: bool = False,
    reference_date: date | None = None,
) -> dict[str, Any]:
    return _fresh_ss().compute_stock_forecast(
        root,
        "changjiang",
        auto_fetch=auto_fetch,
        force_refresh=force_refresh,
        reference_date=reference_date,
    )
