"""Rebuild signals from local closed bars, without preview rows or pickle reuse."""
from pathlib import Path
import time
from typing import Any

from forecast_log.db import get_series
import forecast_log.stock_signals as ss

ROOT = Path(__file__).resolve().parents[1]


def closed_docs():
    t0 = time.time()
    all_syms = ss.all_required_stock_symbols()
    rows_cache: dict[str, list[dict[str, Any]]] = {}
    series_cache: dict[str, Any] = {}
    for sym in all_syms:
        ser = get_series(ROOT, sym)
        series_cache[sym] = ser
        rows_cache[sym] = ss._closed_rows_from_series(ser)
    cal = ss._load_calendar_strings(ROOT)

    docs: dict[str, dict[str, Any]] = {}
    for slug, cfg in ss.STOCK_REGISTRY.items():
        syms = ss.required_symbols_for_stock(slug)
        rows_by_sym = {s: rows_cache.get(s, []) for s in syms}
        target_sym = cfg["symbol"]
        target_ser = series_cache.get(target_sym)
        closed_t = rows_by_sym.get(target_sym) or []
        last_iso = closed_t[-1]["date"] if closed_t else None
        if not last_iso:
            raise ValueError(f"No closed bars for {slug}")
        doc = ss.compute_stock_signals_from_rows(
            slug,
            rows_by_sym,
            calendar=cal,
            intraday_preview=None,
            fetched_at=target_ser.fetched_at if target_ser else None,
            reference_date_iso=last_iso,
            refresh_meta={"fetched": False, "updated": {}, "errors": {}},
        )
        docs[slug] = doc

    print(f"Computed {len(docs)} closed series in {time.time() - t0:.2f}s")
    return docs
