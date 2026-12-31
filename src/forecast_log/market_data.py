"""Unified market data infrastructure shared across ALL indices, ETFs, and stocks.

Indices (`spy`, `qqq`, `ssec`, `ndx`) and individual stocks (`minimax`, `changjiang`,
and all A-share stocks) differ ONLY in their strategy logic — never in how bars are
fetched, deduplicated, loaded from SQLite, cached, or served over HTTP.

This module is the single source of truth for:
1. `refresh_symbols`: concurrent incremental bar fetching with per-symbol single-flight
   locks, short-window burst deduplication, and non-force error cooldown.
2. `load_closed_bars_map` & `load_signals_map`: cached SQLite loaders for closed OHLCV
   bars and signal rows, keyed by actual data signatures (zero `fetched_at` noise).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable

from forecast_log.bars import save_series
from forecast_log.db import connect, db_path, get_series, get_series_tail_batch, symbol_needs_refresh

# ---------------------------------------------------------------------------
# Per-symbol single-flight fetch coordination & burst deduplication
# ---------------------------------------------------------------------------

_SYM_LOCKS_GUARD = threading.Lock()
_SYM_LOCKS: dict[str, threading.Lock] = {}
_SYM_LAST_OK: dict[tuple[str, str], tuple[float, str, bool]] = {}
_SYM_LAST_ERR: dict[tuple[str, str], tuple[float, str]] = {}


def _symbol_lock(db_key: str, symbol: str) -> threading.Lock:
    k = f"{db_key}|{symbol}"
    with _SYM_LOCKS_GUARD:
        lk = _SYM_LOCKS.get(k)
        if lk is None:
            lk = threading.Lock()
            _SYM_LOCKS[k] = lk
        return lk


def symbol_in_error_cooldown(
    root: Path,
    symbol: str,
    cooldown_sec: float = 180.0,
) -> bool:
    """Return True if a non-force fetch for `symbol` failed within `cooldown_sec`."""
    if cooldown_sec <= 0:
        return False
    db_key = str(db_path(root).resolve())
    last_err = _SYM_LAST_ERR.get((db_key, symbol))
    return last_err is not None and (time.monotonic() - last_err[0]) < cooldown_sec


def _provider_for_symbol(root: Path, symbol: str) -> str:
    from forecast_log import fuyao

    if symbol == fuyao.EASTMONEY_RZRQ_SYMBOL:
        return "eastmoney"
    if fuyao.is_fuyao_symbol(symbol) and fuyao.has_api_key(root):
        return "fuyao"
    return "yahoo"


def refresh_symbols(
    root: Path,
    symbols: tuple[str, ...] | list[str],
    *,
    force: bool = False,
    smart_force: bool = False,
    check_stale: bool = False,
    missing_only: bool = False,
    closed_only_symbols: set[str] | frozenset[str] = frozenset(),
    start_map: dict[str, date] | None = None,
    default_start: date | None = None,
    timeout: float = 25.0,
    max_workers: int = 8,
    force_dedup_sec: float = 12.0,
    error_cooldown_sec: float = 180.0,
    now: datetime | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Unified incremental bar refresh for ANY set of symbols (index, ETF, macro, or stock).

    Guarantees:
    - Per-symbol single-flight locking: concurrent callers requesting the same shared
      symbol (e.g. `000001.SS`, `510300.SS`, `SOXX`, `QQQ`) never hit upstream twice.
    - Burst deduplication (`force_dedup_sec`): when a multi-stock scan refreshes 25
      stocks with `force=True`, shared symbols are fetched once instead of 25 times.
    - Smart market-hours force (`smart_force=True`): manual refresh bypasses intraday
      cooldowns for open/unclosed/missing markets, while skipping symbols that are
      already closed outside trading hours so closed US/A-share bars are reused from DB.
    - Error cooldown (`error_cooldown_sec` when `force=False`): prevents a single
      lagging upstream symbol from stalling repeated auto-checks.
    """
    from forecast_log.fuyao import fetch_market_incremental

    uniq_syms = tuple(dict.fromkeys(symbols))
    if not uniq_syms:
        return {
            "fetched": False,
            "updated": {},
            "symbol_closed": {},
            "errors": {},
            "skipped": [],
            "skipped_closed": [],
        }

    dbp = db_path(root)
    db_key = str(dbp.resolve())
    prov_map = {s: _provider_for_symbol(root, s) for s in uniq_syms}

    # Determine candidate symbols before spawning threads
    candidates: list[str] = []
    skipped_closed: list[str] = []
    if force and not smart_force:
        candidates = list(uniq_syms)
    elif smart_force:
        tails = get_series_tail_batch(root, uniq_syms)
        for sym in uniq_syms:
            existing = tails.get(sym)
            if symbol_needs_refresh(
                sym,
                existing,
                now=now,
                intraday_cooldown_sec=0,
                missing_bar_cooldown_sec=0,
                closed_only=(sym in closed_only_symbols),
            ):
                candidates.append(sym)
            else:
                skipped_closed.append(sym)
    elif check_stale:
        tails = get_series_tail_batch(root, uniq_syms)
        for sym in uniq_syms:
            existing = tails.get(sym)
            if symbol_needs_refresh(
                sym,
                existing,
                now=now,
                closed_only=(sym in closed_only_symbols),
            ):
                candidates.append(sym)
            else:
                skipped_closed.append(sym)
    elif missing_only:
        present: set[str] = set()
        if dbp.is_file():
            conn = connect(dbp)
            try:
                ph = ",".join("?" for _ in uniq_syms)
                present = {
                    str(r[0])
                    for r in conn.execute(
                        f"SELECT DISTINCT symbol FROM bars WHERE symbol IN ({ph})",
                        uniq_syms,
                    ).fetchall()
                }
            finally:
                conn.close()
        candidates = [s for s in uniq_syms if s not in present]
        skipped_closed = [s for s in uniq_syms if s in present]
    else:
        candidates = list(uniq_syms)

    def _group_by_source(sym_list: list[str]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {"fuyao": [], "yahoo": [], "eastmoney": []}
        for s in sym_list:
            out.setdefault(prov_map.get(s, "yahoo"), []).append(s)
        return out

    fetch_by_source = _group_by_source(candidates)
    skip_by_source = _group_by_source(skipped_closed)
    if on_event is not None:
        on_event(
            {
                "type": "plan",
                "total": len(uniq_syms),
                "fetch_total": len(candidates),
                "skipped_closed_total": len(skipped_closed),
                "fetch_by_source": fetch_by_source,
                "skipped_by_source": skip_by_source,
            }
        )

    if not candidates:
        return {
            "fetched": False,
            "updated": {},
            "symbol_closed": {},
            "errors": {},
            "skipped": [],
            "skipped_closed": skipped_closed,
        }

    updated: dict[str, str] = {}
    symbol_closed: dict[str, bool] = {}
    errors: dict[str, str] = {}
    skipped: list[str] = []
    prog_lock = threading.Lock()
    done_total = 0
    done_by_source: dict[str, int] = {"fuyao": 0, "yahoo": 0, "eastmoney": 0}
    t_batch_start = time.perf_counter()

    def _pull_one(sym: str) -> tuple[str, str, str | None, bool | None]:
        nonlocal done_total
        t_sym = time.perf_counter()
        lk = _symbol_lock(db_key, sym)
        res_tuple: tuple[str, str, str | None, bool | None]
        with lk:
            now_mono = time.monotonic()
            state_key = (db_key, sym)

            # Burst dedup: if another thread JUST fetched this symbol seconds ago, reuse it.
            if force_dedup_sec > 0:
                last_ok = _SYM_LAST_OK.get(state_key)
                if last_ok is not None and (now_mono - last_ok[0]) < force_dedup_sec:
                    res_tuple = (sym, "dedup", last_ok[1], last_ok[2])
                    lk_done = True
                else:
                    lk_done = False
            else:
                lk_done = False

            # Non-force error cooldown: avoid hammering a currently failing upstream.
            if not lk_done and not force and not smart_force and error_cooldown_sec > 0:
                last_err = _SYM_LAST_ERR.get(state_key)
                if last_err is not None and (now_mono - last_err[0]) < error_cooldown_sec:
                    res_tuple = (sym, "cooldown", last_err[1], None)
                    lk_done = True

            if not lk_done:
                existing = None if missing_only else get_series(root, sym)
                # Double-check staleness inside lock (a peer thread may have just refreshed it!)
                if (check_stale or smart_force) and not force:
                    if not symbol_needs_refresh(
                        sym,
                        existing,
                        now=now,
                        intraday_cooldown_sec=0 if smart_force else 300,
                        missing_bar_cooldown_sec=0 if smart_force else 900,
                        closed_only=(sym in closed_only_symbols),
                    ):
                        if existing and existing.bars:
                            lb = existing.bars[-1]
                            res_tuple = (sym, "dedup", lb.date.isoformat(), bool(lb.is_closed))
                        else:
                            res_tuple = (sym, "dedup", None, None)
                        lk_done = True

            if not lk_done:
                start = (start_map.get(sym) if start_map else None) or default_start
                try:
                    ser = fetch_market_incremental(
                        sym,
                        existing,
                        root=root,
                        timeout=timeout,
                        start=start,
                    )
                    save_series(root, ser)
                    lb = ser.bars[-1]
                    d_iso = lb.date.isoformat()
                    is_cl = bool(lb.is_closed)
                    _SYM_LAST_OK[state_key] = (time.monotonic(), d_iso, is_cl)
                    _SYM_LAST_ERR.pop(state_key, None)
                    res_tuple = (sym, "ok", d_iso, is_cl)
                except Exception as exc:
                    err_s = str(exc)
                    _SYM_LAST_ERR[state_key] = (time.monotonic(), err_s)
                    res_tuple = (sym, "err", err_s, None)

        if on_event is not None:
            src = prov_map.get(sym, "yahoo")
            with prog_lock:
                done_total += 1
                done_by_source[src] = done_by_source.get(src, 0) + 1
                evt = {
                    "type": "symbol_done",
                    "symbol": sym,
                    "source": src,
                    "status": res_tuple[1],
                    "done": done_total,
                    "total": len(candidates),
                    "source_done": done_by_source[src],
                    "source_total": len(fetch_by_source.get(src, [])),
                    "symbol_ms": round((time.perf_counter() - t_sym) * 1000.0, 1),
                    "elapsed_ms": round((time.perf_counter() - t_batch_start) * 1000.0, 1),
                }
            on_event(evt)
        return res_tuple

    workers = min(max_workers, max(1, len(candidates)))
    if workers == 1:
        results = [_pull_one(candidates[0])]
    else:
        results = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_pull_one, s): s for s in candidates}
            for fut in as_completed(futs):
                results.append(fut.result())

    fetched_any = False
    for sym, status, val, is_cl in results:
        if status == "ok" and val is not None:
            fetched_any = True
            updated[sym] = val
            symbol_closed[sym] = bool(is_cl)
        elif status == "dedup":
            skipped.append(sym)
            if val is not None:
                updated[sym] = val
                symbol_closed[sym] = bool(is_cl)
        elif status == "cooldown":
            skipped.append(sym)
            if val:
                errors[sym] = val
        else:
            errors[sym] = val or "unknown error"

    return {
        "fetched": fetched_any,
        "updated": updated,
        "symbol_closed": symbol_closed,
        "errors": errors,
        "skipped": skipped,
        "skipped_closed": skipped_closed,
    }


# ---------------------------------------------------------------------------
# Unified cached closed-bar & signal loaders (shared by champion/sniper/highfreq)
# ---------------------------------------------------------------------------

_CLOSED_BARS_LOCK = threading.Lock()
_CLOSED_BARS_CACHE: dict[tuple[str, str], tuple[tuple[Any, ...], dict[str, list[Any]]]] = {}

_SIGNALS_MAP_LOCK = threading.Lock()
_SIGNALS_MAP_CACHE: dict[tuple[str, str], tuple[tuple[Any, ...], dict[str, tuple[int, int, int]]]] = {}


def _norm_ssec_vol(vol: float | int | None) -> float:
    if vol is None:
        return math.nan
    v = float(vol)
    if not math.isfinite(v) or v <= 0:
        return math.nan
    return v / 10000.0 if v > 50_000_000.0 else v


def load_closed_bars_map(
    root: Path,
    symbols: tuple[str, ...] | list[str],
    *,
    normalize_ssec_volume: bool = False,
) -> dict[str, dict[str, list[Any]]]:
    """Load closed OHLCV arrays (`is_closed = 1 AND close > 0`) for `symbols` with per-symbol cache.

    Returns `{sym: {"dates": [...], "o": [...], "h": [...], "l": [...], "c": [...], "v": [...]}}`.
    Cache key uses strictly closed-bar value signatures (NEVER `fetched_at` or `is_closed = 0`).
    """
    uniq_syms = tuple(dict.fromkeys(symbols))
    if not uniq_syms:
        return {}
    dbp = db_path(root)
    if not dbp.is_file():
        return {}

    db_key = str(dbp.resolve())
    norm_tag = "norm" if normalize_ssec_volume else "raw"
    conn = connect(dbp)
    try:
        ph = ",".join("?" for _ in uniq_syms)
        meta_rows = conn.execute(
            f"""
            SELECT symbol, COUNT(*), MAX(date),
                   ROUND(COALESCE(SUM(close), 0), 4),
                   ROUND(COALESCE(SUM(COALESCE(volume, 0)), 0), 2)
            FROM bars
            WHERE is_closed = 1 AND close > 0 AND symbol IN ({ph})
            GROUP BY symbol
            """,
            uniq_syms,
        ).fetchall()
        sigs: dict[str, tuple[Any, ...]] = {
            str(r[0]): (int(r[1]), str(r[2] or ""), float(r[3] or 0.0), float(r[4] or 0.0))
            for r in meta_rows
        }

        out: dict[str, dict[str, list[Any]]] = {}
        to_load: list[str] = []

        with _CLOSED_BARS_LOCK:
            for sym in uniq_syms:
                sig = sigs.get(sym)
                if sig is None:
                    continue
                hit = _CLOSED_BARS_CACHE.get((db_key, f"{norm_tag}:{sym}"))
                if hit is not None and hit[0] == sig:
                    out[sym] = hit[1]
                else:
                    to_load.append(sym)

        if to_load:
            p2 = ",".join("?" for _ in to_load)
            cur = conn.execute(
                f"""
                SELECT symbol, date, open, high, low, close, volume
                FROM bars
                WHERE is_closed = 1 AND close > 0 AND symbol IN ({p2})
                ORDER BY symbol, date
                """,
                to_load,
            )
            loaded: dict[str, dict[str, list[Any]]] = {}
            for sym, d_s, o_v, h_v, l_v, c_v, v_v in cur:
                s_key = str(sym)
                d_str = str(d_s)
                b = loaded.setdefault(s_key, {"dates": [], "o": [], "h": [], "l": [], "c": [], "v": []})
                o_f = float(o_v) if o_v is not None else math.nan
                h_f = float(h_v) if h_v is not None else math.nan
                l_f = float(l_v) if l_v is not None else math.nan
                c_f = float(c_v)
                if normalize_ssec_volume and s_key == "000001.SS":
                    v_f = _norm_ssec_vol(v_v)
                else:
                    v_f = float(v_v) if (v_v is not None and float(v_v) > 0) else math.nan
                if b["dates"] and b["dates"][-1] == d_str:
                    b["o"][-1] = o_f
                    b["h"][-1] = h_f
                    b["l"][-1] = l_f
                    b["c"][-1] = c_f
                    b["v"][-1] = v_f
                else:
                    b["dates"].append(d_str)
                    b["o"].append(o_f)
                    b["h"].append(h_f)
                    b["l"].append(l_f)
                    b["c"].append(c_f)
                    b["v"].append(v_f)

            with _CLOSED_BARS_LOCK:
                if len(_CLOSED_BARS_CACHE) > 256:
                    _CLOSED_BARS_CACHE.clear()
                for sym in to_load:
                    b = loaded.get(sym)
                    if b is not None and sym in sigs:
                        _CLOSED_BARS_CACHE[(db_key, f"{norm_tag}:{sym}")] = (sigs[sym], b)
                        out[sym] = b
    finally:
        conn.close()
    return out


def load_signals_map(
    root: Path,
    markets: tuple[str, ...] | list[str],
) -> dict[str, dict[str, tuple[int, int, int]]]:
    """Load `{market: {date: (flag, sell_flag, factors_packed)}}` with per-market cache."""
    uniq_mkts = tuple(dict.fromkeys(markets))
    if not uniq_mkts:
        return {}
    dbp = db_path(root)
    if not dbp.is_file():
        return {}

    db_key = str(dbp.resolve())
    conn = connect(dbp)
    try:
        ph = ",".join("?" for _ in uniq_mkts)
        meta_rows = conn.execute(
            f"""
            SELECT market, COUNT(*), MAX(date),
                   COALESCE(SUM(COALESCE(flag, 0) + COALESCE(sell_flag, 0) * 2), 0),
                   COALESCE(SUM(COALESCE(factors_packed, 0)), 0)
            FROM signals
            WHERE market IN ({ph})
            GROUP BY market
            """,
            uniq_mkts,
        ).fetchall()
        sigs: dict[str, tuple[Any, ...]] = {
            str(r[0]): (int(r[1]), str(r[2] or ""), int(r[3] or 0), int(r[4] or 0))
            for r in meta_rows
        }

        out: dict[str, dict[str, tuple[int, int, int]]] = {}
        to_load: list[str] = []

        with _SIGNALS_MAP_LOCK:
            for mkt in uniq_mkts:
                sig = sigs.get(mkt)
                if sig is None:
                    continue
                hit = _SIGNALS_MAP_CACHE.get((db_key, mkt))
                if hit is not None and hit[0] == sig:
                    out[mkt] = hit[1]
                else:
                    to_load.append(mkt)

        if to_load:
            p2 = ",".join("?" for _ in to_load)
            cur = conn.execute(
                f"""
                SELECT market, date, flag, sell_flag, factors_packed
                FROM signals
                WHERE market IN ({p2})
                ORDER BY market, date
                """,
                to_load,
            )
            loaded: dict[str, dict[str, tuple[int, int, int]]] = {}
            for mkt, d_s, fl, sfl, fp in cur:
                loaded.setdefault(str(mkt), {})[str(d_s)] = (
                    int(fl or 0),
                    int(sfl or 0),
                    int(fp or 0),
                )

            with _SIGNALS_MAP_LOCK:
                if len(_SIGNALS_MAP_CACHE) > 64:
                    _SIGNALS_MAP_CACHE.clear()
                for mkt in to_load:
                    m_map = loaded.get(mkt, {})
                    if mkt in sigs:
                        _SIGNALS_MAP_CACHE[(db_key, mkt)] = (sigs[mkt], m_map)
                        out[mkt] = m_map
    finally:
        conn.close()
    return out
