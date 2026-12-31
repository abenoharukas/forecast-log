"""Unified thread-safe single-flight caching & DB fingerprinting for index and stock endpoints.

Reused across:
- `champion.py` (`_get_live_map`)
- `sniper.py` (`get_sniper_live_map`)
- `highfreq.py` (`get_highfreq_live_map`, `get_highfreq_gate_masks`)
- `artifacts_db.py` (`load_cross_market`, `load_cross_market_json_bytes`)
- `stock_signals.py` (`compute_stock_forecast`, JSON response bytes)
- `server.py` (pre-encoded UTF-8 JSON response streaming)
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Callable, TypeVar

from forecast_log.db import connect, db_path

T = TypeVar("T")

_DISK_CACHE_DIR = Path(tempfile.gettempdir()) / "forecast_log_cache_v1"


def file_mtime_sig(path: Path | None) -> tuple[int, int]:
    """Return `(mtime_ns, size)` for a file, or `(0, 0)` if missing."""
    if path is None:
        return (0, 0)
    try:
        st = path.stat()
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (0, 0)


def bars_signals_fingerprint(
    root: Path,
    symbols: tuple[str, ...],
    markets: tuple[str, ...],
    *,
    closed_bars_only: bool = True,
    include_fetched_at: bool = False,
) -> tuple[Any, ...] | None:
    """Compute a fast, data-accurate SQLite fingerprint for `(bars, signals)`.

    When `closed_bars_only=True`, intraday (`is_closed = 0`) updates and wall-clock
    `fetched_at` refreshes NEVER cause false cache invalidations.
    """
    path = db_path(root)
    if not path.is_file():
        return None
    conn = connect(path)
    try:
        bar_sig: tuple[Any, ...] = ()
        if symbols:
            sym_ph = ", ".join("?" for _ in symbols)
            where_closed = "is_closed = 1 AND close > 0 AND " if closed_bars_only else ""
            if include_fetched_at:
                row = conn.execute(
                    f"""
                    SELECT COUNT(*), MAX(date),
                           ROUND(COALESCE(SUM(close), 0), 4),
                           ROUND(COALESCE(SUM(COALESCE(open, 0) + COALESCE(high, 0) + COALESCE(low, 0)), 0), 4),
                           ROUND(COALESCE(SUM(COALESCE(volume, 0)), 0), 2),
                           SUM(CASE WHEN COALESCE(is_closed, 1) = 0 THEN 1 ELSE 0 END),
                           MAX(COALESCE(fetched_at, ''))
                    FROM bars
                    WHERE {where_closed}symbol IN ({sym_ph})
                    """,
                    symbols,
                ).fetchone()
            else:
                row = conn.execute(
                    f"""
                    SELECT COUNT(*), MAX(date),
                           ROUND(COALESCE(SUM(close), 0), 4),
                           ROUND(COALESCE(SUM(COALESCE(open, 0) + COALESCE(high, 0) + COALESCE(low, 0)), 0), 4),
                           ROUND(COALESCE(SUM(COALESCE(volume, 0)), 0), 2),
                           SUM(CASE WHEN COALESCE(is_closed, 1) = 0 THEN 1 ELSE 0 END)
                    FROM bars
                    WHERE {where_closed}symbol IN ({sym_ph})
                    """,
                    symbols,
                ).fetchone()
            bar_sig = tuple(row) if row is not None else ()

        sig_sig: tuple[Any, ...] = ()
        if markets:
            mkt_ph = ", ".join("?" for _ in markets)
            if include_fetched_at:
                srow = conn.execute(
                    f"""
                    SELECT COUNT(*), MAX(date),
                           COALESCE(SUM(COALESCE(flag, 0) + COALESCE(sell_flag, 0) * 2), 0),
                           COALESCE(SUM(COALESCE(factors_packed, 0)), 0),
                           MAX(COALESCE(fetched_at, ''))
                    FROM signals
                    WHERE market IN ({mkt_ph})
                    """,
                    markets,
                ).fetchone()
            else:
                srow = conn.execute(
                    f"""
                    SELECT COUNT(*), MAX(date),
                           COALESCE(SUM(COALESCE(flag, 0) + COALESCE(sell_flag, 0) * 2), 0),
                           COALESCE(SUM(COALESCE(factors_packed, 0)), 0)
                    FROM signals
                    WHERE market IN ({mkt_ph})
                    """,
                    markets,
                ).fetchone()
            sig_sig = tuple(srow) if srow is not None else ()
    finally:
        conn.close()
    return (str(path.resolve()), bar_sig, sig_sig)


class SingleFlightCache:
    """Thread-safe per-key single-flight LRU memory cache with optional JSON disk backing."""

    def __init__(self, *, max_entries: int = 32, disk_namespace: str | None = None) -> None:
        self._max_entries = max(1, int(max_entries))
        self._disk_namespace = disk_namespace
        self._guard = threading.Lock()
        self._store: dict[str, tuple[Any, Any]] = {}
        self._locks: dict[str, threading.Lock] = {}

    def _lock_for(self, key: str) -> threading.Lock:
        with self._guard:
            lk = self._locks.get(key)
            if lk is None:
                lk = threading.Lock()
                self._locks[key] = lk
            return lk

    def _disk_path(self, key: str, fingerprint: Any) -> Path | None:
        if not self._disk_namespace:
            return None
        raw = json.dumps([self._disk_namespace, key, fingerprint], sort_keys=True, default=str).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()[:24]
        safe_ns = "".join(c if c.isalnum() or c in "-_" else "_" for c in self._disk_namespace)
        return _DISK_CACHE_DIR / f"{safe_ns}_{digest}.json"

    def _read_disk(self, key: str, fingerprint: Any) -> tuple[bool, Any]:
        p = self._disk_path(key, fingerprint)
        if p is None or not p.is_file():
            return False, None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return True, data
        except Exception:
            return False, None

    def _write_disk(self, key: str, fingerprint: Any, value: Any) -> None:
        p = self._disk_path(key, fingerprint)
        if p is None:
            return
        try:
            _DISK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, p)
        except Exception:
            pass

    def get_or_compute(self, key: str, fingerprint: Any, compute_fn: Callable[[], T]) -> T:
        with self._guard:
            hit = self._store.get(key)
            if hit is not None and hit[0] == fingerprint:
                return hit[1]

        lk = self._lock_for(key)
        with lk:
            with self._guard:
                hit = self._store.get(key)
                if hit is not None and hit[0] == fingerprint:
                    return hit[1]

            if self._disk_namespace:
                ok_disk, disk_val = self._read_disk(key, fingerprint)
                if ok_disk:
                    self._put(key, fingerprint, disk_val)
                    return disk_val

            val = compute_fn()
            self._put(key, fingerprint, val)
            if self._disk_namespace:
                self._write_disk(key, fingerprint, val)
            return val

    def _put(self, key: str, fingerprint: Any, value: Any) -> None:
        with self._guard:
            if key in self._store:
                self._store.pop(key, None)
            elif len(self._store) >= self._max_entries:
                self._store.pop(next(iter(self._store)), None)
            self._store[key] = (fingerprint, value)

    def clear(self) -> None:
        with self._guard:
            self._store.clear()


_JSON_BYTES_CACHE = SingleFlightCache(max_entries=64)


def encode_json_bytes(doc: dict[str, Any]) -> bytes:
    return json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def get_or_encode_json_bytes(cache_key: str, fingerprint: Any, doc_fn: Callable[[], dict[str, Any] | None]) -> bytes | None:
    """Return cached UTF-8 JSON bytes for `cache_key` when `fingerprint` matches."""
    if fingerprint is None:
        doc = doc_fn()
        return encode_json_bytes(doc) if doc is not None else None

    def _build() -> bytes | None:
        doc = doc_fn()
        return encode_json_bytes(doc) if doc is not None else None

    return _JSON_BYTES_CACHE.get_or_compute(cache_key, fingerprint, _build)
