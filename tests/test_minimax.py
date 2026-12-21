from __future__ import annotations

import json
import math
import shutil
import subprocess
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from forecast_log.bars import Bar, Series, is_session_closed, save_series
from forecast_log.db import get_series, timezone_for_symbol
from forecast_log.minimax import (
    MAX_STALENESS_DAYS,
    MINIMAX_HK_SYMBOLS,
    OPTIONAL_US_SYMBOLS,
    SINGLE_STOCK_MAX_WEIGHT,
    compute_minimax_forecast,
)

ROOT = Path(__file__).resolve().parents[1]
HK_TZ = ZoneInfo("Asia/Hong_Kong")


def _make_hk_series(
    symbol: str,
    days: list[date],
    closes: list[float],
    *,
    unclosed_tail: tuple[date, float] | None = None,
) -> Series:
    bars = [
        Bar(
            date=d,
            open=round(c * 0.985, 4),
            high=round(c * 1.045, 4),
            low=round(c * 0.955, 4),
            close=round(c, 4),
            volume=15_000_000 + (i % 9) * 2_000_000,
            is_closed=True,
        )
        for i, (d, c) in enumerate(zip(days, closes))
    ]
    if unclosed_tail is not None:
        ud, uc = unclosed_tail
        bars.append(
            Bar(
                date=ud,
                open=round(uc * 0.99, 4),
                high=round(uc * 1.02, 4),
                low=round(uc * 0.98, 4),
                close=round(uc, 4),
                volume=5_000_000,
                is_closed=False,
            )
        )
    return Series(
        symbol=symbol,
        timezone="Asia/Hong_Kong",
        fetched_at="2026-12-21T16:30:00+08:00",
        bars=tuple(bars),
    )


def test_hong_kong_session_close_boundary():
    assert timezone_for_symbol("0100.HK") == "Asia/Hong_Kong"
    assert timezone_for_symbol("^HSI") == "Asia/Hong_Kong"
    d = date(2026, 12, 21)
    before_cas = datetime(2026, 12, 21, 16, 8, tzinfo=HK_TZ)
    after_cas = datetime(2026, 12, 21, 16, 16, tzinfo=HK_TZ)
    assert is_session_closed(d, "Asia/Hong_Kong", before_cas) is False
    assert is_session_closed(d, "Asia/Hong_Kong", after_cas) is True
    assert is_session_closed(date(2026, 12, 18), "Asia/Hong_Kong", before_cas) is True


def test_minimax_renormalization_blind_fail_closed_and_cones(tmp_path: Path):
    start = date(2026, 3, 2)
    days: list[date] = []
    cur = start
    while len(days) < 120:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)

    mm_c = [180.0 * math.exp(0.18 * math.sin(i / 5.5) - 0.001 * i) for i in range(len(days))]
    zp_c = [320.0 * math.exp(0.15 * math.sin(i / 5.5 + 0.35)) for i in range(len(days))]
    hst_c = [4.5 * math.exp(0.06 * math.cos(i / 7.0)) for i in range(len(days))]
    hsi_c = [21000.0 * math.exp(0.04 * math.cos(i / 8.0)) for i in range(len(days))]
    ndq_c = [52.0 * math.exp(0.05 * math.sin(i / 6.5)) for i in range(len(days))]

    unclosed_day = days[-1] + timedelta(days=1)
    save_series(tmp_path, _make_hk_series("0100.HK", days, mm_c, unclosed_tail=(unclosed_day, mm_c[-1] * 1.03)))
    save_series(tmp_path, _make_hk_series("2513.HK", days, zp_c))
    save_series(tmp_path, _make_hk_series("3033.HK", days, hst_c))
    save_series(tmp_path, _make_hk_series("^HSI", days, hsi_c))
    save_series(tmp_path, _make_hk_series("3086.HK", days, ndq_c))

    doc = compute_minimax_forecast(tmp_path, auto_fetch=False, reference_date=days[-1])
    assert doc["ok"] is True
    assert doc["latest"]["date"] == days[-1].isoformat()
    assert doc["intraday_preview"] is not None
    assert doc["intraday_preview"]["date"] == unclosed_day.isoformat()
    assert doc["governance"]["active_factor_count"] == 5
    assert doc["governance"]["blind"] is False
    assert doc["risk_wall"]["recommended_max_position_pct"] <= SINGLE_STOCK_MAX_WEIGHT * 100.0 + 1e-6

    for key in ("d1", "d5", "d15"):
        hkd = doc["cones"][key]["hkd"]
        assert hkd["p10"] < hkd["p25"] < hkd["p50"] < hkd["p75"] < hkd["p90"]

    # 1. Make 2513.HK stale by > 14 calendar days: should degrade to 4/5 and renormalize (not blind)
    deg_root = tmp_path / "degraded"
    cutoff_idx = next(i for i, d in enumerate(days) if (days[-1] - d).days <= MAX_STALENESS_DAYS) - 2
    save_series(deg_root, _make_hk_series("0100.HK", days, mm_c))
    save_series(deg_root, _make_hk_series("2513.HK", days[:cutoff_idx], zp_c[:cutoff_idx]))
    save_series(deg_root, _make_hk_series("3033.HK", days, hst_c))
    save_series(deg_root, _make_hk_series("^HSI", days, hsi_c))
    save_series(deg_root, _make_hk_series("3086.HK", days, ndq_c))
    doc_deg = compute_minimax_forecast(deg_root, auto_fetch=False, reference_date=days[-1])
    assert doc_deg["governance"]["active_factor_count"] == 4
    assert doc_deg["governance"]["degraded_factors"] == ["peer_leadership"]
    assert doc_deg["governance"]["blind"] is False
    assert doc_deg["latest"]["composite"] is not None

    # 2. Stale target series (> 14d behind reference_date) MUST fail closed (BLIND)
    stale_ref = days[-1] + timedelta(days=MAX_STALENESS_DAYS + 3)
    doc_blind = compute_minimax_forecast(deg_root, auto_fetch=False, reference_date=stale_ref)
    assert doc_blind["governance"]["blind"] is True
    assert doc_blind["latest"]["buy_flag"] == 0
    assert doc_blind["latest"]["sell_flag"] == 0
    assert doc_blind["latest"]["prob_up_5d"] is None
    assert doc_blind["risk_wall"]["recommended_max_position_pct"] == 0.0


def test_minimax_hidden_from_main_ui_and_node_worker_parity():
    for main_page in ("web/points.html", "web/index.html", "web/sim.html", "web/agent.html"):
        text = (ROOT / main_page).read_text(encoding="utf-8")
        assert "/minimax" not in text, f"{main_page} must not expose /minimax on main UI"
        assert "0100.HK" not in text, f"{main_page} must not expose 0100.HK on main UI"

    assert (ROOT / "web" / "minimax.html").is_file()

    if not (ROOT / "data" / "forecast.db").is_file():
        return

    py_doc = compute_minimax_forecast(ROOT, auto_fetch=False)

    node_bin = (
        shutil.which("node")
        or ("/opt/homebrew/bin/node" if Path("/opt/homebrew/bin/node").is_file() else None)
        or ("/usr/local/bin/node" if Path("/usr/local/bin/node").is_file() else None)
    )
    if node_bin is None:
        return

    node_script = """
import { DatabaseSync } from "node:sqlite";
import { MINIMAX_HK_SYMBOLS, OPTIONAL_US_SYMBOLS, computeMinimaxFromRows } from "./deploy/minimax.mjs";

function rnd(value, digits) {
  if (value === null || value === undefined) return null;
  const x = Number(value);
  if (!Number.isFinite(x)) return null;
  const negative = x < 0;
  const abs = Math.abs(x);
  const text = abs.toFixed(digits + 25);
  const dot = text.indexOf(".");
  const integerPart = text.slice(0, dot);
  const fraction = text.slice(dot + 1);
  const head = fraction.slice(0, digits);
  const rest = fraction.slice(digits);
  let scaled = BigInt(integerPart + head);
  const first = rest[0] || "0";
  const tail = rest.slice(1);
  let roundUp = false;
  if (first > "5") roundUp = true;
  else if (first === "5") {
    if (tail.replace(/0+$/, "") !== "") roundUp = true;
    else roundUp = scaled % 2n === 1n;
  }
  if (roundUp) scaled += 1n;
  const out = Number(scaled) / 10 ** digits;
  return negative ? -out : out;
}

const db = new DatabaseSync("data/forecast.db", { readOnly: true });
const syms = [...MINIMAX_HK_SYMBOLS, ...OPTIONAL_US_SYMBOLS];
const rows = db.prepare(
  `SELECT symbol, date, open, high, low, close, volume, is_closed, fetched_at
   FROM bars WHERE symbol IN (${syms.map(() => "?").join(",")}) ORDER BY symbol ASC, date ASC`
).all(...syms);
const bySym = new Map();
for (const r of rows) {
  if (!bySym.has(r.symbol)) bySym.set(r.symbol, []);
  bySym.get(r.symbol).push(r);
}
const doc = computeMinimaxFromRows(bySym, { rnd });
console.log(JSON.stringify(doc));
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", node_script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    js_doc = json.loads(proc.stdout)

    assert js_doc["latest"] == py_doc["latest"]
    assert js_doc["gates"] == py_doc["gates"]
    assert js_doc["risk_wall"] == py_doc["risk_wall"]
    assert js_doc["backtest"] == py_doc["backtest"]
    assert js_doc["cones"] == py_doc["cones"]
    assert js_doc["factors"] == py_doc["factors"]
    assert js_doc["series"]["buy_flag"] == py_doc["series"]["buy_flag"]
    assert js_doc["series"]["sell_flag"] == py_doc["series"]["sell_flag"]
    assert js_doc["series"]["composite"] == py_doc["series"]["composite"]
    assert js_doc["series"]["prob_up_5d"] == py_doc["series"]["prob_up_5d"]


def test_minimax_strict_point_in_time_no_lookahead(tmp_path: Path):
    """严格反前视测试：物理截断未来 K 线、篡改未来暴涨暴跌 10 倍、或注入同日夜间美股收盘，均不得改变 T 日预测分毫。"""
    days: list[date] = []
    cur = date(2026, 2, 2)
    while len(days) < 130:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)

    base_paths = {
        "0100.HK": [190.0 * math.exp(0.20 * math.sin(i / 5.0) + 0.001 * i) for i in range(len(days))],
        "2513.HK": [310.0 * math.exp(0.16 * math.sin(i / 5.2 + 0.4)) for i in range(len(days))],
        "3033.HK": [4.8 * math.exp(0.07 * math.cos(i / 6.5)) for i in range(len(days))],
        "^HSI": [21500.0 * math.exp(0.05 * math.cos(i / 7.5)) for i in range(len(days))],
        "3086.HK": [54.0 * math.exp(0.06 * math.sin(i / 6.0)) for i in range(len(days))],
        "QQQ": [520.0 * math.exp(0.05 * math.sin(i / 6.2)) for i in range(len(days))],
        "^VXN": [22.0 + 6.0 * math.sin(i / 4.3) for i in range(len(days))],
        "^TNX": [4.2 + 0.35 * math.cos(i / 9.0) for i in range(len(days))],
    }

    cut_idx = 85
    cutoff = days[cut_idx]

    # 1. 严格站在 `cutoff` 港股 16:15 HKT 收盘时刻：港股仅 `<= cutoff`，美股仅 `< cutoff`
    pit_root = tmp_path / "pit"
    for sym, arr in base_paths.items():
        if sym in OPTIONAL_US_SYMBOLS:
            ser = Series(
                symbol=sym,
                timezone="America/New_York",
                fetched_at="2026-12-21T09:00:00+08:00",
                bars=tuple(
                    Bar(date=d, open=c, high=c * 1.02, low=c * 0.98, close=c, volume=1_000_000, is_closed=True)
                    for d, c in zip(days[:cut_idx], arr[:cut_idx])
                ),
            )
        else:
            ser = _make_hk_series(sym, days[: cut_idx + 1], arr[: cut_idx + 1])
        save_series(pit_root, ser)
    pit_doc = compute_minimax_forecast(pit_root, auto_fetch=False, reference_date=cutoff)

    # 2. 注入同日 `cutoff` 当晚（次日凌晨才收盘）的美股暴跌数据 + `cutoff` 之后未来港股暴涨 9 倍数据
    shock_root = tmp_path / "future_shock"
    for sym, arr in base_paths.items():
        shocked = [
            (c * 9.0 if i > cut_idx else (c * 0.25 if (sym in OPTIONAL_US_SYMBOLS and i == cut_idx) else c))
            for i, c in enumerate(arr)
        ]
        if sym in OPTIONAL_US_SYMBOLS:
            ser = Series(
                symbol=sym,
                timezone="America/New_York",
                fetched_at="2026-12-21T09:00:00+08:00",
                bars=tuple(
                    Bar(date=d, open=c, high=c * 1.02, low=c * 0.98, close=c, volume=1_000_000, is_closed=True)
                    for d, c in zip(days, shocked)
                ),
            )
        else:
            ser = _make_hk_series(sym, days, shocked)
        save_series(shock_root, ser)

    full_shock_doc = compute_minimax_forecast(shock_root, auto_fetch=False, reference_date=days[-1])
    assert full_shock_doc["series"]["composite"][cut_idx] == pit_doc["latest"]["composite"]
    assert full_shock_doc["series"]["prob_up_5d"][cut_idx] == pit_doc["latest"]["prob_up_5d"]
    assert full_shock_doc["series"]["buy_flag"][cut_idx] == pit_doc["latest"]["buy_flag"]
    assert full_shock_doc["series"]["sell_flag"][cut_idx] == pit_doc["latest"]["sell_flag"]

    # 3. 同日美股收盘（`i == cut_idx`）即使已经入库，在港股 `cutoff` 当日预测中也绝不可被偷看
    same_day_us_root = tmp_path / "same_day_us"
    for sym, arr in base_paths.items():
        if sym in OPTIONAL_US_SYMBOLS:
            vals = [c * 0.20 if i == cut_idx else c for i, c in enumerate(arr[: cut_idx + 1])]
            ser = Series(
                symbol=sym,
                timezone="America/New_York",
                fetched_at="2026-12-21T09:00:00+08:00",
                bars=tuple(
                    Bar(date=d, open=c, high=c * 1.02, low=c * 0.98, close=c, volume=1_000_000, is_closed=True)
                    for d, c in zip(days[: cut_idx + 1], vals)
                ),
            )
        else:
            ser = _make_hk_series(sym, days[: cut_idx + 1], arr[: cut_idx + 1])
        save_series(same_day_us_root, ser)
    same_us_doc = compute_minimax_forecast(same_day_us_root, auto_fetch=False, reference_date=cutoff)
    assert same_us_doc["latest"] == pit_doc["latest"]
    assert same_us_doc["cones"] == pit_doc["cones"]
    assert same_us_doc["risk_wall"] == pit_doc["risk_wall"]

    # 4. 真实库 `data/forecast.db` 多历史截面物理截断一致性核验
    if (ROOT / "data" / "forecast.db").is_file():
        real_full = compute_minimax_forecast(ROOT, auto_fetch=False, reference_date=date(2026, 12, 21))
        raw_map = {sym: get_series(ROOT, sym) for sym in list(MINIMAX_HK_SYMBOLS) + list(OPTIONAL_US_SYMBOLS)}
        real_dates = [date.fromisoformat(x) for x in real_full["series"]["time"]]
        for idx in (35, 75, 120, 165, 205, len(real_dates) - 1):
            c_day = real_dates[idx]
            sub_dir = tmp_path / f"real_{idx}"
            for sym, ser in raw_map.items():
                if ser is None:
                    continue
                is_us = sym in OPTIONAL_US_SYMBOLS
                kept = tuple(b for b in ser.bars if b.is_closed and (b.date < c_day if is_us else b.date <= c_day))
                if kept:
                    save_series(sub_dir, Series(symbol=sym, timezone=ser.timezone, fetched_at=ser.fetched_at, bars=kept))
            sub_real = compute_minimax_forecast(sub_dir, auto_fetch=False, reference_date=c_day)
            assert sub_real["latest"]["composite"] == real_full["series"]["composite"][idx]
            assert sub_real["latest"]["prob_up_5d"] == real_full["series"]["prob_up_5d"][idx]
            assert sub_real["latest"]["buy_flag"] == real_full["series"]["buy_flag"][idx]
            assert sub_real["latest"]["sell_flag"] == real_full["series"]["sell_flag"][idx]
