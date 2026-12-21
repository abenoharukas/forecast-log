from __future__ import annotations

import json
import math
import shutil
import subprocess
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from forecast_log.bars import Bar, Series, is_session_closed, save_series
from forecast_log.changjiang import (
    CHANGJIANG_CN_SYMBOLS,
    MAX_STALENESS_DAYS,
    OPTIONAL_MACRO_SYMBOLS,
    SINGLE_STOCK_MAX_WEIGHT,
    compute_changjiang_forecast,
)
from forecast_log.db import get_series, timezone_for_symbol

ROOT = Path(__file__).resolve().parents[1]
SH_TZ = ZoneInfo("Asia/Shanghai")


def _make_cn_series(
    symbol: str,
    days: list[date],
    closes: list[float],
    *,
    unclosed_tail: tuple[date, float] | None = None,
) -> Series:
    bars = [
        Bar(
            date=d,
            open=round(c * 0.996, 4),
            high=round(c * 1.014, 4),
            low=round(c * 0.988, 4),
            close=round(c, 4),
            volume=45_000_000 + (i % 9) * 5_000_000,
            is_closed=True,
        )
        for i, (d, c) in enumerate(zip(days, closes))
    ]
    if unclosed_tail is not None:
        ud, uc = unclosed_tail
        bars.append(
            Bar(
                date=ud,
                open=round(uc * 0.998, 4),
                high=round(uc * 1.008, 4),
                low=round(uc * 0.992, 4),
                close=round(uc, 4),
                volume=18_000_000,
                is_closed=False,
            )
        )
    return Series(
        symbol=symbol,
        timezone="Asia/Shanghai",
        fetched_at="2026-12-21T15:10:00+08:00",
        bars=tuple(bars),
    )


def test_ashare_changjiang_session_close_boundary():
    assert timezone_for_symbol("600900.SS") == "Asia/Shanghai"
    assert timezone_for_symbol("600025.SS") == "Asia/Shanghai"
    d = date(2026, 12, 21)
    before_close = datetime(2026, 12, 21, 15, 2, tzinfo=SH_TZ)
    after_close = datetime(2026, 12, 21, 15, 6, tzinfo=SH_TZ)
    assert is_session_closed(d, "Asia/Shanghai", before_close) is False
    assert is_session_closed(d, "Asia/Shanghai", after_close) is True
    assert is_session_closed(date(2026, 12, 18), "Asia/Shanghai", before_close) is True


def test_changjiang_renormalization_blind_fail_closed_and_cones(tmp_path: Path):
    start = date(2025, 1, 2)
    days: list[date] = []
    cur = start
    while len(days) < 180:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)

    cj_c = [28.5 * math.exp(0.04 * math.sin(i / 8.0) + 0.0003 * i) for i in range(len(days))]
    hn_c = [10.2 * math.exp(0.05 * math.sin(i / 7.8 + 0.35) + 0.0003 * i) for i in range(len(days))]
    gt_c = [14.5 * math.exp(0.05 * math.sin(i / 8.1 + 0.25) + 0.0002 * i) for i in range(len(days))]
    div_c = [3.2 * math.exp(0.03 * math.cos(i / 9.0)) for i in range(len(days))]
    hs_c = [3.9 * math.exp(0.04 * math.sin(i / 10.0)) for i in range(len(days))]
    cy_c = [2.2 * math.exp(0.06 * math.sin(i / 9.5)) for i in range(len(days))]
    ss_c = [3600.0 * math.exp(0.03 * math.cos(i / 11.0)) for i in range(len(days))]

    unclosed_day = days[-1] + timedelta(days=1)
    save_series(tmp_path, _make_cn_series("600900.SS", days, cj_c, unclosed_tail=(unclosed_day, cj_c[-1] * 1.008)))
    save_series(tmp_path, _make_cn_series("600025.SS", days, hn_c))
    save_series(tmp_path, _make_cn_series("600886.SS", days, gt_c))
    save_series(tmp_path, _make_cn_series("510880.SS", days, div_c))
    save_series(tmp_path, _make_cn_series("510300.SS", days, hs_c))
    save_series(tmp_path, _make_cn_series("159915.SZ", days, cy_c))
    save_series(tmp_path, _make_cn_series("000001.SS", days, ss_c))

    doc = compute_changjiang_forecast(tmp_path, auto_fetch=False, reference_date=days[-1])
    assert doc["ok"] is True
    assert doc["latest"]["date"] == days[-1].isoformat()
    assert doc["intraday_preview"] is not None
    assert doc["intraday_preview"]["date"] == unclosed_day.isoformat()
    assert doc["governance"]["active_factor_count"] == 5
    assert doc["governance"]["blind"] is False
    assert doc["risk_wall"]["recommended_max_position_pct"] <= SINGLE_STOCK_MAX_WEIGHT * 100.0 + 1e-6

    for key in ("d1", "d5", "d15"):
        cny = doc["cones"][key]["cny"]
        assert cny["p10"] < cny["p25"] < cny["p50"] < cny["p75"] < cny["p90"]

    # 1. Both hydro peers stale by > 14 calendar days: should degrade to 4/5 and renormalize (not blind)
    deg_root = tmp_path / "degraded"
    cutoff_idx = next(i for i, d in enumerate(days) if (days[-1] - d).days <= MAX_STALENESS_DAYS) - 2
    save_series(deg_root, _make_cn_series("600900.SS", days, cj_c))
    save_series(deg_root, _make_cn_series("600025.SS", days[:cutoff_idx], hn_c[:cutoff_idx]))
    save_series(deg_root, _make_cn_series("600886.SS", days[:cutoff_idx], gt_c[:cutoff_idx]))
    save_series(deg_root, _make_cn_series("510880.SS", days, div_c))
    save_series(deg_root, _make_cn_series("510300.SS", days, hs_c))
    save_series(deg_root, _make_cn_series("159915.SZ", days, cy_c))
    save_series(deg_root, _make_cn_series("000001.SS", days, ss_c))

    doc_deg = compute_changjiang_forecast(deg_root, auto_fetch=False, reference_date=days[-1])
    assert doc_deg["governance"]["active_factor_count"] == 4
    assert doc_deg["governance"]["degraded_factors"] == ["hydro_peer_lag"]
    assert doc_deg["governance"]["blind"] is False
    assert doc_deg["latest"]["composite"] is not None

    # 2. Stale target series (> 14d behind reference_date) MUST fail closed (BLIND)
    stale_ref = days[-1] + timedelta(days=MAX_STALENESS_DAYS + 3)
    doc_blind = compute_changjiang_forecast(deg_root, auto_fetch=False, reference_date=stale_ref)
    assert doc_blind["governance"]["blind"] is True
    assert doc_blind["latest"]["buy_flag"] == 0
    assert doc_blind["latest"]["sell_flag"] == 0
    assert doc_blind["latest"]["prob_up_5d"] is None
    assert doc_blind["risk_wall"]["recommended_max_position_pct"] == 0.0


def test_changjiang_hidden_from_main_ui_and_node_worker_parity():
    from forecast_log import server

    assert server.PAGES["/changjiang"] == "web/changjiang.html"
    for alias in (
        "/600900",
        "/600900.ss",
        "/600900.sh",
        "/stocks/changjiang",
        "/stocks/600900",
        "/stocks/600900.ss",
        "/web/changjiang.html",
        "/changjiang.html",
        "/web/changjiang",
    ):
        assert server.LEGACY.get(alias) == "/changjiang", f"Missing alias {alias}"

    worker_src = (ROOT / "deploy" / "worker.mjs").read_text(encoding="utf-8")
    assert '"/changjiang": "/web/changjiang.html"' in worker_src
    assert '"/api/changjiang"' in worker_src
    assert '"/api/600900"' in worker_src

    for main_page in ("web/points.html", "web/index.html", "web/sim.html", "web/agent.html"):
        text = (ROOT / main_page).read_text(encoding="utf-8")
        assert "/changjiang" not in text, f"{main_page} must not expose /changjiang on main UI"
        assert "600900.SS" not in text, f"{main_page} must not expose 600900.SS on main UI"

    assert (ROOT / "web" / "changjiang.html").is_file()

    if not (ROOT / "data" / "forecast.db").is_file() or get_series(ROOT, "600900.SS") is None:
        return

    py_doc = compute_changjiang_forecast(ROOT, auto_fetch=False)

    node_bin = (
        shutil.which("node")
        or ("/opt/homebrew/bin/node" if Path("/opt/homebrew/bin/node").is_file() else None)
        or ("/usr/local/bin/node" if Path("/usr/local/bin/node").is_file() else None)
    )
    if node_bin is None:
        return

    node_script = """
import { DatabaseSync } from "node:sqlite";
import { CHANGJIANG_CN_SYMBOLS, OPTIONAL_MACRO_SYMBOLS, computeChangjiangFromRows } from "./deploy/changjiang.mjs";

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
const syms = [...CHANGJIANG_CN_SYMBOLS, ...OPTIONAL_MACRO_SYMBOLS];
const rows = db.prepare(
  `SELECT symbol, date, open, high, low, close, volume, is_closed, fetched_at
   FROM bars WHERE symbol IN (${syms.map(() => "?").join(",")}) ORDER BY symbol ASC, date ASC`
).all(...syms);
const bySym = new Map();
for (const r of rows) {
  if (!bySym.has(r.symbol)) bySym.set(r.symbol, []);
  bySym.get(r.symbol).push(r);
}
const doc = computeChangjiangFromRows(bySym, { rnd });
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
    assert js_doc["fundamentals"] == py_doc["fundamentals"]
    assert js_doc["gates"] == py_doc["gates"]
    assert js_doc["risk_wall"] == py_doc["risk_wall"]
    assert js_doc["backtest"] == py_doc["backtest"]
    assert js_doc["cones"] == py_doc["cones"]
    assert js_doc["factors"] == py_doc["factors"]
    assert js_doc["series"]["buy_flag"] == py_doc["series"]["buy_flag"]
    assert js_doc["series"]["sell_flag"] == py_doc["series"]["sell_flag"]
    assert js_doc["series"]["composite"] == py_doc["series"]["composite"]
    assert js_doc["series"]["prob_up_5d"] == py_doc["series"]["prob_up_5d"]


def test_changjiang_strict_point_in_time_no_lookahead(tmp_path: Path):
    """严格反前视测试：物理截断未来 K 线、篡改未来价格暴涨 9 倍、或注入同日夜间美债收益率飙升，均不得改变 T 日预测分毫。"""
    days: list[date] = []
    cur = date(2025, 2, 3)
    while len(days) < 190:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)

    base_paths = {
        "600900.SS": [28.0 * math.exp(0.05 * math.sin(i / 7.0) + 0.0004 * i) for i in range(len(days))],
        "600025.SS": [10.0 * math.exp(0.06 * math.sin(i / 6.8 + 0.4) + 0.0003 * i) for i in range(len(days))],
        "600886.SS": [14.2 * math.exp(0.05 * math.sin(i / 7.1 + 0.3) + 0.0003 * i) for i in range(len(days))],
        "510880.SS": [3.1 * math.exp(0.03 * math.cos(i / 8.5)) for i in range(len(days))],
        "510300.SS": [3.8 * math.exp(0.04 * math.cos(i / 9.5)) for i in range(len(days))],
        "159915.SZ": [2.1 * math.exp(0.07 * math.sin(i / 8.2)) for i in range(len(days))],
        "000001.SS": [3500.0 * math.exp(0.03 * math.sin(i / 10.0)) for i in range(len(days))],
        "^TNX": [4.1 + 0.30 * math.cos(i / 9.0) for i in range(len(days))],
        "CNY=X": [7.18 + 0.08 * math.sin(i / 11.0) for i in range(len(days))],
    }

    cut_idx = 135
    cutoff = days[cut_idx]

    pit_root = tmp_path / "pit"
    for sym, arr in base_paths.items():
        if sym in OPTIONAL_MACRO_SYMBOLS:
            tz = "Europe/London" if sym == "CNY=X" else "America/New_York"
            ser = Series(
                symbol=sym,
                timezone=tz,
                fetched_at="2026-12-21T09:00:00+08:00",
                bars=tuple(
                    Bar(date=d, open=c, high=c * 1.01, low=c * 0.99, close=c, volume=100_000, is_closed=True)
                    for d, c in zip(days[:cut_idx], arr[:cut_idx])
                ),
            )
        else:
            ser = _make_cn_series(sym, days[: cut_idx + 1], arr[: cut_idx + 1])
        save_series(pit_root, ser)
    pit_doc = compute_changjiang_forecast(pit_root, auto_fetch=False, reference_date=cutoff)

    shock_root = tmp_path / "future_shock"
    for sym, arr in base_paths.items():
        shocked = [
            (c * 9.0 if i > cut_idx else (c + 3.5 if (sym == "^TNX" and i == cut_idx) else c))
            for i, c in enumerate(arr)
        ]
        if sym in OPTIONAL_MACRO_SYMBOLS:
            tz = "Europe/London" if sym == "CNY=X" else "America/New_York"
            ser = Series(
                symbol=sym,
                timezone=tz,
                fetched_at="2026-12-21T09:00:00+08:00",
                bars=tuple(
                    Bar(date=d, open=c, high=c * 1.01, low=c * 0.99, close=c, volume=100_000, is_closed=True)
                    for d, c in zip(days, shocked)
                ),
            )
        else:
            ser = _make_cn_series(sym, days, shocked)
        save_series(shock_root, ser)

    full_shock_doc = compute_changjiang_forecast(shock_root, auto_fetch=False, reference_date=days[-1])
    assert full_shock_doc["series"]["composite"][cut_idx] == pit_doc["latest"]["composite"]
    assert full_shock_doc["series"]["prob_up_5d"][cut_idx] == pit_doc["latest"]["prob_up_5d"]
    assert full_shock_doc["series"]["buy_flag"][cut_idx] == pit_doc["latest"]["buy_flag"]
    assert full_shock_doc["series"]["sell_flag"][cut_idx] == pit_doc["latest"]["sell_flag"]

    if (ROOT / "data" / "forecast.db").is_file() and get_series(ROOT, "600900.SS") is not None:
        real_full = compute_changjiang_forecast(ROOT, auto_fetch=False, reference_date=date(2026, 12, 21))
        raw_map = {sym: get_series(ROOT, sym) for sym in list(CHANGJIANG_CN_SYMBOLS) + list(OPTIONAL_MACRO_SYMBOLS)}
        real_dates = [date.fromisoformat(x) for x in real_full["series"]["time"]]
        for idx in (160, 450, 900, 1350, len(real_dates) - 1):
            if idx >= len(real_dates):
                continue
            c_day = real_dates[idx]
            sub_dir = tmp_path / f"real_{idx}"
            for sym, ser in raw_map.items():
                if ser is None:
                    continue
                is_macro = sym in OPTIONAL_MACRO_SYMBOLS
                kept = tuple(b for b in ser.bars if b.is_closed and (b.date < c_day if is_macro else b.date <= c_day))
                if kept:
                    save_series(sub_dir, Series(symbol=sym, timezone=ser.timezone, fetched_at=ser.fetched_at, bars=kept))
            sub_real = compute_changjiang_forecast(sub_dir, auto_fetch=False, reference_date=c_day)
            assert sub_real["latest"]["composite"] == real_full["series"]["composite"][idx]
            assert sub_real["latest"]["prob_up_5d"] == real_full["series"]["prob_up_5d"][idx]
            assert sub_real["latest"]["buy_flag"] == real_full["series"]["buy_flag"][idx]
            assert sub_real["latest"]["sell_flag"] == real_full["series"]["sell_flag"][idx]
