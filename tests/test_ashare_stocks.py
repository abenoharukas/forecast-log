from __future__ import annotations

import json
import math
import shutil
import subprocess
from datetime import date, timedelta
from pathlib import Path

import pytest

from forecast_log.ashare_stocks import (
    MAX_STALENESS_DAYS,
    STOCK_CONFIGS,
    compute_ashare_stock_forecast,
    resolve_stock_slug,
)
from forecast_log.bars import Bar, Series, save_series
from forecast_log.db import get_series, timezone_for_symbol

ROOT = Path(__file__).resolve().parents[1]


def _make_series(
    symbol: str,
    days: list[date],
    closes: list[float],
    *,
    tz: str | None = None,
    unclosed_tail: tuple[date, float] | None = None,
) -> Series:
    eff_tz = tz or timezone_for_symbol(symbol)
    bars = [
        Bar(
            date=d,
            open=round(c * 0.994, 4),
            high=round(c * 1.022, 4),
            low=round(c * 0.980, 4),
            close=round(c, 4),
            volume=25_000_000 + ((i * 7) % 13) * 4_000_000,
            is_closed=True,
        )
        for i, (d, c) in enumerate(zip(days, closes))
    ]
    if unclosed_tail is not None:
        ud, uc = unclosed_tail
        bars.append(
            Bar(
                date=ud,
                open=round(uc * 0.997, 4),
                high=round(uc * 1.010, 4),
                low=round(uc * 0.990, 4),
                close=round(uc, 4),
                volume=11_000_000,
                is_closed=False,
            )
        )
    return Series(
        symbol=symbol,
        timezone=eff_tz,
        fetched_at="2026-12-21T15:10:00+08:00",
        bars=tuple(bars),
    )


def _business_days(start: date, count: int) -> list[date]:
    out: list[date] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def test_ashare_stocks_routes_aliases_and_hidden_from_main_ui():
    from forecast_log import server

    expected = {
        "xiangnong": (
            "300475.SZ",
            "web/xiangnong.html",
            ("/300475", "/300475.sz", "/shannon", "/stocks/xiangnong", "/stocks/300475", "/web/xiangnong.html", "/xiangnong.html", "/web/xiangnong"),
        ),
        "haiguang": (
            "688041.SS",
            "web/haiguang.html",
            ("/688041", "/688041.ss", "/688041.sh", "/hygon", "/stocks/haiguang", "/stocks/688041", "/web/haiguang.html", "/haiguang.html", "/web/haiguang"),
        ),
        "changxin": (
            "688825.SS",
            "web/changxin.html",
            ("/688825", "/688825.ss", "/688825.sh", "/cxmt", "/stocks/changxin", "/stocks/688825", "/web/changxin.html", "/changxin.html", "/web/changxin"),
        ),
        "jushi": (
            "600176.SS",
            "web/jushi.html",
            ("/600176", "/600176.ss", "/600176.sh", "/stocks/jushi", "/stocks/600176", "/web/jushi.html", "/jushi.html", "/web/jushi"),
        ),
    }

    worker_src = (ROOT / "deploy" / "worker.mjs").read_text(encoding="utf-8")
    assert (ROOT / "web" / "stock_desk.js").is_file()
    assert (ROOT / "web" / "stock_desk.css").is_file()

    for slug, (sym, rel_html, aliases) in expected.items():
        assert resolve_stock_slug(slug) == slug
        assert resolve_stock_slug(sym) == slug
        assert server.PAGES[f"/{slug}"] == rel_html
        assert f'"/{slug}": "/{rel_html}"' in worker_src
        assert (ROOT / rel_html).is_file()
        for alias in aliases:
            assert server.LEGACY.get(alias) == f"/{slug}", f"Missing server alias {alias}"
            assert f'"{alias}": "/{slug}"' in worker_src, f"Missing worker alias {alias}"

    for main_page in ("web/points.html", "web/index.html", "web/sim.html", "web/agent.html"):
        text = (ROOT / main_page).read_text(encoding="utf-8")
        for slug, (sym, _, _) in expected.items():
            assert f"/{slug}" not in text, f"{main_page} must not expose /{slug}"
            assert sym not in text, f"{main_page} must not expose {sym}"


def test_ashare_stocks_renormalization_blind_and_changxin_lockup_gate(tmp_path: Path):
    # 1. Test 4/5 renormalization and target staleness BLIND fail-closed on xiangnong
    days = _business_days(date(2025, 1, 2), 185)
    cfg = STOCK_CONFIGS["xiangnong"]
    unclosed_day = days[-1] + timedelta(days=1)

    for idx, sym in enumerate((*cfg["cn_symbols"], *cfg["macro_symbols"])):
        arr = [40.0 * math.exp(0.06 * math.sin(i / (6.5 + 0.3 * idx) + 0.2 * idx) + 0.0004 * i) for i in range(len(days))]
        tail = (unclosed_day, arr[-1] * 1.012) if sym == "300475.SZ" else None
        save_series(tmp_path, _make_series(sym, days, arr, unclosed_tail=tail))

    doc = compute_ashare_stock_forecast(tmp_path, "xiangnong", auto_fetch=False, reference_date=days[-1])
    assert doc["ok"] is True
    assert doc["intraday_preview"] is not None
    assert doc["intraday_preview"]["date"] == unclosed_day.isoformat()
    assert doc["governance"]["active_factor_count"] == 5
    assert doc["governance"]["blind"] is False
    for key in ("d1", "d5", "d15"):
        cny = doc["cones"][key]["cny"]
        assert cny["p10"] < cny["p25"] < cny["p50"] < cny["p75"] < cny["p90"]

    # Make MU stale by > 14 days -> degrades to 4/5 active factors and renormalizes cleanly
    deg_root = tmp_path / "deg"
    cutoff_idx = next(i for i, d in enumerate(days) if (days[-1] - d).days <= MAX_STALENESS_DAYS) - 3
    for idx, sym in enumerate((*cfg["cn_symbols"], *cfg["macro_symbols"])):
        arr = [40.0 * math.exp(0.06 * math.sin(i / (6.5 + 0.3 * idx) + 0.2 * idx) + 0.0004 * i) for i in range(len(days))]
        use_days = days[:cutoff_idx] if sym == "MU" else days
        use_arr = arr[:cutoff_idx] if sym == "MU" else arr
        save_series(deg_root, _make_series(sym, use_days, use_arr))

    doc_deg = compute_ashare_stock_forecast(deg_root, "300475", auto_fetch=False, reference_date=days[-1])
    assert doc_deg["governance"]["active_factor_count"] == 4
    assert doc_deg["governance"]["degraded_factors"] == ["us_mu_overnight"]
    assert doc_deg["governance"]["blind"] is False
    assert doc_deg["latest"]["composite"] is not None

    # Target stale > 14d -> BLIND fail-closed
    doc_blind = compute_ashare_stock_forecast(
        deg_root,
        "xiangnong",
        auto_fetch=False,
        reference_date=days[-1] + timedelta(days=MAX_STALENESS_DAYS + 2),
    )
    assert doc_blind["governance"]["blind"] is True
    assert doc_blind["latest"]["buy_flag"] == 0
    assert doc_blind["latest"]["sell_flag"] == 0
    assert doc_blind["latest"]["prob_up_5d"] is None
    assert doc_blind["risk_wall"]["recommended_max_position_pct"] == 0.0

    # 2. Test Changxin 2027-01-27 6-month offline IPO lockup gate & live milestone countdown
    from forecast_log.ashare_stocks import _lockup_veto_at

    cx_cfg = STOCK_CONFIGS["changxin"]
    assert _lockup_veto_at(date(2026, 12, 21), cx_cfg) is False
    assert _lockup_veto_at(date(2027, 1, 15), cx_cfg) is True   # T-12d inside lockup protection window
    assert _lockup_veto_at(date(2027, 1, 27), cx_cfg) is True   # Lockup release day
    assert _lockup_veto_at(date(2027, 1, 30), cx_cfg) is True   # T+3d inside post-lockup window
    assert _lockup_veto_at(date(2027, 2, 5), cx_cfg) is False

    lk_root = tmp_path / "changxin_live"
    cx_days = _business_days(date(2026, 8, 3), 95)
    assert cx_days[-1] <= date(2026, 12, 21)
    for idx, sym in enumerate((*cx_cfg["cn_symbols"], *cx_cfg["macro_symbols"])):
        arr = [38.0 * math.exp(0.07 * math.cos(i / (5.5 + 0.25 * idx))) for i in range(len(cx_days))]
        save_series(lk_root, _make_series(sym, cx_days, arr))

    cx_doc = compute_ashare_stock_forecast(lk_root, "688825", auto_fetch=False, reference_date=cx_days[-1])
    assert cx_doc["gates"]["next_milestone"]["date"] == "2027-01-27"
    assert cx_doc["gates"]["next_milestone"]["is_lockup"] is True


@pytest.mark.parametrize("slug", ("xiangnong", "haiguang", "changxin", "jushi"))
def test_ashare_stocks_python_node_worker_exact_parity(slug: str):
    cfg = STOCK_CONFIGS[slug]
    if not (ROOT / "data" / "forecast.db").is_file() or get_series(ROOT, cfg["symbol"]) is None:
        pytest.skip(f"{cfg['symbol']} not seeded in local DB")

    py_doc = compute_ashare_stock_forecast(ROOT, slug, auto_fetch=False)

    node_bin = (
        shutil.which("node")
        or ("/opt/homebrew/bin/node" if Path("/opt/homebrew/bin/node").is_file() else None)
        or ("/usr/local/bin/node" if Path("/usr/local/bin/node").is_file() else None)
    )
    if node_bin is None:
        pytest.skip("node binary unavailable")

    node_script = f"""
import {{ DatabaseSync }} from "node:sqlite";
import {{ STOCK_CONFIGS, computeAshareStockFromRows }} from "./deploy/ashare_stocks.mjs";

function rnd(value, digits) {{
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
  else if (first === "5") {{
    if (tail.replace(/0+$/, "") !== "") roundUp = true;
    else roundUp = scaled % 2n === 1n;
  }}
  if (roundUp) scaled += 1n;
  const out = Number(scaled) / 10 ** digits;
  return negative ? -out : out;
}}

const cfg = STOCK_CONFIGS[{json.dumps(slug)}];
const syms = [...cfg.cn_symbols, ...cfg.macro_symbols];
const db = new DatabaseSync("data/forecast.db", {{ readOnly: true }});
const rows = db.prepare(
  `SELECT symbol, date, open, high, low, close, volume, is_closed, fetched_at
   FROM bars WHERE symbol IN (${{syms.map(() => "?").join(",")}}) ORDER BY symbol ASC, date ASC`
).all(...syms);
const bySym = new Map();
for (const r of rows) {{
  if (!bySym.has(r.symbol)) bySym.set(r.symbol, []);
  bySym.get(r.symbol).push(r);
}}
const doc = computeAshareStockFromRows({json.dumps(slug)}, bySym, {{ rnd }});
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


@pytest.mark.parametrize("slug", ("xiangnong", "haiguang", "changxin", "jushi"))
def test_ashare_stocks_strict_point_in_time_no_lookahead(slug: str, tmp_path: Path):
    """物理截断未来 K 线、未来价格暴涨 9 倍、以及同日夜间美股(MU/SOXX/^TNX)异动，均不得改变 T 日预测分毫。"""
    cfg = STOCK_CONFIGS[slug]
    total_bars = 95 if slug == "changxin" else 195
    cut_idx = 62 if slug == "changxin" else 142
    days = _business_days(date(2025, 3, 3), total_bars)
    cutoff = days[cut_idx]
    macro_set = set(cfg["macro_symbols"])

    base_paths: dict[str, list[float]] = {}
    for idx, sym in enumerate((*cfg["cn_symbols"], *cfg["macro_symbols"])):
        if sym == "^TNX":
            base_paths[sym] = [4.15 + 0.25 * math.cos(i / 8.0) for i in range(total_bars)]
        elif sym == "CNY=X":
            base_paths[sym] = [7.18 + 0.07 * math.sin(i / 9.5) for i in range(total_bars)]
        else:
            base_paths[sym] = [
                (45.0 + 5.0 * idx) * math.exp(0.065 * math.sin(i / (6.0 + 0.35 * idx) + 0.25 * idx) + 0.0003 * i)
                for i in range(total_bars)
            ]

    pit_root = tmp_path / f"pit_{slug}"
    for sym, arr in base_paths.items():
        if sym in macro_set:
            save_series(pit_root, _make_series(sym, days[:cut_idx], arr[:cut_idx]))
        else:
            save_series(pit_root, _make_series(sym, days[: cut_idx + 1], arr[: cut_idx + 1]))

    pit_doc = compute_ashare_stock_forecast(pit_root, slug, auto_fetch=False, reference_date=cutoff)

    shock_root = tmp_path / f"shock_{slug}"
    for sym, arr in base_paths.items():
        shocked = [
            (c * 9.0 if i > cut_idx else (c * 3.5 if (sym in macro_set and i == cut_idx) else c))
            for i, c in enumerate(arr)
        ]
        save_series(shock_root, _make_series(sym, days, shocked))

    shock_doc = compute_ashare_stock_forecast(shock_root, slug, auto_fetch=False, reference_date=days[-1])
    assert shock_doc["series"]["composite"][cut_idx] == pit_doc["latest"]["composite"]
    assert shock_doc["series"]["prob_up_5d"][cut_idx] == pit_doc["latest"]["prob_up_5d"]
    assert shock_doc["series"]["buy_flag"][cut_idx] == pit_doc["latest"]["buy_flag"]
    assert shock_doc["series"]["sell_flag"][cut_idx] == pit_doc["latest"]["sell_flag"]
