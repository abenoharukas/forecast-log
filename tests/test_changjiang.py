from __future__ import annotations

from datetime import date, timedelta
import math
from pathlib import Path

from forecast_log.bars import Bar, Series, save_series
from forecast_log.changjiang import (
    CHANGJIANG_CN_SYMBOLS,
    MAX_STALENESS_DAYS,
    SINGLE_STOCK_MAX_WEIGHT,
    compute_changjiang_forecast,
)
from forecast_log.server import LEGACY, PAGES

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_weekdays(start: date, count: int) -> list[date]:
    out: list[date] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _seed_changjiang_env(
    root: Path,
    days: list[date],
    *,
    peer_cutoff: date | None = None,
    bench_cutoff: date | None = None,
    future_shock_from_idx: int | None = None,
    same_day_close_shock_idx: int | None = None,
    same_day_peer_shock_day: date | None = None,
) -> None:
    def _build_bars(sym: str, base: float, vol_amp: float, phase: float, cutoff: date | None = None) -> None:
        bars: list[Bar] = []
        px = base
        for idx, d in enumerate(days):
            if cutoff is not None and d > cutoff:
                continue
            cyc = math.sin(idx * 0.24 + phase) * vol_amp + math.cos(idx * 0.09) * (vol_amp * 0.5)
            drift = 0.0004
            if future_shock_from_idx is not None and idx >= future_shock_from_idx:
                cyc = 0.07 if sym == "600900.SS" else -0.05
            px = max(1.0, px * math.exp(drift + cyc))
            o_px = round(px * 0.998, 4)
            c_px = round(px, 4)
            h_px = round(px * (1.0 + abs(vol_amp) * 0.7 + 0.005), 4)
            l_px = round(px * (1.0 - abs(vol_amp) * 0.7 - 0.005), 4)
            vol = 48_000_000 + (idx % 13) * 3_500_000
            if same_day_close_shock_idx is not None and idx == same_day_close_shock_idx and sym == "600900.SS":
                c_px = round(o_px * 1.10, 4)
                h_px = round(o_px * 1.10, 4)
                l_px = round(o_px * 0.90, 4)
                vol = 350_000_000
            if same_day_peer_shock_day is not None and d == same_day_peer_shock_day and sym != "600900.SS":
                c_px = round(c_px * 1.25, 4)
            bars.append(Bar(date=d, open=o_px, high=h_px, low=l_px, close=c_px, volume=vol, is_closed=True))
        if bars:
            save_series(root, Series(symbol=sym, timezone="Asia/Shanghai", bars=tuple(bars), fetched_at="2026-12-21T15:10:00+08:00"))

    _build_bars("600900.SS", 25.5, 0.011, 0.0)
    _build_bars("600025.SS", 9.2, 0.013, 0.45, cutoff=peer_cutoff)
    _build_bars("600886.SS", 14.0, 0.013, 0.25, cutoff=peer_cutoff)
    _build_bars("510880.SS", 3.05, 0.009, 0.15, cutoff=bench_cutoff)
    _build_bars("510300.SS", 3.95, 0.012, -0.25)
    _build_bars("159915.SZ", 2.15, 0.017, -0.45)
    _build_bars("000001.SS", 3250.0, 0.010, -0.15)
    _build_bars("TLT", 92.0, 0.010, 0.30)
    _build_bars("^TNX", 4.10, 0.007, -0.20)


def test_changjiang_strict_preopen_zero_lookahead(tmp_path: Path) -> None:
    days = _make_weekdays(date(2025, 1, 2), 200)
    probe_i = 135

    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    root_c = tmp_path / "c"
    _seed_changjiang_env(root_a, days)
    _seed_changjiang_env(root_b, days, future_shock_from_idx=probe_i + 1)
    _seed_changjiang_env(
        root_c,
        days,
        same_day_close_shock_idx=probe_i,
        same_day_peer_shock_day=days[probe_i],
    )

    doc_a = compute_changjiang_forecast(root_a, auto_fetch=False, reference_date=days[-1])
    doc_b = compute_changjiang_forecast(root_b, auto_fetch=False, reference_date=days[-1])
    doc_c = compute_changjiang_forecast(root_c, auto_fetch=False, reference_date=days[-1])

    assert doc_a["score"][: probe_i + 1] == doc_b["score"][: probe_i + 1]
    assert doc_a["flag"][: probe_i + 1] == doc_b["flag"][: probe_i + 1]
    assert doc_a["champion"]["p_up_5d"][: probe_i + 1] == doc_b["champion"]["p_up_5d"][: probe_i + 1]
    assert doc_a["champion"]["buy_flag"][: probe_i + 1] == doc_b["champion"]["buy_flag"][: probe_i + 1]

    # Day T signals depend ONLY on < T closed bars + Open[T] (never Close[T] or same-day peer/US closes):
    assert doc_a["score"][probe_i] == doc_c["score"][probe_i]
    assert doc_a["flag"][probe_i] == doc_c["flag"][probe_i]
    assert doc_a["champion"]["p_up_5d"][probe_i] == doc_c["champion"]["p_up_5d"][probe_i]
    assert doc_a["champion"]["buy_flag"][probe_i] == doc_c["champion"]["buy_flag"][probe_i]


def test_changjiang_staleness_renormalization_and_blind_governance(tmp_path: Path) -> None:
    days = _make_weekdays(date(2025, 1, 2), 190)

    # 1. Both hydro peers stale > 14d (4/5 active factors remain) -> renormalize cleanly
    root_deg = tmp_path / "deg"
    _seed_changjiang_env(root_deg, days, peer_cutoff=days[-25])
    doc_deg = compute_changjiang_forecast(root_deg, auto_fetch=False, reference_date=days[-1])
    assert doc_deg["governance"]["blind"] is False
    assert doc_deg["governance"]["active_factor_count"] == 4
    assert "peer_convergence" in doc_deg["governance"]["degraded_factors"]
    assert doc_deg["risk_wall"]["recommended_max_position_pct"] <= SINGLE_STOCK_MAX_WEIGHT * 100.0 + 1e-6

    # 2. Target stale > 14d -> BLIND fail-closed
    stale_ref = days[-1] + timedelta(days=MAX_STALENESS_DAYS + 4)
    doc_blind = compute_changjiang_forecast(root_deg, auto_fetch=False, reference_date=stale_ref)
    assert doc_blind["governance"]["blind"] is True
    assert doc_blind["latest"]["buy_flag"] == 0
    assert doc_blind["latest"]["prob_up_5d"] is None
    assert doc_blind["risk_wall"]["recommended_max_position_pct"] == 0.0

    # 3. Benchmark 510880.SS stale > 14d -> BLIND fail-closed
    root_no_bench = tmp_path / "no_bench"
    _seed_changjiang_env(root_no_bench, days, bench_cutoff=days[-25])
    doc_no_bench = compute_changjiang_forecast(root_no_bench, auto_fetch=False, reference_date=days[-1])
    assert doc_no_bench["governance"]["blind"] is True
    assert doc_no_bench["risk_wall"]["recommended_max_position_pct"] == 0.0


def test_changjiang_real_db_honest_hits_and_misses_and_route_isolation() -> None:
    assert PAGES.get("/changjiang") == "web/points.html"
    assert not (REPO_ROOT / "web" / "changjiang.html").exists()
    assert LEGACY.get("/600900") == "/changjiang"
    assert LEGACY.get("/600900.ss") == "/changjiang"
    assert "600900.SS" in CHANGJIANG_CN_SYMBOLS

    for other_html in ("index.html", "sim.html", "agent.html"):
        text = (REPO_ROOT / "web" / other_html).read_text(encoding="utf-8")
        assert "/changjiang" not in text
        assert "600900" not in text

    points_text = (REPO_ROOT / "web" / "points.html").read_text(encoding="utf-8")
    assert '"/changjiang": "changjiang"' in points_text
    assert 'data-market="changjiang"' not in points_text.split("</header>")[0]

    if (REPO_ROOT / "data" / "forecast.db").is_file():
        doc = compute_changjiang_forecast(REPO_ROOT, auto_fetch=False)
        sh = doc["summary"]["holdout"]
        assert sh["signals"] >= 40
        assert sh["hits"] > 0
        assert sh["misses"] > 0
        assert sh["hits"] + sh["misses"] == sh["signals"]
        assert 0.40 <= sh["hit"] <= 0.80
        rs = doc["range_summary"]["holdout"]["high"]["total"]
        assert rs["signals"] >= 60
        assert 0.55 <= rs["rate_1_3"] <= rs["rate_1_5"] <= 0.92
        assert rs["hits_1_5"] + rs["misses"] == rs["signals"]
        assert len(doc["sector_analysis"]["benchmarks"]) >= 3
        assert len(doc["peer_analysis"]["peers"]) >= 2
