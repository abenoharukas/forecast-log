from __future__ import annotations

from datetime import date, timedelta
import math
from pathlib import Path

from forecast_log.bars import Bar, Series, save_series
from forecast_log.minimax import (
    MAX_STALENESS_DAYS,
    MINIMAX_HK_SYMBOLS,
    SINGLE_STOCK_MAX_WEIGHT,
    compute_minimax_forecast,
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


def _seed_minimax_env(
    root: Path,
    days: list[date],
    *,
    qqq_cutoff: date | None = None,
    stale_peers_cutoff: date | None = None,
    future_shock_from_idx: int | None = None,
    same_day_close_shock_idx: int | None = None,
    same_day_us_shock_day: date | None = None,
) -> None:
    def _build_bars(sym: str, base: float, vol_amp: float, phase: float, cutoff: date | None = None) -> None:
        bars: list[Bar] = []
        px = base
        for idx, d in enumerate(days):
            if cutoff is not None and d > cutoff:
                continue
            cyc = math.sin(idx * 0.31 + phase) * vol_amp + math.cos(idx * 0.13) * (vol_amp * 0.5)
            drift = 0.002
            if future_shock_from_idx is not None and idx >= future_shock_from_idx:
                cyc = 0.18 if sym == "0100.HK" else -0.09
            px = max(5.0, px * math.exp(drift + cyc))
            o_px = round(px * 0.995, 4)
            c_px = round(px, 4)
            h_px = round(px * (1.0 + abs(vol_amp) * 0.8 + 0.012), 4)
            l_px = round(px * (1.0 - abs(vol_amp) * 0.8 - 0.012), 4)
            vol = 2_400_000 + (idx % 11) * 320_000
            if same_day_close_shock_idx is not None and idx == same_day_close_shock_idx and sym == "0100.HK":
                # Mutate ONLY day T's intraday High/Low/Close/Volume while keeping Open[T] identical!
                c_px = round(o_px * 1.35, 4)
                h_px = round(o_px * 1.40, 4)
                l_px = round(o_px * 0.72, 4)
                vol = 99_000_000
            if same_day_us_shock_day is not None and d == same_day_us_shock_day and sym in ("QQQ", "^TNX", "2513.HK", "3033.HK"):
                c_px = round(c_px * 1.50, 4)
            bars.append(Bar(date=d, open=o_px, high=h_px, low=l_px, close=c_px, volume=vol, is_closed=True))
        if bars:
            save_series(root, Series(symbol=sym, timezone="Asia/Hong_Kong", bars=tuple(bars), fetched_at="2026-12-21T09:00:00+08:00"))

    _build_bars("0100.HK", 165.0, 0.048, 0.0)
    _build_bars("2513.HK", 120.0, 0.044, 0.4, cutoff=stale_peers_cutoff)
    _build_bars("3033.HK", 5.6, 0.018, 0.1)
    _build_bars("^HSI", 25800.0, 0.013, 0.2)
    _build_bars("3086.HK", 15.2, 0.015, 0.3, cutoff=stale_peers_cutoff)
    _build_bars("QQQ", 600.0, 0.014, 0.25, cutoff=qqq_cutoff)
    _build_bars("^TNX", 4.15, 0.008, -0.3, cutoff=qqq_cutoff)


def test_minimax_strict_preopen_zero_lookahead(tmp_path: Path) -> None:
    days = _make_weekdays(date(2026, 1, 9), 150)
    probe_i = 95

    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    root_c = tmp_path / "c"
    _seed_minimax_env(root_a, days)
    # B mutates bars strictly > probe_i
    _seed_minimax_env(root_b, days, future_shock_from_idx=probe_i + 1)
    # C mutates day probe_i's own Close[T]/High[T]/Low[T]/Volume[T] AND same-day US/peer closes == T!
    _seed_minimax_env(
        root_c,
        days,
        same_day_close_shock_idx=probe_i,
        same_day_us_shock_day=days[probe_i],
    )

    doc_a = compute_minimax_forecast(root_a, auto_fetch=False, reference_date=days[-1])
    doc_b = compute_minimax_forecast(root_b, auto_fetch=False, reference_date=days[-1])
    doc_c = compute_minimax_forecast(root_c, auto_fetch=False, reference_date=days[-1])

    assert doc_a["score"][: probe_i + 1] == doc_b["score"][: probe_i + 1]
    assert doc_a["flag"][: probe_i + 1] == doc_b["flag"][: probe_i + 1]
    assert doc_a["champion"]["p_up_5d"][: probe_i + 1] == doc_b["champion"]["p_up_5d"][: probe_i + 1]
    assert doc_a["champion"]["buy_flag"][: probe_i + 1] == doc_b["champion"]["buy_flag"][: probe_i + 1]

    # Pre-open invariance on day T itself when Close[T]/High[T]/Low[T]/Vol[T] & same-day peers/US change:
    assert doc_a["score"][probe_i] == doc_c["score"][probe_i]
    assert doc_a["flag"][probe_i] == doc_c["flag"][probe_i]
    assert doc_a["champion"]["p_up_5d"][probe_i] == doc_c["champion"]["p_up_5d"][probe_i]
    assert doc_a["champion"]["buy_flag"][probe_i] == doc_c["champion"]["buy_flag"][probe_i]
    assert doc_a["champion"]["sell_flag"][probe_i] == doc_c["champion"]["sell_flag"][probe_i]

    # Unresolved tail (< 5 future closed bars) must have outcome == None
    for tail_k in range(1, 5):
        assert doc_a["outcome"][-tail_k] is None


def test_minimax_staleness_renormalization_and_blind_fail_closed(tmp_path: Path) -> None:
    days = _make_weekdays(date(2026, 1, 9), 120)

    # 1. Peer factor stale > 14d (4/5 active factors remain) -> renormalize cleanly without BLIND
    root_deg = tmp_path / "deg"
    _seed_minimax_env(root_deg, days, stale_peers_cutoff=days[-25])
    doc_deg = compute_minimax_forecast(root_deg, auto_fetch=False, reference_date=days[-1])
    assert doc_deg["governance"]["blind"] is False
    assert doc_deg["governance"]["active_factor_count"] == 4
    assert "peer_convergence" in doc_deg["governance"]["degraded_factors"]
    assert doc_deg["risk_wall"]["recommended_max_position_pct"] <= SINGLE_STOCK_MAX_WEIGHT * 100.0 + 1e-6

    # 2. Target stock 0100.HK stale > 14d -> Fail-Closed BLIND
    stale_ref = days[-1] + timedelta(days=MAX_STALENESS_DAYS + 3)
    doc_blind = compute_minimax_forecast(root_deg, auto_fetch=False, reference_date=stale_ref)
    assert doc_blind["governance"]["blind"] is True
    assert doc_blind["latest"]["buy_flag"] == 0
    assert doc_blind["latest"]["flag"] == 0
    assert doc_blind["latest"]["prob_up_5d"] is None
    assert doc_blind["risk_wall"]["recommended_max_position_pct"] == 0.0


def test_minimax_real_db_honest_hits_and_misses_and_route_isolation() -> None:
    assert PAGES.get("/minimax") == "web/points.html"
    assert not (REPO_ROOT / "web" / "minimax.html").exists()
    assert LEGACY.get("/0100.hk") == "/minimax"
    assert LEGACY.get("/stocks/minimax") == "/minimax"
    assert "0100.HK" in MINIMAX_HK_SYMBOLS

    for other_html in ("index.html", "sim.html", "agent.html"):
        text = (REPO_ROOT / "web" / other_html).read_text(encoding="utf-8")
        assert "/minimax" not in text
        assert "0100.HK" not in text

    points_text = (REPO_ROOT / "web" / "points.html").read_text(encoding="utf-8")
    assert '"/minimax": "minimax"' in points_text
    assert 'data-market="minimax"' not in points_text.split("</header>")[0]

    if (REPO_ROOT / "data" / "forecast.db").is_file():
        doc = compute_minimax_forecast(REPO_ROOT, auto_fetch=False)
        sh = doc["summary"]["holdout"]
        assert sh["signals"] >= 15
        assert sh["hits"] > 0
        assert sh["misses"] > 0
        assert sh["hits"] + sh["misses"] == sh["signals"]
        assert 0.35 <= sh["hit"] <= 0.85
        rs = doc["range_summary"]["holdout"]["high"]["total"]
        assert rs["signals"] >= 20
        assert 0.55 <= rs["rate_1_3"] <= rs["rate_1_5"] <= 0.95
        assert rs["hits_1_5"] + rs["misses"] == rs["signals"]
        assert len(doc["sector_analysis"]["benchmarks"]) >= 3
        assert len(doc["peer_analysis"]["peers"]) >= 2
