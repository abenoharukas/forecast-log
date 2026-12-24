from __future__ import annotations

from datetime import date, timedelta
import math
from pathlib import Path
import pytest

from forecast_log.ashare_stocks import (
    MAX_STALENESS_DAYS,
    STOCK_CONFIGS,
    _lockup_veto_at,
    compute_ashare_stock_forecast,
    resolve_stock_slug,
)
from forecast_log.bars import Bar, Series, save_series
from forecast_log.server import ASSET_FILES, LEGACY, PAGES

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_weekdays(start: date, count: int) -> list[date]:
    out: list[date] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _seed_stock_universe(
    root: Path,
    slug: str,
    days: list[date],
    *,
    peer_cutoff: date | None = None,
    future_shock_from_idx: int | None = None,
    same_day_close_shock_idx: int | None = None,
    same_day_macro_shock_day: date | None = None,
) -> None:
    cfg = STOCK_CONFIGS[slug]
    target_sym = cfg["symbol"]
    peer_set = set(cfg["peers"])
    all_syms = list(dict.fromkeys((*cfg["cn_symbols"], *cfg["macro_symbols"])))

    for s_idx, sym in enumerate(all_syms):
        cutoff = peer_cutoff if sym in peer_set else None
        bars: list[Bar] = []
        px = 80.0 + s_idx * 9.0
        vol_amp = 0.024 if sym == target_sym else 0.017
        phase = s_idx * 0.33
        for idx, d in enumerate(days):
            if cutoff is not None and d > cutoff:
                continue
            cyc = math.sin(idx * 0.25 + phase) * vol_amp + math.cos(idx * 0.11) * (vol_amp * 0.45)
            if future_shock_from_idx is not None and idx >= future_shock_from_idx:
                cyc = 0.10 if sym == target_sym else -0.06
            px = max(1.5, px * math.exp(0.0005 + cyc))
            o_px = round(px * 0.997, 4)
            c_px = round(px, 4)
            h_px = round(px * (1.0 + vol_amp * 0.8 + 0.006), 4)
            l_px = round(px * (1.0 - vol_amp * 0.8 - 0.006), 4)
            vol = 18_000_000 + ((idx + s_idx) % 13) * 2_800_000
            if same_day_close_shock_idx is not None and idx == same_day_close_shock_idx and sym == target_sym:
                c_px = round(o_px * 1.18, 4)
                h_px = round(o_px * 1.20, 4)
                l_px = round(o_px * 0.84, 4)
                vol = 260_000_000
            if same_day_macro_shock_day is not None and d == same_day_macro_shock_day and sym != target_sym:
                c_px = round(c_px * 1.40, 4)
            bars.append(Bar(date=d, open=o_px, high=h_px, low=l_px, close=c_px, volume=vol, is_closed=True))
        if bars:
            save_series(root, Series(symbol=sym, timezone="Asia/Shanghai", bars=tuple(bars), fetched_at="2026-12-21T15:10:00+08:00"))


@pytest.mark.parametrize("slug", ["xiangnong", "haiguang", "changxin", "jushi", "lixun", "pengding", "saiwei", "changshan", "wangsu", "sanhua", "guojifucai", "fenghua"])
def test_ashare_stocks_strict_preopen_zero_lookahead(tmp_path: Path, slug: str) -> None:
    bar_count = 95 if slug == "changxin" else 200
    probe_i = 58 if slug == "changxin" else 135
    days = _make_weekdays(date(2025, 2, 3), bar_count)

    root_a = tmp_path / f"{slug}_a"
    root_b = tmp_path / f"{slug}_b"
    root_c = tmp_path / f"{slug}_c"
    _seed_stock_universe(root_a, slug, days)
    _seed_stock_universe(root_b, slug, days, future_shock_from_idx=probe_i + 1)
    _seed_stock_universe(
        root_c,
        slug,
        days,
        same_day_close_shock_idx=probe_i,
        same_day_macro_shock_day=days[probe_i],
    )

    doc_a = compute_ashare_stock_forecast(root_a, slug, auto_fetch=False, reference_date=days[-1])
    doc_b = compute_ashare_stock_forecast(root_b, slug, auto_fetch=False, reference_date=days[-1])
    doc_c = compute_ashare_stock_forecast(root_c, slug, auto_fetch=False, reference_date=days[-1])

    assert doc_a["score"][: probe_i + 1] == doc_b["score"][: probe_i + 1]
    assert doc_a["flag"][: probe_i + 1] == doc_b["flag"][: probe_i + 1]
    assert doc_a["champion"]["p_up_5d"][: probe_i + 1] == doc_b["champion"]["p_up_5d"][: probe_i + 1]
    assert doc_a["champion"]["buy_flag"][: probe_i + 1] == doc_b["champion"]["buy_flag"][: probe_i + 1]

    # Strict pre-open invariance on day T when Close[T]/High[T]/Low[T]/Vol[T] or same-day macro/peers change:
    assert doc_a["score"][probe_i] == doc_c["score"][probe_i]
    assert doc_a["flag"][probe_i] == doc_c["flag"][probe_i]
    assert doc_a["champion"]["p_up_5d"][probe_i] == doc_c["champion"]["p_up_5d"][probe_i]
    assert doc_a["champion"]["buy_flag"][probe_i] == doc_c["champion"]["buy_flag"][probe_i]


@pytest.mark.parametrize("slug", ["xiangnong", "haiguang", "changxin", "jushi"])
def test_ashare_stocks_staleness_and_fail_closed_blind(tmp_path: Path, slug: str) -> None:
    bar_count = 95 if slug == "changxin" else 190
    days = _make_weekdays(date(2025, 2, 3), bar_count)

    root_deg = tmp_path / f"{slug}_deg"
    _seed_stock_universe(root_deg, slug, days, peer_cutoff=days[-24])
    doc_deg = compute_ashare_stock_forecast(root_deg, slug, auto_fetch=False, reference_date=days[-1])
    assert doc_deg["governance"]["blind"] is False
    assert doc_deg["governance"]["active_factor_count"] == 4
    assert "peer_convergence" in doc_deg["governance"]["degraded_factors"]

    stale_ref = days[-1] + timedelta(days=MAX_STALENESS_DAYS + 3)
    doc_blind = compute_ashare_stock_forecast(root_deg, slug, auto_fetch=False, reference_date=stale_ref)
    assert doc_blind["governance"]["blind"] is True
    assert doc_blind["latest"]["buy_flag"] == 0
    assert doc_blind["latest"]["prob_up_5d"] is None
    assert doc_blind["risk_wall"]["recommended_max_position_pct"] == 0.0


def test_changxin_ipo_lockup_gate_and_real_db_honest_hits_and_misses() -> None:
    cx_cfg = STOCK_CONFIGS["changxin"]
    assert _lockup_veto_at(date(2027, 1, 20), cx_cfg) is True
    assert _lockup_veto_at(date(2027, 1, 27), cx_cfg) is True
    assert _lockup_veto_at(date(2026, 12, 21), cx_cfg) is False

    assert "/stock_desk.css" not in ASSET_FILES
    assert "/stock_desk.js" not in ASSET_FILES
    assert not (REPO_ROOT / "web" / "stock_desk.css").exists()
    assert not (REPO_ROOT / "web" / "stock_desk.js").exists()

    all_slug_codes = tuple((slug, cfg["code"]) for slug, cfg in STOCK_CONFIGS.items())
    assert len(all_slug_codes) == 23
    points_text = (REPO_ROOT / "web" / "points.html").read_text(encoding="utf-8")
    header_html = points_text.split("</header>")[0]
    for slug, code in all_slug_codes:
        assert resolve_stock_slug(slug) == slug
        assert resolve_stock_slug(code) == slug
        assert PAGES.get(f"/{slug}") == "web/points.html"
        assert LEGACY.get(f"/{code}") == f"/{slug}"
        assert not (REPO_ROOT / "web" / f"{slug}.html").exists()
        assert f'"/{slug}": "{slug}"' in points_text
        assert f'data-market="{slug}"' not in header_html

    for other_html in ("index.html", "sim.html", "agent.html"):
        text = (REPO_ROOT / "web" / other_html).read_text(encoding="utf-8")
        for slug, code in all_slug_codes:
            assert f"/{slug}" not in text
            assert code not in text

    if (REPO_ROOT / "data" / "forecast.db").is_file():
        for slug, _ in all_slug_codes:
            doc = compute_ashare_stock_forecast(REPO_ROOT, slug, auto_fetch=False)
            sh = doc["summary"]["holdout"]
            assert sh["signals"] >= 10
            assert sh["hits"] > 0
            assert sh["misses"] > 0
            assert sh["hits"] + sh["misses"] == sh["signals"]
            assert 0.35 <= sh["hit"] <= 0.88
            rs = doc["range_summary"]["holdout"]["high"]["total"]
            assert rs["signals"] >= 15
            assert 0.50 <= rs["rate_1_3"] <= rs["rate_1_5"] <= 0.96
            assert rs["hits_1_5"] + rs["misses"] == rs["signals"]
            sa = doc["sector_analysis"]
            pa = doc["peer_analysis"]
            last_closed_day = [d for d, cl in zip(doc["time"], doc["is_closed"]) if cl == 1][-1]
            assert sa["as_of"] == last_closed_day
            assert len(sa["benchmarks"]) >= 3
            assert len(pa["peers"]) >= 2
            assert pa["summary"]["peer_count"] == len(pa["peers"])


def test_all_six_stocks_persisted_in_sqlite_signals_table(tmp_path: Path) -> None:
    from forecast_log.db import connect, db_path
    from forecast_log.stock_signals import compute_stock_forecast

    days = _make_weekdays(date(2025, 2, 3), 160)
    _seed_stock_universe(tmp_path, "xiangnong", days)
    doc = compute_stock_forecast(tmp_path, "xiangnong", auto_fetch=False, persist_signals=True)
    assert doc["storage"]["database"] == "data/forecast.db"
    assert doc["storage"]["tables"] == ["bars", "signals"]

    conn = connect(db_path(tmp_path))
    try:
        tables = sorted(r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall())
        assert tables == ["agent_eval", "bars", "chat_messages", "news", "news_labels", "signals"]
        cnt = conn.execute("SELECT COUNT(*) AS c FROM signals WHERE market = 'xiangnong'").fetchone()["c"]
        assert cnt == len(doc["time"])
    finally:
        conn.close()
