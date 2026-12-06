"""End-to-end tests for pure-NumPy A100 Champion V3 model loading, OOS integrity, and API wiring."""
from __future__ import annotations

from pathlib import Path
import sys

from forecast_log import champion, sniper
from forecast_log.artifacts_db import load_cross_market
from forecast_log.bars import has_series
from forecast_log.signal_detail import load_signal_detail

ROOT = Path(__file__).resolve().parents[1]


def _have_full_db() -> bool:
    return (
        load_cross_market(ROOT, "ndx") is not None
        and has_series(ROOT, "SPY")
        and has_series(ROOT, "QQQ")
        and has_series(ROOT, "000001.SS")
    )


def test_champion_weights_load_pure_numpy_without_ml_frameworks():
    weights = champion.load_weights()
    assert weights is not None
    assert len(weights["nets"]) == 4
    assert len(weights["lgbs"]) == 4
    assert len(weights["xgbs"]) == 4
    assert len(weights["tab_cols"]) == 44
    assert len(weights["seq_cols"]) == 19
    assert len(weights["oos_lookup"]) > 8000
    # Verify heavy GPU training libraries are NOT imported at runtime
    for forbidden in ("torch", "lightgbm", "xgboost", "catboost"):
        assert forbidden not in sys.modules


def test_champion_cross_market_enrichment_and_oos_precision():
    if not _have_full_db():
        return

    status = champion.champion_status_payload(ROOT)
    assert status["ok"] is True
    assert status["runtime"] == "pure_numpy_stdlib"

    for mkt in ("spy", "qqq", "ssec"):
        assert mkt in status["markets"]
        m_stat = status["markets"][mkt]
        assert 0.05 < m_stat["p_up_5d"] < 0.95
        assert 0.05 < m_stat["p_up_3d"] < 0.95
        assert m_stat["signal"] in ("STRONG_BUY", "BUY", "HOLD", "SELL")
        assert m_stat["high_freq_signal"] in ("BUY", "HOLD", "SELL")
        assert m_stat["low_freq_signal"] in ("BUY", "HOLD", "SELL")

        doc = load_cross_market(ROOT, mkt)
        assert doc is not None
        assert "champion" in doc
        ch = doc["champion"]
        n = len(doc["time"])
        assert len(ch["p_up_5d"]) == n
        assert len(ch["p_up_3d"]) == n
        assert len(ch["buy_flag"]) == n
        assert len(ch["resonance_buy_flag"]) == n
        assert len(ch["sell_flag"]) == n

        # Never fire BUY and SELL simultaneously on the same day
        assert all(not (b and s) for b, s in zip(ch["buy_flag"], ch["sell_flag"]))

        # Verify 2015+ out-of-sample 5-day precision exceeds 67% across all 3 markets
        oos_outcomes = [
            int(doc["outcome"][i])
            for i in range(n)
            if doc["time"][i] >= "2015-01-01" and doc["outcome"][i] is not None and ch["buy_flag"][i] == 1
        ]
        assert len(oos_outcomes) >= 250
        oos_hit = sum(oos_outcomes) / len(oos_outcomes)
        assert oos_hit >= 0.67, f"{mkt} OOS hit rate {oos_hit:.4f} below 0.67"

        # Verify V4 Ultra-Low-Frequency Sniper OOS precision & d3/d5 take-profit win rate
        sw = sniper.load_sniper_weights()
        assert sw is not None
        assert len(ch["sniper_buy_flag"]) == n
        assert len(ch["sniper_sell_flag"]) == n
        assert all(not (b and s) for b, s in zip(ch["sniper_buy_flag"], ch["sniper_sell_flag"]))

        sniper_hits5 = [
            int(doc["outcome"][i])
            for i in range(n)
            if doc["time"][i] >= "2015-01-01" and doc["outcome"][i] is not None and ch["sniper_buy_flag"][i] == 1
        ]
        sniper_hits35 = [
            1 if (doc["outcome"][i] == 1 or doc["hit3"][i] == 1) else 0
            for i in range(n)
            if doc["time"][i] >= "2015-01-01" and doc["outcome"][i] is not None and ch["sniper_buy_flag"][i] == 1
        ]
        assert 20 <= len(sniper_hits5) <= 60
        min_5d = 0.71 if mkt == "ssec" else 0.80
        assert sum(sniper_hits5) / len(sniper_hits5) >= min_5d
        assert sum(sniper_hits35) / len(sniper_hits35) >= 0.82


def test_signal_detail_includes_champion_popover_row():
    if not _have_full_db():
        return

    detail = load_signal_detail(ROOT, market="qqq", date_str="2026-12-03", fetch_poly=False)
    assert detail is not None and detail["ok"] is True
    assert detail["champion"] is not None
    assert 0.05 < detail["champion"]["p_up_5d"] < 0.95
    factors = detail["cross_factors"]
    assert len(factors) >= 1
    first = factors[0]
    assert first["symbol"] == "A100·AI"
    assert "5d看涨" in first["metric"]


def test_points_html_exposes_high_and_low_frequency_modes():
    html = (ROOT / "web" / "points.html").read_text(encoding="utf-8")
    assert 'data-engine="high"' in html
    assert 'data-engine="low"' in html
    assert ">高频模式<" in html
    assert ">低频模式<" in html
    # High-frequency mode is active by default so the chart isn't sparse on load
    assert 'class="toggle active" type="button" data-engine="high"' in html
