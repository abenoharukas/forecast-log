"""Tests for 4-Family Forced-Flow Inefficiency Attribution, Deterministic Risk Wall,
Read-Only Trial Verifier, and 100-Run Offline-vs-Live BSQ Fuzz Parity.
"""

from __future__ import annotations

from datetime import date, timedelta
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from forecast_log import inefficiency
from forecast_log.bars import Bar, Series
from forecast_log.db import save_news_fetch, upsert_series
from forecast_log.highfreq import (
    _eval_bsq_tokens as runtime_eval_bsq,
    compute_qlib_vsumd5,
    compute_vibe_fused_regime,
)
from forecast_log.risk_wall import classify_sharpe_decay, evaluate_risk_wall
import ml_train_v6_kronos as v6t
import verify_trials


def test_noise_filter_drops_crypto_crime_and_stock_recaps_but_keeps_forced_flow(tmp_path: Path):
    noisy_and_real = [
        "Balochistan Liberation Front gunmen open fire and take hostages at mine",
        "Bitcoin trades below $41,000, cut in half in one month",
        "Stocks fall as investors await key inflation report next week",
        "Futures little changed as Wall Street digests mixed commentary",
        "Margin call wave triggers forced liquidation across leveraged equity funds",
        "汇金公司增持四大宽基ETF，单日放量护盘逾百亿",
    ]
    kept, dropped = inefficiency.filter_actionable_titles(noisy_and_real)
    assert len(dropped) == 4
    assert len(kept) == 2

    scan = inefficiency.scan_forced_mechanisms(noisy_and_real)
    assert scan["noise_filtered"] == 4
    assert scan["actionable"] is True
    assert scan["primary_family"] == "forced_flow"
    assert "无" not in scan["forced_actor"]

    # Pure noise day skips LLM calls entirely with zero token usage
    day_iso = "2026-12-06"
    save_news_fetch(
        tmp_path,
        {
            "as_of": day_iso,
            "source": "wiki",
            "fetched_at": "2026-12-06T03:00:00+00:00",
            "documents": [
                {"id": "1", "published_at": day_iso, "title": noisy_and_real[0]},
                {"id": "2", "published_at": day_iso, "title": noisy_and_real[1]},
                {"id": "3", "published_at": day_iso, "title": noisy_and_real[2]},
            ],
        },
    )
    st = inefficiency.run_attribution(
        tmp_path,
        [date.fromisoformat(day_iso)],
        "deepseek-chat",
        llm=None,  # Must not even instantiate LLM when 100% pre-filtered as noise!
    )
    assert st["days"] == 1
    loaded = inefficiency.load_model_attributions(tmp_path, "deepseek")
    assert loaded[day_iso]["actionable"] is False
    assert loaded[day_iso]["primary_family"] == "noise"


def test_deterministic_risk_wall_quarter_kelly_and_vol_spike_gate(tmp_path: Path):
    start = date(2026, 10, 1)
    # 1. Calm volatility regime (~0.5% daily moves)
    calm_bars = tuple(
        Bar(
            start + timedelta(days=i),
            close=500.0 + (i % 2) * 2.0,
            open=500.0,
            high=502.5,
            low=498.5,
            volume=10_000_000,
            is_closed=True,
        )
        for i in range(30)
    )
    upsert_series(tmp_path, Series("SPY", "America/New_York", "2026-11-15T00:00:00Z", calm_bars))
    rw_calm_hold = evaluate_risk_wall(tmp_path, "spy", high_freq_signal="HOLD", low_freq_signal="HOLD")
    assert rw_calm_hold is not None
    assert rw_calm_hold["recommended_size_pct"] == 0.0
    assert rw_calm_hold["active_cap_if_triggered_pct"] >= 50.0

    rw_calm_buy = evaluate_risk_wall(tmp_path, "spy", high_freq_signal="BUY", low_freq_signal="HOLD")
    assert rw_calm_buy is not None
    assert rw_calm_buy["recommended_size_pct"] >= 50.0
    assert rw_calm_buy["verdict"] == "OK"

    # 2. High volatility turmoil (~3.5% daily swings + SKEW = 152 tail warning) -> shrinks size & trips <=30% cap
    wild_bars = tuple(
        Bar(
            start + timedelta(days=i),
            close=500.0 * (1.035 if i % 2 == 0 else 0.965),
            open=500.0,
            high=522.0,
            low=480.0,
            volume=35_000_000,
            is_closed=True,
        )
        for i in range(30)
    )
    upsert_series(tmp_path, Series("SPY", "America/New_York", "2026-11-15T00:00:00Z", wild_bars))
    upsert_series(
        tmp_path,
        Series("^SKEW", "America/New_York", "2026-11-15T00:00:00Z", (Bar(start + timedelta(days=29), 152.0, is_closed=True),)),
    )
    rw_wild_buy = evaluate_risk_wall(tmp_path, "spy", high_freq_signal="BUY", low_freq_signal="HOLD")
    assert rw_wild_buy is not None
    assert rw_wild_buy["vol_spike_tripped"] is True
    assert rw_wild_buy["recommended_size_pct"] <= 30.0
    assert rw_wild_buy["recommended_size_pct"] < rw_calm_buy["recommended_size_pct"]
    assert rw_wild_buy["decay_signal"] in ("HEALTHY", "WARNING", "DECAYED", "CRITICAL")

    # 3. Verify DecayEvaluator thresholds & FUSED cross-asset correlation Schmitt-trigger hysteresis
    assert classify_sharpe_decay(0.85, 1.0)[0] == "HEALTHY"
    assert classify_sharpe_decay(0.55, 1.0)[0] == "WARNING"
    assert classify_sharpe_decay(0.35, 1.0)[0] == "DECAYED"
    assert classify_sharpe_decay(0.15, 1.0)[0] == "CRITICAL"

    dts = [(start + timedelta(days=i)).isoformat() for i in range(45)]
    base_path = 100.0 * np.exp(np.cumsum(np.where(np.arange(45) % 2 == 0, 0.02, -0.018)))
    fused_basket = {f"A{k}": (dts, base_path * (1.0 + 0.0001 * k)) for k in range(5)}
    ed_arr, fu_arr = compute_vibe_fused_regime(["9999-12-31"], fused_basket, ("A0", "A1", "A2", "A3", "A4"))
    assert ed_arr[0] >= 0.90 and fu_arr[0] == 1.0
    vs_neg = compute_qlib_vsumd5(dts[:10], np.array([100, 95, 90, 85, 80, 75, 70, 65, 60, 55], dtype=float), ["9999-12-31"])
    assert abs(vs_neg[0] - (-1.0)) < 1e-9


def test_fuzz_parity_100_random_paths_training_vs_runtime_bsq():
    """Fuzz-test offline `ml_train_v6_kronos` vs live `highfreq._eval_bsq_tokens` & trajectory math on 100 random paths."""
    rng = np.random.default_rng(20261219)
    for trial in range(100):
        n = int(rng.integers(32, 65))
        dates = [(date(2025, 1, 1) + timedelta(days=i)).isoformat() for i in range(n)]
        rets = rng.normal(0.0, 0.022, size=n)
        # Inject occasional +-12% flash gap and zero-range halt bar
        rets[int(rng.integers(5, n - 2))] = float(rng.choice([-0.12, 0.12]))
        c = 100.0 * np.exp(np.cumsum(rets))
        o = c * np.exp(rng.normal(0.0, 0.008, size=n))
        h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0.0, 0.01, size=n)))
        l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0.0, 0.01, size=n)))
        halt_i = int(rng.integers(10, n - 3))
        o[halt_i] = h[halt_i] = l[halt_i] = c[halt_i]
        v = rng.uniform(1e5, 5e7, size=n)
        if trial % 3 == 0:
            v[int(rng.integers(2, n - 5))] = 0.0  # missing/zero volume shock

        # Append trailing `next_open` slot (o[-1] = NaN, evaluating purely on `< n` closed bars)
        dates_ext = dates + ["9999-12-31"]
        o_ext = np.append(o, math.nan)
        h_ext = np.append(h, c[-1])
        l_ext = np.append(l, c[-1])
        c_ext = np.append(c, c[-1])
        v_ext = np.append(v, math.nan)

        cd = v6t.compute_symbol_kronos_arrays(dates_ext, o_ext, h_ext, l_ext, c_ext, v_ext)
        assert np.all(np.isfinite(cd["kseq"]))
        assert np.all(np.isfinite(cd["kvec"]))
        assert np.all(np.isfinite(cd["micro"]))

        # Verify bit-identical BSQ token lookup between training `eval_bsq_tokens` and runtime `_eval_bsq_tokens`
        for dim in (26, 22):
            K = cd["kseq"] if dim == 26 else cd["kvec"]
            mean = rng.normal(0.0, 0.5, size=dim).astype(np.float32)
            proj = rng.normal(0.0, 1.0, size=(dim, 6)).astype(np.float32)
            table = rng.uniform(0.4, 0.85, size=64).astype(np.float32)
            p_train = v6t.eval_bsq_tokens(K, mean, proj, table)
            p_runtime = runtime_eval_bsq(K, {"mean": mean, "proj": proj, "table": table}, 0.55)
            assert np.max(np.abs(p_train - p_runtime)) < 1e-9


def test_read_only_verifier_passes_ledger_and_v6_oos():
    if not (ROOT / "data" / "forecast.db").is_file():
        return
    res = verify_trials.verify_v6_oos(ROOT)
    assert res["ledger"]["total_trials"] >= 19
    assert res["ledger"]["t_bar"] >= 3.00
    for mkt in ("spy", "qqq", "ssec"):
        v = res["markets"][mkt]
        assert v["verdict"] in ("[ACCEPTED]", "[ACCEPTED_CLUSTERED]")
        assert v["t_stat_net_all"] >= res["ledger"]["t_bar"]
        assert v["breakeven_fee_bps"] >= 60.0
        assert v["bootstrap_indep"]["p_value_edge"] < 0.03
        assert set(v["regimes"].keys()) == {"bull_market", "bear_market", "structural"}
        assert v["report_parity_diff_pp"] < 0.25
        assert v["silent_gaps"] == []
    assert res["markets"]["qqq"]["t_stat_net_non_overlap"] >= 3.00
    assert res["markets"]["ssec"]["t_stat_net_non_overlap"] >= 3.00
