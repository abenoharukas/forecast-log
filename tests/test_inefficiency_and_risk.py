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


def test_staleness_cap_unclosed_rejection_and_post_warmup_factor_renormalization(tmp_path: Path):
    import json
    import shutil
    import subprocess
    from forecast_log import cross

    start = date(2025, 1, 1)
    # 1. Unclosed-only bars must NEVER leak through `_aligned`
    unclosed_only = Series(
        "^VIX",
        "America/New_York",
        "2025-01-05T10:00:00-05:00",
        (Bar(start, 22.5, is_closed=False),),
    )
    al_unclosed = cross._aligned(np.array([np.datetime64(start + timedelta(days=1))]), unclosed_only)
    assert math.isnan(float(al_unclosed[0]))

    # 2. Staleness cap: <= 14 calendar days (holiday gap) carries prior close; > 14 days expires to NaN
    closed_one = Series(
        "^VIX",
        "America/New_York",
        "2025-01-05T17:00:00-05:00",
        (Bar(start, 19.0, is_closed=True),),
    )
    q_dates = np.array([
        np.datetime64(start + timedelta(days=11)),  # 11d Spring Festival / National Day gap -> valid
        np.datetime64(start + timedelta(days=14)),  # 14d boundary -> valid
        np.datetime64(start + timedelta(days=15)),  # 15d stale -> NaN (Fail-Closed)
    ])
    al_stale = cross._aligned(q_dates, closed_one)
    assert float(al_stale[0]) == 19.0
    assert float(al_stale[1]) == 19.0
    assert math.isnan(float(al_stale[2]))

    # 3. Post-warmup composite renormalization: 1 stale factor -> average remaining 4; >=2 stale -> Fail-Closed NaN
    n_days = 420
    days = [start + timedelta(days=i) for i in range(n_days)]
    rng = np.random.default_rng(7)
    ndx_bars = tuple(Bar(d, 15000.0 + i * 3.0, open=15000.0 + i * 3.0, is_closed=True) for i, d in enumerate(days))
    upsert_series(tmp_path, Series("^NDX", "America/New_York", "t", ndx_bars))

    # DXY freezes at day 390 (goes >14d stale by day 406); HYG also freezes at day 400 (goes >14d stale by day 416)
    freeze_cut = {"^TNX": n_days, "DX-Y.NYB": 390, "HYG": 400, "TLT": n_days, "^VIX": n_days}
    js_payload: dict[str, list[dict]] = {}
    for sym, cut in freeze_cut.items():
        base = 4.2 if sym == "^TNX" else (18.0 if sym == "^VIX" else 100.0)
        vals = base + np.cumsum(rng.normal(0.0, 0.05 if sym == "^TNX" else 0.4, size=cut))
        vals = np.maximum(vals, 0.5)
        b_tup = tuple(Bar(days[i], float(vals[i]), is_closed=True) for i in range(cut))
        upsert_series(tmp_path, Series(sym, "America/New_York", "t", b_tup))
        js_payload[sym] = [{"date": days[i].isoformat(), "close": float(vals[i]), "is_closed": 1} for i in range(cut)]

    comp = cross.composite(tmp_path, Series("^NDX", "America/New_York", "t", ndx_bars))
    # Day 385: all 5 factors fresh -> finite
    assert math.isfinite(float(comp[385]))
    # Day 408: DXY is 19d stale (1 of 5 missing), remaining 4 factors fresh -> renormalized finite score!
    assert math.isfinite(float(comp[408]))
    # Verify day 408 equals the exact mean of the 4 active z-score legs (not diluted by 0.0 imputation!)
    dates_np = np.array([np.datetime64(d) for d in days])
    legs = [
        sign * cross.expanding_z(cross._leg(cross._prices(tmp_path, s, dates_np, strict_before=True), how))
        for s, how, sign in cross.FACTORS
    ]
    active_408 = [float(leg[408]) for leg in legs if math.isfinite(float(leg[408]))]
    assert len(active_408) == 4
    assert abs(float(comp[408]) - float(np.mean(active_408))) < 1e-12
    # Day 418: both DXY (29d) and HYG (19d) are stale -> only 3/5 factors remain -> Fail-Closed NaN!
    assert math.isnan(float(comp[418]))

    # 4. Verify Node Worker `deploy/signals.mjs::computeComposite` matches Python bit-for-bit on partial & stale days
    node_bin = shutil.which("node") or ("/opt/homebrew/bin/node" if Path("/opt/homebrew/bin/node").is_file() else None)
    if node_bin:
        in_json = tmp_path / "factors.json"
        in_json.write_text(
            json.dumps({"dates": [d.isoformat() for d in days], "factors": js_payload}),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [
                node_bin,
                "--input-type=module",
                "-e",
                f"""
                import fs from "node:fs";
                import {{ computeComposite }} from "./deploy/signals.mjs";
                const d = JSON.parse(fs.readFileSync({json.dumps(str(in_json))}, "utf8"));
                const m = new Map(Object.entries(d.factors));
                const out = computeComposite(d.dates, m);
                console.log(JSON.stringify([out[385], out[408], Number.isNaN(out[418])]));
                """,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        js_385, js_408, js_418_nan = json.loads(proc.stdout.strip())
        assert abs(float(js_385) - float(comp[385])) < 1e-9
        assert abs(float(js_408) - float(comp[408])) < 1e-9
        assert js_418_nan is True


def test_blind_sensors_and_stale_feeds_fail_closed_in_risk_wall_and_helpers(tmp_path: Path):
    from forecast_log.highfreq import compute_ssec_rzrq_features

    start = date(2026, 9, 1)
    dts = [(start + timedelta(days=i)).isoformat() for i in range(45)]

    # 1. Missing volume -> VSUMD5 is NaN (never fake 0.0)
    bad_vol = np.array([100.0, 95.0, math.nan, 90.0, 85.0, 80.0, 75.0, math.nan], dtype=float)
    vs_blind = compute_qlib_vsumd5(dts[:8], bad_vol, ["9999-12-31"])
    assert math.isnan(float(vs_blind[0]))

    # 2. Cross-asset basket: 6 of 8 active -> renormalizes cleanly; <5 of 8 active or >14d stale -> NaN (never fake 0.25)
    base_path = 100.0 * np.exp(np.cumsum(np.where(np.arange(45) % 2 == 0, 0.02, -0.018)))
    order8 = ("A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7")
    basket6 = {f"A{k}": (dts, base_path * (1.0 + 0.0002 * k)) for k in range(6)}  # 2 missing, 6 active (>=60%)
    ed6, fu6 = compute_vibe_fused_regime([dts[-1]], basket6, order8)
    assert math.isfinite(float(ed6[0])) and fu6[0] == 1.0

    basket3 = {f"A{k}": (dts, base_path * (1.0 + 0.0002 * k)) for k in range(3)}  # only 3 of 8 active -> BLIND
    ed3, _ = compute_vibe_fused_regime([dts[-1]], basket3, order8)
    assert math.isnan(float(ed3[0]))

    ed_stale, _ = compute_vibe_fused_regime([(start + timedelta(days=70)).isoformat()], basket6, order8)
    assert math.isnan(float(ed_stale[0]))

    # 3. Stale RZRQ margin balance (>19d behind eval date) -> NaN (never fake 0.0)
    rz_bal = np.linspace(15000.0, 14000.0, 45)
    rz5_stale, rz20_stale = compute_ssec_rzrq_features([(start + timedelta(days=80)).isoformat()], dts, rz_bal)
    assert math.isnan(float(rz5_stale[0])) and math.isnan(float(rz20_stale[0]))

    # 4. Risk Wall: missing High/Low on latest bar triggers CAUTION_BLIND_SENSOR & <=35% cap
    bars_no_hl = tuple(
        Bar(
            start + timedelta(days=i),
            close=500.0 + (i % 3) * 1.5,
            open=500.0,
            high=None if i == 29 else 503.0,
            low=None if i == 29 else 498.0,
            volume=10_000_000,
            is_closed=True,
        )
        for i in range(30)
    )
    upsert_series(tmp_path, Series("SPY", "America/New_York", "t", bars_no_hl))
    rw_no_hl = evaluate_risk_wall(tmp_path, "spy", high_freq_signal="BUY", low_freq_signal="BUY")
    assert rw_no_hl is not None
    assert rw_no_hl["blind_tripped"] is True
    assert "ohlc_high_low_missing" in rw_no_hl["blind_reasons"]
    assert rw_no_hl["verdict"] == "CAUTION_BLIND_SENSOR"
    assert rw_no_hl["recommended_size_pct"] <= 35.0

    # 5. Risk Wall: stale ^SKEW (>14d behind SPY) triggers CAUTION_BLIND_SENSOR & <=35% cap
    bars_clean = tuple(
        Bar(
            start + timedelta(days=i),
            close=500.0 + (i % 2) * 1.5,
            open=500.0,
            high=502.0,
            low=498.5,
            volume=10_000_000,
            is_closed=True,
        )
        for i in range(30)
    )
    upsert_series(tmp_path, Series("SPY", "America/New_York", "t", bars_clean))
    upsert_series(
        tmp_path,
        Series("^SKEW", "America/New_York", "t", (Bar(start + timedelta(days=5), 130.0, is_closed=True),)),
    )
    rw_stale_skew = evaluate_risk_wall(tmp_path, "spy", high_freq_signal="BUY", low_freq_signal="HOLD")
    assert rw_stale_skew is not None
    assert rw_stale_skew["blind_tripped"] is True
    assert "skew_sensor_stale" in rw_stale_skew["blind_reasons"]
    assert rw_stale_skew["verdict"] == "CAUTION_BLIND_SENSOR"
    assert rw_stale_skew["recommended_size_pct"] <= 35.0

    # 6. Risk Wall: stale target series (>14d behind reference_date) freezes recommended size to 0%
    rw_stale_tgt = evaluate_risk_wall(
        tmp_path,
        "spy",
        high_freq_signal="BUY",
        low_freq_signal="BUY",
        reference_date=start + timedelta(days=50),
    )
    assert rw_stale_tgt is not None
    assert rw_stale_tgt["verdict"] == "BLIND_DATA_STALE"
    assert rw_stale_tgt["recommended_size_pct"] == 0.0
