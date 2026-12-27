from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from forecast_log.db import get_series
import forecast_log.stock_signals as ss
import run_exit_risk_ablation as lab


def _make_synthetic_doc(
    symbol: str,
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    buy_flags: list[int],
    sell_flags: list[int],
    *,
    slug: str = "syn",
    archetype: str = "tech_high_beta",
    crash_z: list[float | None] | None = None,
) -> dict:
    n = len(closes)
    dates = [f"2024-{(i // 20) + 1:02d}-{(i % 20) + 1:02d}" for i in range(n)]
    cz = crash_z if crash_z is not None else [0.0] * n
    return {
        "slug": slug,
        "symbol": symbol,
        "short_name": slug,
        "currency": "CNY",
        "time": dates,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "summary": {"holdout_from": dates[0]},
        "archetype_model": {"archetype": archetype},
        "champion": {
            "buy_flag": buy_flags,
            "sell_flag": sell_flags,
            "tail_buy_flag": buy_flags,
            "tail_sell_flag": sell_flags,
            "p_up_5d": [0.60] * n,
            "crash_risk_z": cz,
        },
    }


def test_limit_down_blocks_stop_until_first_tradable_bar() -> None:
    """P0 Audit Test 1: Stop triggered on locked A-share limit-down bar cannot fill until unlocked."""
    n = 12
    closes = [100.0, 100.0, 100.0, 90.0, 81.0, 79.0, 80.0, 80.0, 80.0, 80.0, 80.0, 80.0]
    # Days 3 and 4 are one-word -10% limit-down boards on main board (600584.SS); day 5 opens & trades normally at 79.0
    opens = [100.0, 100.0, 100.0, 90.0, 81.0, 79.0, 80.0, 80.0, 80.0, 80.0, 80.0, 80.0]
    highs = [101.0, 101.0, 101.0, 90.0, 81.0, 80.5, 81.0, 81.0, 81.0, 81.0, 81.0, 81.0]
    lows = [99.0, 99.0, 99.0, 90.0, 81.0, 78.0, 79.0, 79.0, 79.0, 79.0, 79.0, 79.0]
    buys = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    sells = [0] * n
    tr_raw = [0.02] * n

    exit_f, exit_r, dyn_w, _ = ss._compute_adaptive_exit_series(
        target_sym="600584.SS",
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
        tr_raw_arr=tr_raw,
        buy_flags=buys,
        sell_flags=sells,
        vol20_ann_col=[0.30] * n,
        crash_risk_z_col=[0.0] * n,
        max_cap=0.18,
        risk_vol_target=0.35,
        crash_damp_z=0.8,
        start_idx=0,
        at_open=False,
    )
    # Must NOT exit on locked limit-down days 3 and 4; must exit on day 5 as deferred stop!
    assert exit_f[3] == 0
    assert exit_f[4] == 0
    assert exit_f[5] == 1
    assert exit_r[5] == "stop_init_atr_deferred"
    assert dyn_w[3] > 0.0 and dyn_w[4] > 0.0 and dyn_w[5] == 0.0


def test_overnight_gap_past_stop_fills_at_realistic_gap_price_and_flags_overrun() -> None:
    """P0 Audit Test 2: Overnight gap past stop fills at post-gap price (never clipped to stop) & logs budget overrun."""
    # ChiNext 20% limit stock (300475.SZ): buys at 100 on day 2, gaps down -15% on day 3 (not -20% limit-down locked)
    opens = [100.0, 100.0, 100.0, 85.0] + [84.0] * 14
    highs = [101.0, 101.0, 101.0, 86.0] + [85.0] * 14
    lows = [99.0, 99.0, 99.0, 83.0] + [83.0] * 14
    closes = [100.0, 100.0, 100.0, 84.0] + [84.0] * 14
    buys = [0, 0, 1] + [0] * 15
    sells = [0] * 18

    doc = _make_synthetic_doc("300475.SZ", opens, highs, lows, closes, buys, sells, slug="xiangnong")
    # 1) Intraday conditional stop at ~6%: Open[3]=85.0 gaps way below ~94.0 stop -> must fill at 85.0, NOT 94.0!
    pol_intra = lab.ExitPolicy("intra", init_atr_mult=2.8, init_min_pct=0.06, init_max_pct=0.14, stop_exec_mode="intraday_low")
    res_intra = lab.simulate_single_stock(doc, pol_intra, entry_mode="tail_close_v4", from_date="2024-01-01", to_date="2024-12-31")
    assert res_intra["gap_throughs"] == 1
    assert len(res_intra["trades"]) == 1
    assert res_intra["trades"][0]["exit_px"] == pytest.approx(85.0)
    assert res_intra["trades"][0]["net_ret_pct"] < -15.0

    # 2) Close-confirmed stop: fills at Close[3]=84.0 and unified portfolio records gap budget overrun!
    pol_close = lab.ExitPolicy("close", init_atr_mult=2.8, init_min_pct=0.06, init_max_pct=0.14, stop_exec_mode="close")
    res_close = lab.simulate_single_stock(doc, pol_close, entry_mode="tail_close_v4", from_date="2024-01-01", to_date="2024-12-31")
    assert res_close["trades"][0]["exit_px"] == pytest.approx(84.0)
    assert res_close["recon_diff"] == pytest.approx(0.0, abs=1e-6)

    sz = lab.PortfolioSizingConfig("rb", mode="risk_budget", max_single_weight=0.22, risk_budget_pct=0.016, sector_cap_weight=0.45)
    port = lab.simulate_unified_portfolio({"xiangnong": doc}, {"xiangnong": res_close}, sz, pol_close, from_date="2024-01-01", to_date="2024-12-31")
    assert port["gap_budget_overruns"] == 1


def test_position_cap_and_sector_cap_never_exceeded() -> None:
    """P0 Audit Test 3: Low ATR or simultaneous same-sector buys never breach single-stock cap or 45% sector cap."""
    n = 18
    # Ultra-low ATR (0.2%): naive 1.6% / 6.0% = 26.7% > max_cap 18%! Must clamp strictly to <= 18% (and <= 18%*0.65 when crash_z >= 0.8)
    closes = [100.0 + 0.05 * i for i in range(n)]
    opens = closes[:]
    highs = [c * 1.001 for c in closes]
    lows = [c * 0.999 for c in closes]
    buys = [0, 1] + [0] * (n - 2)
    sells = [0] * n
    cz = [0.0, 0.2, 0.95] + [0.0] * (n - 3)

    _, _, dyn_w, port_w = ss._compute_adaptive_exit_series(
        target_sym="300475.SZ",
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
        tr_raw_arr=[0.002] * n,
        buy_flags=buys,
        sell_flags=sells,
        vol20_ann_col=[0.10] * n,
        crash_risk_z_col=cz,
        max_cap=0.18,
        risk_vol_target=0.35,
        crash_damp_z=0.8,
        start_idx=0,
        at_open=False,
    )
    assert max(port_w) <= 0.18 + 1e-9
    # On day 2 crash_z=0.95 >= 0.8 -> damped cleanly
    assert port_w[2] <= 0.18 * 0.65 + 1e-4
    assert dyn_w[2] <= 0.25 + 1e-9

    # Unified portfolio sector cap test: 4 tech_high_beta stocks trigger on the exact same day -> total weight <= 45%!
    docs = {}
    runs = {}
    pol = lab.ExitPolicy("champ", init_atr_mult=2.8, init_min_pct=0.06, init_max_pct=0.14)
    for slug in ("xiangnong", "haiguang", "hudian", "tongfu"):
        d = _make_synthetic_doc("300475.SZ", opens, highs, lows, closes, buys, sells, slug=slug, archetype="tech_high_beta")
        docs[slug] = d
        runs[slug] = lab.simulate_single_stock(d, pol, entry_mode="tail_close_v4", from_date="2024-01-01", to_date="2024-12-31")

    sz = lab.PortfolioSizingConfig("rb45", mode="risk_budget", max_single_weight=0.22, risk_budget_pct=0.016, sector_cap_weight=0.45)
    port = lab.simulate_unified_portfolio(docs, runs, sz, pol, from_date="2024-01-01", to_date="2024-12-31")
    total_entry_w = sum(t["weight_at_entry"] for t in port["port_trades"])
    assert total_entry_w <= 0.45 + 1e-6


def test_chandelier_profit_ratchet_and_daily_ohlc_ambiguity() -> None:
    """Verifies Chandelier ratchet locks +55%->crash round-trips while OHLC ambiguity takes conservative stop first."""
    # 1) Round-trip protection: 100 -> 155 (+55%), then collapses to 78 (-22%). Must lock profit via stop_chandelier_trail!
    closes = [100.0, 100.0, 112.0, 128.0, 145.0, 155.0, 134.0, 115.0, 95.0, 78.0]
    n = len(closes)
    buys = [0, 1] + [0] * (n - 2)
    sells = [0] * n
    exit_f, exit_r, _, _ = ss._compute_adaptive_exit_series(
        target_sym="688525.SS",
        opens=closes,
        highs=[c * 1.01 for c in closes],
        lows=[c * 0.99 for c in closes],
        closes=closes,
        tr_raw_arr=[0.035] * n,
        buy_flags=buys,
        sell_flags=sells,
        vol20_ann_col=[0.40] * n,
        crash_risk_z_col=[0.0] * n,
        max_cap=0.18,
        risk_vol_target=0.35,
        crash_damp_z=0.8,
        start_idx=0,
        at_open=False,
    )
    assert 1 in exit_f
    ex_i = exit_f.index(1)
    assert exit_r[ex_i] == "stop_chandelier_trail"
    assert closes[ex_i] >= 130.0  # Locked >= +30% gain instead of riding down to 78 (-22%)!

    # 2) Daily OHLC ambiguity: on day 2 after buying at 100, High=115 (+15% > breakeven trigger) AND Low=90 (-10% < stop)!
    opens2 = [100.0] * 16
    closes2 = [100.0] * 16
    highs2 = [101.0, 101.0, 115.0] + [101.0] * 13
    lows2 = [99.0, 99.0, 90.0] + [99.0] * 13
    buys2 = [0, 1] + [0] * 14
    doc_amb = _make_synthetic_doc("300475.SZ", opens2, highs2, lows2, closes2, buys2, [0] * 16, slug="xiangnong")
    pol_amb = lab.ExitPolicy(
        "amb", init_atr_mult=2.8, init_min_pct=0.06, init_max_pct=0.14,
        be_trigger_atr=2.2, trail_trigger_atr=3.2, stop_exec_mode="intraday_low",
    )
    res_amb = lab.simulate_single_stock(doc_amb, pol_amb, entry_mode="tail_close_v4", from_date="2024-01-01", to_date="2024-12-31")
    assert res_amb["ambiguous_bars"] == 1
    assert res_amb["trades"][0]["exit_reason"] == "stop_init_atr"
    assert res_amb["trades"][0]["net_ret_pct"] < -5.5


def test_regime_v2_bear_fast_lock_sniper_filter_and_dividend_no_stagnation() -> None:
    """Verifies v2 regime rules: bear preserves user HF buys (never overrides to sniper) & caps bounce trail trigger; weak sector enters at 50% instead of blocking; dividend disables 15d stagnation."""
    # 1) Bear downtrend: 65 bars falling from 140 -> 80 so C < MA60, MA20 < MA60, and MA60 slope < -0.5%.
    # Bar 65 has HF buy=1, sniper=0 (MUST NOT be blocked!). Bar 65 enters at ~80.2 with high ATR=7.5%,
    # bounces +16% to 93.0 (which old v1 missed because 3.2*7.5%=24%!), then drops to 81.0 -> must lock profit via stop_chandelier_trail!
    bear_prefix = [140.0 - 0.92 * i for i in range(66)]  # index 65 is ~80.2
    tail_closes = [80.0, 80.0, 86.0, 93.0, 86.0, 81.0]
    closes = bear_prefix + tail_closes
    n = len(closes)
    buys = [0] * n
    snipers = [0] * n
    buys[65] = 1      # Non-sniper HF buy in bear regime -> MUST be honored!
    buys[67] = 1
    snipers[67] = 1

    exit_f, exit_r, dyn_w, _ = ss._compute_adaptive_exit_series(
        target_sym="002384.SZ",
        opens=closes,
        highs=[c * 1.02 for c in closes],
        lows=[c * 0.98 for c in closes],
        closes=closes,
        tr_raw_arr=[0.075] * n,
        buy_flags=buys,
        sell_flags=[0] * n,
        vol20_ann_col=[0.65] * n,
        crash_risk_z_col=[0.0] * n,
        max_cap=0.18,
        risk_vol_target=0.35,
        crash_damp_z=0.8,
        start_idx=20,
        at_open=False,
        sniper_buy_flags=snipers,
        is_dividend_stock=False,
    )
    assert dyn_w[65] > 0.0 and dyn_w[65] <= 0.55  # Bear HF buy honored with position cap <= 55%
    assert exit_f[71] == 1
    assert exit_r[71] == "stop_chandelier_trail"

    # 1b) Weak-sector entry must NOT block the buy; it enters at 50% half-position instead.
    rot_blk = [0] * n
    rot_blk[65] = 1
    pos_frac_r: list[float] = []
    _ef_r, _er_r, dyn_w_r, _pw_r = ss._compute_adaptive_exit_series(
        target_sym="002384.SZ",
        opens=closes,
        highs=[c * 1.02 for c in closes],
        lows=[c * 0.98 for c in closes],
        closes=closes,
        tr_raw_arr=[0.075] * n,
        buy_flags=buys,
        sell_flags=[0] * n,
        vol20_ann_col=[0.65] * n,
        crash_risk_z_col=[0.0] * n,
        max_cap=0.18,
        risk_vol_target=0.35,
        crash_damp_z=0.8,
        start_idx=20,
        at_open=False,
        sniper_buy_flags=snipers,
        is_dividend_stock=False,
        rot_entry_block_col=rot_blk,
        pos_frac_out=pos_frac_r,
    )
    assert dyn_w_r[65] > 0.0
    assert pos_frac_r[65] == (0.5 if ss.ADAPTIVE_EXIT_POLICY["rot_enabled"] else 1.0)

    # 2) Dividend slow-bull stock: underwater slightly below MA20 for 22 days without hitting stop -> must NOT trigger time_stagnation!
    div_closes = [100.0] * 10 + [100.0] + [98.5] * 25
    m = len(div_closes)
    div_buys = [0] * m
    div_buys[10] = 1
    div_ef, div_er, div_dw, _ = ss._compute_adaptive_exit_series(
        target_sym="601872.SS",
        opens=div_closes,
        highs=[c * 1.005 for c in div_closes],
        lows=[c * 0.995 for c in div_closes],
        closes=div_closes,
        tr_raw_arr=[0.018] * m,
        buy_flags=div_buys,
        sell_flags=[0] * m,
        vol20_ann_col=[0.20] * m,
        crash_risk_z_col=[0.0] * m,
        max_cap=0.22,
        risk_vol_target=0.35,
        crash_damp_z=0.8,
        start_idx=0,
        at_open=False,
        sniper_buy_flags=div_buys,
        is_dividend_stock=True,
    )
    assert sum(div_ef) == 0
    assert "time_stagnation" not in div_er
    assert div_dw[-1] > 0.0


@pytest.mark.skipif(not (REPO_ROOT / "data" / "forecast.db").is_file(), reason="forecast.db not present")
@pytest.mark.parametrize("slug", ["dongshan", "xiangnong", "changjiang", "zhaoshang", "minimax", "fenghua"])
def test_python_and_worker_js_adaptive_exit_zero_diff_parity(slug: str) -> None:
    """Verifies 100% zero-diff parity between Python stock_signals.py and Cloudflare Worker deploy/stock_signals.mjs."""
    syms = ss.required_symbols_for_stock(slug)
    rows_by_sym = {sym: ss._closed_rows_from_series(get_series(REPO_ROOT, sym)) for sym in syms}
    cal = ss._load_calendar_strings(REPO_ROOT)

    py_doc = ss.compute_stock_signals_from_rows(
        slug,
        rows_by_sym,
        calendar=cal,
        reference_date_iso="2026-12-24",
    )

    js_code = """
import fs from "node:fs";
import { computeStockSignalsFromRows } from "./deploy/stock_signals.mjs";
const payload = JSON.parse(fs.readFileSync(0, "utf8"));
const out = computeStockSignalsFromRows(payload.slug, payload.rows_by_sym, {
  calendar: payload.cal,
  referenceDateIso: "2026-12-24",
});
process.stdout.write(JSON.stringify({
  risk_wall: out.risk_wall,
  exit_policy: out.champion.exit_policy,
  regime_code: out.champion.regime_code,
  exit_flag: out.champion.exit_flag,
  exit_reason: out.champion.exit_reason,
  tail_exit_flag: out.champion.tail_exit_flag,
  tail_exit_reason: out.champion.tail_exit_reason,
  dyn_weight: out.champion.dyn_weight,
  tail_dyn_weight: out.champion.tail_dyn_weight,
  portfolio_weight: out.champion.portfolio_weight,
  tail_portfolio_weight: out.champion.tail_portfolio_weight,
  trim_flag: out.champion.trim_flag,
  pos_frac: out.champion.pos_frac,
  tail_trim_flag: out.champion.tail_trim_flag,
  tail_pos_frac: out.champion.tail_pos_frac,
  rot_entry_block: out.champion.rot_entry_block,
  rot_hold_weak: out.champion.rot_hold_weak,
  sector_rotation: out.sector_rotation,
}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_code],
        input=json.dumps({"slug": slug, "rows_by_sym": rows_by_sym, "cal": cal}),
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
        check=True,
    )
    js_out = json.loads(proc.stdout)
    py_ch = py_doc["champion"]

    assert js_out["risk_wall"] == py_doc["risk_wall"]
    assert js_out["exit_policy"] == py_ch["exit_policy"]
    assert js_out["regime_code"] == py_ch["regime_code"]
    assert js_out["exit_flag"] == py_ch["exit_flag"]
    assert js_out["exit_reason"] == py_ch["exit_reason"]
    assert js_out["tail_exit_flag"] == py_ch["tail_exit_flag"]
    assert js_out["tail_exit_reason"] == py_ch["tail_exit_reason"]
    assert js_out["dyn_weight"] == py_ch["dyn_weight"]
    assert js_out["tail_dyn_weight"] == py_ch["tail_dyn_weight"]
    assert js_out["portfolio_weight"] == py_ch["portfolio_weight"]
    assert js_out["tail_portfolio_weight"] == py_ch["tail_portfolio_weight"]
    assert js_out["trim_flag"] == py_ch["trim_flag"]
    assert js_out["pos_frac"] == py_ch["pos_frac"]
    assert js_out["tail_trim_flag"] == py_ch["tail_trim_flag"]
    assert js_out["tail_pos_frac"] == py_ch["tail_pos_frac"]
    assert js_out["rot_entry_block"] == py_ch["rot_entry_block"]
    assert js_out["rot_hold_weak"] == py_ch["rot_hold_weak"]
    assert js_out["sector_rotation"] == py_doc["sector_rotation"]
    enabled = ss.ADAPTIVE_EXIT_POLICY["rot_enabled"]
    state = py_doc["sector_rotation"]
    assert state["rs_total"] == (4 if enabled else 0)
    assert state["degraded"] is (not enabled)
    assert state["entry_blocked"] is False
    assert state["entry_size_mult"] == (0.5 if py_ch["rot_entry_block"][-1] or py_ch["rot_hold_weak"][-1] else 1.0)


def test_receding_tide_detects_post_surge_rollover_without_false_bull_pullback() -> None:
    """High-altitude receding tide must switch to bear when MA20 & MA60 both roll over after >=65% runup & >=18% drawdown, while preserving bull V-pullbacks where MA60 is still rising."""
    # Case 1: +163.6% runup (55 -> 145), secondary lower high (118 -> 138), then breakdown to 110 (-24.1% off 145 peak):
    # MA20 (132.75) >= MA60 (131.92) (still pre-dead-cross), both MA20 and MA60 slope downward, and Close < MA60
    closes_recede = (
        [55.0] * 15
        + [145.0] * 30
        + [118.0] * 20
        + [138.0] * 15
        + [126.0, 120.0, 116.0, 113.0, 110.0]
    )
    reg_r, ma20_r, ma60_r = ss._compute_stock_regime_col(closes_recede, is_dividend_stock=False)
    assert ma20_r[-1] >= ma60_r[-1], "Test setup should be pre-dead-cross (MA20 >= MA60)"
    assert reg_r[-1] == "bear", "High-altitude receding tide should trigger 'bear' before lagging MA20<MA60 dead cross"

    # Case 2: Steady bull trend (+100% runup 50 -> 100) followed by a sharp 3-day V-pullback (-20% to 80) while MA60 is still strongly rising
    closes_v_pullback = [50.0 + (50.0 * i / 89.0) for i in range(90)] + [85.0, 81.0, 80.0]
    reg_v, _ma20_v, ma60_v = ss._compute_stock_regime_col(closes_v_pullback, is_dividend_stock=False)
    assert ma60_v[-1] > ma60_v[-11], "MA60 is still rising during V-pullback"
    assert reg_v[-1] != "bear", "Must not falsely classify bull-market V-pullback as bear when MA60 is still rising"


def test_crash_risk_quick_cut_exits_t_plus_1_when_red() -> None:
    """When crash_risk_z >= 0.90 at entry, T+1 red close (< entry) must trigger stop_crash_quick_cut instead of waiting for -8%~-14% full ATR stop."""
    closes = [100.0] * 30 + [98.5, 92.0, 86.0, 85.0]
    m = len(closes)
    buys = [0] * m
    buys[29] = 1  # Buy at Close[29] = 100.0
    cz = [0.0] * m
    cz[29] = 0.97  # High macro crash risk at entry
    ef, er, _dw, _pw = ss._compute_adaptive_exit_series(
        target_sym="002463.SZ",
        opens=closes,
        highs=[c * 1.01 for c in closes],
        lows=[c * 0.99 for c in closes],
        closes=closes,
        tr_raw_arr=[0.035] * m,
        buy_flags=buys,
        sell_flags=[0] * m,
        vol20_ann_col=[0.35] * m,
        crash_risk_z_col=cz,
        max_cap=0.20,
        risk_vol_target=0.35,
        crash_damp_z=0.8,
        start_idx=0,
        at_open=False,
        sniper_buy_flags=buys,
        is_dividend_stock=False,
    )
    assert ef[30] == 1
    assert er[30] == "stop_crash_quick_cut"


def test_sector_rotation_unknown_stock_and_full_universe_parity() -> None:
    """Unknown stock / sparse group must degrade gracefully; full 25-stock rotation must have 0-diff Python↔JS parity."""
    py_fb = ss.compute_sector_rotation("unknown_future_stock", {}, cutoff_iso="2026-12-24")
    assert py_fb["group"] == "def_other"
    assert py_fb["degraded"] is True
    assert py_fb["entry_blocked"] is False
    assert py_fb["hold_tighten"] is False
    assert py_fb["risk_status"] == "正常开仓"
    assert py_fb["policy_version"] == ss.ADAPTIVE_EXIT_POLICY["rot_policy_version"]

    js_fb_code = """
import { computeSectorRotation } from "./deploy/stock_signals.mjs";
const out = computeSectorRotation("unknown_future_stock", {}, { cutoffIso: "2026-12-24" });
process.stdout.write(JSON.stringify(out));
"""
    proc_fb = subprocess.run(
        ["node", "--input-type=module", "-e", js_fb_code],
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
        check=True,
    )
    js_fb = json.loads(proc_fb.stdout)
    assert js_fb == py_fb

    # Full-universe 4-group parity check on real cached bars
    rows_by_sym = {}
    for s in ss.ROTATION_GROUPS:
        sym = ss.STOCK_REGISTRY[s]["symbol"]
        rows_by_sym[sym] = ss._closed_rows_from_series(get_series(REPO_ROOT, sym))

    sample_slugs = ["xiangnong", "dongshan", "shuguang", "changjiang"]
    py_map = {
        s: ss.compute_sector_rotation(s, rows_by_sym, cutoff_iso="2026-12-24")
        for s in sample_slugs
    }
    js_full_code = """
import fs from "node:fs";
import { computeSectorRotation } from "./deploy/stock_signals.mjs";
const payload = JSON.parse(fs.readFileSync(0, "utf8"));
const out = {};
for (const s of payload.slugs) {
  out[s] = computeSectorRotation(s, payload.rows_by_sym, { cutoffIso: "2026-12-24" });
}
process.stdout.write(JSON.stringify(out));
"""
    proc_full = subprocess.run(
        ["node", "--input-type=module", "-e", js_full_code],
        input=json.dumps({"slugs": sample_slugs, "rows_by_sym": rows_by_sym}),
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
        check=True,
    )
    js_map = json.loads(proc_full.stdout)
    for s in sample_slugs:
        enabled = ss.ADAPTIVE_EXIT_POLICY["rot_enabled"]
        assert py_map[s]["rs_total"] == (4 if enabled else 0)
        assert py_map[s]["degraded"] is (not enabled)
        assert js_map[s] == py_map[s], f"parity mismatch for {s}: {js_map[s]} != {py_map[s]}"
