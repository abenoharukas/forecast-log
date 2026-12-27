from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.exit.build_browser import render, TARGET
from forecast_log.execution import is_limit_up_bar, limit_pct_for_symbol
from scripts import run_exit_risk_ablation as lab


def test_catalog_and_open_limits():
    assert len(lab.exit_catalog()) >= 13
    assert len(lab.sizing_catalog()) >= 4
    assert limit_pct_for_symbol("000001.SS") is None
    assert limit_pct_for_symbol("000001.SZ") == 0.097
    assert not is_limit_up_bar(100, 109.5, 109.5, 109.5, 109.5, .097, True)
    with pytest.raises(ValueError):
        lab.PortfolioSizingConfig("bad", mode="typo")


@pytest.mark.parametrize("name,prices,expected", [
    ("QC", [100, 90, 81, 82], 3),
    ("UR", [100, 100, 102], 2),
    ("R5", [100, 99, 99, 99, 99, 89, 88], 6),
    ("0_baseline_b2s", [100, 90, 81, 82], 3),
])
def test_plugin_trade(name, prices, expected):
    close = prices + [100] * 20
    n = len(close)
    dates = [f"2024-01-{i+1:02}" for i in range(n)]
    doc = dict(slug="syn", short_name="test", symbol="000001.SZ", time=dates,
               open=close, high=close, low=close, close=close, summary={"holdout_from": dates[0]},
               champion=dict(buy_flag=[1] + [0]*(n-1), sell_flag=[0, 1] + [0]*(n-2)))
    t = lab.simulate_single_stock(doc, lab.exit_catalog()[name])["trades"][0]
    assert t["exit_i"] == expected
    assert not t["is_open"]


def test_page_and_single_trade_use_same_plugins():
    assert render() == TARGET.read_text()
    html = (ROOT / "web/points.html").read_text()
    assert 'src="/exit-strategies.js?' in html
    js = TARGET.read_text() + """
const assert = require("node:assert/strict");
const computeDataRegimeInfo = () => null;
const pickExAnteStrategyAtBar = () => ({chosenKey:"s1"});
const engineMode = "rules", quickCutPct = 0;
const FIVE_STRAT_META = {s1:{},s2:{},s3:{},s4:{}};
"""
    for name in ("evalSingleBuy5Strategies", "computeExpectedValueSummary"):
        start = html.index("      function " + name + "(")
        js += html[start:html.index("\n      }", start)] + "\n}\n"
    js += """
const EV_ROUND_TRIP_FEE_PCT = 0.2;
const close = [105, 99, 99, 99, 89, 88, 102, 100, 100];
const open = close.slice();
open[0] = 100;
const data = {symbol:"000001.SZ", close, open, base_close:open, close5:close,
  time:close.map((_,i) => "2024-01-0" + (i+1))};
const buys = [1], sells = [];
const opts = {entryMode:"open",mode:"rules",useVisibleRange:false};
const single = evalSingleBuy5Strategies(data, 0, 8, buys, sells, opts);
assert.equal(single.byKey.s4.exitIdx, 5);
assert.equal(single.byKey.s3.exitIdx, 6);
const summary = computeExpectedValueSummary(data, buys, sells, opts);
assert.equal(summary.firstRedExit.closedTrades, 1);
assert.equal(summary.firstRedExit.endWan, 10 * (1 + single.byKey.s4.ret / 100));
assert.equal(quickCut(100, 100, 0), false);
assert.equal(quickCut(97, 100, -3), true);
"""
    subprocess.run(["node", "-"], input=js, text=True, cwd=ROOT, check=True)


def test_exit_rule_is_selected_by_manifest_and_loaded_lazily():
    from dataclasses import replace

    original = lab.exit_catalog()["QC"]
    assert "decide" not in original.__dict__
    altered = replace(original, name="QC3", quick_cut_pct=-3)
    assert altered.simple_exit(100, 98, 90, 1, True, .002) is None
    assert altered.simple_exit(100, 97, 90, 1, True, .002) == "quick_cut"
    assert original.simple_exit(100, 98, 90, 1, True, .002) == "quick_cut"
    with pytest.raises(ValueError):
        replace(original, rule="../unknown")


def test_strategy_report_matches_registered_configs():
    from dataclasses import asdict
    import json

    saved = json.loads((ROOT / "experiments/portfolio/archive/dev_2022_2024.json").read_text())
    assert len(saved["comparisons"]) == 78
    exits = lab.exit_catalog()
    sizes = lab.sizing_catalog()
    for item in saved["comparisons"]:
        assert item["entry"] in lab.entry_catalog()
        assert item["exit"] == asdict(exits[item["exit"]["name"]])
        assert item["sizing"] == asdict(sizes[item["sizing"]["name"]])
