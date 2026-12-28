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


def test_qqq_five_session_execution():
    html = (ROOT / "web/points.html").read_text()
    js = TARGET.read_text() + """
const assert = require("node:assert/strict");
const quickCutPct = 0, EV_ROUND_TRIP_FEE_PCT = 0.2;
const aiMergedCache = new WeakMap(), regimeInfoCache = new WeakMap();
const engineMode = "high";
let activeMarket = "qqq";
const entryModeEl = {querySelectorAll: () => []};
const pickExAnteStrategyAtBar = () => ({chosenKey:"s1"});
const FIVE_STRAT_META = {s1:{},s2:{},s3:{},s4:{}};
"""
    # 直接读取页面默认设置，避免测试自行指定五日模式而掩盖默认值回归。
    js += html[html.index("      let qqqExecution ="):html.index("      let quickCutPct =")]
    for name in ("syncEntryMode", "qqqStrategyBook", "qqqModelReplay", "computeDataRegimeInfo", "computeAiMergedSignals", "fixedFiveSignals",
                 "resolveChampionFlags", "computeExpectedValueSummary", "evalSingleBuy5Strategies"):
        start = html.index("      function " + name + "(")
        js += html[start:html.index("\n      }", start)] + "\n}\n"
    js += """
const open = [100,100,100,100,80,110,110,110,110,120];
const close = [105,95,99,105,110,111,112,109,105,99];
const data = {instrument:"QQQ", time:open.map((_,i)=> "2026-01-" + String(i+1).padStart(2,"0")),
  close, open, base_close:open, close5:close.slice(4), is_closed:open.map(()=>1),
  champion:{buy_flag:[1,1,0,0,1,1,0,0,0,0], sell_flag:[0,0,1]}};
syncEntryMode();
assert.equal(entryMode, "open");
const opts = {entryMode, useVisibleRange:false};
function replay() {
  const {flags, sellFlags} = resolveChampionFlags(data);
  return computeExpectedValueSummary(data,flags,sellFlags,opts);
}
const {flags, sellFlags} = resolveChampionFlags(data);
assert.deepEqual([...flags],[1,0,0,0,0,1,0,0,0,0]);
assert.deepEqual([...sellFlags],[0,0,0,0,1,0,0,0,0,1]);
const ev = replay();
// 原始模型在第 3 天卖出，第 5 天重新买入，之后没有卖点，不能强平。
const model = qqqModelReplay(data,flags,sellFlags,"open",ev);
assert.deepEqual([...model.buy],[1,0,0,0,1,0,0,0,0,0]);
assert.deepEqual([...model.sell],[0,0,1,0,0,0,0,0,0,0]);
assert.equal(model.sell.kinds[2],"sell");
assert.equal(model.stats.closedTrades,1);
assert.equal(model.stats.closedWins,0);
assert.equal(model.stats.hasOpen,true);
assert.ok(Math.abs(model.stats.endWan - 10 * .998 * (99/80-.002)) < 1e-9);
const tail = qqqModelReplay(data,flags,sellFlags,"close",{fromDate:data.time[2],toDate:data.time[8]});
assert.equal(tail.sell[2],0);
assert.equal(tail.stats.closedTrades,0);
assert.equal(tail.stats.hasOpen,true);
assert.ok(Math.abs(tail.stats.endWan - 10 * (105/110-.002)) < 1e-9);
assert.equal(ev.sell.nIndep,0);
assert.equal(ev.buyToSell.avgHoldDays,5);
assert.equal(ev.buyToSell.closedWins,1);
assert.equal(ev.buyToSell.closedTrades,2);
assert.ok(Math.abs(ev.buyToSell.endWan - 10 * 1.098 * 0.898) < 1e-9);
const single = evalSingleBuy5Strategies(data,0,9,flags,sellFlags,opts);
assert.equal(single.byKey.s1.exitIdx,4);
assert.ok(Math.abs(single.byKey.s1.ret - 9.8) < 1e-9);
// 同一组价格和信号，个股使用尾盘模型，切回 QQQ 后仍按原始开盘信号交易。
const stock = {...data, instrument:"000001.SZ", symbol:"000001.SZ", champion:{
  ...data.champion, tail_buy_flag:[0,1], tail_sell_flag:[0,0,1],
  rot_entry_block:open.map(()=>1), rot_hold_weak:open.map(()=>1),
  crash_risk_z:open.map(()=>2),
}};
activeMarket = "pingan";
syncEntryMode();
assert.equal(entryMode,"close");
const cn = resolveChampionFlags(stock);
assert.equal(cn.flags.fixedFive,undefined);
assert.equal(cn.flags[0],0);
assert.equal(cn.flags[1],1);
assert.equal(cn.flags.halfEntry[1],1);
activeMarket = "qqq";
syncEntryMode();
assert.equal(entryMode,"open");
const again = resolveChampionFlags(data);
assert.deepEqual(again.flags,flags);
assert.deepEqual(again.sellFlags,sellFlags);
assert.deepEqual(replay().buyToSell,ev.buyToSell);
data.is_closed[9] = 0;
const live = replay();
assert.equal(live.buyToSell.live.day,5);
assert.equal(live.buyToSell.closedTrades,1);
assert.equal(live.buyToSell.winRate,1);
assert.equal(live.buy.nIndep,1);

// 同一组买点，收盘止盈、到期强平、次日开盘止损的日期及价格必须与卡片一致。
const book = qqqStrategyBook(data,flags,sellFlags,"open",0,opts);
assert.equal(book.ur.sell[3],1);
assert.equal(book.ur.sell.kinds[3],"profit");
assert.equal(book.r5.buy[0],1);
assert.equal(book.r5.sell[0],1); // 当日开盘买，收盘止盈
assert.equal(book.qc.sell[2],1);
assert.equal(book.qc.sell.kinds[2],"stop");
assert.equal(book.qc.sell.atClose,false);
assert.equal(book.r5.sell.atClose,true);
for (const [key, summary] of [["ur","unlimitedRedExit"], ["r5","firstRedExit"], ["qc","quickCutExit"]]) {
  const {buy, sell} = book[key];
  let capital = 10, entry = null;
  for (let i = 0; i < open.length; i++) {
    if (buy[i]) {
      assert.equal(entry,null);
      entry = open[i];
    }
    if (sell[i]) {
      assert.ok(entry);
      capital *= (sell.atClose ? close[i] : open[i]) / entry - .002;
      entry = null;
    }
  }
  if (entry) capital *= close.at(-1) / entry - .002;
  assert.ok(Math.abs(book.summary[summary].endWan - capital) < 1e-9);
}
const loss = {...data, close:open.map(()=>98), is_closed:open.map(()=>1)};
const timed = qqqStrategyBook(loss,flags,sellFlags,"open",-3,opts);
assert.equal(timed.r5.sell.kinds[4],"deadline");
assert.equal(timed.ur.buy[5],0);
assert.equal(timed.qc.sell[1],0);
assert.equal(qqqStrategyBook(loss,flags,sellFlags,"open",0,opts).qc.sell[1],1);
loss.is_closed[4] = 0;
const partial = qqqStrategyBook(loss,flags,sellFlags,"open",0,{...opts,toDate:data.time[4]});
assert.equal(partial.r5.sell[4],0);
assert.equal(partial.summary.firstRedExit.hasOpen,true);
assert.equal(partial.lastIdx,4);
assert.equal(partial.r5.buy[5],0);
assert.equal(resolveChampionFlags({...data,instrument:"SPY"}).flags.fixedFive,undefined);
assert.equal(resolveChampionFlags(data,"low").flags.fixedFive,undefined);
qqqExecution = "open";
syncEntryMode();
assert.equal(resolveChampionFlags(data).flags.fixedFive,undefined);
// 锁定曾受个股熊市过滤影响的动态对照。普通高频买点与低频精选买点不同。
const bear = {...data, champion:{
  buy_flag:[0,1], sniper_buy_flag:[0,0,1], regime_code:open.map(()=>"bear"),
  sell_flag:[0,0,0,1], sniper_sell_flag:[0,0,0,1],
}};
for (const mode of ["open","close"]) {
  const high = resolveChampionFlags(bear,"high",mode);
  const low = resolveChampionFlags(bear,"low",mode);
  assert.equal(high.flags[1],1);
  assert.equal(low.flags[1],0);
  assert.equal(low.flags[2],1);
  assert.equal(high.sellFlags[3],1);
  assert.equal(low.sellFlags[3],1);
}
activeMarket = "pingan";
syncEntryMode();
assert.equal(entryMode,"close");
assert.deepEqual(resolveChampionFlags(stock).flags,cn.flags);
"""
    subprocess.run(["node", "-"], input=js, text=True, cwd=ROOT, check=True)


def test_qqq_markers_invariant_to_chart_zoom_and_pan():
    html = (ROOT / "web/points.html").read_text()
    # 缩放/平移触发的可视区间刷新绝不能重算或覆盖图上买卖箭头。
    refresh_start = html.index("      function refreshVisibleEvViews(")
    refresh_body = html[refresh_start:html.index("\n      }", refresh_start)]
    assert "applyMarkers(" not in refresh_body

    js = TARGET.read_text() + """
const assert = require("node:assert/strict");
const quickCutPct = 0, EV_ROUND_TRIP_FEE_PCT = 0.2;
const aiMergedCache = new WeakMap(), regimeInfoCache = new WeakMap();
const engineMode = "high";
let activeMarket = "qqq";
let signalFilter = "both";
let shown = {};
let entryOf = {}, sellEntryOf = {};
const arrowByMarkerId = new Map();
const AI_EXIT_KIND_LABEL = { profit: "止盈", deadline: "第5日卖", expiry: "到期卖", stop: "止损", trail: "移动止盈", stag: "滞涨退出", sell: "模型卖点" };
const MARKETS = { qqq: { markerOnEntryAt: false } };
const INDEX_LEGEND_HTML = "";
const tr = (zh) => zh;
const fcTheme = { palette: () => ({ dark: false }) };
const document = { querySelector: () => null };
const entryModeEl = { querySelectorAll: () => [] };
const pickExAnteStrategyAtBar = () => ({ chosenKey: "s1" });
const FIVE_STRAT_META = { s1: {}, s2: {}, s3: {}, s4: {} };
let lastMarkers = null;
const candles = { setMarkers: (m) => { lastMarkers = m; } };
let visibleBounds = { fromDate: "2026-01-01", toDate: "2026-01-10" };
function getVisibleDateBounds() { return visibleBounds; }
function updateQqqStrategyCall() {}
"""
    js += html[html.index("      let qqqExecution ="):html.index("      let quickCutPct =")]
    for name in (
        "markerPalette",
        "resolveEntryOutcome",
        "syncEntryMode",
        "qqqModelReplay",
        "qqqStrategyBook",
        "qqqStrategyName",
        "applyMarkers",
        "computeDataRegimeInfo",
        "computeAiMergedSignals",
        "fixedFiveSignals",
        "resolveChampionFlags",
        "computeExpectedValueSummary",
    ):
        start = html.index("      function " + name + "(")
        js += html[start:html.index("\n      }", start)] + "\n}\n"

    js += """
const open = [100,100,100,100,80,110,110,110,110,120];
const close = [105,95,99,105,110,111,112,109,105,99];
const data = {
  instrument: "QQQ",
  time: open.map((_, i) => "2026-01-" + String(i + 1).padStart(2, "0")),
  close, open, base_close: open, close5: close.slice(4), is_closed: open.map(() => 1),
  champion: { buy_flag: [1,0,0,0,1,0,0,1,0,0], sell_flag: [0,0,0,0,0,0,0,0,0,0] },
};
syncEntryMode();
const { flags, sellFlags } = resolveChampionFlags(data, "high", "open");
for (const strat of ["base", "model", "ur", "r5", "qc"]) {
  qqqStrategy = strat;
  visibleBounds = { fromDate: "2026-01-01", toDate: "2026-01-10" };
  applyMarkers(flags, sellFlags, data, "qqq");
  const fullViewMarkers = JSON.parse(JSON.stringify(lastMarkers));

  // 缩放/平移到局部窗口（跨过早期买点），买卖箭头必须完全不变。
  visibleBounds = { fromDate: "2026-01-04", toDate: "2026-01-09" };
  applyMarkers(flags, sellFlags, data, "qqq");
  assert.deepEqual(lastMarkers, fullViewMarkers, `markers changed on zoom for ${strat}`);

  visibleBounds = { fromDate: "2026-01-07", toDate: "2026-01-10" };
  applyMarkers(flags, sellFlags, data, "qqq");
  assert.deepEqual(lastMarkers, fullViewMarkers, `markers changed on narrow zoom for ${strat}`);
  if (strat === "model") {
    assert.deepEqual(lastMarkers.map(m => m.time), [data.time[0], data.time[4], data.time[7]]);
    assert.ok(lastMarkers.every(m => m.shape === "arrowUp"));
    assert.deepEqual(shown.selected.buy, [0,0,0,0,0,0,0,1,0,0]);
    visibleBounds = { fromDate: data.time[0], toDate: data.time[9] };
    applyMarkers(flags, sellFlags, data, "qqq");
    assert.deepEqual(shown.selected.buy, [1,0,0,0,0,0,0,0,0,0]);
    assert.equal(arrowByMarkerId.get("qqq:2026-01-05:BUY").filled, false);
    qqqStart = "2026-01-04";
    applyMarkers(flags, sellFlags, data, "qqq");
    assert.deepEqual(lastMarkers, fullViewMarkers);
    assert.deepEqual(shown.selected.buy, [0,0,0,0,1,0,0,0,0,0]);
    assert.equal(arrowByMarkerId.get("qqq:2026-01-05:BUY").filled, true);
    const sells = Object.assign([], {rawSell: [0,1,0,0,0,1,1,0,0,0]});
    signalFilter = "sell";
    applyMarkers(flags, sells, data, "qqq");
    assert.deepEqual(lastMarkers.map(m => m.time), [data.time[1], data.time[5], data.time[6]]);
    assert.ok(lastMarkers.every(m => m.shape === "arrowDown"));
    assert.deepEqual([...shown.selected.sell], [0,0,0,0,0,1,0,0,0,0]);
    assert.deepEqual(shown.selected.buy, [0,0,0,0,1,0,0,1,0,0]);
    signalFilter = "both";
    qqqStart = "";
  }
}

// 全历史的 QC 一直持有首笔。明确选择新区间后，卡片与箭头必须一起从空仓开始。
const later = {
  ...data,
  open: [100,105,110,110,110,120,122,120,117,117],
  close: [105,110,110,110,110,121,123,115,116,116],
  champion: { buy_flag: [1,0,0,0,0,1,0,0,0,0], sell_flag: open.map(()=>0) },
};
later.base_close = later.open;
const run = resolveChampionFlags(later, "high", "open");
function select(key, dir = "both") {
  qqqStrategy = key;
  signalFilter = dir;
  applyMarkers(run.flags, run.sellFlags, later, "qqq");
  return lastMarkers.map(m => [later.time.indexOf(m.time), m.shape, m.text]);
}
qqqWindow = {fromDate: later.time[0], toDate: later.time[9]};
assert.deepEqual(select("qc"), [[0, "arrowUp", "开盘买"]]);
qqqWindow = {fromDate: later.time[4], toDate: later.time[9]};
for (const [key, summary, day, reason] of [
    ["base","buyToSell",9,"到期卖"],
    ["ur","unlimitedRedExit",6,"止盈"],
    ["r5","firstRedExit",5,"止盈"],
    ["qc","quickCutExit",8,"止损"],
    ["base","buyToSell",9,"到期卖"]]) {
  const enter = [5,"arrowUp","开盘买"], exit = [day,"arrowDown",reason];
  assert.deepEqual(select(key), [enter,exit]);
  assert.equal(shown.book.summary[summary].trades,1);
  assert.equal(shown.book.summary[summary].hasOpen,false);
  const price = key === "qc" ? later.open[day] : later.close[day];
  assert.ok(Math.abs(shown.book.summary[summary].endWan - 10 * (price / 120 - .002)) < 1e-9);
  assert.equal(arrowByMarkerId.size,2);
  assert.ok(arrowByMarkerId.get("qqq:" + later.time[day] + ":SELL").execution.includes(price.toFixed(2)));
  assert.deepEqual(select(key,"buy"),[enter]);
  assert.deepEqual(select(key,"sell"),[exit]);
  assert.equal(shown.book.summary[summary].trades,1);
}
qqqCutPct = -5;
assert.deepEqual(select("qc"), [[5,"arrowUp","开盘买"]]);
assert.equal(shown.book.summary.quickCutExit.hasOpen,true);
qqqStart = later.time[7];
assert.deepEqual(select("ur"),[]);
assert.deepEqual(select("base"),[]); // 起点前持仓的到期卖不得独自出现
"""
    subprocess.run(["node", "-"], input=js, text=True, cwd=ROOT, check=True)
