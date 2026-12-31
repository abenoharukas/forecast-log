"""Exercise the dashboard's dynamic labels and panel bindings without a live market server."""
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_point_labels_and_factor_controls(lang):
    html = (ROOT / "web/points.html").read_text()
    js = r"""
const assert = require("node:assert/strict");
const lang = process.argv[2];
const window = {location: {pathname: "/" + lang + "/qqq", search: "?range=1", hash: "#chart"}};
const handlers = {};
function node() {
  const classes = new Set();
  return {
    dataset: {}, children: [], textContent: "",
    classList: {contains: key => classes.has(key), add: key => classes.add(key),
      toggle(key, value) { if (value) classes.add(key); else classes.delete(key); }},
    append(...children) { this.children.push(...children); },
    appendChild(child) { this.append(child); },
    replaceChildren() { this.children = []; },
    setAttribute(key, value) { this[key] = value; },
    contains(el) { return el === this; },
    focus() {},
  };
}
const elements = Object.fromEntries(
  [".ctxbar", "#ctx-toggle", "#ctx-close", "#rule", "#ctx-table", "#ctx-picker", "#live-call"].map(k=>[k,node()]));
const document = {documentElement: node(), createElement: node, querySelector: k=>elements[k],
  addEventListener: (key, cb) => { handlers[key] = cb; }};
"""
    js += (ROOT / "web/i18n.js").read_text()
    js += (ROOT / "web/ctxbar.js").read_text()
    js += """
const tr = window.fcI18n.t, qqqCutPct = 0, engineMode = "high", qqqExecution = "five";
const qqqStrategy = "r5", entryMode = "open", shown = {book: {summary: {fromDate: "2026-01-01"}}};
"""
    for start, end in [
        ("const marketLabels = ", "function renderSignalPopover("),
        ("const AI_EXIT_KIND_LABEL = ", "\n      };"),
    ]:
        pos = html.index(start)
        js += html[pos:html.index(end, pos)] + ("\n};\n" if end.endswith(";") else "\n")
    for name in ("fmtWan", "qqqStrategyName", "updateQqqStrategyCall"):
        start = html.index("      function " + name + "(")
        js += html[start:html.index("\n      }", start)] + "\n}\n"
    js += r"""
const en = lang === "en";
assert.equal(window.fcI18n.switchUrl(en ? "zh" : "en"), (en ? "/zh" : "/en") + "/qqq?range=1#chart");
assert.equal(fmtWan(10.64), en ? "106.4k" : "10.6万");
assert.equal(marketLabel("常规期"), en ? "Outside window" : "常规期");
const sell = Object.assign([1], {kinds: ["profit"], atClose: true});
updateQqqStrategyCall({buy:[1],sell}, {time:["2026-01-01"],open:[100],close:[102]}, 0);
const live = elements["#live-call"];
assert.match(live.textContent, en ? /Buy 100% \(open 100\.00\).*Sell 100% \(close 102\.00\)/ : /买100%（开盘 100\.00）.*卖100%（收盘 102\.00）/);
const panel = elements[".ctxbar"], toggle = elements["#ctx-toggle"], rule = elements["#rule"];
const click = target => {
  let stopped = false;
  target.onclick?.({target, stopPropagation() {stopped = true;}});
  if (!stopped) handlers.click({target});
};
panel.classList.add("collapsed");
for (const marketKey of ["ssec","qqq","spy"]) {
  const key = marketKey + "_gap_veto";
  window.initCtxbar({contexts:[{key,kind:"veto",label:"Gap",note:"高开否决"}],
    time:[],summary:{},components:{},hit_1_5:[]}, ()=>{}, {marketKey});
  click(rule);
  assert(panel.classList.contains("collapsed"));
  click(toggle);
  assert.equal(toggle["aria-expanded"], "true");
  const labels = ["base","model","ur","r5","qc"].map(qqqStrategyName);
  const text = JSON.stringify([elements["#ctx-table"],elements["#ctx-picker"],labels,live]);
  assert.match(text, en ? /Range metrics/ : /范围与期望指标/);
  if (en) assert.doesNotMatch(text, /[一-龥]/);
  else assert.match(text, /高开否决/);
  handlers.keydown({key:"Escape"});
  assert.equal(toggle["aria-expanded"], "false");
  click(toggle);
  click(rule);
  assert(panel.classList.contains("collapsed"));
}
"""
    subprocess.run(["node", "-", lang], input=js, cwd=ROOT, check=True, text=True)


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_ai_interception_gate_switches_bilingual_and_isolated(lang):
    import json
    from forecast_log.artifacts_db import load_cross_market
    from forecast_log.stock_signals import compute_stock_forecast

    qqq_doc = load_cross_market(ROOT, "qqq")
    spy_doc = load_cross_market(ROOT, "spy")
    ssec_doc = load_cross_market(ROOT, "ssec")
    stock_doc = compute_stock_forecast(ROOT, "dongshan")

    payload_json = json.dumps({
        "qqq": {k: qqq_doc[k] for k in ("instrument", "time", "open", "high", "low", "close", "base_close", "close5", "is_closed", "summary", "components", "champion")},
        "spy": {k: spy_doc[k] for k in ("instrument", "time", "open", "high", "low", "close", "base_close", "close5", "is_closed", "summary", "components", "champion")},
        "ssec": {k: ssec_doc[k] for k in ("instrument", "time", "open", "high", "low", "close", "base_close", "close5", "is_closed", "summary", "components", "champion")},
        "stock": {k: stock_doc[k] for k in ("slug", "market_type", "instrument", "symbol", "short_name", "time", "open", "high", "low", "close", "base_close", "close5", "is_closed", "hit_1_3", "hit_3_5", "hit_1_5", "sell_hit_1_3", "sell_hit_3_5", "sell_hit_1_5", "summary", "components", "champion")},
    })
    html = (ROOT / "web/points.html").read_text()
    exit_js = (ROOT / "web/exit-strategies.js").read_text()
    js = exit_js + "const payloads = " + payload_json + ";\n" + r"""
const assert = require("node:assert/strict");
const lang = process.argv[2];
const window = {location: {pathname: "/" + lang + "/qqq", search: "", hash: ""}};
const handlers = {};
function node() {
  const classes = new Set();
  const listeners = {};
  return {
    dataset: {}, children: [], textContent: "", hidden: false, checked: false,
    classList: {
      contains: key => classes.has(key),
      add: key => classes.add(key),
      remove: key => classes.delete(key),
      toggle(key, value) {
        const on = value === undefined ? !classes.has(key) : Boolean(value);
        if (on) classes.add(key); else classes.delete(key);
        return on;
      },
    },
    append(...children) { this.children.push(...children); },
    appendChild(child) { this.append(child); },
    replaceChildren() { this.children = []; },
    setAttribute(key, value) { this[key] = value; },
    addEventListener(key, cb) { listeners[key] = cb; },
    dispatch(key, ev = {}) { listeners[key]?.(ev); },
    contains(el) { return el === this; },
    focus() {},
  };
}
const ids = ["#gatebar", "#gate-toggle", "#gate-close", "#gate-reset", "#gate-none", "#gate-all",
  "#gate-picker", "#gate-table", "#gate-status", "#gate-note", "#ctxbar", "#ctx-toggle"];
const elements = Object.fromEntries(ids.map(k => [k, node()]));
elements["#gatebar"].classList.add("collapsed");
elements["#ctxbar"].classList.add("collapsed");
const document = {
  documentElement: node(),
  createElement: node,
  querySelector: k => elements[k] || null,
  addEventListener: (key, cb) => { handlers[key] = cb; },
};
"""
    js += (ROOT / "web/i18n.js").read_text()
    js += """
const tr = window.fcI18n.t;
const EV_ROUND_TRIP_FEE_PCT = 0.2, quickCutPct = 0, qqqCutPct = 0;
const aiMergedCache = new WeakMap(), regimeInfoCache = new WeakMap();
const pickExAnteStrategyAtBar = () => ({chosenKey: "s1"});
const FIVE_STRAT_META = {s1:{},s2:{},s3:{},s4:{}};
let activeMarket = "qqq", currentData = null, engineMode = "high", entryMode = "open";
let qqqExecution = "five", qqqStrategy = "model", qqqStart = "", lastEvBoundsKey = "";
const MARKETS = {
  qqq: {tabLabel: "QQQ (ETF)"},
  spy: {tabLabel: "SPY (ETF)"},
  ssec: {tabLabel: "SSE Composite"},
  dongshan: {tabLabel: "002384.SZ"},
};
function syncEngineButtons() {}
function renderAside() {}
function applyActiveEngine() {}
let viewBounds = {fromDate: "2026-06-05", toDate: "2026-12-30", i0: 0, i1: 100};
function getVisibleDateBounds() { return viewBounds; }
"""
    js += "      const gateMarketStates = new Map();\n      let gateEventsBound = false;\n"
    for name in (
        "fmtWan",
        "qqqStrategyName",
        "qqqModelReplay",
        "computeDataRegimeInfo",
        "computeAiMergedSignals",
        "fixedFiveSignals",
        "resolveMarketKeyFromData",
        "getMarketGateDefs",
        "getMarketGateState",
        "isDefaultGateState",
        "getMarketGateSignature",
        "evaluateRawAiFlagsWithGates",
        "resolveChampionFlags",
        "computeExpectedValueSummary",
        "evalSingleBuy5Strategies",
        "setGatePanelOpen",
        "updateGateToggleButton",
        "refreshGatePanelIfOpen",
        "buildPresetGateState",
        "evaluateGatePresetSummary",
        "computeGateCounterBadge",
        "applyGateChangeLive",
        "renderGatePanel",
        "bindGatePanelEvents",
    ):
        start = html.index("      function " + name + "(")
        js += html[start:html.index("\n      }", start)] + "\n}\n"

    js += r"""
const en = lang === "en";
bindGatePanelEvents();

// 1. Default state zero-diff parity & QQQ live top-escape toggle test
currentData = payloads.qqq;
activeMarket = "qqq";
entryMode = "open";
qqqExecution = "five";
qqqStrategy = "model";
viewBounds = {fromDate: "2026-06-05", toDate: payloads.qqq.time.at(-1), i0: 0, i1: payloads.qqq.time.length - 1};

const resDef = resolveChampionFlags(payloads.qqq, "high", "open");
assert.deepEqual([...resDef.rawHfBuy], payloads.qqq.champion.buy_flag);
assert.deepEqual([...resDef.rawHfSell], payloads.qqq.champion.sell_flag);
const repDef = qqqModelReplay(payloads.qqq, resDef.flags, resDef.sellFlags, "open", viewBounds);
assert.ok(repDef.stats.endWan > 11.0, `Expected >110k default return, got ${repDef.stats.endWan}`);

// Open gatebar & verify 0 mixed language across all 4 markets
elements["#gate-toggle"].dispatch("click", {stopPropagation(){}});
assert.equal(elements["#gate-toggle"]["aria-expanded"], "true");

for (const [mk, doc] of [["qqq", payloads.qqq], ["spy", payloads.spy], ["ssec", payloads.ssec], ["dongshan", payloads.stock]]) {
  activeMarket = mk;
  currentData = doc;
  renderGatePanel(doc, mk);
  const dump = JSON.stringify([
    elements["#gate-toggle"].textContent,
    elements["#gate-status"].textContent,
    elements["#gate-note"].textContent,
    elements["#gate-picker"],
    elements["#gate-table"],
  ]);
  if (en) {
    assert.doesNotMatch(dump, /[一-龥]/, `Chinese leaked into /en/ gatebar on ${mk}: ${dump}`);
  } else {
    assert.match(dump, /拦截/);
  }
}

// 2. Toggle QQQ Sniper top-escape exemption OFF -> verify instant drop to old blocked behavior (~96.5k, 0 sells in view)
activeMarket = "qqq";
currentData = payloads.qqq;
const qqqState = getMarketGateState("qqq", payloads.qqq);
qqqState.qqq_sniper_top_exempt = false;
const resBlocked = resolveChampionFlags(payloads.qqq, "high", "open");
const repBlocked = qqqModelReplay(payloads.qqq, resBlocked.flags, resBlocked.sellFlags, "open", viewBounds);
assert.equal(repBlocked.stats.closedTrades, 0);
assert.ok(repBlocked.stats.endWan < 9.8, `Expected <98k when top-escape blocked, got ${repBlocked.stats.endWan}`);

// 3. Strict market isolation: customizing QQQ gates must leave SPY, SSEC, and A-share single stock at 100% default!
assert.equal(getMarketGateSignature("qqq", payloads.qqq) !== "default", true);
assert.equal(getMarketGateSignature("spy", payloads.spy), "default");
assert.equal(getMarketGateSignature("ssec", payloads.ssec), "default");
assert.equal(getMarketGateSignature("dongshan", payloads.stock), "default");
const stockDef = resolveChampionFlags(payloads.stock, "high", "close");
assert.deepEqual([...stockDef.rawHfBuy], payloads.stock.champion.tail_buy_flag);

// 4. Toggle A-share stock gates OFF (`#gate-none`) -> unlocks vetoed buy signals without touching QQQ
activeMarket = "dongshan";
currentData = payloads.stock;
elements["#gate-none"].dispatch("click");
const stockRaw = resolveChampionFlags(payloads.stock, "high", "close");
const sumArr = a => a.reduce((x, y) => x + (y ? 1 : 0), 0);
assert.ok(sumArr(stockRaw.rawHfBuy) >= sumArr(payloads.stock.champion.tail_buy_flag));
assert.equal(getMarketGateState("qqq", payloads.qqq).qqq_sniper_top_exempt, false);

// Reset QQQ back to default
activeMarket = "qqq";
currentData = payloads.qqq;
elements["#gate-reset"].dispatch("click");
assert.equal(getMarketGateSignature("qqq", payloads.qqq), "default");
"""
    subprocess.run(["node", "-", lang], input=js, cwd=ROOT, check=True, text=True)


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_simplified_buy_sell_percentage_markers(lang):
    html = (ROOT / "web/points.html").read_text()
    exit_js = (ROOT / "web/exit-strategies.js").read_text()
    js = exit_js + r"""
const assert = require("node:assert/strict");
const lang = process.argv[2];
const en = lang === "en";
const window = {location: {pathname: "/" + lang + "/minimax", search: "", hash: ""}};
const document = {documentElement: {dataset: {}}, querySelector: () => null};
""" + (ROOT / "web/i18n.js").read_text() + """
const tr = window.fcI18n.t;
const quickCutPct = 0, EV_ROUND_TRIP_FEE_PCT = 0.2;
const aiMergedCache = new WeakMap(), regimeInfoCache = new WeakMap();
const engineMode = "high";
let activeMarket = "minimax", signalFilter = "both", shown = {}, entryOf = {}, sellEntryOf = {};
const arrowByMarkerId = new Map();
const MARKETS = { minimax: { markerOnEntryAt: false } };
const INDEX_LEGEND_HTML = "";
const fcTheme = { palette: () => ({ dark: false }) };
const entryModeEl = { querySelectorAll: () => [] };
let lastMarkers = null;
const candles = { setMarkers: (m) => { lastMarkers = m; } };
function getVisibleDateBounds(d) { return { fromDate: d.time[0], toDate: d.time.at(-1) }; }
function updateQqqStrategyCall() {}
"""
    js += html[html.index("      let qqqExecution ="):html.index("      let quickCutPct =")]
    pos = html.index("const AI_EXIT_KIND_LABEL = ")
    js += html[pos:html.index("\n      };", pos)] + "\n};\n"
    for name in ("markerPalette", "resolveEntryOutcome", "syncEntryMode", "applyMarkers"):
        start = html.index("      function " + name + "(")
        js += html[start:html.index("\n      }", start)] + "\n}\n"
    js += r"""
const time = ["2026-11-20","2026-11-23","2026-11-24","2026-11-25","2026-11-26","2026-11-27","2026-11-30","2026-12-01"];
const close = [100,102,105,98,95,110,130,125];
const data = {
  time, open: close, high: close, low: close, close, base_close: close,
  close3: close, close5: close, is_closed: close.map(() => 1),
  hit_1_3: close.map(() => 1), hit_3_5: close.map(() => 1), hit_1_5: close.map(() => 1),
  sell_hit_1_3: close.map(() => 1), sell_hit_3_5: close.map(() => 1), sell_hit_1_5: close.map(() => 1),
};
const buy = Object.assign([1,0,0,0,1,0,0,0], { aiMerged: true, halfEntry: [0,0,0,0,1,0,0,0] });
const sell = Object.assign([0,0,0,1,0,0,0,1], {
  aiMerged: true,
  trim: [0,0,1,0,0,0,0,0],
  posFrac: [1,1,0.5,0,0.5,0.5,0.5,0],
  kinds: [null,null,null,"stop",null,null,null,"trail"],
});
applyMarkers(buy, sell, data, "minimax");
const texts = lastMarkers.map(m => m.text);
assert.deepEqual(texts, en
  ? ["Buy 100%", "Sell 50%", "Sell 50%", "Buy 50%", "Sell 50%"]
  : ["买100%", "卖50%", "卖50%", "买50%", "卖50%"]);
// Full position exit (no trim, no halfEntry) -> Sell 100% regardless of exit kind
const buyFull = Object.assign([1,0,0,0,1,0,0,0], { aiMerged: true, halfEntry: [0,0,0,0,0,0,0,0] });
const sellFull = Object.assign([0,0,1,0,0,0,1,0], {
  aiMerged: true,
  posFrac: [1,1,0,0,1,1,0,0],
  kinds: [null,null,"expiry",null,null,null,"stag",null],
});
applyMarkers(buyFull, sellFull, data, "minimax");
assert.deepEqual(lastMarkers.map(m => m.text), en
  ? ["Buy 100%", "Sell 100%", "Buy 100%", "Sell 100%"]
  : ["买100%", "卖100%", "买100%", "卖100%"]);
"""
    subprocess.run(["node", "-", lang], input=js, cwd=ROOT, check=True, text=True)
