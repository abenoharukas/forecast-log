// Context 面板：勾选框由文档里的 `contexts` 动态生成，规则按 `kind` 与用户选择的判断函数实时计算。
//   trigger      → 触发条件（支持任一命中 OR / 多因子共振 ≥2 / 全票通过 AND）
//   boost        → 增强信号（在未触发时按触发逻辑补信号）
//   buy_confirm  → 买入放量共振确认（对非豁免触发器要求共振确认；exempt_triggers 触发器与 exempt_by 豁免因子直接放行）
//   buy_exempt   → 买入放量门槛豁免（如 A 股深跌地量坑 S5 ≤ -1.25 时豁免放量要求，支持实时开关）
//   veto         → 否决条件（支持一票否决 OR / 双重确认否决 ≥2）
//   sell_confirm → 卖出放量共振确认（仅作用于卖出信号确认；买入侧保留逼空信号不否决）
// 统一页面共用这一份，按 marketKey 记忆每个市场的勾选与判断规则配置。
(function () {
  const DEFAULT_KEYS = ["composite", "cal_cpi", "cal_nfp", "tnx_surge_veto"];
  const marketStates = new Map();

  let data = null;
  let currentMarket = "default";
  let selected = new Set();
  let ruleConfig = { triggerMode: "any", vetoMode: "any" };
  let onFlags = () => {};
  let eventsBound = false;

  const pct = (value) => (value === null || value === undefined ? "—" : (value * 100).toFixed(1) + "%");
  const requiredKeys = (doc) => doc.contexts.filter((item) => item.required).map((item) => item.key);
  const defaultKeys = (doc) => {
    const keys = DEFAULT_KEYS.filter((key) => doc.contexts.some((item) => item.key === key));
    doc.contexts.forEach((item) => {
      if (item.default && !keys.includes(item.key)) keys.push(item.key);
    });
    requiredKeys(doc).forEach((key) => { if (!keys.includes(key)) keys.push(key); });
    return keys;
  };

  function isHit(item, rawValue) {
    if (item.threshold !== undefined && item.threshold !== null) {
      return Number(rawValue) >= Number(item.threshold);
    }
    return item.key === "riskoff_hits" ? Number(rawValue) >= 2 : Boolean(rawValue);
  }

  function applyContexts(picked, rules) {
    const c = data.components;
    const active = new Set(picked);
    requiredKeys(data).forEach((key) => active.add(key));

    const contexts = data.contexts.filter((item) => active.has(item.key) && Array.isArray(c[item.key]));
    const triggers = contexts.filter((item) => item.kind === "trigger");
    const boosts = contexts.filter((item) => item.kind === "boost");
    const buyConfirms = contexts.filter((item) => item.kind === "buy_confirm");
    const buyExempts = new Map(
      contexts.filter((item) => item.kind === "buy_exempt").map((item) => [item.key, item])
    );
    const vetoes = contexts.filter((item) => item.kind === "veto");

    const triggerFires = (item, idx) => {
      if (!isHit(item, c[item.key][idx])) return false;
      for (const bc of buyConfirms) {
        if (Array.isArray(bc.exempt_triggers) && bc.exempt_triggers.includes(item.key)) continue;
        if (
          Array.isArray(bc.exempt_by) &&
          bc.exempt_by.some((exKey) => {
            const exItem = buyExempts.get(exKey);
            return exItem && isHit(exItem, c[exKey][idx]);
          })
        ) {
          continue;
        }
        if (!isHit(bc, c[bc.key][idx])) return false;
      }
      return true;
    };

    const triggerMode = (rules && rules.triggerMode) || "any";
    const vetoMode = (rules && rules.vetoMode) || "any";
    const flags = new Array(data.time.length).fill(0);

    for (let i = 0; i < data.time.length; i += 1) {
      let flag = 0;
      if (triggerMode === "all") {
        flag = triggers.length > 0 && triggers.every((item) => triggerFires(item, i)) ? 1 : 0;
        if (!flag && boosts.length > 0) {
          for (const item of boosts) {
            if (triggerFires(item, i)) { flag = 1; break; }
          }
        }
      } else if (triggerMode === "consensus") {
        let count = 0;
        for (const item of triggers) if (triggerFires(item, i)) count += 1;
        for (const item of boosts) if (triggerFires(item, i)) count += 1;
        const needed = Math.min(2, triggers.length + boosts.length);
        flag = needed > 0 && count >= needed ? 1 : 0;
      } else {
        for (const item of triggers) {
          if (triggerFires(item, i)) { flag = 1; break; }
        }
        if (!flag) {
          for (const item of boosts) {
            if (triggerFires(item, i)) { flag = 1; break; }
          }
        }
      }

      if (flag && vetoes.length > 0) {
        if (vetoMode === "consensus" && vetoes.length >= 2) {
          let vetoCount = 0;
          for (const item of vetoes) {
            if (isHit(item, c[item.key][i])) vetoCount += 1;
          }
          if (vetoCount >= 2) flag = 0;
        } else {
          for (const item of vetoes) {
            if (isHit(item, c[item.key][i])) { flag = 0; break; }
          }
        }
      }
      flags[i] = flag;
    }
    return flags;
  }

  function applySellContexts(picked, buyFlags) {
    const c = data.components || {};
    const baseSell = Array.isArray(c.sell_composite)
      ? c.sell_composite
      : (Array.isArray(data.sell_flag) ? data.sell_flag : null);
    const sellFlags = new Array(data.time.length).fill(0);
    if (!baseSell) return sellFlags;

    const active = new Set(picked);
    requiredKeys(data).forEach((key) => active.add(key));
    const sellConfirms = data.contexts.filter(
      (item) => item.kind === "sell_confirm" && active.has(item.key) && Array.isArray(c[item.key])
    );

    for (let i = 0; i < data.time.length; i += 1) {
      if (buyFlags && buyFlags[i]) continue;
      let flag = baseSell[i] ? 1 : 0;
      if (flag && sellConfirms.length > 0) {
        for (const item of sellConfirms) {
          if (!isHit(item, c[item.key][i])) {
            flag = 0;
            break;
          }
        }
      }
      sellFlags[i] = flag;
    }
    return sellFlags;
  }

  function summarise(flags) {
    let signals = 0, hits = 0, hit3 = 0, hit45 = 0, held = 0, heldHits = 0;
    const holdout = (data.summary && data.summary.holdout_from) || "2015-01-01";
    data.time.forEach((day, index) => {
      const outcome = data.outcome[index];
      if (outcome === null || outcome === undefined || !flags[index]) return;
      signals += 1;
      hits += outcome;
      if (data.hit3 && data.hit3[index] === 1) hit3 += 1;
      else if (outcome === 1) hit45 += 1;
      if (day >= holdout) { held += 1; heldHits += outcome; }
    });
    return {
      signals,
      precision: signals ? hits / signals : null,
      precision3: signals ? hit3 / signals : null,
      precision45: signals ? hit45 / signals : null,
      holdoutSignals: held,
      holdoutPrecision: held ? heldHits / held : null,
    };
  }

  function summariseSell(sellFlags) {
    let signals = 0, hits = 0, hit3 = 0, hit45 = 0, held = 0, heldHits = 0;
    const holdout = (data.summary && data.summary.holdout_from) || "2015-01-01";
    data.time.forEach((day, index) => {
      if (!sellFlags[index]) return;
      const base = data.base_close ? data.base_close[index] : null;
      const c5 = data.close5 ? data.close5[index] : null;
      const c3 = data.close3 ? data.close3[index] : null;
      if (base === null || base === undefined || c5 === null || c5 === undefined) return;
      const down5 = c5 < base ? 1 : 0;
      const down3 = c3 !== null && c3 !== undefined && c3 < base ? 1 : 0;
      signals += 1;
      hits += down5;
      if (down3) hit3 += 1;
      else if (down5) hit45 += 1;
      if (day >= holdout) { held += 1; heldHits += down5; }
    });
    return {
      signals,
      precision: signals ? hits / signals : null,
      precision3: signals ? hit3 / signals : null,
      precision45: signals ? hit45 / signals : null,
      holdoutSignals: held,
      holdoutPrecision: held ? heldHits / held : null,
    };
  }

  function summariseActual() {
    let totalUp = 0, up3 = 0, up45 = 0, up5 = 0, heldUp = 0, heldUp5 = 0;
    let totalDown = 0, down3 = 0, down45 = 0, down5 = 0, heldDown = 0, heldDown5 = 0;
    const holdout = (data.summary && data.summary.holdout_from) || "2015-01-01";
    data.time.forEach((day, index) => {
      const outcome = data.outcome[index];
      if (outcome !== null && outcome !== undefined) {
        totalUp += 1;
        up5 += outcome;
        if (data.hit3 && data.hit3[index] === 1) up3 += 1;
        else if (outcome === 1) up45 += 1;
        if (day >= holdout) { heldUp += 1; heldUp5 += outcome; }
      }
      const base = data.base_close ? data.base_close[index] : null;
      const c5 = data.close5 ? data.close5[index] : null;
      const c3 = data.close3 ? data.close3[index] : null;
      if (base !== null && base !== undefined && c5 !== null && c5 !== undefined) {
        const d5 = c5 < base ? 1 : 0;
        const d3 = c3 !== null && c3 !== undefined && c3 < base ? 1 : 0;
        totalDown += 1;
        down5 += d5;
        if (d3) down3 += 1;
        else if (d5) down45 += 1;
        if (day >= holdout) { heldDown += 1; heldDown5 += d5; }
      }
    });
    return {
      up: {
        total: totalUp,
        precision: totalUp ? up5 / totalUp : null,
        precision3: totalUp ? up3 / totalUp : null,
        precision45: totalUp ? up45 / totalUp : null,
        holdoutPrecision: heldUp ? heldUp5 / heldUp : null,
      },
      down: {
        total: totalDown,
        precision: totalDown ? down5 / totalDown : null,
        precision3: totalDown ? down3 / totalDown : null,
        precision45: totalDown ? down45 / totalDown : null,
        holdoutPrecision: heldDown ? heldDown5 / heldDown : null,
      },
    };
  }

  function row(table, values, header) {
    const tr = document.createElement("tr");
    values.forEach((value, index) => {
      const cell = document.createElement(header || index === 0 ? "th" : "td");
      if (header) cell.scope = "col";
      else if (index === 0) cell.scope = "row";
      cell.textContent = value;
      tr.appendChild(cell);
    });
    table.appendChild(tr);
  }

  function saveMarketState() {
    marketStates.set(currentMarket, {
      selected: new Set(selected),
      ruleConfig: { ...ruleConfig },
    });
  }

  const tr = (zh, en) => (window.fcI18n ? window.fcI18n.t(zh, en) : zh);

  function updateToggleUI(isOpen) {
    const toggleBtn = document.querySelector("#ctx-toggle");
    if (!toggleBtn || !data) return;
    const active = data.contexts.filter((item) => selected.has(item.key) || item.required);
    toggleBtn.textContent = tr("因子", "Factors") + " (" + active.length + "/" + data.contexts.length + ") " + (isOpen ? "\u25B4" : "\u25BE");
    toggleBtn.setAttribute("aria-expanded", String(isOpen));
    toggleBtn.classList.toggle("active", isOpen);
    toggleBtn.title = isOpen ? tr("收起因子配置面板", "Close the factors panel") : tr("展开因子配置面板", "Configure model context factors");
  }

  function setOpen(open) {
    const panel = document.querySelector(".ctxbar");
    if (!panel) return;
    panel.classList.toggle("collapsed", !open);
    updateToggleUI(open);
  }

  function summariseRangeStock(flags, sellFlags) {
    const holdout = (data.summary && data.summary.holdout_from) || "1900-01-01";
    const fmtLift = (r, b) => (r == null || b == null ? null : r - b);
    function tally(pairs, base13, base35, base15) {
      const m = pairs.length;
      if (!m) {
        return {
          signals: 0, hits13: 0, hits35: 0, hits15: 0, misses: 0,
          rate13: null, rate35: null, rate15: null,
          base13, base35, base15,
          lift13: null, lift35: null, lift15: null,
        };
      }
      let c13 = 0, c35 = 0, c15 = 0;
      pairs.forEach(([idx, isSell]) => {
        if ((isSell ? data.sell_hit_1_3[idx] : data.hit_1_3[idx]) === 1) c13 += 1;
        if ((isSell ? data.sell_hit_3_5[idx] : data.hit_3_5[idx]) === 1) c35 += 1;
        if ((isSell ? data.sell_hit_1_5[idx] : data.hit_1_5[idx]) === 1) c15 += 1;
      });
      const r13 = c13 / m, r35 = c35 / m, r15 = c15 / m;
      return {
        signals: m,
        hits13: c13,
        hits35: c35,
        hits15: c15,
        misses: m - c15,
        rate13: r13,
        rate35: r35,
        rate15: r15,
        base13,
        base35,
        base15,
        lift13: fmtLift(r13, base13),
        lift35: fmtLift(r35, base35),
        lift15: fmtLift(r15, base15),
      };
    }
    const bPairs = [], sPairs = [];
    let uN = 0, bb13 = 0, bb35 = 0, bb15 = 0, sb13 = 0, sb35 = 0, sb15 = 0;
    data.time.forEach((day, idx) => {
      if (day < holdout) return;
      if (data.hit_1_5[idx] === null || data.hit_1_5[idx] === undefined) return;
      uN += 1;
      if (data.hit_1_3[idx] === 1) bb13 += 1;
      if (data.hit_3_5 && data.hit_3_5[idx] === 1) bb35 += 1;
      if (data.hit_1_5[idx] === 1) bb15 += 1;
      if (data.sell_hit_1_3 && data.sell_hit_1_3[idx] === 1) sb13 += 1;
      if (data.sell_hit_3_5 && data.sell_hit_3_5[idx] === 1) sb35 += 1;
      if (data.sell_hit_1_5 && data.sell_hit_1_5[idx] === 1) sb15 += 1;
      if (flags[idx]) bPairs.push([idx, false]);
      else if (sellFlags[idx]) sPairs.push([idx, true]);
    });
    const bBase13 = uN ? bb13 / uN : null;
    const bBase35 = uN ? bb35 / uN : null;
    const bBase15 = uN ? bb15 / uN : null;
    const sBase13 = uN ? sb13 / uN : null;
    const sBase35 = uN ? sb35 / uN : null;
    const sBase15 = uN ? sb15 / uN : null;
    const totN = bPairs.length + sPairs.length;
    const wb = totN ? bPairs.length / totN : 1;
    const ws = totN ? sPairs.length / totN : 0;
    const tBase13 = bBase13 != null && sBase13 != null ? wb * bBase13 + ws * sBase13 : bBase13;
    const tBase35 = bBase35 != null && sBase35 != null ? wb * bBase35 + ws * sBase35 : bBase35;
    const tBase15 = bBase15 != null && sBase15 != null ? wb * bBase15 + ws * sBase15 : bBase15;
    return {
      sessions: uN,
      total: tally(bPairs.concat(sPairs), tBase13, tBase35, tBase15),
      buy: tally(bPairs, bBase13, bBase35, bBase15),
      sell: tally(sPairs, sBase13, sBase35, sBase15),
    };
  }

  const fmtPp = (val) => (val === null || val === undefined ? "—" : (val >= 0 ? "+" : "−") + Math.abs(val * 100).toFixed(1) + "pp");

  function render() {
    if (!data) return;
    saveMarketState();
    const flags = applyContexts(selected, ruleConfig);
    const sellFlags = applySellContexts(selected, flags);
    onFlags(flags, sellFlags);
    const isRangeStock = Array.isArray(data.hit_1_5);
    const now = summarise(flags);
    const sellNow = summariseSell(sellFlags);
    const actual = summariseActual();
    const latestIdx = data.time.length - 1;
    const latestFlag = flags[latestIdx];
    const latestSellFlag = sellFlags[latestIdx];

    const totalSignals = now.signals + sellNow.signals;
    const totalHits =
      (now.precision != null ? Math.round(now.precision * now.signals) : 0) +
      (sellNow.precision != null ? Math.round(sellNow.precision * sellNow.signals) : 0);
    const totalPrecision = totalSignals ? totalHits / totalSignals : null;
    const totalHoldoutSignals = now.holdoutSignals + sellNow.holdoutSignals;
    const totalHoldoutHits =
      (now.holdoutPrecision != null ? Math.round(now.holdoutPrecision * now.holdoutSignals) : 0) +
      (sellNow.holdoutPrecision != null ? Math.round(sellNow.holdoutPrecision * sellNow.holdoutSignals) : 0);
    const totalHoldoutPrecision = totalHoldoutSignals ? totalHoldoutHits / totalHoldoutSignals : null;

    const rangeStats = isRangeStock ? summariseRangeStock(flags, sellFlags) : null;
    const evStats = (typeof window.computeExpectedValueSummary === "function")
      ? window.computeExpectedValueSummary(data, flags, sellFlags)
      : null;
    const fmtEv = (v, d = 2) => (v == null || !Number.isFinite(v) ? "—" : (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(d) + "%");
    const fmtPf = (b) => (b && b.profitFactor != null ? b.profitFactor.toFixed(2) : "—");

    const table = document.querySelector("#ctx-table");
    if (table) {
      table.replaceChildren();
      if (isRangeStock && rangeStats) {
        row(table, [tr("范围与期望指标 (扣0.2%双边费)", "Range metrics (0.2% round-trip fee)"), tr("买+卖合计", "Buy + sell"), tr("看涨 (BUY)", "Bullish (BUY)"), tr("看跌 (SELL)", "Bearish (SELL)")], true);
        if (evStats) {
          row(table, [tr("5d 净期望 EV (去重叠)", "5d net EV (non-overlapping)"), fmtEv(evStats.total.netEv), fmtEv(evStats.buy.netEv), fmtEv(evStats.sell.netEv)]);
          row(table, [tr("随机基准 / 择时超额", "Random baseline / timing edge"), fmtEv(evStats.total.randNetEv) + " / " + fmtEv(evStats.total.alphaEv), fmtEv(evStats.buy.randNetEv) + " / " + fmtEv(evStats.buy.alphaEv), fmtEv(evStats.sell.randNetEv) + " / " + fmtEv(evStats.sell.alphaEv)]);
          row(table, [tr("c5 定点胜率 / 盈亏比 PF", "Day 5 win rate / profit factor"), pct(evStats.total.c5WinRate) + " / " + fmtPf(evStats.total), pct(evStats.buy.c5WinRate) + " / " + fmtPf(evStats.buy), pct(evStats.sell.c5WinRate) + " / " + fmtPf(evStats.sell)]);
          row(table, [tr("去重叠复利 (独立笔)", "Compound return (non-overlapping trades)"), fmtEv(evStats.total.stratCum, 1) + " (" + evStats.total.nIndep + ")", fmtEv(evStats.buy.stratCum, 1) + " (" + evStats.buy.nIndep + ")", fmtEv(evStats.sell.stratCum, 1) + " (" + evStats.sell.nIndep + ")"]);
        }
        row(table, [tr("已结算信号数", "Settled signals"), String(rangeStats.total.signals), String(rangeStats.buy.signals), String(rangeStats.sell.signals)]);
        row(table, [tr("1~3d 命中率 (Lift)", "1–3d hit rate / lift"), pct(rangeStats.total.rate13) + " / " + fmtPp(rangeStats.total.lift13), pct(rangeStats.buy.rate13) + " / " + fmtPp(rangeStats.buy.lift13), pct(rangeStats.sell.rate13) + " / " + fmtPp(rangeStats.sell.lift13)]);
        row(table, [tr("1~5d 命中率 (Lift)", "1–5d hit rate / lift"), pct(rangeStats.total.rate15) + " / " + fmtPp(rangeStats.total.lift15), pct(rangeStats.buy.rate15) + " / " + fmtPp(rangeStats.buy.lift15), pct(rangeStats.sell.rate15) + " / " + fmtPp(rangeStats.sell.lift15)]);
        row(table, [tr("1~5d 无脑基准", "1–5d baseline"), pct(rangeStats.total.base15), pct(rangeStats.buy.base15), pct(rangeStats.sell.base15)]);
        row(table, [
          tr("最新交易日", "Latest session"),
          latestFlag ? "BUY" : latestSellFlag ? "SELL" : "HOLD",
          latestFlag ? "BUY" : "—",
          latestSellFlag ? "SELL" : "—",
        ]);
      } else {
        row(table, ["", tr("预测上涨 (BUY)", "Predicted up (BUY)"), tr("真实上涨 (基率)", "Actual up (base rate)"), tr("预测下跌 (SELL)", "Predicted down (SELL)"), tr("真实下跌 (基率)", "Actual down (base rate)")], true);
        row(table, [tr("样本 / 信号数", "Samples / signals"), String(now.signals), String(actual.up.total), String(sellNow.signals), String(actual.down.total)]);
        row(table, [tr("1–3d 命中率", "1–3d hit rate"), pct(now.precision3), pct(actual.up.precision3), pct(sellNow.precision3), pct(actual.down.precision3)]);
        row(table, [tr("4–5d 补中率", "First hit on days 4–5"), pct(now.precision45), pct(actual.up.precision45), pct(sellNow.precision45), pct(actual.down.precision45)]);
        row(table, [tr("5d 收盘命中率", "Day 5 close hit rate"), pct(now.precision), pct(actual.up.precision), pct(sellNow.precision), pct(actual.down.precision)]);
        row(table, [tr("2015+ 样本外", "Out of sample since 2015"), pct(now.holdoutPrecision) + " (" + now.holdoutSignals + ")", pct(actual.up.holdoutPrecision), pct(sellNow.holdoutPrecision) + " (" + sellNow.holdoutSignals + ")", pct(actual.down.holdoutPrecision)]);
        row(table, [
          tr("买卖合并总准确率", "Combined accuracy"),
          tr("全样本 ", "Full sample ") + pct(totalPrecision) + " (" + totalSignals + ")",
          "—",
          "2015+ " + pct(totalHoldoutPrecision) + " (" + totalHoldoutSignals + ")",
          "—",
        ]);
        row(table, [
          tr("最新交易日", "Latest session"),
          latestFlag ? "BUY" : "—",
          "—",
          latestSellFlag ? "SELL" : "—",
          "—",
        ]);
      }
    }

    const active = data.contexts.filter((item) => selected.has(item.key) || item.required);
    const starts = active.map((item) => item.available_from || "0000-00-00").sort();
    const effectiveFrom = starts.length ? starts[starts.length - 1] : "—";

    const ruleLabel =
      (ruleConfig.triggerMode === "consensus" ? "consensus ≥2" : ruleConfig.triggerMode === "all" ? "strict AND" : "any OR") +
      (ruleConfig.vetoMode === "consensus" ? " · veto ≥2" : "");

    const rule = document.querySelector("#rule");
    if (rule) {
      rule.textContent = "";
      if (isRangeStock && rangeStats) {
        if (typeof window.renderHeroMetricsGrid === "function") {
          window.renderHeroMetricsGrid(rule, data, flags, sellFlags, { mode: "rules", dirMode: "both" });
        } else {
          rule.textContent = tr("规则模式：", "Rule mode: ") + rangeStats.total.signals + tr("笔 · 1~5d ", " trades · 1–5d ") + pct(rangeStats.total.rate15);
        }
      } else {
        const buyLine = document.createElement("span");
        buyLine.className = "rule-line";
        buyLine.textContent = tr(
          "▲ 预测上涨 " + now.signals +
            " · 5d " + pct(now.precision) + " (2015+ " + pct(now.holdoutPrecision) + ") vs 基率 " + pct(actual.up.precision) +
            " · 1-3d " + pct(now.precision3),
          "▲ Buy signals " + now.signals +
            " · 5d " + pct(now.precision) + " (2015+ " + pct(now.holdoutPrecision) + ") vs base " + pct(actual.up.precision) +
            " · 1-3d " + pct(now.precision3)
        );
        const sellLine = document.createElement("span");
        sellLine.className = "rule-line";
        sellLine.textContent = tr(
          "▼ 预测下跌 " + sellNow.signals +
            " · 5d " + pct(sellNow.precision) + " (2015+ " + pct(sellNow.holdoutPrecision) + ") vs 基率 " + pct(actual.down.precision) +
            " · 总准确率 " + pct(totalHoldoutPrecision) +
            " · " + active.length + "/" + data.contexts.length + " 因子 (" + ruleLabel + ")",
          "▼ Sell signals " + sellNow.signals +
            " · 5d " + pct(sellNow.precision) + " (2015+ " + pct(sellNow.holdoutPrecision) + ") vs base " + pct(actual.down.precision) +
            " · Total " + pct(totalHoldoutPrecision) +
            " · " + active.length + "/" + data.contexts.length + " factors (" + ruleLabel + ")"
        );
        rule.appendChild(buyLine);
        rule.appendChild(sellLine);
      }
    }

    const statusElem = document.querySelector("#ctx-status");
    if (statusElem) {
      statusElem.textContent = tr(
        active.length + "/" + data.contexts.length + " 因子 · 买 " +
          now.signals + " / 卖 " + sellNow.signals + " · 起始 " + effectiveFrom,
        active.length + "/" + data.contexts.length + " contexts · BUY " +
          now.signals + " / SELL " + sellNow.signals + " · from " + effectiveFrom
      );
    }

    const baseRate = data.summary.base_rate ?? (data.summary.all || {}).base_rate;
    const noteElem = document.querySelector("#ctx-note");
    if (noteElem) {
      noteElem.textContent = active.length
        ? tr(
            "当前启用: " + active.map((item) => item.label).join(" · ") +
              " | 随机日基率 " + pct(baseRate) +
              (now.signals < 60 ? " | 信号不足 60 笔，准确率仅供参考" : ""),
            "Using: " + active.map((item) => item.label).join(" · ") +
              " | any random day " + pct(baseRate) +
              (now.signals < 60 ? " | fewer than 60 signals: treat precision as noise" : "")
          )
        : tr("未选择任何因子：无信号。", "Nothing selected: no signals at all.");
    }

    const panel = document.querySelector(".ctxbar");
    const isOpen = panel && !panel.classList.contains("collapsed");
    updateToggleUI(isOpen);
  }

  // Shared factor keys can have different rules on an index and an individual stock.
  function factorNote(item) {
    if (item.note_en) return tr(item.note, item.note_en);
    if (!/[一-龥]/.test(item.note)) return item.note || "";
    const stock = Boolean(data.slug);
    const ssec = currentMarket === "ssec";
    const stretch = "Block entries when S5 ≥ +1.25 and volume Z20 < +0.8. Strong volume breakouts are allowed.";
    const notes = {
      composite: "Buy when the pre-open five-factor score reaches the historical top 10%.",
      cal_cpi: "Additional buy signal 0–3 days before CPI if the score is at or above its historical median.",
      cal_nfp: "Additional buy signal 3–7 days before payrolls if the score is at or above its historical median.",
      tnx_surge_veto: "Block buys when the US 10Y yield rises at least 15 bp in five sessions." + (stock ? "" : " Blocked signals had a 35.7% win rate."),
      oil_surge_veto: "Block buys when USO gains at least 12% in 20 sessions.",
      skew_tail_veto: "Block buys when pre-open Cboe SKEW reaches 145.",
      qqq_gap_veto: "Block buys when QQQ opens more than 2% above the previous close.",
      spy_gap_veto: "Block buys when SPY opens more than 1.5% above the previous close.",
      qqq_stretch_vol_veto: stretch,
      spy_stretch_vol_veto: stretch,
      ssec_gap_veto: "Block buys on opening gaps above +1%. Blocked signals averaged −0.55% over five days.",
      stock_gap_veto: "Block buys on a gap Z-score above +1.25, prior S5 ≥ +1.25 with volume Z20 < +0.8, or during the IPO lockup expiry window.",
      huijin_etf_buy: data.market_type === "hk"
        ? "Prior 3033.HK washout Z ≥ +1.35 triggers a buy and waives volume confirmation."
        : "A prior mean turnover-share Z20 ≥ +1.5 across the four broad ETFs triggers a buy and blocks shorts." + (stock ? "" : " At least three ETFs are required."),
      ssec_vol_confirm: stock
        ? "Require prior volume Z20 ≥ +0.8 or peer confirmation. Index support and deep oversold signals are exempt."
        : "Require prior Shanghai volume Z20 ≥ +1.0 for overnight US buys. Index support and S5 ≤ −1.25 are exempt. Win rate since 2015: 68.2%.",
      ssec_oversold_exempt: stock
        ? "Waive volume confirmation when prior S5 ≤ −1.15 or RSI ≤ 38."
        : "Waive volume confirmation when prior Shanghai S5 ≤ −1.25. Exempt signals had a 70% out-of-sample win rate.",
      short_vol_resonance: stock
        ? "Confirm a bottom-decile composite score with inverse ETF short volume Z20 ≥ +1.0 or prior S5 ≥ +1.0."
        : ssec ? "Overnight US inverse ETF volume share Z20 ≥ +1.0 confirms sells. Out-of-sample 3-day hit rate: 74.3%."
          : "Prior inverse ETF volume share Z20 ≥ +1.0 confirms sells. Z20 ≥ +1.5 still allows squeeze buys.",
      cny_deprec_confirm: "A 20-day rise in USD/CNY confirms the sell signal.",
    };
    return tr(item.note, notes[item.key] || item.note);
  }

  function buildPicker() {
    const holder = document.querySelector("#ctx-picker");
    if (!holder || !data) return;
    holder.replaceChildren();

    const groups = {};
    data.contexts.filter((item) => item.group).forEach((item) => {
      (groups[item.group] = groups[item.group] || []).push(item.key);
    });

    function option(item) {
      const label = document.createElement("label");
      label.className = "ctx-item";
      const box = document.createElement("input");
      const required = Boolean(item.required);
      box.type = item.group ? "radio" : "checkbox";
      if (item.group) box.name = "group-" + item.group;
      box.checked = required || selected.has(item.key);
      box.disabled = required;
      if (required) label.classList.add("required");
      box.onchange = () => {
        if (item.group) {
          groups[item.group].forEach((key) => selected.delete(key));
          if (box.checked) selected.add(item.key);
          buildPicker();
        } else if (box.checked) {
          selected.add(item.key);
        } else {
          selected.delete(item.key);
        }
        render();
      };
      const text = document.createElement("span");
      const kindLabel = {
        trigger: tr("触发", "trigger"),
        boost: tr("增强", "boost"),
        veto: tr("否决", "veto"),
        sell_confirm: tr("卖出确认", "sell confirmation"),
        buy_confirm: tr("买入确认", "buy confirmation"),
        buy_exempt: tr("量能豁免", "volume exemption"),
      }[item.kind] || item.kind;
      text.textContent = item.label + " ";
      const description = document.createElement("span");
      description.className = "kind";
      description.textContent = "· " + kindLabel;
      if (required) {
        const badge = document.createElement("span");
        badge.className = "badge";
        badge.textContent = tr("始终开启", "always on");
        description.append(" ", badge);
      }
      description.append(" · " + factorNote(item));
      text.appendChild(description);
      label.appendChild(box);
      label.appendChild(text);
      return label;
    }

    const standalone = document.createElement("div");
    standalone.className = "ctx-standalone";
    data.contexts.filter((item) => !item.group).forEach((item) => standalone.appendChild(option(item)));
    holder.appendChild(standalone);

    Object.entries(groups).forEach(([name, keys]) => {
      const members = data.contexts.filter((item) => item.group === name);
      const field = document.createElement("fieldset");
      field.className = "ctx-group";
      const legend = document.createElement("legend");
      legend.textContent = (members[0].group_label || name) + " · select one";
      field.appendChild(legend);

      const offLabel = document.createElement("label");
      offLabel.className = "ctx-item";
      const offBox = document.createElement("input");
      offBox.type = "radio";
      offBox.name = "group-" + name;
      offBox.checked = keys.every((key) => !selected.has(key));
      offBox.onchange = () => {
        keys.forEach((key) => selected.delete(key));
        buildPicker();
        render();
      };
      const offText = document.createElement("span");
      offText.innerHTML = 'None <span class="kind">· off · no news veto</span>';
      offLabel.appendChild(offBox);
      offLabel.appendChild(offText);
      field.appendChild(offLabel);

      members.forEach((item) => field.appendChild(option(item)));
      holder.appendChild(field);
    });

    // 判断函数规则配置：让用户不再受限于写死的单一布尔规则
    const ruleBar = document.createElement("div");
    ruleBar.className = "ctx-rule-bar";

    const trigField = document.createElement("div");
    trigField.className = "ctx-rule-field";
    const trigLabel = document.createElement("label");
    trigLabel.htmlFor = "ctx-trigger-mode";
    trigLabel.textContent = tr("触发判断函数", "Trigger rule");
    const trigSelect = document.createElement("select");
    trigSelect.id = "ctx-trigger-mode";
    [
      ["any", tr("任一触发即命中 (OR)", "Any selected trigger (OR)")],
      ["consensus", tr("多因子共振 (≥ 2)", "Multi-factor consensus (≥ 2)")],
      ["all", tr("全部触发才命中 (AND)", "All selected triggers (AND)")],
    ].forEach(([val, text]) => {
      const opt = document.createElement("option");
      opt.value = val;
      opt.textContent = text;
      opt.selected = ruleConfig.triggerMode === val;
      trigSelect.appendChild(opt);
    });
    trigSelect.onchange = () => {
      ruleConfig.triggerMode = trigSelect.value;
      render();
    };
    trigField.appendChild(trigLabel);
    trigField.appendChild(trigSelect);

    const vetoField = document.createElement("div");
    vetoField.className = "ctx-rule-field";
    const vetoLabel = document.createElement("label");
    vetoLabel.htmlFor = "ctx-veto-mode";
    vetoLabel.textContent = tr("否决容忍度", "Veto tolerance");
    const vetoSelect = document.createElement("select");
    vetoSelect.id = "ctx-veto-mode";
    [
      ["any", tr("严格一票否决 (任一命中即取消)", "Strict veto (any 1 hit cancels)")],
      ["consensus", tr("双重确认否决 (≥ 2 命中)", "Double-confirm veto (≥ 2 hits)")],
    ].forEach(([val, text]) => {
      const opt = document.createElement("option");
      opt.value = val;
      opt.textContent = text;
      opt.selected = ruleConfig.vetoMode === val;
      vetoSelect.appendChild(opt);
    });
    vetoSelect.onchange = () => {
      ruleConfig.vetoMode = vetoSelect.value;
      render();
    };
    vetoField.appendChild(vetoLabel);
    vetoField.appendChild(vetoSelect);

    ruleBar.appendChild(trigField);
    ruleBar.appendChild(vetoField);
    holder.appendChild(ruleBar);
  }

  function bindGlobalEvents() {
    if (eventsBound) return;
    eventsBound = true;

    const resetBtn = document.querySelector("#ctx-reset");
    if (resetBtn) {
      resetBtn.onclick = () => {
        selected = new Set(requiredKeys(data));
        ruleConfig = { triggerMode: "any", vetoMode: "any" };
        buildPicker();
        render();
      };
    }

    const allBtn = document.querySelector("#ctx-all");
    if (allBtn) {
      allBtn.onclick = () => {
        selected = new Set(data.contexts.map((item) => item.key));
        buildPicker();
        render();
      };
    }

    const toggleBtn = document.querySelector("#ctx-toggle");
    if (toggleBtn) {
      toggleBtn.onclick = (e) => {
        e.stopPropagation();
        const panel = document.querySelector(".ctxbar");
        const isOpen = panel && !panel.classList.contains("collapsed");
        setOpen(!isOpen);
      };
    }

    const closeBtn = document.querySelector("#ctx-close");
    if (closeBtn) {
      closeBtn.onclick = (e) => {
        e.stopPropagation();
        setOpen(false);
      };
    }

    document.addEventListener("click", (e) => {
      const panel = document.querySelector(".ctxbar");
      if (!panel || panel.classList.contains("collapsed")) return;
      if (panel.contains(e.target)) return;
      if (toggleBtn && toggleBtn.contains(e.target)) return;
      setOpen(false);
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        const panel = document.querySelector(".ctxbar");
        if (panel && !panel.classList.contains("collapsed")) {
          setOpen(false);
          if (toggleBtn) toggleBtn.focus();
        }
      }
    });
  }

  window.explainCtxAt = function (index, direction) {
    if (!data || index == null || index < 0 || index >= data.time.length) return null;
    const c = data.components || {};
    const active = new Set(selected);
    requiredKeys(data).forEach((key) => active.add(key));

    if (direction === "SELL") {
      const baseSell = Array.isArray(c.sell_composite)
        ? Boolean(c.sell_composite[index])
        : Boolean(data.sell_flag && data.sell_flag[index]);
      const checks = [
        {
          key: "sell_composite",
          label: tr("跨资产复合因子 ≤ 历史 10% 分位", "Cross-asset composite ≤ historical 10th percentile"),
          kind: "trigger",
          hit: baseSell,
          passed: baseSell,
        },
      ];
      const sellConfirms = data.contexts.filter(
        (item) => item.kind === "sell_confirm" && active.has(item.key) && Array.isArray(c[item.key])
      );
      const confirmLabels = [];
      sellConfirms.forEach((item) => {
        const rawVal = Number(c[item.key][index] || 0);
        const hitVal = isHit(item, rawVal);
        let lbl = item.label;
        if (item.key === "short_vol_resonance") {
          lbl = rawVal >= 2
            ? tr("反向 ETF 做空激增共振 (Short Z20 ≥ +1.5)", "Inverse ETF short volume spike (Short Z20 ≥ +1.5)")
            : tr("反向 ETF 做空放量共振 (Short Z20 ≥ +1.0)", "Elevated inverse ETF short volume (Short Z20 ≥ +1.0)");
          confirmLabels.push(tr("做空放量共振", "Short volume confirmation"));
        } else if (item.key === "cny_deprec_confirm") {
          lbl = tr("人民币贬值通道确认 (USD/CNY 20d > 0)", "Yuan depreciation confirmed (USD/CNY 20d > 0)");
          confirmLabels.push(tr("汇率贬值共振", "FX confirmation"));
        } else {
          confirmLabels.push(item.label);
        }
        checks.push({
          key: item.key,
          label: lbl,
          kind: "trigger",
          hit: hitVal,
          passed: hitVal,
          raw: rawVal,
        });
      });
      return {
        direction: "SELL",
        ruleSummary: tr("复合因子 ≤ 10% 分位", "Composite ≤ 10th percentile") + (confirmLabels.length ? " + " + confirmLabels.join(" + ") : ""),
        checks,
      };
    }

    const contexts = data.contexts.filter((item) => active.has(item.key) && Array.isArray(c[item.key]));
    const triggers = contexts.filter((item) => item.kind === "trigger" || item.kind === "boost");
    const buyConfirms = contexts.filter((item) => item.kind === "buy_confirm");
    const buyExempts = new Map(
      contexts.filter((item) => item.kind === "buy_exempt").map((item) => [item.key, item])
    );
    const vetoes = contexts.filter((item) => item.kind === "veto");
    const checks = [];
    triggers.forEach((item) => {
      const hit = isHit(item, c[item.key][index]);
      checks.push({
        key: item.key,
        label: item.label,
        kind: item.kind,
        hit,
        passed: hit,
        raw: c[item.key][index],
      });
    });
    buyConfirms.forEach((bc) => {
      const rawVal = Number(c[bc.key][index] || 0);
      const hitVal = isHit(bc, rawVal);
      const exemptTriggerFired = Array.isArray(bc.exempt_triggers) && triggers.some(
        (t) => bc.exempt_triggers.includes(t.key) && isHit(t, c[t.key][index])
      );
      let exemptFactorItem = null;
      let exemptFactorRaw = 0;
      if (Array.isArray(bc.exempt_by)) {
        for (const exKey of bc.exempt_by) {
          const exIt = buyExempts.get(exKey);
          if (exIt && isHit(exIt, c[exKey][index])) {
            exemptFactorItem = exIt;
            exemptFactorRaw = Number(c[exKey][index] || 0);
            break;
          }
        }
      }
      const exemptFired = Boolean(exemptTriggerFired || exemptFactorItem);
      let lbl = bc.label;
      if (bc.key === "ssec_vol_confirm") {
        if (rawVal >= 2) lbl = tr("A股昨日巨量突破共振 (SSEC Vol Z20 ≥ +1.5)", "Prior session: volume breakout (SSEC Vol Z20 ≥ +1.5)");
        else if (hitVal) lbl = tr("A股昨日放量活跃共振 (SSEC Vol Z20 ≥ +1.0)", "Prior session: elevated volume (SSEC Vol Z20 ≥ +1.0)");
        else if (exemptTriggerFired) lbl = tr("A股昨日量能未超 +1.0（国家队护盘买点已豁免）", "Prior volume ≤ +1.0. State support signal exempts this entry.");
        else if (exemptFactorItem) {
          lbl = exemptFactorRaw >= 2
            ? tr("A股昨日缩量极度超跌豁免 (S5 ≤ -1.75 · 地量黄金坑放行)", "Extreme oversold exemption on low volume (S5 ≤ −1.75)")
            : tr("A股昨日缩量超跌势能豁免 (S5 ≤ -1.25 · 地量坑放行)", "Oversold exemption on low volume (S5 ≤ −1.25)");
        } else lbl = tr("A股昨日放量共振确认 (需 SSEC Vol Z20 ≥ +1.0)", "Prior volume confirmation required (SSEC Vol Z20 ≥ +1.0)");
      }
      checks.push({
        key: bc.key,
        label: lbl,
        kind: exemptFired && !hitVal ? "boost" : "trigger",
        hit: hitVal || exemptFired,
        passed: hitVal || exemptFired,
        raw: rawVal,
      });
    });
    if (Array.isArray(c.short_vol_resonance) && Number(c.short_vol_resonance[index] || 0) >= 2) {
      checks.push({
        key: "short_squeeze_fuel",
        label: tr("反向 ETF 逼空燃料共振 (Short Z20 ≥ +1.5 · 保留买入不否决)", "Inverse ETF short squeeze potential (Short Z20 ≥ +1.5, buy allowed)"),
        kind: "boost",
        hit: true,
        passed: true,
        raw: 2,
      });
    }
    vetoes.forEach((item) => {
      const vetoed = isHit(item, c[item.key][index]);
      checks.push({
        key: item.key,
        label: item.label,
        kind: "veto",
        hit: vetoed,
        passed: !vetoed,
        raw: c[item.key][index],
      });
    });
    const trigLabel =
      ruleConfig.triggerMode === "consensus"
        ? tr("多因子共振 ≥2", "At least two triggers")
        : ruleConfig.triggerMode === "all"
          ? tr("全部触发 AND", "All triggers (AND)")
          : tr("任一触发 OR", "Any trigger (OR)");
    const buyConfirmSuffix = buyConfirms.length ? tr(" · 买点放量共振", " · Buy volume confirmation") : "";
    const vetoLabel = ruleConfig.vetoMode === "consensus" ? tr("双重否决 ≥2", "At least two vetoes") : tr("一票否决", "Any veto");
    return {
      direction: "BUY",
      ruleSummary: tr("触发规则：", "Triggers: ") + trigLabel + buyConfirmSuffix + tr(" · 否决规则：", " · Vetoes: ") + vetoLabel,
      checks,
    };
  };

  window.initCtxbar = function (document_, callback, options) {
    data = document_;
    onFlags = callback;
    currentMarket = (options && options.marketKey) || document_.instrument || "default";

    const saved = marketStates.get(currentMarket);
    if (saved) {
      selected = new Set(
        [...saved.selected].filter((key) => data.contexts.some((item) => item.key === key))
      );
      requiredKeys(data).forEach((key) => selected.add(key));
      ruleConfig = { ...saved.ruleConfig };
    } else {
      selected = new Set(defaultKeys(data));
      ruleConfig = { triggerMode: "any", vetoMode: "any" };
    }

    bindGlobalEvents();
    buildPicker();
    render();
  };
})();
