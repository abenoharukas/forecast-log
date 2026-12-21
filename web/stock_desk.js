(function () {
  const cfg = window.STOCK_DESK_CONFIG || {};
  const slug = cfg.slug || "xiangnong";
  const apiPath = cfg.apiPath || `/api/${slug}`;
  const fallbackPath = cfg.fallbackPath || `/deploy/dist/_meta/${slug}.json`;

  let currentDoc = null;
  let activeFilter = "ALL";
  let activeSpanBars = cfg.defaultSpanBars !== undefined ? Number(cfg.defaultSpanBars) : 420;
  let showConeLines = true;
  let showCmp1 = false;
  let showCmp2 = false;
  let slidersInitialized = false;

  let priceChart = null;
  let scoreChart = null;
  let candleSeries = null;
  let cmp1Series = null;
  let cmp2Series = null;
  let scoreSeries = null;
  let scoreBuyLine = null;
  let scoreTrimLine = null;
  let conePriceLines = [];

  const fmtPct = (v, plus = true) => {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    const n = Number(v);
    return (plus && n > 0 ? "+" : "") + n.toFixed(2) + "%";
  };
  const fmtCny = (v) => (v === null || v === undefined ? "—" : "¥" + Number(v).toFixed(2));

  function medianOf(arr) {
    if (!arr.length) return null;
    const s = [...arr].sort((a, b) => a - b);
    const m = Math.floor(s.length / 2);
    return s.length % 2 === 1 ? s[m] : 0.5 * (s[m - 1] + s[m]);
  }

  function initSlidersFromDoc(doc) {
    if (slidersInitialized || !doc?.fundamentals) return;
    const F = doc.fundamentals;
    const slProfit = document.getElementById("sl-profit");
    const slPe = document.getElementById("sl-pe");
    if (slProfit) {
      const baseP = Number(F.net_profit_2026e_yi || 50);
      const minP = Math.max(1, Math.round(baseP * 0.55 * 10) / 10);
      const maxP = Math.round(baseP * 1.55 * 10) / 10;
      const stepP = baseP >= 300 ? 10 : (baseP >= 40 ? 0.5 : 0.2);
      slProfit.min = String(minP);
      slProfit.max = String(maxP);
      slProfit.step = String(stepP);
      slProfit.value = String(baseP);
    }
    if (slPe) {
      const basePe = Number(F.target_pe_anchor || 20);
      const minPe = Math.max(4, Math.round(basePe * 0.5));
      const maxPe = Math.round(basePe * 1.75);
      const stepPe = basePe >= 60 ? 1 : 0.5;
      slPe.min = String(minPe);
      slPe.max = String(maxPe);
      slPe.step = String(stepPe);
      slPe.value = String(basePe);
    }
    slidersInitialized = true;
  }

  function updateValuationCalc() {
    if (!currentDoc) return;
    const spot = currentDoc.latest?.close || 1;
    const F = currentDoc.fundamentals;
    const shares = F.total_shares_billion || 1;
    const slProfit = document.getElementById("sl-profit");
    const slPe = document.getElementById("sl-pe");
    const profit = Number(slProfit ? slProfit.value : F.net_profit_2026e_yi);
    const targetPe = Number(slPe ? slPe.value : F.target_pe_anchor);

    const lblProfit = document.getElementById("lbl-profit");
    const lblPe = document.getElementById("lbl-pe");
    if (lblProfit) lblProfit.textContent = `${profit.toFixed(profit >= 300 ? 0 : 1)}亿`;
    if (lblPe) lblPe.textContent = `${targetPe.toFixed(targetPe >= 60 ? 0 : 1)}x`;

    const eps = profit / shares;
    const fairPx = eps * targetPe;
    const upside = ((fairPx / spot) - 1.0) * 100.0;
    const livePe = (spot * shares) / Math.max(profit, 0.01);

    document.getElementById("calc-fair").textContent = `¥${fairPx.toFixed(2)}`;
    const upEl = document.getElementById("calc-upside");
    upEl.textContent = fmtPct(upside);
    upEl.className = upside >= 0 ? "chg-pos" : "chg-neg";
    document.getElementById("calc-eps").textContent = `¥${eps.toFixed(3)}/股`;
    document.getElementById("calc-live-pe").textContent = `${livePe.toFixed(2)}x`;
  }

  function renderSummary(doc, usedStaticFallback = false) {
    const L = doc.latest;
    const F = doc.fundamentals;
    const R = doc.risk_wall;
    const B = doc.backtest;
    const G = doc.governance;
    const gates = doc.gates;
    const tpPct = Number(doc.peak_tp_pct || 2.0);

    document.getElementById("asof-label").textContent =
      `最新完结日线 ${L.date}` +
      (doc.intraday_preview ? ` · 盘中预览 ¥${doc.intraday_preview.close}` : "") +
      (usedStaticFallback ? ` · 本地缓存快照（重启 serve 启用实时 /${doc.slug}）` : "");

    document.getElementById("exch-meta").textContent =
      `${doc.exchange} ${doc.code} · 市值 ${F.market_cap_yi_cny.toFixed(0)}亿 · PE(26E) ${F.pe_2026e}x`;
    document.getElementById("spot-price").textContent = `¥${L.close.toFixed(2)}`;

    const c1 = document.getElementById("chg-1d");
    c1.textContent = `1D ${fmtPct(L.chg_1d_pct)}`;
    c1.className = L.chg_1d_pct >= 0 ? "chg-pos" : "chg-neg";
    document.getElementById("chg-20d").textContent =
      `5D ${fmtPct(L.chg_5d_pct)} · 20D ${fmtPct(L.chg_20d_pct)}`;

    const vb = document.getElementById("verdict-banner");
    vb.textContent = L.verdict_label;
    vb.className = "verdict-banner " + (
      L.buy_flag ? "verdict-buy" : (L.sell_flag || G.blind ? "verdict-trim" : "verdict-wait")
    );

    document.getElementById("prob-5d").textContent =
      L.prob_up_5d !== null ? `${(L.prob_up_5d * 100).toFixed(1)}%` : "BLIND";
    document.getElementById("comp-score").textContent =
      L.composite !== null ? (L.composite >= 0 ? `+${L.composite.toFixed(3)}` : L.composite.toFixed(3)) : "—";

    const ytdLabel = document.getElementById("ytd-dd-label");
    const ytdEl = document.getElementById("ytd-dd");
    if (doc.ipo_offer_price && L.vs_ipo_offer_pct !== null && L.vs_ipo_offer_pct !== undefined) {
      if (ytdLabel) ytdLabel.textContent = `较发行价¥${doc.ipo_offer_price} / 峰值回撤`;
      ytdEl.textContent = `${fmtPct(L.vs_ipo_offer_pct)} / ${fmtPct(L.dd_from_52w_high_pct)}`;
      ytdEl.className = L.vs_ipo_offer_pct >= 0 ? "chg-pos" : "chg-neg";
    } else {
      if (ytdLabel) ytdLabel.textContent = "年内涨跌 / 52W回撤";
      ytdEl.textContent = `${fmtPct(L.ytd_pct)} / ${fmtPct(L.dd_from_52w_high_pct)}`;
      ytdEl.className = L.ytd_pct >= 0 ? "chg-pos" : "chg-neg";
    }

    const rsiLabel = document.getElementById("rsi-bb-label");
    if (rsiLabel) {
      rsiLabel.textContent = `RSI(${L.rsi_period || 14}) / 布林 Z`;
    }
    document.getElementById("rsi-bb").textContent =
      `${L.rsi14 !== null ? L.rsi14.toFixed(1) : "—"} / ${L.bb_z20 !== null ? (L.bb_z20 >= 0 ? "+" : "") + L.bb_z20.toFixed(2) + "σ" : "—"}`;

    const gateTags = document.getElementById("gate-tags");
    gateTags.replaceChildren();
    const addTag = (txt, cls) => {
      const s = document.createElement("span");
      s.className = "tag" + (cls ? ` ${cls}` : "");
      s.textContent = txt;
      gateTags.appendChild(s);
    };
    if (L.rsi14 !== null && L.rsi14 <= 34) addTag(`短线超卖蓄力 (RSI ${L.rsi14.toFixed(1)})`, "ok");
    if (gates.overheat_veto) addTag(`短线拉伸过热否决 (RSI ${L.rsi14})`, "warn");
    if (gates.breakdown_veto) addTag("中期破位 / 放量急跌保护门控", "warn");
    if (gates.lockup_veto) addTag("首发限售解禁窗口保护门控", "warn");
    if (gates.next_milestone?.is_lockup && !gates.lockup_veto) {
      addTag(`${gates.next_milestone.date} 限售解禁倒计时 ${gates.next_milestone.days_to}d`, "");
    }
    if (!gates.overheat_veto && !gates.breakdown_veto && !gates.lockup_veto) {
      addTag("风控门控全放行", "ok");
    }

    const ctbody = document.getElementById("cone-tbody");
    ctbody.replaceChildren();
    for (const [key, label] of [["d1", "1D (次日)"], ["d5", "5D (一周)"], ["d15", "15D (三周)"]]) {
      const c = doc.cones[key];
      if (!c) continue;
      const tr = document.createElement("tr");
      const cov = c.oos_calibration?.cov_80_pct;
      const cells = [
        label,
        `¥${c.cny.p10.toFixed(2)} (${fmtPct(c.ret_pct.p10)})`,
        `¥${c.cny.p25.toFixed(2)} (${fmtPct(c.ret_pct.p25)})`,
        `¥${c.cny.p50.toFixed(2)} (${fmtPct(c.ret_pct.p50)})`,
        `¥${c.cny.p75.toFixed(2)} (${fmtPct(c.ret_pct.p75)})`,
        `¥${c.cny.p90.toFixed(2)} (${fmtPct(c.ret_pct.p90)})`,
        cov !== null && cov !== undefined ? `${cov.toFixed(1)}% (n=${c.oos_calibration.samples})` : "—",
      ];
      cells.forEach((txt, idx) => {
        const el = document.createElement(idx === 0 ? "th" : "td");
        if (idx === 0) el.setAttribute("scope", "row");
        el.textContent = txt;
        tr.appendChild(el);
      });
      ctbody.appendChild(tr);
    }

    const rwHead = document.getElementById("rw-title");
    if (rwHead) rwHead.textContent = `单股确定性风控墙（${R.target_portfolio_vol_pct.toFixed(0)}% 波动预算）`;
    document.getElementById("gov-badge").textContent =
      G.blind ? "BLIND 闭锁" : (G.degraded_factors.length ? `降级运行 (${G.active_factor_count}/5)` : `全量在线 (${G.active_factor_count}/5)`);
    document.getElementById("rec-pos").textContent = `${R.recommended_max_position_pct.toFixed(1)}%`;
    document.getElementById("ann-vol").textContent = `${L.ann_vol_pct.toFixed(1)}%`;
    document.getElementById("vol-cap").textContent = `${R.vol_budget_cap_pct.toFixed(1)}% (硬顶 ${R.single_stock_hard_cap_pct.toFixed(0)}%)`;
    document.getElementById("kelly-cap").textContent = `${R.quarter_kelly_pct.toFixed(1)}%`;
    document.getElementById("stop-p25").textContent = fmtCny(R.support_5d_p25_cny);
    document.getElementById("tail-p10").textContent = fmtCny(R.extreme_tail_5d_p10_cny);
    document.getElementById("milestone-note").textContent = gates.next_milestone
      ? `下一关键日历节点：${gates.next_milestone.date}（剩余 ${gates.next_milestone.days_to} 天）— ${gates.next_milestone.label}。`
      : "当前无临近事件节点。";

    const firstYr = doc.series?.time?.length ? doc.series.time[0].slice(0, 4) : "2020";
    const lastYr = L.date.slice(0, 4);
    const btTitle = document.getElementById("bt-card-title");
    if (btTitle) {
      btTitle.textContent = firstYr === lastYr
        ? `五日涨跌零前视回测（${doc.ipo_date || firstYr} 以来）`
        : `五日涨跌零前视回测（${firstYr}–${lastYr}）`;
    }
    document.getElementById("bt-sessions").textContent = `完结评估 ${B.evaluated_sessions} 日 / 共 ${B.total_closed_bars} 日`;
    document.getElementById("bt-base").textContent = `${B.base_up_rate_pct.toFixed(1)}%`;
    document.getElementById("bt-base-med").textContent = fmtPct(B.base_median_ret_5d_pct);
    document.getElementById("bt-buy-prec").textContent =
      B.buy_precision_5d_pct !== null ? `${B.buy_precision_5d_pct.toFixed(1)}% (n=${B.buy_signals})` : "—";
    const peakLbl = document.getElementById("bt-buy-peak-label");
    if (peakLbl) peakLbl.textContent = `BUY 5D +${tpPct.toFixed(1)}% 冲高率`;
    document.getElementById("bt-buy-peak").textContent =
      B.buy_peak_tp_hit_rate !== null ? `${B.buy_peak_tp_hit_rate.toFixed(1)}%` : "—";
    document.getElementById("bt-buy-med").textContent = fmtPct(B.buy_median_ret_5d_pct);
    document.getElementById("bt-trim-prec").textContent =
      B.trim_down_precision_5d_pct !== null ? `${B.trim_down_precision_5d_pct.toFixed(1)}% (n=${B.trim_signals})` : "—";
    document.getElementById("bt-cluster-note").textContent =
      `去重叠独立周期（≥5 交易日间隔）：战术 BUY ${B.buy_independent_episodes} 段（独立胜率 ${B.buy_episode_precision_5d_pct ?? "—"}%，单笔均收益 ${fmtPct(B.buy_mean_ret_5d_pct)}）；风险减仓 TRIM ${B.trim_independent_episodes} 段（独立 5D 下跌率 ${B.trim_episode_down_precision_5d_pct ?? "—"}%，中位 ${fmtPct(B.trim_median_ret_5d_pct)}）。`;

    // Comparison button labels
    const btnCmp1 = document.getElementById("tog-cmp1");
    const btnCmp2 = document.getElementById("tog-cmp2");
    if (btnCmp1 && doc.comparisons?.cmp1) {
      btnCmp1.textContent = `同起点对标 ${doc.comparisons.cmp1.label}`;
    }
    if (btnCmp2 && doc.comparisons?.cmp2) {
      btnCmp2.textContent = `同起点对标 ${doc.comparisons.cmp2.label}`;
    }

    document.getElementById("active-factors-count").textContent = `${G.active_factor_count}/${G.total_factor_count} 因子有效`;
    const flist = document.getElementById("factor-list");
    flist.replaceChildren();
    for (const f of doc.factors) {
      const item = document.createElement("div");
      item.className = "factor-item";
      const top = document.createElement("div");
      top.className = "factor-top";
      const nameSpan = document.createElement("span");
      nameSpan.textContent = `${f.label} (${Math.round(f.weight * 100)}%)`;
      const valSpan = document.createElement("span");
      if (f.active && f.z !== null) {
        valSpan.textContent = `Z=${f.z >= 0 ? "+" : ""}${f.z.toFixed(2)} (贡献 ${f.contribution >= 0 ? "+" : ""}${f.contribution.toFixed(3)})`;
        valSpan.className = f.z >= 0 ? "chg-pos" : "chg-neg";
      } else {
        valSpan.textContent = "陈旧超期 → 已重归一化剔除";
        valSpan.className = "status-note";
      }
      top.append(nameSpan, valSpan);

      const track = document.createElement("div");
      track.className = "z-track";
      const mid = document.createElement("div");
      mid.className = "z-mid";
      track.appendChild(mid);
      if (f.active && f.z !== null) {
        const fill = document.createElement("div");
        fill.className = "z-fill";
        const pct = Math.min(50, (Math.abs(f.z) / 3.0) * 50);
        fill.style.inlineSize = `${pct}%`;
        if (f.z >= 0) {
          fill.style.insetInlineStart = "50%";
          fill.style.background = "var(--green)";
        } else {
          fill.style.insetInlineStart = `${50 - pct}%`;
          fill.style.background = "var(--red)";
        }
        track.appendChild(fill);
      }

      const meta = document.createElement("div");
      meta.className = "factor-meta";
      meta.textContent = `源: ${f.source} — ${f.desc}`;
      item.append(top, track, meta);
      flist.appendChild(item);
    }

    const ff = document.getElementById("feed-freshness");
    ff.replaceChildren();
    for (const [sym, gap] of Object.entries(G.feed_gaps_days || {})) {
      const sp = document.createElement("span");
      const stale = gap === null || gap > G.max_staleness_days;
      sp.className = "tag " + (stale ? "warn" : "ok");
      sp.textContent = gap === null ? `${sym}: 未入库` : `${sym}: 滞后 ${gap}d${stale ? " (>14d 已过期)" : ""}`;
      ff.appendChild(sp);
    }

    // Fundamentals & Valuation Anchor Card
    document.getElementById("cap-pe-badge").textContent =
      `26Q1-Q3 营收 ${F.rev_2026_q1_q3_yi}亿 (+${F.rev_yoy_pct}%) · 净利 ${F.profit_2026_q1_q3_yi}亿`;
    document.getElementById("fund-summary-note").textContent = F.summary_note || "";
    initSlidersFromDoc(doc);
    updateValuationCalc();
    renderBacktestAccuracyTables(doc);
  }

  function renderBacktestAccuracyTables(doc) {
    const S = doc.series;
    if (!S || !Array.isArray(S.time)) return;
    const n = S.time.length;
    const warmup = Number(doc.warmup_sessions || 65);
    const buyTh = Number(doc.buy_threshold || 0.70);
    const tpPct = Number(doc.peak_tp_pct || 2.0);

    // Group by calendar year when >=2 years exist; otherwise group by YYYY-MM month (e.g. Changxin IPO)
    const distinctYears = new Set();
    for (let i = warmup; i < n - 5; i += 1) {
      distinctYears.add(String(S.time[i]).slice(0, 4));
    }
    const groupByMonth = distinctYears.size <= 1;

    const periodTitle = document.getElementById("yearly-bt-title");
    const periodColHdr = document.getElementById("yearly-col-period");
    const tpColHdr1 = document.getElementById("yearly-col-tp");
    const tpColHdr2 = document.getElementById("band-col-tp");
    if (periodTitle) {
      periodTitle.textContent = groupByMonth
        ? `${doc.ipo_date || "上市"} 以来逐月样本外 5D 涨跌预测准确度成绩单（零前视 Walk-Forward）`
        : `${Array.from(distinctYears).sort()[0]}–${Array.from(distinctYears).sort().slice(-1)[0]} 逐年样本外 5D 涨跌预测准确度成绩单（零前视 Walk-Forward）`;
    }
    if (periodColHdr) periodColHdr.textContent = groupByMonth ? "月份" : "年份";
    if (tpColHdr1) tpColHdr1.textContent = `5D +${tpPct.toFixed(1)}%冲高`;
    if (tpColHdr2) tpColHdr2.textContent = `5D +${tpPct.toFixed(1)}%率`;

    const byPeriod = new Map();
    let totDays = 0, totUp = 0, totBuy = 0, totBuyUp = 0, totBuyTp = 0;
    const allBuyRets = [];

    const bandDefs = [
      { label: "≤ -0.50 · 弱势回避档", test: (sc, bf) => bf !== 1 && sc <= -0.50 },
      { label: "-0.50 ~ -0.15 · 偏弱整理", test: (sc, bf) => bf !== 1 && sc > -0.50 && sc <= -0.15 },
      { label: "-0.15 ~ +0.25 · 中性震荡", test: (sc, bf) => bf !== 1 && sc > -0.15 && sc < 0.25 },
      { label: `+0.25 ~ +${buyTh.toFixed(2)} · 左侧蓄力`, test: (sc, bf) => bf !== 1 && sc >= 0.25 },
      { label: `≥ +${buyTh.toFixed(2)} & 门控放行 (BUY)`, test: (_sc, bf) => bf === 1, isBuy: true },
    ];
    const bandStats = bandDefs.map((d) => ({ ...d, n: 0, up: 0, tp: 0, probSum: 0, probN: 0, retSum: 0 }));
    let brierSum = 0, brierN = 0;

    for (let i = warmup; i < n - 5; i += 1) {
      const sc = S.composite[i];
      const c0 = S.close[i];
      const c5 = S.close[i + 5];
      if (sc === null || sc === undefined || !c0 || !c5) continue;
      const pKey = String(S.time[i]).slice(0, groupByMonth ? 7 : 4);
      if (!byPeriod.has(pKey)) {
        byPeriod.set(pKey, { n: 0, up: 0, buyN: 0, buyUp: 0, buyTp: 0, buyRets: [] });
      }
      const pRec = byPeriod.get(pKey);
      const isUp = c5 > c0 ? 1 : 0;
      const ret5 = ((c5 / c0) - 1.0) * 100.0;
      let maxHigh = c0;
      for (let k = i + 1; k <= i + 5; k += 1) {
        if (S.high[k] !== null && S.high[k] > maxHigh) maxHigh = S.high[k];
      }
      const hitTp = ((maxHigh / c0) - 1.0) * 100.0 >= tpPct ? 1 : 0;

      pRec.n += 1;
      pRec.up += isUp;
      totDays += 1;
      totUp += isUp;

      const bf = S.buy_flag[i] === 1 ? 1 : 0;
      if (bf === 1) {
        pRec.buyN += 1;
        pRec.buyUp += isUp;
        pRec.buyTp += hitTp;
        pRec.buyRets.push(ret5);
        totBuy += 1;
        totBuyUp += isUp;
        totBuyTp += hitTp;
        allBuyRets.push(ret5);
      }

      const p = S.prob_up_5d ? S.prob_up_5d[i] : null;
      if (p !== null && p !== undefined) {
        brierSum += (p - isUp) * (p - isUp);
        brierN += 1;
      }
      for (const bs of bandStats) {
        if (bs.test(sc, bf)) {
          bs.n += 1;
          bs.up += isUp;
          bs.tp += hitTp;
          bs.retSum += ret5;
          if (p !== null && p !== undefined) {
            bs.probSum += p * 100.0;
            bs.probN += 1;
          }
          break;
        }
      }
    }

    const yTbody = document.getElementById("yearly-bt-tbody");
    const yTfoot = document.getElementById("yearly-bt-tfoot");
    yTbody.replaceChildren();
    yTfoot.replaceChildren();
    let beatPeriods = 0, activePeriods = 0;
    for (const pKey of Array.from(byPeriod.keys()).sort()) {
      const r = byPeriod.get(pKey);
      const basePct = r.n ? (r.up / r.n) * 100.0 : 0;
      const buyPrec = r.buyN ? (r.buyUp / r.buyN) * 100.0 : null;
      const buyTpPct = r.buyN ? (r.buyTp / r.buyN) * 100.0 : null;
      const lift = buyPrec !== null ? buyPrec - basePct : null;
      if (lift !== null) {
        activePeriods += 1;
        if (lift > 0) beatPeriods += 1;
      }
      const med = medianOf(r.buyRets);
      const tr = document.createElement("tr");
      const cells = [
        [pKey, ""],
        [String(r.n), ""],
        [`${basePct.toFixed(1)}%`, ""],
        [String(r.buyN), ""],
        [buyPrec !== null ? `${buyPrec.toFixed(1)}%` : "—", buyPrec !== null && buyPrec >= 55 ? "chg-pos" : ""],
        [buyTpPct !== null ? `${buyTpPct.toFixed(1)}%` : "—", ""],
        [lift !== null ? `${lift >= 0 ? "+" : ""}${lift.toFixed(1)} pp` : "—", lift !== null ? (lift >= 0 ? "chg-pos" : "chg-neg") : ""],
        [med !== null ? fmtPct(med) : "—", med !== null ? (med >= 0 ? "chg-pos" : "chg-neg") : ""],
      ];
      cells.forEach(([txt, cls], idx) => {
        const el = document.createElement(idx === 0 ? "th" : "td");
        if (idx === 0) el.setAttribute("scope", "row");
        if (cls) el.className = cls;
        el.textContent = txt;
        tr.appendChild(el);
      });
      yTbody.appendChild(tr);
    }

    const totBase = totDays ? (totUp / totDays) * 100.0 : 0;
    const totPrec = totBuy ? (totBuyUp / totBuy) * 100.0 : null;
    const totTpPct = totBuy ? (totBuyTp / totBuy) * 100.0 : null;
    const totLift = totPrec !== null ? totPrec - totBase : null;
    const totMed = medianOf(allBuyRets);
    const ftr = document.createElement("tr");
    [
      ["全样本合计", ""],
      [String(totDays), ""],
      [`${totBase.toFixed(1)}%`, ""],
      [String(totBuy), ""],
      [totPrec !== null ? `${totPrec.toFixed(1)}%` : "—", "chg-pos"],
      [totTpPct !== null ? `${totTpPct.toFixed(1)}%` : "—", "chg-pos"],
      [totLift !== null ? `${totLift >= 0 ? "+" : ""}${totLift.toFixed(1)} pp` : "—", "chg-pos"],
      [totMed !== null ? fmtPct(totMed) : "—", "chg-pos"],
    ].forEach(([txt, cls], idx) => {
      const el = document.createElement(idx === 0 ? "th" : "td");
      if (idx === 0) el.setAttribute("scope", "row");
      if (cls) el.className = cls;
      el.textContent = txt;
      ftr.appendChild(el);
    });
    yTfoot.appendChild(ftr);
    document.getElementById("yearly-bt-badge").textContent =
      `${beatPeriods}/${activePeriods} 个${groupByMonth ? "有信号月份" : "年份"}跑赢随机基准`;

    const bTbody = document.getElementById("band-bt-tbody");
    bTbody.replaceChildren();
    for (const bs of bandStats) {
      const tr = document.createElement("tr");
      const predP = bs.probN ? bs.probSum / bs.probN : null;
      const actP = bs.n ? (bs.up / bs.n) * 100.0 : null;
      const tpP = bs.n ? (bs.tp / bs.n) * 100.0 : null;
      const meanR = bs.n ? bs.retSum / bs.n : null;
      const cells = [
        [bs.label, bs.isBuy ? "chg-pos" : ""],
        [String(bs.n), ""],
        [predP !== null ? `${predP.toFixed(1)}%` : "—", ""],
        [actP !== null ? `${actP.toFixed(1)}%` : "—", bs.isBuy ? "chg-pos" : ""],
        [tpP !== null ? `${tpP.toFixed(1)}%` : "—", bs.isBuy ? "chg-pos" : ""],
        [meanR !== null ? fmtPct(meanR) : "—", meanR !== null && meanR > 0.5 ? "chg-pos" : ""],
      ];
      cells.forEach(([txt, cls], idx) => {
        const el = document.createElement(idx === 0 ? "th" : "td");
        if (idx === 0) el.setAttribute("scope", "row");
        if (cls) el.className = cls;
        el.textContent = txt;
        tr.appendChild(el);
      });
      bTbody.appendChild(tr);
    }
    const brier = brierN ? (brierSum / brierN).toFixed(4) : "—";
    document.getElementById("brier-badge").textContent = `OOS Brier = ${brier}`;
    const c1 = doc.cones?.d1?.oos_calibration?.cov_80_pct;
    const c5 = doc.cones?.d5?.oos_calibration?.cov_80_pct;
    const c15 = doc.cones?.d15?.oos_calibration?.cov_80_pct;
    document.getElementById("brier-cone-note").textContent =
      `共形分位锥（理论 80.0% 区间 P10–P90）样本外实测覆盖率：1D ${c1 ?? "—"}% · 5D ${c5 ?? "—"}% · 15D ${c15 ?? "—"}%（仅用 k ≤ t − H 已完结残差校准）。`;
  }

  function renderSignalTable(doc) {
    const tbody = document.getElementById("sig-tbody");
    tbody.replaceChildren();
    const rsiHdr = document.getElementById("sig-col-rsi");
    if (rsiHdr) rsiHdr.textContent = `RSI(${doc.latest?.rsi_period || 14})`;
    const rows = (doc.signals_log || []).filter((r) => activeFilter === "ALL" || r.kind === activeFilter);
    document.getElementById("sig-count-label").textContent = `共 ${rows.length} 条记录`;
    for (const r of rows) {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.setAttribute("scope", "row");
      th.textContent = r.date;
      tr.appendChild(th);

      const tdKind = document.createElement("td");
      const pill = document.createElement("span");
      pill.className = "pill-kind " + (r.kind === "BUY" ? "pill-buy" : "pill-trim");
      pill.textContent = r.kind === "BUY" ? "BUY 低吸" : "TRIM 减仓";
      tdKind.appendChild(pill);
      tr.appendChild(tdKind);

      const addTd = (txt, cls) => {
        const td = document.createElement("td");
        if (cls) td.className = cls;
        td.textContent = txt;
        tr.appendChild(td);
      };
      addTd(r.close.toFixed(2));
      addTd(r.composite !== null ? (r.composite >= 0 ? `+${r.composite.toFixed(3)}` : r.composite.toFixed(3)) : "—");
      addTd(r.rsi14 !== null ? r.rsi14.toFixed(1) : "—");
      addTd(r.close_t5 !== null ? r.close_t5.toFixed(2) : "待兑现");
      if (r.ret_5d_pct !== null) {
        const good = r.hit === true;
        addTd(`${fmtPct(r.ret_5d_pct)} ${good ? "✓" : "✗"}`, good ? "chg-pos" : "chg-neg");
      } else {
        addTd("进行中", "status-note");
      }
      addTd(r.reasons, "reason-cell");
      tbody.appendChild(tr);
    }
  }

  function syncConeLines() {
    if (!candleSeries || !currentDoc) return;
    for (const pl of conePriceLines) candleSeries.removePriceLine(pl);
    conePriceLines = [];
    const p = window.fcTheme ? window.fcTheme.palette() : { blue: "#1b5fa7", green: "#1f7a3e", red: "#c62828", ochre: "#b37400" };

    if (currentDoc.fundamentals?.fair_anchor_price_cny) {
      conePriceLines.push(
        candleSeries.createPriceLine({
          price: currentDoc.fundamentals.fair_anchor_price_cny,
          color: p.ochre,
          lineWidth: 1,
          lineStyle: LightweightCharts.LineStyle.Dashed,
          axisLabelVisible: true,
          title: currentDoc.fundamentals.anchor_label || "26E PE 估值锚",
        })
      );
    }
    if (!showConeLines) return;
    const c5 = currentDoc.cones?.d5?.cny;
    if (!c5) return;
    const defs = [
      { price: c5.p75, color: p.green, title: "5D P75" },
      { price: c5.p50, color: p.blue, title: "5D P50 中位" },
      { price: c5.p25, color: p.red, title: "5D P25 承接" },
    ];
    for (const d of defs) {
      conePriceLines.push(
        candleSeries.createPriceLine({
          price: d.price,
          color: d.color,
          lineWidth: 1,
          lineStyle: LightweightCharts.LineStyle.Dotted,
          axisLabelVisible: true,
          title: d.title,
        })
      );
    }
  }

  function renderCharts(doc) {
    if (!window.LightweightCharts) return;
    const p = window.fcTheme ? window.fcTheme.palette() : {
      sheet: "#ffffff", muted: "#5c6573", grid: "#eceff4", rule: "#d5dae2",
      blue: "#1b5fa7", red: "#c62828", green: "#1f7a3e", amber: "#d48806",
    };
    const baseOpts = window.fcTheme ? window.fcTheme.chartOptions(p) : {};
    const priceEl = document.getElementById("price-chart");
    const scoreEl = document.getElementById("score-chart");
    const buyTh = Number(doc.buy_threshold || 0.70);
    const trimTh = Number(doc.trim_threshold || -0.68);

    if (!priceChart) {
      priceChart = LightweightCharts.createChart(priceEl, {
        ...baseOpts,
        width: priceEl.clientWidth,
        height: 380,
        timeScale: { borderColor: p.rule, timeVisible: false },
      });
      candleSeries = priceChart.addCandlestickSeries({
        upColor: p.green,
        downColor: p.red,
        borderUpColor: p.green,
        borderDownColor: p.red,
        wickUpColor: p.green,
        wickDownColor: p.red,
      });
      cmp1Series = priceChart.addLineSeries({
        color: "#7c3aed",
        lineWidth: 2,
        visible: showCmp1,
        title: `${doc.comparisons?.cmp1?.label || "对标1"}(同起点)`,
      });
      cmp2Series = priceChart.addLineSeries({
        color: p.blue,
        lineWidth: 2,
        visible: showCmp2,
        title: `${doc.comparisons?.cmp2?.label || "对标2"}(同起点)`,
      });

      scoreChart = LightweightCharts.createChart(scoreEl, {
        ...baseOpts,
        width: scoreEl.clientWidth,
        height: 140,
        timeScale: { borderColor: p.rule, timeVisible: false },
      });
      scoreSeries = scoreChart.addHistogramSeries({
        priceFormat: { type: "price", precision: 2, minMove: 0.01 },
      });

      let syncing = false;
      priceChart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
        if (syncing || !range) return;
        syncing = true;
        scoreChart.timeScale().setVisibleLogicalRange(range);
        syncing = false;
      });
      scoreChart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
        if (syncing || !range) return;
        syncing = true;
        priceChart.timeScale().setVisibleLogicalRange(range);
        syncing = false;
      });

      priceChart.subscribeCrosshairMove((param) => {
        if (!param || !param.time || !currentDoc) return;
        const idx = currentDoc.series.time.indexOf(String(param.time));
        if (idx < 0) return;
        const S = currentDoc.series;
        const comp = S.composite[idx];
        const rsi = S.rsi14[idx];
        document.getElementById("hover-readout").textContent =
          `${S.time[idx]} · O ${S.open[idx]} H ${S.high[idx]} L ${S.low[idx]} C ¥${S.close[idx]} · 合成 ${comp !== null ? comp.toFixed(3) : "—"} · RSI ${rsi !== null ? rsi.toFixed(1) : "—"}`;
      });

      const ro = new ResizeObserver(() => {
        if (priceChart) priceChart.applyOptions({ width: priceEl.clientWidth });
        if (scoreChart) scoreChart.applyOptions({ width: scoreEl.clientWidth });
      });
      ro.observe(priceEl);
    }

    if (scoreBuyLine) scoreSeries.removePriceLine(scoreBuyLine);
    if (scoreTrimLine) scoreSeries.removePriceLine(scoreTrimLine);
    scoreBuyLine = scoreSeries.createPriceLine({
      price: buyTh,
      color: p.green,
      lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Dashed,
      axisLabelVisible: true,
      title: `BUY +${buyTh.toFixed(2)}`,
    });
    scoreTrimLine = scoreSeries.createPriceLine({
      price: trimTh,
      color: p.red,
      lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Dashed,
      axisLabelVisible: true,
      title: `TRIM ${trimTh.toFixed(2)}`,
    });

    const S = doc.series;
    const candles = [];
    const markers = [];
    const cmp1Pts = [];
    const cmp2Pts = [];
    const scorePts = [];

    for (let i = 0; i < S.time.length; i += 1) {
      const t = S.time[i];
      candles.push({ time: t, open: S.open[i], high: S.high[i], low: S.low[i], close: S.close[i] });
      if (S.cmp1_norm && S.cmp1_norm[i] !== null) cmp1Pts.push({ time: t, value: S.cmp1_norm[i] });
      if (S.cmp2_norm && S.cmp2_norm[i] !== null) cmp2Pts.push({ time: t, value: S.cmp2_norm[i] });
      const cVal = S.composite[i];
      scorePts.push({
        time: t,
        value: cVal !== null ? cVal : 0,
        color: cVal === null ? "#cbd5e1" : (cVal >= buyTh ? p.green : (cVal <= trimTh ? p.red : "#94a3b8")),
      });
      if (S.buy_flag[i] === 1) {
        markers.push({ time: t, position: "belowBar", color: p.green, shape: "arrowUp", text: "BUY" });
      } else if (S.sell_flag[i] === 1) {
        markers.push({ time: t, position: "aboveBar", color: p.red, shape: "arrowDown", text: "TRIM" });
      }
    }

    candleSeries.setData(candles);
    candleSeries.setMarkers(markers);
    cmp1Series.setData(cmp1Pts);
    cmp2Series.setData(cmp2Pts);
    scoreSeries.setData(scorePts);
    syncConeLines();
    applyChartSpan();
  }

  function applyChartSpan() {
    if (!priceChart || !scoreChart || !currentDoc) return;
    const total = currentDoc.series.time.length;
    if (!activeSpanBars || activeSpanBars <= 0 || total <= activeSpanBars) {
      priceChart.timeScale().fitContent();
      scoreChart.timeScale().fitContent();
      return;
    }
    const fromIdx = Math.max(0, total - activeSpanBars);
    priceChart.timeScale().setVisibleLogicalRange({ from: fromIdx, to: total + 6 });
    scoreChart.timeScale().setVisibleLogicalRange({ from: fromIdx, to: total + 6 });
  }

  async function loadData(refresh = false) {
    const btn = document.getElementById("btn-refresh");
    btn.disabled = true;
    btn.textContent = refresh ? "正在拉取 A 股日线..." : "加载中...";
    try {
      let usedFallback = false;
      let res = await fetch(`${apiPath}${refresh ? "?refresh=1" : ""}`, {
        method: refresh ? "POST" : "GET",
        cache: "no-store",
      });
      if (!refresh && res.status === 404) {
        const fb = await fetch(fallbackPath, { cache: "no-store" });
        if (fb.ok) {
          res = fb;
          usedFallback = true;
        }
      }
      const doc = await res.json();
      if (!doc || !doc.ok) throw new Error(doc?.error || `HTTP ${res.status}`);
      currentDoc = doc;
      renderSummary(doc, usedFallback);
      renderSignalTable(doc);
      renderCharts(doc);
    } catch (err) {
      document.getElementById("verdict-banner").textContent = `加载失败：${err.message || err}`;
      document.getElementById("verdict-banner").className = "verdict-banner verdict-trim";
    } finally {
      btn.disabled = false;
      btn.textContent = "刷新 A 股最新日线";
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("btn-refresh").addEventListener("click", () => loadData(true));
    document.getElementById("tog-cone").addEventListener("click", (e) => {
      showConeLines = !showConeLines;
      e.currentTarget.classList.toggle("active", showConeLines);
      syncConeLines();
    });
    document.getElementById("tog-cmp1").addEventListener("click", (e) => {
      showCmp1 = !showCmp1;
      e.currentTarget.classList.toggle("active", showCmp1);
      if (cmp1Series) cmp1Series.applyOptions({ visible: showCmp1 });
    });
    document.getElementById("tog-cmp2").addEventListener("click", (e) => {
      showCmp2 = !showCmp2;
      e.currentTarget.classList.toggle("active", showCmp2);
      if (cmp2Series) cmp2Series.applyOptions({ visible: showCmp2 });
    });
    for (const id of ["sl-profit", "sl-pe"]) {
      const el = document.getElementById(id);
      if (el) el.addEventListener("input", updateValuationCalc);
    }
    document.querySelectorAll(".span-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeSpanBars = Number(btn.dataset.span || 0);
        document.querySelectorAll(".span-btn").forEach((b) => b.classList.toggle("active", b === btn));
        applyChartSpan();
      });
    });
    document.querySelectorAll(".sig-filter").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeFilter = btn.dataset.filter || "ALL";
        document.querySelectorAll(".sig-filter").forEach((b) => b.classList.toggle("active", b === btn));
        if (currentDoc) renderSignalTable(currentDoc);
      });
    });
    loadData(false);
  });
})();
