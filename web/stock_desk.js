/**
 * Unified `/qqq`-identical K-line 5-day rise/fall prediction & historical backtest board
 * for all 6 hidden single-stock routes (`/minimax`, `/changjiang`, `/xiangnong`, `/haiguang`, `/changxin`, `/jushi`).
 *
 * Uses the exact same 8-color outcome marker system as `web/points.html` + `web/ctxbar.js`:
 *   BUY  (belowBar): ▲ green (1-3d hit) · ▲ amber (4-5d hit) · ▲ grey (5d MISS / 猜错) · ▲ blue (pending)
 *   SELL (aboveBar): ▼ red   (1-3d hit) · ▼ violet (4-5d hit) · ▼ grey (5d MISS / 猜错) · ▼ pink (pending)
 */
(function () {
  const SLUG = document.body.dataset.stockSlug || "changjiang";
  const STOCK_TABS = [
    { slug: "minimax", label: "MiniMax", code: "0100.HK", href: "/minimax" },
    { slug: "changjiang", label: "长江电力", code: "600900", href: "/changjiang" },
    { slug: "xiangnong", label: "香农芯创", code: "300475", href: "/xiangnong" },
    { slug: "haiguang", label: "海光信息", code: "688041", href: "/haiguang" },
    { slug: "changxin", label: "长鑫科技", code: "688825", href: "/changxin" },
    { slug: "jushi", label: "中国巨石", code: "600176", href: "/jushi" },
  ];

  let data = null;
  let activeFlags = [];
  let activeSellFlags = [];
  let aiMode = "high"; // "high" | "low" | "rule"
  let signalMode = "both"; // "both" | "buy" | "sell"
  let currentRange = "ALL";
  let auditFilter = "all"; // "all" | "hit" | "miss"
  let activeSideTab = "stats";

  // Build top stock tabs dynamically so all 6 pages stay DRY & consistent
  const marketsNav = document.getElementById("stock-tabs");
  if (marketsNav) {
    marketsNav.innerHTML = STOCK_TABS.map(
      (t) =>
        `<a href="${t.href}" class="${t.slug === SLUG ? "active" : ""}" data-slug="${t.slug}">${t.label}<span class="code-sub">${t.code}</span></a>`,
    ).join("");
  }

  function chartPalette() {
    const light = window. currentTheme && window.currentTheme() === "light";
    return light
      ? {
          bg: "#ffffff", text: "#57606a", grid: "#eef1f4", border: "#d0d7de",
          vol: "rgba(100, 116, 139, 0.22)",
        }
      : {
          bg: "#0b0e14", text: "#8b95a7", grid: "#131823", border: "#1c2230",
          vol: "rgba(148, 163, 184, 0.18)",
        };
  }

  function candleColors() {
    const light = window.currentTheme && window.currentTheme() === "light";
    // A-shares (`cn`) use red-up / green-down (identical to `/a-shares` in `points.html`);
    // HK (`hk`, MiniMax) uses green-up / red-down. Signal arrows ALWAYS use the 8-color `markerPalette`!
    const isCn = !data || data.market_type === "cn";
    const green = light ? "#16a34a" : "#26a69a";
    const red = light ? "#dc2626" : "#ef5350";
    const up = isCn ? red : green;
    const down = isCn ? green : red;
    return { upColor: up, downColor: down, borderUpColor: up, borderDownColor: down, wickUpColor: up, wickDownColor: down };
  }

  function markerPalette() {
    const light = window.currentTheme && window.currentTheme() === "light";
    return light
      ? {
          fast: "#00c853", hit: "#ff9100", miss: "#64748b", pending: "#0091ea",
          sellFast: "#e53935", sellHit: "#9c27b0", sellPending: "#d500f9",
        }
      : {
          fast: "#00e676", hit: "#ffab00", miss: "#94a3b8", pending: "#40c4ff",
          sellFast: "#ff5252", sellHit: "#ce93d8", sellPending: "#ff4081",
        };
  }

  const chartEl = document.getElementById("chart");
  const p0 = chartPalette();
  const chart = LightweightCharts.createChart(chartEl, {
    layout: { background: { type: "solid", color: p0.bg }, textColor: p0.text },
    grid: { vertLines: { color: p0.grid }, horzLines: { color: p0.grid } },
    rightPriceScale: {
      borderColor: p0.border,
      mode: LightweightCharts.PriceScaleMode.Logarithmic,
      scaleMargins: { top: 0.08, bottom: 0.18 },
    },
    timeScale: { borderColor: p0.border, timeVisible: false, rightOffset: 5 },
    crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
  });

  const candles = chart.addCandlestickSeries(candleColors());
  const volumeSeries = chart.addHistogramSeries({
    priceFormat: { type: "volume" },
    priceScaleId: "vol",
    color: p0.vol,
  });
  chart.priceScale("vol").applyOptions({
    scaleMargins: { top: 0.84, bottom: 0 },
  });

  new ResizeObserver(() => {
    chart.applyOptions({ width: chartEl.clientWidth, height: chartEl.clientHeight });
  }).observe(chartEl);

  let indexByDate = new Map();
  const signalArrowMap = new Map();

  const fmt = (x, d = 2) => (x == null || Number.isNaN(Number(x)) ? "–" : Number(x).toFixed(d));
  const pct = (x, d = 1) => (x == null || Number.isNaN(Number(x)) ? "–" : (Number(x) * 100).toFixed(d) + "%");
  const signedPct = (x, d = 1) =>
    x == null || Number.isNaN(Number(x)) ? "–" : (x >= 0 ? "+" : "") + (Number(x) * 100).toFixed(d) + "%";
  const escHtml = (s) =>
    String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  function recomputeActiveFlags() {
    if (!data) return;
    const n = data.time.length;
    const ch = data.champion;
    if (aiMode === "low" && ch && Array.isArray(ch.sniper_buy_flag)) {
      activeFlags = ch.sniper_buy_flag.map((v) => Number(v || 0));
      activeSellFlags = Array.isArray(ch.sniper_sell_flag) ? ch.sniper_sell_flag.map((v) => Number(v || 0)) : new Array(n).fill(0);
    } else if (aiMode === "high" && ch && Array.isArray(ch.buy_flag)) {
      activeFlags = ch.buy_flag.map((v) => Number(v || 0));
      activeSellFlags = Array.isArray(ch.sell_flag) ? ch.sell_flag.map((v) => Number(v || 0)) : (data.sell_flag || new Array(n).fill(0)).slice();
    } else if (window.CtxBar && data.components && data.contexts) {
      activeFlags = CtxBar.computeFlags(data);
      activeSellFlags = CtxBar.computeSellFlags(data, activeFlags);
    } else {
      activeFlags = (data.flag || new Array(n).fill(0)).slice();
      activeSellFlags = (data.sell_flag || new Array(n).fill(0)).slice();
    }
  }

  function applyMarkers() {
    if (!data) return;
    const mp = markerPalette();
    const markers = [];
    signalArrowMap.clear();
    const showBuy = signalMode !== "sell";
    const showSell = signalMode !== "buy";
    let buyHits = 0;
    let buyMisses = 0;
    let buyPend = 0;
    let sellHits = 0;
    let sellMisses = 0;

    for (let i = 0; i < data.time.length; i += 1) {
      if (showBuy && activeFlags[i]) {
        const out = data.outcome[i];
        let color;
        let kindLabel;
        if (out === null || out === undefined) {
          color = mp.pending;
          kindLabel = "pending";
          buyPend += 1;
        } else if (out === 1) {
          const fast = data.hit3 && data.hit3[i] === 1;
          color = fast ? mp.fast : mp.hit;
          kindLabel = fast ? "fast" : "late";
          buyHits += 1;
        } else {
          color = mp.miss;
          kindLabel = "miss";
          buyMisses += 1;
        }
        markers.push({ time: data.time[i], position: "belowBar", color, shape: "arrowUp", size: 1 });
        signalArrowMap.set(data.time[i], {
          index: i,
          dir: "buy",
          kindLabel,
          marketDay: data.time[i],
          usDay: data.us_date ? data.us_date[i] : null,
          high: data.high[i],
          low: data.low[i],
        });
      }
      if (showSell && activeSellFlags[i]) {
        const base = data.base_close ? data.base_close[i] : data.open[i];
        const c3 = data.close3 ? data.close3[i] : null;
        const c5 = data.close5 ? data.close5[i] : null;
        let color;
        let kindLabel;
        if (c5 === null || c5 === undefined || base === null || base === undefined) {
          color = mp.sellPending;
          kindLabel = "pending";
        } else if (c5 < base) {
          const fast = c3 !== null && c3 < base;
          color = fast ? mp.sellFast : mp.sellHit;
          kindLabel = fast ? "fast" : "late";
          sellHits += 1;
        } else {
          color = mp.miss;
          kindLabel = "miss";
          sellMisses += 1;
        }
        markers.push({ time: data.time[i], position: "aboveBar", color, shape: "arrowDown", size: 1 });
        if (!signalArrowMap.has(data.time[i])) {
          signalArrowMap.set(data.time[i], {
            index: i,
            dir: "sell",
            kindLabel,
            marketDay: data.time[i],
            usDay: data.us_date ? data.us_date[i] : null,
            high: data.high[i],
            low: data.low[i],
          });
        }
      }
    }
    candles.setMarkers(markers);

    const lgTally = document.getElementById("legend-tally");
    if (lgTally) {
      const resolvedBuy = buyHits + buyMisses;
      const buyRate = resolvedBuy > 0 ? ((buyHits / resolvedBuy) * 100).toFixed(1) + "%" : "–";
      const sellResolved = sellHits + sellMisses;
      const sellPart = showSell && sellResolved > 0 ? ` · ▼SELL 命中 ${sellHits} / 猜错 ${sellMisses}` : "";
      const pendPart = buyPend > 0 ? ` (+${buyPend}待结算)` : "";
      lgTally.innerHTML =
        `当前图上 ▲BUY: <span class="lg-tally">命中 ${buyHits}</span> / <span class="lg-miss">猜错 ${buyMisses}</span> (5d准确率 ${buyRate})${pendPart}${sellPart}`;
    }
  }

  function setRange(code) {
    currentRange = code;
    document.querySelectorAll("#ranges button").forEach((b) => b.classList.toggle("active", b.dataset.range === code));
    if (!data || !data.time.length) return;
    if (code === "ALL") {
      chart.timeScale().fitContent();
      return;
    }
    const days = { "3M": 63, "1Y": 252, "5Y": 252 * 5 }[code] || data.time.length;
    const to = data.time.length - 1;
    const from = Math.max(0, to - days);
    chart.timeScale().setVisibleLogicalRange({ from, to: to + 4 });
  }

  function describeDay(i) {
    const el = document.getElementById("readout");
    if (!el || !data || i == null || i < 0 || i >= data.time.length) return;
    const prev = i > 0 ? data.close[i - 1] : data.open[i];
    const chg = prev ? data.close[i] / prev - 1 : 0;
    const cls = (data.market_type === "cn" ? (chg >= 0 ? "dn" : "up") : (chg >= 0 ? "up" : "dn"));
    // Keep readout crisp with explicit colour class matching candle up/down:
    const chgColor = chg >= 0 ? candleColors().upColor : candleColors().downColor;
    let html =
      `<b>${escHtml(data.short_name)} (${escHtml(data.symbol)})</b>  ${data.time[i]} · ` +
      `O ${fmt(data.open[i])}  H ${fmt(data.high[i])}  L ${fmt(data.low[i])}  C <b>${fmt(data.close[i])}</b> ` +
      `<span style="color:${chgColor};font-weight:600">${signedPct(chg, 2)}</span>`;

    const ch = data.champion;
    if (ch && Array.isArray(ch.p_up_5d) && ch.p_up_5d[i] != null) {
      html += ` · <span>盘前5d涨概率 ${(ch.p_up_5d[i] * 100).toFixed(1)}%</span>`;
    }

    if (signalMode !== "sell" && activeFlags[i]) {
      const base = data.base_close[i];
      const c3 = data.close3[i];
      const c5 = data.close5[i];
      const out = data.outcome[i];
      if (out === null || out === undefined) {
        html += `<span class="sig pending">▲ BUY (入场 Open ${fmt(base)}) → 5d 待结算</span>`;
      } else if (out === 1 && data.hit3[i] === 1) {
        html += `<span class="sig">▲ BUY (Open ${fmt(base)}) → d3 ${fmt(c3)} (${signedPct(c3 / base - 1)}) · 1-3d 命中</span>`;
      } else if (out === 1) {
        html += `<span class="sig late">▲ BUY (Open ${fmt(base)}) → d5 ${fmt(c5)} (${signedPct(c5 / base - 1)}) · 4-5d 命中</span>`;
      } else {
        html += `<span class="sig miss">▲ BUY (Open ${fmt(base)}) → d5 ${fmt(c5)} (${signedPct(c5 / base - 1)}) · 5d 猜错(未命中)</span>`;
      }
    } else if (signalMode !== "buy" && activeSellFlags[i]) {
      const base = data.base_close[i];
      const c3 = data.close3[i];
      const c5 = data.close5[i];
      if (c5 === null || c5 === undefined) {
        html += `<span class="sig sell-pending">▼ SELL (Open ${fmt(base)}) → 5d 待结算</span>`;
      } else if (c5 < base && c3 !== null && c3 < base) {
        html += `<span class="sig sell-fast">▼ SELL (Open ${fmt(base)}) → d3 ${fmt(c3)} (${signedPct(c3 / base - 1)}) · 1-3d 看跌命中</span>`;
      } else if (c5 < base) {
        html += `<span class="sig sell-hit">▼ SELL (Open ${fmt(base)}) → d5 ${fmt(c5)} (${signedPct(c5 / base - 1)}) · 4-5d 看跌命中</span>`;
      } else {
        html += `<span class="sig miss">▼ SELL (Open ${fmt(base)}) → d5 ${fmt(c5)} (${signedPct(c5 / base - 1)}) · 5d 猜错(反涨)</span>`;
      }
    }
    el.innerHTML = html;
  }

  // Compute live tally for whichever mode (`高频模式` / `低频模式` / `规则开关`) is active!
  function tallyCurrentFlags(flagsArr, sell = false, lowIso = "1900-01-01") {
    const usable = [];
    for (let i = 0; i < data.time.length; i += 1) {
      if (data.time[i] >= lowIso && data.outcome[i] !== null && data.base_close[i] !== null && data.close5[i] !== null) {
        // skip pre-warmup bars where score is null
        if (data.score && data.score[i] === null) continue;
        usable.push(i);
      }
    }
    const chosen = usable.filter((i) => Number(flagsArr[i] || 0) === 1);
    const isHit5 = (i) => (sell ? (data.close5[i] < data.base_close[i] ? 1 : 0) : Number(data.outcome[i]));
    const isHit3 = (i) => (sell ? (data.close3[i] !== null && data.close3[i] < data.base_close[i] ? 1 : 0) : Number(data.hit3[i] === 1));

    let fast = 0;
    let late = 0;
    let any35 = 0;
    const rets = [];
    for (const i of chosen) {
      const h5 = isHit5(i);
      const h3 = isHit3(i);
      if (h5 && h3) fast += 1;
      else if (h5 && !h3) late += 1;
      if (h5 || h3) any35 += 1;
      rets.push((sell ? data.base_close[i] / data.close5[i] - 1 : data.close5[i] / data.base_close[i] - 1) * 100);
    }
    const hits = fast + late;
    const misses = chosen.length - hits;
    const baseHits = usable.reduce((acc, i) => acc + isHit5(i), 0);
    const baseRate = usable.length ? baseHits / usable.length : null;
    const hitRate = chosen.length ? hits / chosen.length : null;
    const missRate = chosen.length ? misses / chosen.length : null;
    const meanRet = rets.length ? rets.reduce((a, b) => a + b, 0) / rets.length : null;
    return {
      sessions: usable.length,
      signals: chosen.length,
      hits,
      misses,
      fast,
      late,
      hit: hitRate,
      miss: missRate,
      hit3: chosen.length ? fast / chosen.length : null,
      hit45: chosen.length ? late / chosen.length : null,
      hit35: chosen.length ? any35 / chosen.length : null,
      base_rate: baseRate,
      lift: hitRate !== null && baseRate !== null ? hitRate - baseRate : null,
      mean_ret_pct: meanRet,
    };
  }

  function renderStats() {
    const box = document.getElementById("stats-scroll");
    if (!box || !data) return;

    const holdFrom = (data.summary && data.summary.holdout_from) || data.first_session || "2022-01-01";
    const buyAll = tallyCurrentFlags(activeFlags, false, "1900-01-01");
    const buyHold = tallyCurrentFlags(activeFlags, false, holdFrom);
    const sellHold = tallyCurrentFlags(activeSellFlags, true, holdFrom);

    const lat = data.latest || {};
    const chLat = (data.champion && data.champion.latest) || {};
    const rw = data.risk_wall || {};
    const gov = data.governance || {};

    const lastIdx = data.time.length - 1;
    const curBuy = Boolean(activeFlags[lastIdx]);
    const curSell = Boolean(activeSellFlags[lastIdx]);
    let stanceCls = "hold";
    let stanceTxt = "观望 HOLD（未达高赔率阈值）";
    if (gov.blind) {
      stanceCls = "blind";
      stanceTxt = "数据盲区 BLIND（暂停信号）";
    } else if (curBuy) {
      stanceCls = "buy";
      stanceTxt = "触发看涨 ▲ BUY";
    } else if (curSell) {
      stanceCls = "sell";
      stanceTxt = "触发看跌 ▼ SELL";
    }

    const modeName = aiMode === "high" ? "高频模式 (88%分位)" : aiMode === "low" ? "低频模式 (95%严选)" : "自定义因子开关";
    const p5Txt = chLat.p_up_5d != null ? (chLat.p_up_5d * 100).toFixed(1) + "%" : "–";
    const pTpTxt = chLat.p_tp_5d != null ? (chLat.p_tp_5d * 100).toFixed(1) + "%" : "–";

    const fastW = buyHold.signals ? ((buyHold.fast / buyHold.signals) * 100).toFixed(1) : 0;
    const lateW = buyHold.signals ? ((buyHold.late / buyHold.signals) * 100).toFixed(1) : 0;
    const missW = buyHold.signals ? ((buyHold.misses / buyHold.signals) * 100).toFixed(1) : 0;

    let html = `
      <div class="live-box">
        <div class="live-top">
          <div>
            <div style="font-size:11px;color:var(--subtle)">${escHtml(data.full_name || data.name)} · ${escHtml(lat.date || "")} ${lat.is_closed ? "已收盘" : "盘中"}</div>
            <div class="live-price">${escHtml(data.currency)} ${fmt(lat.close)} <span style="font-size:11.5px;font-weight:500;color:var(--muted)">(Open ${fmt(lat.open)})</span></div>
          </div>
          <span class="stance-pill ${stanceCls}">${stanceTxt}</span>
        </div>
        <div class="live-kv">
          <div><span>盘前 5d 看涨概率</span><b>${p5Txt}</b></div>
          <div><span>3-5d 触及止盈概率</span><b>${pTpTxt}</b></div>
          <div><span>单股风控墙上限</span><b>≤${fmt(rw.active_cap_if_triggered_pct, 0)}% (止损-${fmt(rw.stop_loss_pct, 1)}%)</b></div>
        </div>
        ${gov.blind ? `<div style="margin-top:6px;color:var(--hit);font-size:11px">盲区原因：${escHtml((gov.blind_reasons || []).join("；"))}</div>` : ""}
        ${data.gates && data.gates.next_lockup ? `<div style="margin-top:5px;color:var(--subtle);font-size:11px">解禁门控：${escHtml(data.gates.next_lockup.label)}（${escHtml(data.gates.next_lockup.date)}，距最新日 ${data.gates.next_lockup.days_to} 天）</div>` : ""}
      </div>

      <h3><span>样本外 5 日涨跌回测 (${escHtml(holdFrom)}+)</span><span style="text-transform:none;color:var(--accent)">${modeName}</span></h3>
      <p class="note" style="margin-top:0">入场基准严格为信号当日开盘价 <b>Open[T]</b>（仅用 &lt; T 已收盘因子猜测），观察第 3 日收盘 <b>Close[T+2]</b> 与第 5 日收盘 <b>Close[T+4]</b>；未涨过开盘价一律记为<b>灰色猜错 (Miss)</b>。</p>

      <div class="hm-bar-wrap">
        <div class="hm-bar">
          <div class="hm-seg-fast" style="width:${fastW}%" title="1-3d 命中 ${buyHold.fast} 次"></div>
          <div class="hm-seg-late" style="width:${lateW}%" title="4-5d 命中 ${buyHold.late} 次"></div>
          <div class="hm-seg-miss" style="width:${missW}%" title="5d 猜错 ${buyHold.misses} 次"></div>
        </div>
        <div class="hm-caption">
          <span><b style="color:var(--fast)">1-3d命中 ${buyHold.fast}</b> + <b style="color:var(--hit)">4-5d命中 ${buyHold.late}</b> = <b>命中 ${buyHold.hits} (${pct(buyHold.hit)})</b></span>
          <span class="miss-txt">猜错 ${buyHold.misses} 次 (${pct(buyHold.miss)})</span>
        </div>
      </div>

      <table>
        <thead>
          <tr><th>口径 (${escHtml(holdFrom)}+)</th><th>触发</th><th>命中</th><th>猜错(灰)</th><th>5d准确率</th><th>vs基准</th></tr>
        </thead>
        <tbody>
          <tr>
            <td>▲ BUY 看涨 (${buyHold.sessions}日)</td>
            <td>${buyHold.signals}</td>
            <td class="pos">${buyHold.hits}</td>
            <td class="miss-txt">${buyHold.misses}</td>
            <td><b>${pct(buyHold.hit)}</b></td>
            <td class="${(buyHold.lift || 0) >= 0 ? "pos" : "neg"}">${signedPct(buyHold.lift)}</td>
          </tr>
          ${buyAll.sessions !== buyHold.sessions ? `
          <tr>
            <td>▲ BUY 全历史 (${buyAll.sessions}日)</td>
            <td>${buyAll.signals}</td>
            <td class="pos">${buyAll.hits}</td>
            <td class="miss-txt">${buyAll.misses}</td>
            <td><b>${pct(buyAll.hit)}</b></td>
            <td class="${(buyAll.lift || 0) >= 0 ? "pos" : "neg"}">${signedPct(buyAll.lift)}</td>
          </tr>` : ""}
          <tr>
            <td>▼ SELL 看跌 (d5&lt;Open)</td>
            <td>${sellHold.signals}</td>
            <td class="pos">${sellHold.hits}</td>
            <td class="miss-txt">${sellHold.misses}</td>
            <td><b>${pct(sellHold.hit)}</b></td>
            <td class="${(sellHold.lift || 0) >= 0 ? "pos" : "neg"}">${signedPct(sellHold.lift)}</td>
          </tr>
          <tr>
            <td>自然基准 (随便猜涨)</td>
            <td>${buyHold.sessions}</td>
            <td>${Math.round((buyHold.base_rate || 0) * buyHold.sessions)}</td>
            <td>${buyHold.sessions - Math.round((buyHold.base_rate || 0) * buyHold.sessions)}</td>
            <td>${pct(buyHold.base_rate)}</td>
            <td>0.0%</td>
          </tr>
        </tbody>
      </table>
      <p class="note">其中 <b>3–5 天内曾收涨</b>（d3 &gt; Open 或 d5 &gt; Open）共 <b>${pct(buyHold.hit35)}</b>；单次信号 5 日平均收益 <b>${buyHold.mean_ret_pct != null ? (buyHold.mean_ret_pct >= 0 ? "+" : "") + buyHold.mean_ret_pct.toFixed(2) + "%" : "–"}</b>。</p>
    `;

    // Same-day Benchmark comparison (exact /qqq & /a-shares pattern)
    const ref = data.reference;
    if (ref && ref.holdout_signals != null) {
      html += `
        <h3>同信号日个股 vs 板块基准对比</h3>
        <table>
          <thead><tr><th>标的</th><th>信号数</th><th>5d命中率</th><th>自然基准</th><th>超额提升</th></tr></thead>
          <tbody>
            <tr>
              <td><b>${escHtml(data.short_name)} (${escHtml(data.code)})</b></td>
              <td>${buyHold.signals}</td>
              <td><b>${pct(buyHold.hit)}</b></td>
              <td>${pct(buyHold.base_rate)}</td>
              <td class="${(buyHold.lift || 0) >= 0 ? "pos" : "neg"}">${signedPct(buyHold.lift)}</td>
            </tr>
            <tr>
              <td>${escHtml(ref.name || ref.instrument)}</td>
              <td>${ref.holdout_signals}</td>
              <td>${pct(ref.holdout_hit)}</td>
              <td>${pct(ref.holdout_base_rate)}</td>
              <td class="${(ref.holdout_lift || 0) >= 0 ? "pos" : "neg"}">${signedPct(ref.holdout_lift)}</td>
            </tr>
          </tbody>
        </table>
      `;
    }

    // Pre-open score decile calibration bands (matching `/a-shares` in `points.html`)
    if (Array.isArray(data.bands) && data.bands.length) {
      const baseMark = ((buyAll.base_rate || 0.5) * 100).toFixed(1);
      html += `<h3>盘前评分分位校准 (低分 → 高分实际 5d 上涨率)</h3><div class="bands">`;
      data.bands.forEach((b, idx) => {
        const isTop = idx >= data.bands.length - 2;
        const w = ((b.hit || 0) * 100).toFixed(1);
        html += `
          <div class="row ${isTop ? "top" : ""}">
            <span>D${b.band}</span>
            <div class="bar"><div class="fill" style="width:${w}%"></div><div class="mark" style="left:${baseMark}%"></div></div>
            <span style="text-align:right">${w}%</span>
          </div>`;
      });
      html += `</div>`;
    }

    // Current day 5-factor pre-open breakdown
    if (Array.isArray(data.factors) && data.factors.length) {
      html += `
        <h3>最新盘前 5 因子拆解 (&lt; T 已收盘)</h3>
        <table>
          <thead><tr><th>盘前子因子</th><th>权重</th><th>Z分数</th><th>贡献</th></tr></thead>
          <tbody>
            ${data.factors
              .map(
                (f) => `
              <tr>
                <td title="${escHtml(f.desc)}">${escHtml(f.label.replace(/ \(.*\)$/, ""))}</td>
                <td>${pct(f.weight, 0)}</td>
                <td class="${(f.z || 0) >= 0 ? "pos" : "neg"}">${f.z != null ? (f.z >= 0 ? "+" : "") + f.z.toFixed(2) : "缺失"}</td>
                <td>${f.contribution != null ? (f.contribution >= 0 ? "+" : "") + f.contribution.toFixed(2) : "–"}</td>
              </tr>`,
              )
              .join("")}
          </tbody>
        </table>
      `;
    }

    // Signal-by-signal audit log (transparently listing EVERY hit AND EVERY grey miss!)
    const sigRows = [];
    for (let i = data.time.length - 1; i >= 0; i -= 1) {
      const isB = signalMode !== "sell" && activeFlags[i] === 1;
      const isS = !isB && signalMode !== "buy" && activeSellFlags[i] === 1;
      if (!isB && !isS) continue;
      const base = data.base_close[i];
      const c3 = data.close3[i];
      const c5 = data.close5[i];
      let status = "pend";
      let badgeCls = "pend";
      let badgeTxt = "待结算";
      let isHit = null;
      if (isB) {
        const out = data.outcome[i];
        if (out === 1 && data.hit3[i] === 1) {
          status = "hit"; badgeCls = "fast"; badgeTxt = "1-3d命中"; isHit = true;
        } else if (out === 1) {
          status = "hit"; badgeCls = "late"; badgeTxt = "4-5d命中"; isHit = true;
        } else if (out === 0) {
          status = "miss"; badgeCls = "miss"; badgeTxt = "5d猜错"; isHit = false;
        }
      } else {
        if (c5 != null && base != null) {
          if (c5 < base && c3 != null && c3 < base) {
            status = "hit"; badgeCls = "sfast"; badgeTxt = "1-3d看跌中"; isHit = true;
          } else if (c5 < base) {
            status = "hit"; badgeCls = "slate"; badgeTxt = "4-5d看跌中"; isHit = true;
          } else {
            status = "miss"; badgeCls = "miss"; badgeTxt = "5d猜错"; isHit = false;
          }
        }
      }
      if (auditFilter === "hit" && isHit !== true) continue;
      if (auditFilter === "miss" && isHit !== false) continue;
      const r5 = c5 != null && base ? c5 / base - 1 : null;
      sigRows.push({
        i,
        date: data.time[i],
        dir: isB ? "▲BUY" : "▼SELL",
        dirColor: isB ? "var(--fast)" : "var(--sell-fast)",
        open: base,
        c5,
        r5,
        badgeCls,
        badgeTxt,
      });
    }

    html += `
      <h3>
        <span>逐笔历史预测记录 (${sigRows.length}笔 · 点击定位K线)</span>
        <span class="sig-filters">
          <button data-af="all" class="${auditFilter === "all" ? "active" : ""}">全部</button>
          <button data-af="hit" class="${auditFilter === "hit" ? "active" : ""}">命中</button>
          <button data-af="miss" class="${auditFilter === "miss" ? "active" : ""}">猜错(灰)</button>
        </span>
      </h3>
      <table>
        <thead><tr><th>信号日</th><th>方向</th><th>Open[T]</th><th>d5收盘</th><th>5d涨跌</th><th>结果</th></tr></thead>
        <tbody>
          ${sigRows
            .slice(0, 140)
            .map(
              (r) => `
            <tr class="sig-row" data-idx="${r.i}" data-day="${r.date}">
              <td>${r.date}</td>
              <td style="color:${r.dirColor};font-weight:600">${r.dir}</td>
              <td>${fmt(r.open)}</td>
              <td>${fmt(r.c5)}</td>
              <td class="${r.r5 == null ? "" : r.r5 >= 0 ? "pos" : "neg"}">${r.r5 == null ? "–" : signedPct(r.r5, 2)}</td>
              <td><span class="badge-out ${r.badgeCls}">${r.badgeTxt}</span></td>
            </tr>`,
            )
            .join("")}
        </tbody>
      </table>
    `;

    box.innerHTML = html;

    box.querySelectorAll(".sig-filters button").forEach((btn) => {
      btn.addEventListener("click", () => {
        auditFilter = btn.dataset.af;
        renderStats();
      });
    });

    box.querySelectorAll("tr.sig-row").forEach((tr) => {
      tr.addEventListener("click", () => {
        const idx = Number(tr.dataset.idx);
        const day = tr.dataset.day;
        if (Number.isFinite(idx) && data) {
          const span = 45;
          chart.timeScale().setVisibleLogicalRange({
            from: Math.max(0, idx - span),
            to: Math.min(data.time.length + 4, idx + span),
          });
          describeDay(idx);
          const arrow = signalArrowMap.get(day);
          if (arrow) openArrowPopover(arrow, { x: chartEl.clientWidth * 0.52, y: chartEl.clientHeight * 0.36 }, true);
        }
      });
    });
  }

  // ---------------- Signal Arrow Hover / Click Popover ----------------
  const popEl = document.getElementById("sig-popover");
  let pinnedDay = null;
  const detailCache = new Map();

  function positionPopover(point) {
    if (!popEl) return;
    const cw = chartEl.clientWidth;
    const ch = chartEl.clientHeight;
    const pw = 386;
    const left = point.x + 18 + pw < cw ? point.x + 18 : Math.max(10, point.x - pw - 18);
    const top = Math.max(10, Math.min(point.y - 24, ch - 300));
    popEl.style.left = `${Math.round(left)}px`;
    popEl.style.top = `${Math.round(top)}px`;
  }

  function renderPopoverHtml(arrow, extraDetail) {
    const i = arrow.index;
    const base = data.base_close[i];
    const c3 = data.close3[i];
    const c5 = data.close5[i];
    const isBuy = arrow.dir === "buy";
    let resText = "5d 待结算";
    let resColor = "var(--pending)";
    if (isBuy) {
      if (data.outcome[i] === 1 && data.hit3[i] === 1) { resText = "1–3d 命中 (绿色)"; resColor = "var(--fast)"; }
      else if (data.outcome[i] === 1) { resText = "4–5d 命中 (橙色)"; resColor = "var(--hit)"; }
      else if (data.outcome[i] === 0) { resText = "5d 猜错 / 未命中 (灰色)"; resColor = "var(--miss)"; }
    } else if (c5 != null && base != null) {
      if (c5 < base && c3 != null && c3 < base) { resText = "1–3d 看跌命中 (红色)"; resColor = "var(--sell-fast)"; }
      else if (c5 < base) { resText = "4–5d 看跌命中 (紫色)"; resColor = "var(--sell-hit)"; }
      else { resText = "5d 看跌猜错 / 反涨 (灰色)"; resColor = "var(--miss)"; }
    }

    const items = (extraDetail && Array.isArray(extraDetail.cross_factors) && extraDetail.cross_factors.length)
      ? extraDetail.cross_factors
      : ((data.day_details && data.day_details[arrow.marketDay]) || []);

    const explain = window.CtxBar ? CtxBar.explainAt(data, i, arrow.dir) : { triggers: [], confirms: [], vetoes: [] };
    const trigSummary = [...(explain.triggers || []), ...(explain.confirms || [])].join(" · ");

    return `
      <div class="sig-pop-head">
        <span class="sig-pop-badge ${isBuy ? "buy" : "sell"}">${isBuy ? "▲ BUY 盘前看涨" : "▼ SELL 盘前看跌"}</span>
        <b>${escHtml(arrow.marketDay)}</b>
        <span style="color:${resColor};font-weight:700">${resText}</span>
        <button class="sig-pop-close" id="sig-pop-close" title="关闭">×</button>
      </div>
      <div style="font-variant-numeric:tabular-nums;font-size:11.5px;color:var(--muted)">
        入场 Open[T]: <b>${fmt(base)}</b> · d3 收盘: <b>${fmt(c3)}</b> ${c3 != null && base ? `(${signedPct(c3 / base - 1, 2)})` : ""} ·
        d5 收盘: <b>${fmt(c5)}</b> ${c5 != null && base ? `(${signedPct(c5 / base - 1, 2)})` : ""}
      </div>
      ${trigSummary ? `<div style="margin-top:4px;font-size:11px;color:var(--subtle)">触发开关：${escHtml(trigSummary)}</div>` : ""}
      <div class="sig-pop-sec">
        <div class="sig-pop-sec-title">开盘前 (&lt; T) 跨资产与 T-1 量价依据快照</div>
        <div class="sig-pop-grid">
          ${items
            .slice(0, 8)
            .map(
              (it) => `
            <div class="sig-pop-cell" title="${escHtml(it.note || "")}">
              <div class="k"><span>${escHtml(it.symbol)}</span><span>${escHtml(it.date || "")}</span></div>
              <div class="v ${escHtml(it.tone || "")}">${escHtml(it.display != null ? it.display : fmt(it.close))} <span style="font-weight:400;font-size:10.5px;color:var(--muted)">${escHtml(it.metric || "")}</span></div>
              <div style="font-size:10px;color:var(--subtle);white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${escHtml(it.label || "")}</div>
            </div>`,
            )
            .join("")}
        </div>
      </div>
    `;
  }

  async function openArrowPopover(arrow, point, pin = false) {
    if (!popEl) return;
    if (pin) pinnedDay = arrow.marketDay;
    popEl.innerHTML = renderPopoverHtml(arrow, detailCache.get(arrow.marketDay));
    popEl.classList.add("open");
    positionPopover(point);
    const closeBtn = document.getElementById("sig-pop-close");
    if (closeBtn) {
      closeBtn.onclick = (ev) => {
        ev.stopPropagation();
        pinnedDay = null;
        popEl.classList.remove("open");
      };
    }

    if (!detailCache.has(arrow.marketDay)) {
      try {
        const qs = new URLSearchParams({ market: SLUG, date: arrow.marketDay, poly: "0" });
        if (arrow.usDay) qs.set("us_date", arrow.usDay);
        const r = await fetch(`/api/signal-detail?${qs.toString()}`);
        if (r.ok) {
          const det = await r.json();
          if (det && det.ok) {
            detailCache.set(arrow.marketDay, det);
            if (popEl.classList.contains("open") && (pinnedDay === arrow.marketDay || !pinnedDay)) {
              popEl.innerHTML = renderPopoverHtml(arrow, det);
              const cb = document.getElementById("sig-pop-close");
              if (cb) {
                cb.onclick = () => {
                  pinnedDay = null;
                  popEl.classList.remove("open");
                };
              }
            }
          }
        }
      } catch (_) {}
    }
  }

  function findArrowAtParam(param) {
    if (!param || !param.time || !param.point || !data) return null;
    const key = typeof param.time === "string" ? param.time : null;
    if (!key) return null;
    const arrow = signalArrowMap.get(key);
    if (!arrow) return null;
    const anchorPrice = arrow.dir === "sell" ? arrow.high : arrow.low;
    const yPrice = candles.priceToCoordinate(anchorPrice);
    if (yPrice == null) return arrow;
    const arrowCenterY = arrow.dir === "sell" ? yPrice - 16 : yPrice + 16;
    if (Math.abs(param.point.y - arrowCenterY) <= 28) return arrow;
    return null;
  }

  chart.subscribeCrosshairMove((param) => {
    if (!data) return;
    if (!param || !param.time) {
      describeDay(data.time.length - 1);
      if (!pinnedDay && popEl) popEl.classList.remove("open");
      return;
    }
    const i = indexByDate.get(param.time);
    if (i !== undefined) describeDay(i);
    if (pinnedDay) return;
    const arrow = findArrowAtParam(param);
    if (arrow) {
      openArrowPopover(arrow, param.point, false);
    } else if (popEl) {
      popEl.classList.remove("open");
    }
  });

  chart.subscribeClick((param) => {
    if (!data) return;
    const arrow = findArrowAtParam(param);
    if (arrow && param.point) {
      openArrowPopover(arrow, param.point, true);
    } else if (pinnedDay && popEl) {
      pinnedDay = null;
      popEl.classList.remove("open");
    }
  });

  // ---------------- Controls: AI mode, Buy/Sell filter, Ranges, CtxBar, Side Panel ----------------
  function syncModeButtons() {
    document.querySelectorAll("#ai-mode-bar button").forEach((b) => {
      b.classList.toggle("active", b.dataset.aiMode === aiMode);
    });
  }

  document.querySelectorAll("#ai-mode-bar button").forEach((btn) => {
    btn.addEventListener("click", () => {
      aiMode = btn.dataset.aiMode;
      syncModeButtons();
      recomputeActiveFlags();
      applyMarkers();
      renderStats();
      if (data) describeDay(data.time.length - 1);
    });
  });

  document.querySelectorAll("#dir-bar button").forEach((btn) => {
    btn.addEventListener("click", () => {
      signalMode = btn.dataset.dir;
      document.querySelectorAll("#dir-bar button").forEach((b) => b.classList.toggle("active", b === btn));
      applyMarkers();
      renderStats();
      if (data) describeDay(data.time.length - 1);
    });
  });

  document.querySelectorAll("#ranges button").forEach((btn) => {
    btn.addEventListener("click", () => setRange(btn.dataset.range));
  });

  const ctxBtn = document.getElementById("ctx-toggle");
  const ctxBarEl = document.getElementById("ctxbar");
  if (ctxBtn && ctxBarEl) {
    ctxBtn.addEventListener("click", () => {
      const open = ctxBarEl.classList.toggle("open");
      ctxBtn.classList.toggle("open", open);
    });
  }

  const sidePanel = document.getElementById("side-panel");
  const sideToggle = document.getElementById("side-toggle");
  const sideClose = document.getElementById("side-close");

  function setSideOpen(open) {
    if (!sidePanel || !sideToggle) return;
    sidePanel.classList.toggle("open", open);
    sideToggle.classList.toggle("open", open);
    sideToggle.textContent = open ? "panel ‹" : "panel ›";
  }

  if (sideToggle) sideToggle.addEventListener("click", () => setSideOpen(!sidePanel.classList.contains("open")));
  if (sideClose) sideClose.addEventListener("click", () => setSideOpen(false));

  document.querySelectorAll("#side-panel .side-tabs button.tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeSideTab = btn.dataset.tab;
      document.querySelectorAll("#side-panel .side-tabs button.tab").forEach((b) => b.classList.toggle("active", b === btn));
      document.getElementById("pane-stats").classList.toggle("active", activeSideTab === "stats");
      document.getElementById("pane-chat").classList.toggle("active", activeSideTab === "chat");
      document.getElementById("pane-news").classList.toggle("active", activeSideTab === "news");
      if (activeSideTab === "chat") loadChatThreads();
      if (activeSideTab === "news") loadNewsTab();
    });
  });

  window.addEventListener("themechange", () => {
    const p = chartPalette();
    chart.applyOptions({
      layout: { background: { type: "solid", color: p.bg }, textColor: p.text },
      grid: { vertLines: { color: p.grid }, horzLines: { color: p.grid } },
      rightPriceScale: { borderColor: p.border },
      timeScale: { borderColor: p.border },
    });
    candles.applyOptions(candleColors());
    volumeSeries.applyOptions({ color: p.vol });
    applyMarkers();
    if (data) describeDay(data.time.length - 1);
  });

  // ---------------- Group Chat & News Reference Tabs ----------------
  let chatLoadedFor = null;
  let activeThreadId = null;

  async function loadChatThreads() {
    if (chatLoadedFor === SLUG) return;
    const ctxEl = document.getElementById("chat-ctx-body");
    const feedEl = document.getElementById("chat-feed");
    const selEl = document.getElementById("chat-thread-select");
    try {
      const r = await fetch(`/api/chat/threads?market=${encodeURIComponent(SLUG)}`);
      const doc = await r.json();
      if (!doc || !doc.ok) return;
      chatLoadedFor = SLUG;
      if (ctxEl && doc.context) ctxEl.textContent = doc.context.text || "";
      const threads = doc.threads || [];
      activeThreadId = doc.active_thread_id || null;
      if (selEl) {
        selEl.innerHTML = threads.length
          ? threads.map((t) => `<option value="${escHtml(t.thread_id)}">${escHtml(t.as_of || "")} (${t.message_count}条)</option>`).join("")
          : `<option value="">新会话 (${escHtml(SLUG)})</option>`;
      }
      renderChatMessages(doc.messages || []);
    } catch (_) {
      if (feedEl) feedEl.innerHTML = `<div class="chat-empty">本地离线预览模式；连接本地服务后可发起 DeepSeek × Qwen 双模型辩论。</div>`;
    }
  }

  function renderChatMessages(msgs) {
    const feedEl = document.getElementById("chat-feed");
    if (!feedEl) return;
    const visible = (msgs || []).filter((m) => m.role !== "context");
    if (!visible.length) {
      feedEl.innerHTML = `<div class="chat-empty">点击下方「开始双模型研讨」，由 DeepSeek 与 Qwen 基于当前盘前 5 因子、历史命中/猜错率与风控墙上限展开多轮多空辩论。</div>`;
      return;
    }
    feedEl.innerHTML = visible
      .map(
        (m) => `
      <div class="msg ${escHtml(m.role)}">
        <div class="msg-head">
          <span class="who">${m.role === "deepseek" ? "DeepSeek" : m.role === "qwen" ? "Qwen" : "交易员"}</span>
          ${m.stance ? `<span class="stance-badge ${escHtml(m.stance)}">${escHtml(m.stance)}</span>` : ""}
          <span style="margin-left:auto">${escHtml((m.created_at || "").slice(11, 19))}</span>
        </div>
        <div>${escHtml(m.content)}</div>
      </div>`,
      )
      .join("");
    feedEl.scrollTop = feedEl.scrollHeight;
  }

  const chatNewBtn = document.getElementById("chat-new");
  if (chatNewBtn) {
    chatNewBtn.addEventListener("click", () => {
      activeThreadId = null;
      renderChatMessages([]);
    });
  }

  const chatForm = document.getElementById("chat-form");
  if (chatForm) {
    chatForm.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const inputEl = document.getElementById("chat-input");
      const btnEl = document.getElementById("chat-run");
      const statusEl = document.getElementById("chat-status");
      const roundsEl = document.getElementById("chat-rounds");
      if (!btnEl) return;
      btnEl.disabled = true;
      if (statusEl) statusEl.textContent = "正在召集 DeepSeek × Qwen 辩论…";
      try {
        const res = await fetch("/api/chat/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            market: SLUG,
            thread_id: activeThreadId,
            user_message: inputEl ? inputEl.value : "",
            rounds: roundsEl ? Number(roundsEl.value || 2) : 2,
          }),
        });
        if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
        if (inputEl) inputEl.value = "";
        const msgs = [];
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buf = "";
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const lines = buf.split("\n");
          buf = lines.pop() || "";
          for (const line of lines) {
            if (!line.trim()) continue;
            const evt = JSON.parse(line);
            if (evt.type === "thread") activeThreadId = evt.thread_id;
            else if (evt.type === "thinking" && statusEl) {
              statusEl.textContent = `${evt.role === "deepseek" ? "DeepSeek" : "Qwen"} 正在发言 (${evt.step}/${evt.total_steps})…`;
            } else if (evt.type === "message") {
              msgs.push(evt.message);
              renderChatMessages(msgs);
            } else if (evt.type === "error" && statusEl) {
              statusEl.textContent = `错误：${evt.error}`;
            }
          }
        }
        if (statusEl) statusEl.textContent = "本轮研讨已完成";
      } catch (err) {
        if (statusEl) statusEl.textContent = `暂无法运行群聊：${err.message || err}`;
      } finally {
        btnEl.disabled = false;
      }
    });
  }

  let newsLoaded = false;
  async function loadNewsTab(force = false) {
    if (newsLoaded && !force) return;
    const box = document.getElementById("news-scroll");
    if (!box) return;
    box.innerHTML = `<div class="note">正在加载宏观日历与跨资产新闻参考…</div>`;
    try {
      const mkt = data && data.market_type === "hk" ? "qqq" : "ssec";
      const url = force ? `/api/news/refresh?force=1&market=${mkt}&limit=25` : `/api/news?market=${mkt}&limit=25`;
      const r = await fetch(url);
      const doc = await r.json();
      if (!doc || !doc.ok) throw new Error("unavailable");
      newsLoaded = true;
      const evs = (doc.macro_calendar && doc.macro_calendar.events) || [];
      const items = (doc.news && doc.news.items) || [];
      box.innerHTML = `
        <div class="news-card">
          <div class="news-card-title"><span>宏观事件窗口</span><button class="ctx-link" id="news-ref-btn">刷新</button></div>
          ${evs.map((e) => `<div style="font-size:11.5px;margin:3px 0"><b>${escHtml(e.label)}</b>：${escHtml(e.next_date || "–")}（${e.days_away != null ? e.days_away + "天后" : "–"} · ${escHtml(e.window_status)}）</div>`).join("") || `<div class="note">暂无日历数据</div>`}
        </div>
        <div class="news-card">
          <div class="news-card-title"><span>市场与宏观资讯参考（不直接覆盖纯量价信号）</span></div>
          ${items
            .slice(0, 18)
            .map(
              (it) => `
            <div class="news-item">
              <a href="${escHtml(it.url)}" target="_blank" rel="noopener">${escHtml(it.title)}</a>
              <div class="news-meta">${escHtml(String(it.published_at || "").slice(0, 16))} · ${escHtml(it.domain || it.source || "")}</div>
            </div>`,
            )
            .join("") || `<div class="note">暂无缓存新闻</div>`}
        </div>
      `;
      const rb = document.getElementById("news-ref-btn");
      if (rb) rb.onclick = () => loadNewsTab(true);
    } catch (_) {
      box.innerHTML = `<div class="note">离线快照模式下不拉取外部 RSS；主 K 线盘前信号 100% 由纯量价与跨资产日线驱动。</div>`;
    }
  }

  // ---------------- Load Stock Forecast Payload from /api/<slug> (SQLite data/forecast.db) ----------------
  async function loadStockData(forceRefresh = false) {
    const emptyEl = document.getElementById("empty");
    const refreshBtn = document.getElementById("refresh");
    if (refreshBtn && forceRefresh) {
      refreshBtn.disabled = true;
      refreshBtn.textContent = "刷新中…";
    }
    try {
      let jsonDoc = null;
      const apiUrl = `/api/${encodeURIComponent(SLUG)}${forceRefresh ? "?refresh=1" : ""}`;
      try {
        const res = await fetch(apiUrl, { cache: "no-store" });
        if (res.ok) {
          const candidate = await res.json();
          if (candidate && candidate.ok && Array.isArray(candidate.time)) jsonDoc = candidate;
        }
      } catch (_) {}


      if (!jsonDoc) {
        if (emptyEl) {
          emptyEl.style.display = "flex";
          emptyEl.textContent = `暂未找到 ${SLUG} 行情数据，请检查本地数据库或点击「刷新行情」。`;
        }
        return;
      }

      if (emptyEl) emptyEl.style.display = "none";
      data = jsonDoc;
      document.title = `${data.short_name} (${data.symbol}) · 5日涨跌预测与历史回测`;

      candles.applyOptions(candleColors());
      const rows = [];
      const vols = [];
      const cc = candleColors();
      indexByDate = new Map();
      for (let i = 0; i < data.time.length; i += 1) {
        indexByDate.set(data.time[i], i);
        rows.push({
          time: data.time[i],
          open: data.open[i],
          high: data.high[i],
          low: data.low[i],
          close: data.close[i],
        });
        const up = data.close[i] >= data.open[i];
        vols.push({
          time: data.time[i],
          value: Number(data.volume[i] || 0),
          color: up ? (cc.upColor + "38") : (cc.downColor + "38"),
        });
      }
      candles.setData(rows);
      volumeSeries.setData(vols);

      if (window.CtxBar && ctxBarEl) {
        CtxBar.mount(ctxBarEl, data, (ruleBuyFlags, ruleSellFlags) => {
          // If the user explicitly clicks a checkbox inside `factors ▾`, switch to `rule` mode so the chart reflects their exact switch selection!
          if (CtxBar._userToggled) {
            aiMode = "rule";
            syncModeButtons();
            activeFlags = ruleBuyFlags;
            activeSellFlags = ruleSellFlags;
            applyMarkers();
            renderStats();
            describeDay(data.time.length - 1);
          }
        });
        // Track explicit checkbox clicks inside ctxBarEl
        ctxBarEl.querySelectorAll("input[type=checkbox], button.ctx-link").forEach((inp) => {
          inp.addEventListener("click", () => {
            CtxBar._userToggled = true;
          });
        });
      }

      recomputeActiveFlags();
      applyMarkers();
      setRange(currentRange);
      describeDay(data.time.length - 1);
      renderStats();
    } finally {
      if (refreshBtn) {
        refreshBtn.disabled = false;
        refreshBtn.textContent = "刷新行情";
      }
    }
  }

  const refreshBtn = document.getElementById("refresh");
  if (refreshBtn) {
    refreshBtn.addEventListener("click", () => loadStockData(true));
  }

  // Open side panel by default to `统计` so the user sees K-line + hit/miss backtest statistics side-by-side immediately!
  setSideOpen(true);
  loadStockData(false);
})();
