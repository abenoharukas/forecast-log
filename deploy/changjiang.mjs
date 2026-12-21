/**
 * Edge JavaScript mirror of `src/forecast_log/changjiang.py` for `/api/changjiang`.
 *
 * Enforces 100% identical V6.2 missing-data governance (`MAX_STALENESS_DAYS = 14`,
 * `MIN_ACTIVE_FACTORS = 4`, fail-closed `blind` gating), strictly causal `k <= i - 5`
 * expanding Bayesian IC shrinkage & Platt calibration, Quarter-Kelly + 15%-vol-budget
 * bond-proxy position wall, and block-conformal 1D / 5D / 15D CNY price cones.
 */

export const TARGET_SYMBOL = "600900.SS";
export const SSE_CODE = "600900";
export const TOTAL_SHARES_BILLION = 244.6822;
export const DPS_2025_CNY = 1.0;
export const PAYOUT_2025_PCT = 70.92;
export const PAYOUT_FLOOR_2026_2030_PCT = 70.0;
export const NET_PROFIT_2026E_YI = 358.7;
export const DPS_2026E_CNY = 1.038;
export const CGB_10Y_REF_PCT = 1.6;
export const HIST_MEAN_SPREAD_BPS = 100;

export const MAX_STALENESS_DAYS = 14;
export const MIN_ACTIVE_FACTORS = 4;
export const WARMUP_SESSIONS = 65;
export const Z_WINDOW = 120;
export const Z_MIN_PERIODS = 25;
export const BUY_THRESHOLD = 0.7;
export const SELL_COMPOSITE_FLOOR = -0.85;
export const SINGLE_STOCK_MAX_WEIGHT = 0.25;
export const TARGET_PORTFOLIO_VOL = 0.15;
export const PRIOR_WEIGHT_PSEUDOCOUNT = 80.0;
export const IC_GAIN_SCALE = 2.5;

export const CHANGJIANG_CN_SYMBOLS = [
  "600900.SS",
  "600025.SS",
  "600886.SS",
  "510880.SS",
  "510300.SS",
  "159915.SZ",
  "000001.SS",
];
export const OPTIONAL_MACRO_SYMBOLS = ["^TNX", "CNY=X"];

const HYDRO_MILESTONES = [
  { month_day: "04-30", label: "年报与年度分红预案披露窗口（核验 >=70% 分红兑现与三峡折旧节奏）" },
  { month_day: "07-12", label: "年度现金分红除权派息与主汛期三峡/金沙江入库流量高峰窗口" },
  { month_day: "08-31", label: "半年报与梯级水库汛期蓄水发电量披露窗口" },
  { month_day: "10-31", label: "三季报与枯水期蓄水调度收官披露窗口" },
];

const FACTOR_SPECS = [
  {
    key: "hydro_peer_lag",
    label: "水电同业补涨差 (vs 华能/国投)",
    weight: 0.25,
    source: "0.5*(600025+600886) - 600900",
    desc: "水电双雄（华能水电、国投电力）5D 均值收益减长江电力 5D 收益的因果 Z 分数；同业先涨而长电滞后时收敛胜率最高。",
  },
  {
    key: "div_regime_tailwind",
    label: "红利防御风格顺风度 (20D)",
    weight: 0.25,
    source: "510880.SS vs 510300/159915",
    desc: "红利 ETF 相对沪深 300（60%）与创业板（40%）20D 超额收益 Z 分数；市场避险资金向红利赛道迁移时提供趋势顺风。",
  },
  {
    key: "rsi_oversold",
    label: "RSI(14) 超卖赔率偏离",
    weight: 0.2,
    source: "600900.SS",
    desc: "(50 - RSI_14) 的 120 日因果 Z 分数（标准 50 中轴，零事后调参）；捕捉低波类债资产回调至超卖区的高胜率赔率。",
  },
  {
    key: "bollinger_pullback",
    label: "20D 布林通道与 10D 回调回归",
    weight: 0.15,
    source: "600900.SS",
    desc: "-0.6*BB_Z20 - 0.4*(10D 波动率标准化收益) 的因果 Z 分数；刻画股价回踩布林下轨后的均值回归弹性。",
  },
  {
    key: "div_etf_lag",
    label: "红利基准短期收敛差 (vs 510880)",
    weight: 0.15,
    source: "510880.SS - 600900.SS",
    desc: "红利 ETF 与长江电力 5D 收益差的因果 Z 分数；捕捉红利板块整体企稳而个股短线错杀的补涨空间。",
  },
];

function dayDiff(laterIso, earlierIso) {
  const a = Date.parse(`${laterIso}T00:00:00Z`);
  const b = Date.parse(`${earlierIso}T00:00:00Z`);
  return Math.round((a - b) / 86400000);
}

function shTodayStr(now = new Date()) {
  const parts = new Intl.DateTimeFormat("en-CA", {
    timeZone: "Asia/Shanghai",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
  }).formatToParts(now);
  const get = (t) => parts.find((p) => p.type === t)?.value || "01";
  return `${get("year")}-${get("month")}-${get("day")}`;
}

function addDaysIso(iso, days) {
  const ms = Date.parse(`${iso}T00:00:00Z`) + days * 86400000;
  return new Date(ms).toISOString().slice(0, 10);
}

function npQuantile(sortedVals, q) {
  const m = sortedVals.length;
  if (!m) return NaN;
  if (q <= 0) return sortedVals[0];
  if (q >= 1) return sortedVals[m - 1];
  const pos = (m - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sortedVals[lo];
  const frac = pos - lo;
  return sortedVals[lo] * (1 - frac) + sortedVals[hi] * frac;
}

function npMedian(vals) {
  if (!vals.length) return NaN;
  const s = [...vals].sort((a, b) => a - b);
  return npQuantile(s, 0.5);
}

function mean(vals) {
  if (!vals.length) return NaN;
  let acc = 0;
  for (const v of vals) acc += v;
  return acc / vals.length;
}

function stdPop(vals) {
  if (!vals.length) return 0;
  const m = mean(vals);
  let acc = 0;
  for (const v of vals) acc += (v - m) ** 2;
  return Math.sqrt(acc / vals.length);
}

function bisectLeft(dates, target) {
  let lo = 0;
  let hi = dates.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (dates[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function bisectRight(dates, target) {
  let lo = 0;
  let hi = dates.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (dates[mid] <= target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function closedBars(rows) {
  if (!Array.isArray(rows)) return [];
  return rows.filter((b) => Number(b.is_closed) === 1 && Number.isFinite(Number(b.close)) && Number(b.close) > 0);
}

function alignClosedSeries(targetDates, rows, strictPrev = false, maxStalenessDays = MAX_STALENESS_DAYS) {
  const n = targetDates.length;
  const out = new Float64Array(n).fill(NaN);
  const bars = closedBars(rows);
  if (!bars.length) return { values: out, lastGap: null };
  const odates = bars.map((b) => b.date);
  const ocloses = bars.map((b) => Number(b.close));
  let lastGap = null;
  for (let i = 0; i < n; i += 1) {
    const td = targetDates[i];
    const idx = (strictPrev ? bisectLeft(odates, td) : bisectRight(odates, td)) - 1;
    if (idx >= 0) {
      const gap = dayDiff(td, odates[idx]);
      if (i === n - 1) lastGap = gap;
      if (gap <= maxStalenessDays) out[i] = ocloses[idx];
    }
  }
  return { values: out, lastGap };
}

function logRet(arr, k) {
  const n = arr.length;
  const out = new Float64Array(n).fill(NaN);
  for (let i = k; i < n; i += 1) {
    const a = arr[i];
    const b = arr[i - k];
    if (Number.isFinite(a) && Number.isFinite(b) && a > 0 && b > 0) {
      out[i] = Math.log(a / b);
    }
  }
  return out;
}

function diffK(arr, k) {
  const n = arr.length;
  const out = new Float64Array(n).fill(NaN);
  for (let i = k; i < n; i += 1) {
    if (Number.isFinite(arr[i]) && Number.isFinite(arr[i - k])) {
      out[i] = arr[i] - arr[i - k];
    }
  }
  return out;
}

function causalZ(arr, window = Z_WINDOW, minPeriods = Z_MIN_PERIODS) {
  const n = arr.length;
  const out = new Float64Array(n).fill(NaN);
  for (let i = 0; i < n; i += 1) {
    const v = arr[i];
    if (!Number.isFinite(v)) continue;
    const wf = [];
    for (let j = Math.max(0, i - window + 1); j <= i; j += 1) {
      if (Number.isFinite(arr[j])) wf.push(arr[j]);
    }
    if (wf.length < minPeriods) continue;
    const m = mean(wf);
    const sd = stdPop(wf);
    if (sd < 1e-9) out[i] = 0;
    else out[i] = Math.max(-3.0, Math.min(3.0, (v - m) / sd));
  }
  return out;
}

function nextHydroMilestone(dayIso) {
  const yr0 = Number(dayIso.slice(0, 4));
  const candidates = [];
  for (const yr of [yr0, yr0 + 1]) {
    for (const ev of HYDRO_MILESTONES) {
      const evIso = `${yr}-${ev.month_day}`;
      const delta = dayDiff(evIso, dayIso);
      if (delta >= -3) candidates.push({ delta, date: evIso, label: ev.label });
    }
  }
  candidates.sort((a, b) => a.delta - b.delta);
  const top = candidates[0];
  return {
    date: top.date,
    label: top.label,
    days_to: top.delta,
    in_window: top.delta >= -3 && top.delta <= 10,
  };
}

function buildHorizonCone(closes, highs, lows, horizon, compositeLast, rnd) {
  const n = closes.length;
  const logC = Float64Array.from(closes, (x) => Math.log(x));
  const rH = logRet(closes, horizon);
  const parkUnit = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    const hi = Math.max(highs[i], lows[i]);
    const lo = Math.max(lows[i], 1e-9);
    parkUnit[i] = (Math.log(hi / lo) ** 2) / (4 * Math.log(2));
  }

  const scaleH = new Float64Array(n).fill(NaN);
  const startIdx = 20 + horizon;
  for (let i = startIdx; i < n; i += 1) {
    let pSum = 0;
    const rhF = [];
    for (let j = i - 19; j <= i; j += 1) {
      pSum += parkUnit[j];
      if (Number.isFinite(rH[j])) rhF.push(rH[j]);
    }
    const park20 = Math.sqrt(pSum / 20) * Math.sqrt(horizon) * 1.15;
    const rms20 = rhF.length >= 10 ? Math.sqrt(mean(rhF.map((x) => x * x))) : park20;
    scaleH[i] = Math.max(0.55 * rms20 + 0.45 * park20, 0.008 * Math.sqrt(horizon));
  }

  const zReal = new Float64Array(n).fill(NaN);
  for (let i = 0; i < n - horizon; i += 1) {
    if (Number.isFinite(scaleH[i]) && scaleH[i] > 0) {
      zReal[i] = (logC[i + horizon] - logC[i]) / scaleH[i];
    }
  }

  const quantilesAt = (idx) => {
    const hiK = idx - horizon;
    if (hiK < startIdx + 15) return null;
    const loK = Math.max(startIdx, hiK - 504);
    const pastF = [];
    for (let k = loK; k <= hiK; k += 1) {
      if (Number.isFinite(zReal[k])) pastF.push(zReal[k]);
    }
    if (pastF.length < 15) return null;
    pastF.sort((a, b) => a - b);
    const mEff = Math.max(pastF.length / horizon, 8.0);
    const pad50 = Math.min(0.1, 0.8 / mEff);
    const pad80 = Math.min(0.06, 0.6 / mEff);
    return [
      npQuantile(pastF, Math.max(0.01, 0.1 - pad80)),
      npQuantile(pastF, Math.max(0.04, 0.25 - pad50)),
      npQuantile(pastF, 0.5),
      npQuantile(pastF, Math.min(0.96, 0.75 + pad50)),
      npQuantile(pastF, Math.min(0.99, 0.9 + pad80)),
    ];
  };

  let in50 = 0;
  let in80 = 0;
  let evalN = 0;
  for (let i = Math.max(WARMUP_SESSIONS, startIdx + 15 + horizon); i < n - horizon; i += 1) {
    const q = quantilesAt(i);
    const zi = zReal[i];
    if (!q || !Number.isFinite(zi)) continue;
    evalN += 1;
    if (zi >= q[1] && zi <= q[3]) in50 += 1;
    if (zi >= q[0] && zi <= q[4]) in80 += 1;
  }

  const lastIdx = n - 1;
  const spot = closes[lastIdx];
  const curScale = Number.isFinite(scaleH[lastIdx]) ? scaleH[lastIdx] : 0.012 * Math.sqrt(horizon);
  const qLive = quantilesAt(lastIdx) || [-1.2816, -0.6745, 0.0, 0.6745, 1.2816];
  const compClamped =
    compositeLast !== null && Number.isFinite(compositeLast)
      ? Math.max(-1.5, Math.min(1.5, compositeLast))
      : 0.0;
  const regimeShift = 0.08 * compClamped * curScale;

  const labels = ["p10", "p25", "p50", "p75", "p90"];
  const bandsCny = {};
  const bandsPct = {};
  for (let j = 0; j < labels.length; j += 1) {
    const px = spot * Math.exp(qLive[j] * curScale + regimeShift);
    bandsCny[labels[j]] = rnd(px, 2);
    bandsPct[labels[j]] = rnd((px / spot - 1.0) * 100.0, 2);
  }

  return {
    horizon_days: horizon,
    scale_pct: rnd(curScale * 100.0, 2),
    regime_shift_pct: rnd(regimeShift * 100.0, 2),
    cny: bandsCny,
    ret_pct: bandsPct,
    oos_calibration: {
      samples: evalN,
      cov_50_pct: evalN ? rnd((in50 / evalN) * 100.0, 1) : null,
      cov_80_pct: evalN ? rnd((in80 / evalN) * 100.0, 1) : null,
    },
  };
}

function nonOverlappingClusters(indices, horizon = 5) {
  const out = [];
  let last = -999999;
  for (const idx of indices) {
    if (idx - last >= horizon) {
      out.push(idx);
      last = idx;
    }
  }
  return out;
}

export function computeChangjiangFromRows(rowsBySymbol, { rnd, referenceDate = null, refreshMeta = null } = {}) {
  const round = rnd || ((v, d) => (Number.isFinite(v) ? Number(v.toFixed(d)) : null));
  const cjAll = rowsBySymbol.get(TARGET_SYMBOL) || [];
  const bars = closedBars(cjAll);
  if (bars.length < WARMUP_SESSIONS + 6) {
    throw new Error(`${TARGET_SYMBOL} 已收盘日线不足（当前 ${bars.length} 根，至少需要 ${WARMUP_SESSIONS + 6} 根）`);
  }

  const n = bars.length;
  const dates = bars.map((b) => b.date);
  const opens = Float64Array.from(bars, (b) => Number(b.open ?? b.close));
  const highs = Float64Array.from(bars, (b) => Number(b.high ?? b.close));
  const lows = Float64Array.from(bars, (b) => Number(b.low ?? b.close));
  const closes = Float64Array.from(bars, (b) => Number(b.close));
  const volumes = Float64Array.from(bars, (b) => Number(b.volume ?? 0));
  const fetchedAt = cjAll[cjAll.length - 1]?.fetched_at || null;

  let intraday = null;
  if (cjAll.length) {
    const tail = cjAll[cjAll.length - 1];
    if (Number(tail.is_closed) === 0 && tail.date > dates[n - 1]) {
      intraday = {
        date: tail.date,
        open: tail.open != null ? round(Number(tail.open), 2) : null,
        high: tail.high != null ? round(Number(tail.high), 2) : null,
        low: tail.low != null ? round(Number(tail.low), 2) : null,
        close: round(Number(tail.close), 2),
        volume: tail.volume != null ? Math.trunc(Number(tail.volume)) : null,
        fetched_at: tail.fetched_at || fetchedAt,
      };
    }
  }

  const { values: hnsdC, lastGap: hnsdGap } = alignClosedSeries(dates, rowsBySymbol.get("600025.SS"), false);
  const { values: gtdlC, lastGap: gtdlGap } = alignClosedSeries(dates, rowsBySymbol.get("600886.SS"), false);
  const { values: divC, lastGap: divGap } = alignClosedSeries(dates, rowsBySymbol.get("510880.SS"), false);
  const { values: hs300C, lastGap: hs300Gap } = alignClosedSeries(dates, rowsBySymbol.get("510300.SS"), false);
  const { values: cybC, lastGap: cybGap } = alignClosedSeries(dates, rowsBySymbol.get("159915.SZ"), false);
  const { values: ssecC, lastGap: ssecGap } = alignClosedSeries(dates, rowsBySymbol.get("000001.SS"), false);

  const { values: tnxC, lastGap: tnxGap } = alignClosedSeries(dates, rowsBySymbol.get("^TNX"), true);
  const { values: cnyC, lastGap: cnyGap } = alignClosedSeries(dates, rowsBySymbol.get("CNY=X"), true);

  const logC = Float64Array.from(closes, (x) => Math.log(x));
  const ret1 = new Float64Array(n);
  for (let i = 1; i < n; i += 1) ret1[i] = logC[i] - logC[i - 1];

  const r5Cj = logRet(closes, 5);
  const r10Cj = logRet(closes, 10);
  const r20Cj = logRet(closes, 20);
  const r5Hnsd = logRet(hnsdC, 5);
  const r5Gtdl = logRet(gtdlC, 5);
  const r5Div = logRet(divC, 5);
  const r10Div = logRet(divC, 10);
  const r20Div = logRet(divC, 20);
  const r20Hs300 = logRet(hs300C, 20);
  const r20Cyb = logRet(cybC, 20);
  const tnxD5 = diffK(tnxC, 5);
  const r20Cny = logRet(cnyC, 20);

  const rsi14 = new Float64Array(n).fill(NaN);
  const bbZ20 = new Float64Array(n).fill(NaN);
  const parkUnit = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    parkUnit[i] = (Math.log(Math.max(highs[i], lows[i]) / Math.max(lows[i], 1e-9)) ** 2) / (4 * Math.log(2));
  }
  const ewmaVar = new Float64Array(n);
  ewmaVar[0] = Math.max(parkUnit[0], 0.012 ** 2);
  for (let i = 1; i < n; i += 1) {
    ewmaVar[i] = 0.92 * ewmaVar[i - 1] + 0.08 * (0.5 * (ret1[i] ** 2) + 0.5 * parkUnit[i]);
  }
  const sigma1d = Float64Array.from(ewmaVar, (v) => Math.sqrt(v));

  for (let i = 14; i < n; i += 1) {
    let up = 0;
    let dn = 0;
    for (let j = i - 13; j <= i; j += 1) {
      const d = logC[j] - logC[j - 1];
      if (d > 0) up += d;
      else dn += -d;
    }
    up /= 14;
    dn /= 14;
    rsi14[i] = (100.0 * up) / Math.max(up + dn, 1e-9);
  }

  for (let i = 19; i < n; i += 1) {
    const w = [];
    for (let j = i - 19; j <= i; j += 1) w.push(closes[j]);
    bbZ20[i] = (closes[i] - mean(w)) / Math.max(stdPop(w), 1e-6);
  }

  const logVol = Float64Array.from(volumes, (v) => Math.log1p(Math.max(v, 0)));
  const volZ20 = causalZ(logVol, 20, 15);

  const hydroPeerDiff = new Float64Array(n).fill(NaN);
  let peerSourceLast = "none";
  for (let i = 0; i < n; i += 1) {
    if (!Number.isFinite(r5Cj[i])) continue;
    const okHn = Number.isFinite(r5Hnsd[i]);
    const okGt = Number.isFinite(r5Gtdl[i]);
    if (okHn && okGt) {
      hydroPeerDiff[i] = 0.5 * r5Hnsd[i] + 0.5 * r5Gtdl[i] - r5Cj[i];
      if (i === n - 1) peerSourceLast = "0.5*(600025.SS + 600886.SS) - 600900.SS";
    } else if (okHn) {
      hydroPeerDiff[i] = r5Hnsd[i] - r5Cj[i];
      if (i === n - 1) peerSourceLast = "600025.SS - 600900.SS (单同业降级)";
    } else if (okGt) {
      hydroPeerDiff[i] = r5Gtdl[i] - r5Cj[i];
      if (i === n - 1) peerSourceLast = "600886.SS - 600900.SS (单同业降级)";
    }
  }
  const f1HydroLag = causalZ(hydroPeerDiff);

  const divRegimeRaw = new Float64Array(n).fill(NaN);
  for (let i = 0; i < n; i += 1) {
    if (!Number.isFinite(r20Div[i])) continue;
    const okHs = Number.isFinite(r20Hs300[i]);
    const okCy = Number.isFinite(r20Cyb[i]);
    if (okHs && okCy) {
      divRegimeRaw[i] = 0.6 * (r20Div[i] - r20Hs300[i]) + 0.4 * (r20Div[i] - r20Cyb[i]);
    } else if (okHs) {
      divRegimeRaw[i] = r20Div[i] - r20Hs300[i];
    } else if (okCy) {
      divRegimeRaw[i] = r20Div[i] - r20Cyb[i];
    }
  }
  const f2DivRegime = causalZ(divRegimeRaw);

  const f3RsiOs = causalZ(Float64Array.from(rsi14, (v) => (Number.isFinite(v) ? 50.0 - v : NaN)));

  const pullbackRaw = new Float64Array(n).fill(NaN);
  for (let i = 0; i < n; i += 1) {
    if (Number.isFinite(bbZ20[i]) && Number.isFinite(r10Cj[i])) {
      pullbackRaw[i] = -0.6 * bbZ20[i] - 0.4 * (r10Cj[i] / Math.max(sigma1d[i] * Math.sqrt(10.0), 0.01));
    }
  }
  const f4Pullback = causalZ(pullbackRaw);

  const divLagRaw = new Float64Array(n).fill(NaN);
  for (let i = 0; i < n; i += 1) {
    if (Number.isFinite(r5Div[i]) && Number.isFinite(r5Cj[i])) {
      divLagRaw[i] = r5Div[i] - r5Cj[i];
    }
  }
  const f5DivLag = causalZ(divLagRaw);

  const tnxZ = causalZ(tnxD5, 60, 18);

  const scale5Arr = new Float64Array(n).fill(NaN);
  for (let i = 25; i < n; i += 1) {
    let pSum = 0;
    const r5f = [];
    for (let j = i - 19; j <= i; j += 1) {
      pSum += parkUnit[j];
      if (Number.isFinite(r5Cj[j])) r5f.push(r5Cj[j]);
    }
    const park20 = Math.sqrt(pSum / 20) * Math.sqrt(5.0) * 1.15;
    const rms5 = r5f.length >= 10 ? Math.sqrt(mean(r5f.map((x) => x * x))) : park20;
    scale5Arr[i] = Math.max(0.55 * rms5 + 0.45 * park20, 0.015);
  }
  const overheatStretch = new Float64Array(n).fill(NaN);
  for (let i = 0; i < n; i += 1) {
    if (Number.isFinite(r10Cj[i]) && Number.isFinite(scale5Arr[i])) {
      overheatStretch[i] = r10Cj[i] / Math.max(scale5Arr[i], 0.015);
    }
  }

  const ret5Fwd = new Float64Array(n).fill(NaN);
  const outcome5 = new Int32Array(n).fill(-1);
  const peak5Hit15 = new Int32Array(n);
  for (let i = 0; i < n - 5; i += 1) {
    ret5Fwd[i] = Math.log(closes[i + 5] / closes[i]);
    outcome5[i] = closes[i + 5] > closes[i] ? 1 : 0;
    let mx = -Infinity;
    for (let k = i + 1; k <= i + 5; k += 1) if (highs[k] > mx) mx = highs[k];
    if (mx >= closes[i] * 1.015) peak5Hit15[i] = 1;
  }

  const overheatFlags = new Uint8Array(n);
  const styleVetoFlags = new Uint8Array(n);
  const exDivFlags = new Uint8Array(n);
  for (let i = 0; i < n; i += 1) {
    const ov =
      (Number.isFinite(overheatStretch[i]) && overheatStretch[i] > 1.55)
      || (Number.isFinite(rsi14[i]) && rsi14[i] > 72.0)
      || (Number.isFinite(bbZ20[i]) && bbZ20[i] > 2.05);
    overheatFlags[i] = ov ? 1 : 0;
    const sv =
      (Number.isFinite(r10Div[i]) && r10Div[i] < -0.045)
      || (Number.isFinite(tnxZ[i]) && tnxZ[i] > 1.8);
    styleVetoFlags[i] = sv ? 1 : 0;
    const mo = Number(dates[i].slice(5, 7));
    const dy = Number(dates[i].slice(8, 10));
    exDivFlags[i] = mo === 7 && dy >= 8 && dy <= 22 ? 1 : 0;
  }

  const fCols = [f1HydroLag, f2DivRegime, f3RsiOs, f4Pullback, f5DivLag];
  const priorWeights = FACTOR_SPECS.map((s) => s.weight);
  const composite = new Float64Array(n).fill(NaN);
  const probSeries = new Float64Array(n).fill(NaN);
  const activeCounts = new Int32Array(n);
  let effWeightsLast = [...priorWeights];
  let warmedUp = false;

  for (let i = 0; i < n; i += 1) {
    const mask = [];
    let cnt = 0;
    for (let j = 0; j < fCols.length; j += 1) {
      const ok = Number.isFinite(fCols[j][i]);
      mask.push(ok);
      if (ok) cnt += 1;
    }
    activeCounts[i] = cnt;
    if (cnt === priorWeights.length) warmedUp = true;
    if (!Number.isFinite(divC[i]) || !(cnt === priorWeights.length || (warmedUp && cnt >= MIN_ACTIVE_FACTORS))) {
      continue;
    }

    const hiK = i - 5;
    const wRaw = new Float64Array(priorWeights.length);
    for (let j = 0; j < priorWeights.length; j += 1) {
      if (!mask[j]) continue;
      const xj = [];
      const yj = [];
      for (let k = WARMUP_SESSIONS; k <= hiK; k += 1) {
        if (Number.isFinite(fCols[j][k]) && Number.isFinite(ret5Fwd[k])) {
          xj.push(fCols[j][k]);
          yj.push(Math.max(-0.12, Math.min(0.12, ret5Fwd[k])));
        }
      }
      if (xj.length >= 30) {
        const sx = stdPop(xj);
        const sy = stdPop(yj);
        let ic = 0.0;
        if (sx > 1e-9 && sy > 1e-9) {
          const mx = mean(xj);
          const my = mean(yj);
          let cov = 0.0;
          for (let m = 0; m < xj.length; m += 1) cov += (xj[m] - mx) * (yj[m] - my);
          ic = cov / xj.length / (sx * sy);
        }
        const icScaled = Math.max(0.0, Math.min(0.35, ic) * IC_GAIN_SCALE);
        wRaw[j] = (PRIOR_WEIGHT_PSEUDOCOUNT * priorWeights[j] + xj.length * icScaled)
          / (PRIOR_WEIGHT_PSEUDOCOUNT + xj.length);
      } else {
        wRaw[j] = priorWeights[j];
      }
    }

    let denom = 0.0;
    for (let j = 0; j < priorWeights.length; j += 1) {
      if (mask[j]) denom += Math.abs(wRaw[j]);
    }
    if (denom > 1e-9) {
      const wNorm = new Float64Array(priorWeights.length);
      let wx = 0.0;
      for (let j = 0; j < priorWeights.length; j += 1) {
        if (mask[j]) {
          wNorm[j] = wRaw[j] / denom;
          wx += fCols[j][i] * wNorm[j];
        }
      }
      composite[i] = wx;
      if (i === n - 1) effWeightsLast = Array.from(wNorm);
    }

    if (Number.isFinite(composite[i])) {
      const ck = [];
      const yk = [];
      for (let k = WARMUP_SESSIONS; k <= hiK; k += 1) {
        if (Number.isFinite(composite[k]) && outcome5[k] >= 0) {
          ck.push(composite[k]);
          yk.push(outcome5[k]);
        }
      }
      let b0 = 0.05;
      let b1 = 0.45;
      if (ck.length >= 30) {
        let sumY = 0.0;
        for (const y of yk) sumY += y;
        const pBase = (20.0 * 0.52 + sumY) / (20.0 + yk.length);
        b0 = Math.log(pBase / (1.0 - pBase));
        const mc = mean(ck);
        const my = mean(yk);
        let varC = 0.0;
        let covCy = 0.0;
        for (let m = 0; m < ck.length; m += 1) {
          varC += (ck[m] - mc) ** 2;
          covCy += (ck[m] - mc) * (yk[m] - my);
        }
        varC /= ck.length;
        covCy /= ck.length;
        const b1Emp = Math.max(-1.0, Math.min(1.5, (covCy / Math.max(varC, 0.05)) / Math.max(pBase * (1.0 - pBase), 0.18)));
        b1 = (40.0 * 0.45 + yk.length * b1Emp) / (40.0 + yk.length);
      }
      let rawP = 1.0 / (1.0 + Math.exp(-(b0 + b1 * composite[i])));
      if (overheatFlags[i]) rawP *= 0.86;
      if (styleVetoFlags[i]) rawP *= 0.9;
      if (cnt < priorWeights.length) rawP = 0.5 + (rawP - 0.5) * 0.88;
      probSeries[i] = Math.max(0.12, Math.min(0.88, rawP));
    }
  }

  let refDay = referenceDate;
  if (!refDay) {
    const todaySh = shTodayStr();
    const capIso = addDaysIso(dates[n - 1], MAX_STALENESS_DAYS);
    const clampedToday = todaySh < capIso ? todaySh : capIso;
    refDay = dates[n - 1] > clampedToday ? dates[n - 1] : clampedToday;
  }
  const targetStalenessDays = dayDiff(refDay, dates[n - 1]);

  const buyFlags = new Int32Array(n);
  const sellFlags = new Int32Array(n);

  for (let i = 0; i < n; i += 1) {
    const ov = Boolean(overheatFlags[i]);
    const sv = Boolean(styleVetoFlags[i]);
    const cVal = composite[i];
    if (i >= WARMUP_SESSIONS && Number.isFinite(cVal) && Number.isFinite(divC[i])) {
      if (cVal >= BUY_THRESHOLD && !ov && !sv) {
        buyFlags[i] = 1;
      } else if (
        (ov && Number.isFinite(rsi14[i]) && rsi14[i] >= 78.0 && cVal <= SELL_COMPOSITE_FLOOR)
        || (Boolean(exDivFlags[i]) && cVal <= -0.65 && Number.isFinite(r10Cj[i]) && r10Cj[i] > 0.02)
      ) {
        sellFlags[i] = 1;
      }
    }
  }

  const lastI = n - 1;
  const blindReasons = [];
  if (targetStalenessDays > MAX_STALENESS_DAYS) {
    blindReasons.push(`600900.SS 日线停更 ${targetStalenessDays} 天 (> ${MAX_STALENESS_DAYS} 天上限)`);
  }
  if (activeCounts[lastI] < MIN_ACTIVE_FACTORS) {
    blindReasons.push(`有效子因子不足 (${activeCounts[lastI]}/5 < ${MIN_ACTIVE_FACTORS})`);
  }
  if (divGap === null || divGap > MAX_STALENESS_DAYS || !Number.isFinite(divC[lastI])) {
    blindReasons.push("核心红利基准 510880.SS 缺失或超期");
  }
  const blindLive = blindReasons.length > 0;
  if (blindLive) {
    buyFlags[lastI] = 0;
    sellFlags[lastI] = 0;
    probSeries[lastI] = NaN;
  }

  const degradedFactors = [];
  for (let j = 0; j < FACTOR_SPECS.length; j += 1) {
    if (!Number.isFinite(fCols[j][lastI])) degradedFactors.push(FACTOR_SPECS[j].key);
  }

  const evalSlice = [];
  for (let i = WARMUP_SESSIONS; i < n - 5; i += 1) evalSlice.push(i);
  const baseUpRate = evalSlice.length ? mean(evalSlice.map((i) => outcome5[i])) : 0.5;
  const baseMedRet = evalSlice.length ? (Math.exp(npMedian(evalSlice.map((i) => ret5Fwd[i]))) - 1.0) * 100.0 : 0.0;

  const buyEvalIdx = evalSlice.filter((i) => buyFlags[i] === 1);
  const buyClusters = nonOverlappingClusters(buyEvalIdx, 5);
  const sellEvalIdx = evalSlice.filter((i) => sellFlags[i] === 1);
  const sellClusters = nonOverlappingClusters(sellEvalIdx, 5);

  const buyPrecision = buyEvalIdx.length ? mean(buyEvalIdx.map((i) => outcome5[i])) : null;
  const buyClusterPrec = buyClusters.length ? mean(buyClusters.map((i) => outcome5[i])) : null;
  const buyPeak15Rate = buyEvalIdx.length ? mean(buyEvalIdx.map((i) => peak5Hit15[i])) : null;
  const buyRetsPct = buyEvalIdx.map((i) => (Math.exp(ret5Fwd[i]) - 1.0) * 100.0);
  const buyMedRet = buyRetsPct.length ? npMedian(buyRetsPct) : null;
  const buyMeanRet = buyRetsPct.length ? mean(buyRetsPct) : null;

  const sellDownPrec = sellEvalIdx.length ? mean(sellEvalIdx.map((i) => 1 - outcome5[i])) : null;
  const sellClusterPrec = sellClusters.length ? mean(sellClusters.map((i) => 1 - outcome5[i])) : null;
  const sellRetsPct = sellEvalIdx.map((i) => (Math.exp(ret5Fwd[i]) - 1.0) * 100.0);
  const sellMedRet = sellRetsPct.length ? npMedian(sellRetsPct) : null;

  const compLast = Number.isFinite(composite[lastI]) ? composite[lastI] : null;
  const probUp5d = !blindLive && Number.isFinite(probSeries[lastI]) ? round(probSeries[lastI], 4) : null;

  const cones = {
    d1: buildHorizonCone(closes, highs, lows, 1, compLast, round),
    d5: buildHorizonCone(closes, highs, lows, 5, compLast, round),
    d15: buildHorizonCone(closes, highs, lows, 15, compLast, round),
  };

  const annVol = sigma1d[lastI] * Math.sqrt(252.0);
  const volTargetCap = Math.min(SINGLE_STOCK_MAX_WEIGHT, TARGET_PORTFOLIO_VOL / Math.max(annVol, 0.12));
  const wins = buyRetsPct.filter((r) => r > 0);
  const losses = buyRetsPct.filter((r) => r <= 0).map((r) => Math.abs(r));
  const winLossB = wins.length && losses.length ? mean(wins) / Math.max(mean(losses), 0.4) : 1.1;
  const pKelly = probUp5d !== null ? probUp5d : 0.0;
  const fullKelly = Math.max(0.0, pKelly - (1.0 - pKelly) / Math.max(winLossB, 0.2));
  const quarterKelly = 0.25 * fullKelly;

  const nextMilestone = nextHydroMilestone(dates[lastI]);
  let verdictCode;
  let verdictLabel;
  let recWeight = 0.0;
  if (blindLive) {
    verdictCode = "BLIND_HOLD_OFF";
    verdictLabel = "数据盲区闭锁 · 暂停开仓";
  } else if (buyFlags[lastI] === 1) {
    verdictCode = "TACTICAL_BUY";
    verdictLabel = "战术低吸 / 水电同业与红利共振（高赔率承接）";
    recWeight = Math.min(volTargetCap, Math.max(0.06, quarterKelly));
  } else if (sellFlags[lastI] === 1) {
    verdictCode = "OVERHEAT_YIELD_TRIM";
    verdictLabel = "短线拉伸过热 / 股息利差收窄 · 逢高减仓勿追";
  } else {
    verdictCode = "NEUTRAL_WAIT";
    verdictLabel = "中性观察 · 左侧超卖蓄力，等待同业/红利右侧共振";
    if (pKelly > 0.53 && !styleVetoFlags[lastI]) {
      recWeight = Math.min(volTargetCap * 0.4, quarterKelly);
    }
  }
  if (degradedFactors.length && recWeight > 0) recWeight = Math.min(recWeight, 0.1);

  const spot = closes[lastI];
  let high52 = -Infinity;
  let low52 = Infinity;
  for (let i = Math.max(0, n - 252); i < n; i += 1) {
    if (highs[i] > high52) high52 = highs[i];
    if (lows[i] < low52) low52 = lows[i];
  }
  let high20 = -Infinity;
  let low20 = Infinity;
  for (let i = Math.max(0, n - 20); i < n; i += 1) {
    if (highs[i] > high20) high20 = highs[i];
    if (lows[i] < low20) low20 = lows[i];
  }

  let prevYearEndIdx = -1;
  const curYear = Number(dates[lastI].slice(0, 4));
  for (let k = lastI - 1; k >= 0; k -= 1) {
    if (Number(dates[k].slice(0, 4)) < curYear) {
      prevYearEndIdx = k;
      break;
    }
  }
  const ytdPct = prevYearEndIdx >= 0
    ? round((spot / closes[prevYearEndIdx] - 1.0) * 100.0, 2)
    : round((spot / closes[0] - 1.0) * 100.0, 2);

  const trailingYieldPct = round((DPS_2025_CNY / spot) * 100.0, 2);
  const forwardYieldPct = round((DPS_2026E_CNY / spot) * 100.0, 2);
  const spreadVsCgbBps = round((forwardYieldPct - CGB_10Y_REF_PCT) * 100.0, 0);
  const mktCapYi = round(spot * TOTAL_SHARES_BILLION, 1);
  const pe2026e = round(mktCapYi / NET_PROFIT_2026E_YI, 2);
  const fairPrice180bps = round(DPS_2026E_CNY / ((CGB_10Y_REF_PCT + 1.8) / 100.0), 2);

  const signalEvents = [];
  for (let i = WARMUP_SESSIONS; i < n; i += 1) {
    if (buyFlags[i] === 1 || sellFlags[i] === 1) {
      const kind = buyFlags[i] === 1 ? "BUY" : "TRIM";
      const c5 = i + 5 < n ? closes[i + 5] : null;
      const r5Real = c5 !== null ? round((c5 / closes[i] - 1.0) * 100.0, 2) : null;
      const hit = c5 !== null ? (kind === "BUY" ? c5 > closes[i] : c5 < closes[i]) : null;
      const reasons = [];
      if (kind === "BUY") {
        if (Number.isFinite(f1HydroLag[i]) && f1HydroLag[i] >= 0.5) reasons.push("水电同业领涨补涨");
        if (Number.isFinite(f2DivRegime[i]) && f2DivRegime[i] >= 0.4) reasons.push("红利防御抱团顺风");
        if (Number.isFinite(f4Pullback[i]) && f4Pullback[i] >= 0.5) reasons.push("回踩20D布林支撑");
        if (Number.isFinite(rsi14[i]) && rsi14[i] <= 38.0) reasons.push(`RSI超卖(${round(rsi14[i], 0)})`);
        if (Number.isFinite(f5DivLag[i]) && f5DivLag[i] >= 0.5) reasons.push("滞后红利ETF收敛");
      } else {
        if (overheatFlags[i]) reasons.push(Number.isFinite(rsi14[i]) ? `短线过热(RSI ${round(rsi14[i], 0)})` : "10D拉伸过热");
        if (exDivFlags[i]) reasons.push("7月分红除权换手窗口");
        if (Number.isFinite(composite[i]) && composite[i] <= SELL_COMPOSITE_FLOOR) reasons.push("短期跑赢同业+红利动能回落");
      }
      signalEvents.push({
        date: dates[i],
        kind,
        close: round(closes[i], 2),
        composite: Number.isFinite(composite[i]) ? round(composite[i], 3) : null,
        rsi14: Number.isFinite(rsi14[i]) ? round(rsi14[i], 1) : null,
        close_t5: c5 !== null ? round(c5, 2) : null,
        ret_5d_pct: r5Real,
        hit,
        reasons: reasons.length ? reasons.join(" · ") : kind,
      });
    }
  }
  signalEvents.reverse();

  const factorBreakdown = FACTOR_SPECS.map((spec, j) => {
    const val = fCols[j][lastI];
    const ok = Number.isFinite(val);
    const effW = ok ? effWeightsLast[j] : 0.0;
    return {
      key: spec.key,
      label: spec.label,
      weight: round(Math.abs(effW), 3),
      signed_weight: round(effW, 3),
      prior_weight: spec.weight,
      source: spec.key === "hydro_peer_lag" ? peerSourceLast : spec.source,
      z: ok ? round(val, 3) : null,
      contribution: ok ? round(val * effW, 3) : null,
      active: ok,
      desc: spec.desc,
    };
  });

  const rList = (arr, d = 2) => Array.from(arr, (x) => (Number.isFinite(x) ? round(x, d) : null));
  const normToSpot0 = (arr) => {
    let validIdx = -1;
    for (let i = 0; i < arr.length; i += 1) {
      if (Number.isFinite(arr[i]) && arr[i] > 0) {
        validIdx = i;
        break;
      }
    }
    if (validIdx < 0) return Array.from(arr, () => null);
    const ratio = closes[validIdx] / arr[validIdx];
    return Array.from(arr, (x) => (Number.isFinite(x) ? round(x * ratio, 2) : null));
  };

  return {
    ok: true,
    symbol: TARGET_SYMBOL,
    sse_code: SSE_CODE,
    name: "长江电力 · 中国长江电力股份有限公司",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    fetched_at: fetchedAt,
    refresh: refreshMeta || { fetched: false, updated: {}, errors: {} },
    intraday_preview: intraday,
    latest: {
      date: dates[lastI],
      open: round(opens[lastI], 2),
      high: round(highs[lastI], 2),
      low: round(lows[lastI], 2),
      close: round(spot, 2),
      volume: Math.trunc(volumes[lastI]),
      chg_1d_pct: n >= 2 ? round((Math.exp(ret1[lastI]) - 1.0) * 100.0, 2) : 0.0,
      chg_5d_pct: Number.isFinite(r5Cj[lastI]) ? round((Math.exp(r5Cj[lastI]) - 1.0) * 100.0, 2) : null,
      chg_10d_pct: Number.isFinite(r10Cj[lastI]) ? round((Math.exp(r10Cj[lastI]) - 1.0) * 100.0, 2) : null,
      chg_20d_pct: Number.isFinite(r20Cj[lastI]) ? round((Math.exp(r20Cj[lastI]) - 1.0) * 100.0, 2) : null,
      ytd_pct: ytdPct,
      high_52w_cny: round(high52, 2),
      low_52w_cny: round(low52, 2),
      dd_from_52w_high_pct: round((spot / high52 - 1.0) * 100.0, 2),
      high_20d: round(high20, 2),
      low_20d: round(low20, 2),
      bb_z20: Number.isFinite(bbZ20[lastI]) ? round(bbZ20[lastI], 2) : null,
      rsi14: Number.isFinite(rsi14[lastI]) ? round(rsi14[lastI], 1) : null,
      vol_z20: Number.isFinite(volZ20[lastI]) ? round(volZ20[lastI], 2) : null,
      ann_vol_pct: round(annVol * 100.0, 1),
      composite: compLast !== null ? round(compLast, 3) : null,
      prob_up_5d: probUp5d,
      buy_flag: buyFlags[lastI],
      sell_flag: sellFlags[lastI],
      verdict_code: verdictCode,
      verdict_label: verdictLabel,
    },
    fundamentals: {
      total_shares_billion: TOTAL_SHARES_BILLION,
      market_cap_yi_cny: mktCapYi,
      dps_2025_cny: DPS_2025_CNY,
      payout_2025_pct: PAYOUT_2025_PCT,
      payout_floor_2026_2030_pct: PAYOUT_FLOOR_2026_2030_PCT,
      net_profit_2026e_yi: NET_PROFIT_2026E_YI,
      dps_2026e_cny: DPS_2026E_CNY,
      pe_2026e: pe2026e,
      trailing_div_yield_pct: trailingYieldPct,
      forward_div_yield_pct: forwardYieldPct,
      cgb_10y_ref_pct: CGB_10Y_REF_PCT,
      spread_vs_cgb10y_bps: Math.trunc(spreadVsCgbBps),
      hist_mean_spread_bps: HIST_MEAN_SPREAD_BPS,
      fair_price_at_180bps_cny: fairPrice180bps,
    },
    governance: {
      max_staleness_days: MAX_STALENESS_DAYS,
      min_active_factors: MIN_ACTIVE_FACTORS,
      active_factor_count: activeCounts[lastI],
      total_factor_count: FACTOR_SPECS.length,
      degraded_factors: degradedFactors,
      blind: blindLive,
      blind_reasons: blindReasons,
      feed_gaps_days: {
        "600900.SS": targetStalenessDays,
        "600025.SS": hnsdGap,
        "600886.SS": gtdlGap,
        "510880.SS": divGap,
        "510300.SS": hs300Gap,
        "159915.SZ": cybGap,
        "000001.SS": ssecGap,
        "^TNX": tnxGap,
        "CNY=X": cnyGap,
      },
    },
    gates: {
      overheat_veto: Boolean(overheatFlags[lastI]),
      style_crash_veto: Boolean(styleVetoFlags[lastI]),
      ex_div_window: Boolean(exDivFlags[lastI]),
      overheat_stretch_ratio: Number.isFinite(overheatStretch[lastI]) ? round(overheatStretch[lastI], 2) : null,
      cny_20d_chg_pct: Number.isFinite(r20Cny[lastI]) ? round((Math.exp(r20Cny[lastI]) - 1.0) * 100.0, 2) : null,
      next_milestone: nextMilestone,
    },
    risk_wall: {
      target_portfolio_vol_pct: round(TARGET_PORTFOLIO_VOL * 100.0, 1),
      single_stock_hard_cap_pct: round(SINGLE_STOCK_MAX_WEIGHT * 100.0, 1),
      vol_budget_cap_pct: round(volTargetCap * 100.0, 1),
      quarter_kelly_pct: round(quarterKelly * 100.0, 1),
      recommended_max_position_pct: round(recWeight * 100.0, 1),
      support_5d_p25_cny: cones.d5.cny.p25,
      extreme_tail_5d_p10_cny: cones.d5.cny.p10,
    },
    cones,
    factors: factorBreakdown,
    backtest: {
      horizon_days: 5,
      total_closed_bars: n,
      evaluated_sessions: evalSlice.length,
      base_up_rate_pct: round(baseUpRate * 100.0, 1),
      base_median_ret_5d_pct: round(baseMedRet, 2),
      buy_signals: buyEvalIdx.length,
      buy_independent_episodes: buyClusters.length,
      buy_precision_5d_pct: buyPrecision !== null ? round(buyPrecision * 100.0, 1) : null,
      buy_episode_precision_5d_pct: buyClusterPrec !== null ? round(buyClusterPrec * 100.0, 1) : null,
      buy_peak_plus15pct_hit_rate: buyPeak15Rate !== null ? round(buyPeak15Rate * 100.0, 1) : null,
      buy_median_ret_5d_pct: buyMedRet !== null ? round(buyMedRet, 2) : null,
      buy_mean_ret_5d_pct: buyMeanRet !== null ? round(buyMeanRet, 2) : null,
      trim_signals: sellEvalIdx.length,
      trim_independent_episodes: sellClusters.length,
      trim_down_precision_5d_pct: sellDownPrec !== null ? round(sellDownPrec * 100.0, 1) : null,
      trim_episode_down_precision_5d_pct: sellClusterPrec !== null ? round(sellClusterPrec * 100.0, 1) : null,
      trim_median_ret_5d_pct: sellMedRet !== null ? round(sellMedRet, 2) : null,
    },
    signals_log: signalEvents,
    series: {
      time: dates,
      open: rList(opens, 2),
      high: rList(highs, 2),
      low: rList(lows, 2),
      close: rList(closes, 2),
      volume: Array.from(volumes, (v) => Math.trunc(v)),
      composite: rList(composite, 3),
      prob_up_5d: rList(probSeries, 4),
      rsi14: rList(rsi14, 1),
      buy_flag: Array.from(buyFlags),
      sell_flag: Array.from(sellFlags),
      peer_hnsd_norm: normToSpot0(hnsdC),
      div_etf_norm: normToSpot0(divC),
    },
  };
}
