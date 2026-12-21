/**
 * Edge JavaScript mirror of `src/forecast_log/minimax.py` for `/api/minimax`.
 *
 * Enforces identical V6.2 missing-data governance (`MAX_STALENESS_DAYS = 14`,
 * `MIN_ACTIVE_FACTORS = 4`, fail-closed `blind` gating), causal 60D Z-scores,
 * HKEX 6M/12M IPO lockup windows, Quarter-Kelly + target-volatility position
 * wall, and block-conformal 1D / 5D / 15D price cones.
 */

export const TARGET_SYMBOL = "0100.HK";
export const IPO_DATE = "2026-01-09";
export const IPO_OFFER_PRICE_HKD = 165.0;
export const MAX_STALENESS_DAYS = 14;
export const MIN_ACTIVE_FACTORS = 4;
export const WARMUP_SESSIONS = 25;
export const BUY_THRESHOLD = 0.55;
export const SELL_COMPOSITE_FLOOR = -0.35;
export const SINGLE_STOCK_MAX_WEIGHT = 0.20;
export const TARGET_PORTFOLIO_VOL = 0.18;
export const PRIOR_WEIGHT_PSEUDOCOUNT = 35.0;

export const MINIMAX_HK_SYMBOLS = ["0100.HK", "2513.HK", "3033.HK", "^HSI", "3086.HK"];
export const OPTIONAL_US_SYMBOLS = ["QQQ", "^VXN", "^TNX"];

const LOCKUP_EVENTS = [
  { date: "2026-07-09", label: "上市满 6 个月基石 / Pre-IPO 首轮解禁", window_pre_days: 22, window_post_days: 3 },
  { date: "2027-01-09", label: "上市满 12 个月周年 / 创始团队自愿禁售期满窗口", window_pre_days: 22, window_post_days: 3 },
];

const FACTOR_SPECS = [
  {
    key: "hstech_washout",
    label: "恒生科技 10D 超跌洗盘度",
    weight: 0.25,
    source: "3033.HK",
    desc: "-log(C_t / C_{t-10}) 的 60 日因果 Z 分数；板块深跌洗盘后弹性显著高于追高。",
  },
  {
    key: "peer_leadership",
    label: "双雄相对强弱 (vs 2513.HK 智谱)",
    weight: 0.20,
    source: "0100.HK - 2513.HK",
    desc: "MiniMax 与同周上市大模型股 2513.HK 的 5D 相对收益差 Z 分数；领涨抗跌为正，掉队补跌为负。",
  },
  {
    key: "nasdaq_washout",
    label: "隔夜纳指 / AI 恐慌洗盘度",
    weight: 0.20,
    source: "QQQ+^VXN (<T) / 3086.HK",
    desc: "美股隔夜 QQQ 回撤与 VXN 脉冲（若美股库表停更 >14 天则自动无缝切换至港股 3086.HK 纳指 ETF）。",
  },
  {
    key: "vol_conviction",
    label: "波动率洗盘活跃度 (15D Vol Z)",
    weight: 0.15,
    source: "0100.HK",
    desc: "15 日已实现日收益波动率 Z 分数；高换手剧烈震荡后的企稳胜率显著优于缩量阴跌。",
  },
  {
    key: "rsi_extremity",
    label: "RSI(14) 极值偏离度 (U 型弹性)",
    weight: 0.20,
    source: "0100.HK",
    desc: "|RSI_14 - 50| 的因果 Z 分数（标准 50 中轴，零事后调参）；捕捉极端超卖反抽与强势突破两端弹性。",
  },
];

function dayDiff(laterIso, earlierIso) {
  const a = Date.parse(`${laterIso}T00:00:00Z`);
  const b = Date.parse(`${earlierIso}T00:00:00Z`);
  return Math.round((a - b) / 86400000);
}

function hkTodayStr(now = new Date()) {
  const parts = new Intl.DateTimeFormat("en-CA", {
    timeZone: "Asia/Hong_Kong",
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

function causalZ(arr, window = 60, minPeriods = 18) {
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

function lockupState(dayIso) {
  let active = false;
  let nearestDays = null;
  let nearestEv = null;
  for (const ev of LOCKUP_EVENTS) {
    const daysTo = dayDiff(ev.date, dayIso);
    if (daysTo >= -ev.window_post_days && daysTo <= ev.window_pre_days) active = true;
    if (daysTo >= -ev.window_post_days && (nearestDays === null || daysTo < nearestDays)) {
      nearestDays = daysTo;
      nearestEv = {
        date: ev.date,
        label: ev.label,
        days_to: daysTo,
        in_window: daysTo >= -ev.window_post_days && daysTo <= ev.window_pre_days,
      };
    }
  }
  return { active, nearestDays, nearestEv };
}

function buildHorizonCone(closes, highs, lows, horizon, compositeLast, lockupActiveLast, rnd) {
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
    const park20 = Math.sqrt(pSum / 20) * Math.sqrt(horizon) * 1.20;
    const rms20 = rhF.length >= 10 ? Math.sqrt(mean(rhF.map((x) => x * x))) : park20;
    scaleH[i] = Math.max(0.55 * rms20 + 0.45 * park20, 0.03 * Math.sqrt(horizon));
  }

  const zReal = new Float64Array(n).fill(NaN);
  for (let i = 0; i < n - horizon; i += 1) {
    if (Number.isFinite(scaleH[i]) && scaleH[i] > 0) {
      zReal[i] = (logC[i + horizon] - logC[i]) / scaleH[i];
    }
  }

  const quantilesAt = (idx) => {
    const hiK = idx - horizon;
    if (hiK < startIdx + 12) return null;
    const pastF = [];
    for (let k = startIdx; k <= hiK; k += 1) {
      if (Number.isFinite(zReal[k])) pastF.push(zReal[k]);
    }
    if (pastF.length < 12) return null;
    pastF.sort((a, b) => a - b);
    const mEff = Math.max(pastF.length / horizon, 6.0);
    const pad50 = Math.min(0.13, 0.90 / mEff);
    const pad80 = Math.min(0.08, 0.70 / mEff);
    return [
      npQuantile(pastF, Math.max(0.01, 0.10 - pad80)),
      npQuantile(pastF, Math.max(0.04, 0.25 - pad50)),
      npQuantile(pastF, 0.50),
      npQuantile(pastF, Math.min(0.96, 0.75 + pad50)),
      npQuantile(pastF, Math.min(0.99, 0.90 + pad80)),
    ];
  };

  let in50 = 0;
  let in80 = 0;
  let evalN = 0;
  for (let i = startIdx + 15 + horizon; i < n - horizon; i += 1) {
    const q = quantilesAt(i);
    const zi = zReal[i];
    if (!q || !Number.isFinite(zi)) continue;
    evalN += 1;
    if (zi >= q[1] && zi <= q[3]) in50 += 1;
    if (zi >= q[0] && zi <= q[4]) in80 += 1;
  }

  const lastIdx = n - 1;
  const spot = closes[lastIdx];
  const curScale = Number.isFinite(scaleH[lastIdx]) ? scaleH[lastIdx] : 0.08 * Math.sqrt(horizon);
  const qLive = quantilesAt(lastIdx) || [-1.2816, -0.6745, 0.0, 0.6745, 1.2816];
  const compClamped = compositeLast !== null && Number.isFinite(compositeLast)
    ? Math.max(-1.5, Math.min(1.5, compositeLast))
    : 0.0;
  const regimeShift = 0.10 * compClamped * curScale - (lockupActiveLast ? 0.06 * curScale : 0.0);

  const labels = ["p10", "p25", "p50", "p75", "p90"];
  const bandsHkd = {};
  const bandsPct = {};
  for (let j = 0; j < labels.length; j += 1) {
    const px = spot * Math.exp(qLive[j] * curScale + regimeShift);
    bandsHkd[labels[j]] = rnd(px, 2);
    bandsPct[labels[j]] = rnd((px / spot - 1.0) * 100.0, 2);
  }

  return {
    horizon_days: horizon,
    scale_pct: rnd(curScale * 100.0, 2),
    regime_shift_pct: rnd(regimeShift * 100.0, 2),
    hkd: bandsHkd,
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

export function computeMinimaxFromRows(rowsBySymbol, { rnd, referenceDate = null, refreshMeta = null } = {}) {
  const round = rnd || ((v, d) => (Number.isFinite(v) ? Number(v.toFixed(d)) : null));
  const mmAll = rowsBySymbol.get(TARGET_SYMBOL) || [];
  const bars = closedBars(mmAll);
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
  const fetchedAt = mmAll[mmAll.length - 1]?.fetched_at || null;

  let intraday = null;
  if (mmAll.length) {
    const tail = mmAll[mmAll.length - 1];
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

  const { values: zpC, lastGap: zpGap } = alignClosedSeries(dates, rowsBySymbol.get("2513.HK"), false);
  const { values: hstC, lastGap: hstGap } = alignClosedSeries(dates, rowsBySymbol.get("3033.HK"), false);
  const { values: hsiC, lastGap: hsiGap } = alignClosedSeries(dates, rowsBySymbol.get("^HSI"), false);
  const { values: hkNdqC, lastGap: hkNdqGap } = alignClosedSeries(dates, rowsBySymbol.get("3086.HK"), false);

  const { values: qqqC, lastGap: qqqGap } = alignClosedSeries(dates, rowsBySymbol.get("QQQ"), true);
  const { values: vxnC, lastGap: vxnGap } = alignClosedSeries(dates, rowsBySymbol.get("^VXN"), true);
  const { values: tnxC, lastGap: tnxGap } = alignClosedSeries(dates, rowsBySymbol.get("^TNX"), true);

  const logC = Float64Array.from(closes, (x) => Math.log(x));
  const ret1 = new Float64Array(n);
  for (let i = 1; i < n; i += 1) ret1[i] = logC[i] - logC[i - 1];

  const r5Mm = logRet(closes, 5);
  const r10Mm = logRet(closes, 10);
  const r20Mm = logRet(closes, 20);
  const r5Zp = logRet(zpC, 5);
  const r10Hst = logRet(hstC, 10);
  const r5Hsi = logRet(hsiC, 5);
  const r5HkNdq = logRet(hkNdqC, 5);
  const r5Qqq = logRet(qqqC, 5);
  const vxnD5 = diffK(vxnC, 5);
  const tnxD5 = diffK(tnxC, 5);

  const vol15 = new Float64Array(n).fill(NaN);
  const rsi14 = new Float64Array(n).fill(NaN);
  const parkUnit = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    parkUnit[i] = (Math.log(Math.max(highs[i], lows[i]) / Math.max(lows[i], 1e-9)) ** 2) / (4 * Math.log(2));
  }
  const ewmaVar = new Float64Array(n);
  ewmaVar[0] = Math.max(parkUnit[0], 0.05 ** 2);
  for (let i = 1; i < n; i += 1) {
    ewmaVar[i] = 0.90 * ewmaVar[i - 1] + 0.10 * (0.5 * (ret1[i] ** 2) + 0.5 * parkUnit[i]);
  }
  const sigma1d = Float64Array.from(ewmaVar, (v) => Math.sqrt(v));

  for (let i = 14; i < n; i += 1) {
    const slice = [];
    for (let j = Math.max(1, i - 14); j <= i; j += 1) slice.push(ret1[j]);
    vol15[i] = stdPop(slice);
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

  const logVol = Float64Array.from(volumes, (v) => Math.log1p(Math.max(v, 0)));
  const volZ20 = causalZ(logVol, 20, 15);

  const negR10Hst = Float64Array.from(r10Hst, (v) => -v);
  const peerDiff = new Float64Array(n).fill(NaN);
  for (let i = 0; i < n; i += 1) {
    if (Number.isFinite(r5Mm[i]) && Number.isFinite(r5Zp[i])) peerDiff[i] = r5Mm[i] - r5Zp[i];
  }
  const f1Hstech = causalZ(negR10Hst);
  const f2Peer = causalZ(peerDiff);

  const zQqqWash = causalZ(Float64Array.from(r5Qqq, (v) => -v));
  const zVxnJump = causalZ(vxnD5);
  const zHkNdqWash = causalZ(Float64Array.from(r5HkNdq, (v) => -v));
  const f3Nasdaq = new Float64Array(n).fill(NaN);
  let nasdaqSourceLast = "none";
  for (let i = 0; i < n; i += 1) {
    if (Number.isFinite(zQqqWash[i]) && Number.isFinite(zVxnJump[i])) {
      f3Nasdaq[i] = 0.5 * zQqqWash[i] + 0.5 * zVxnJump[i];
      if (i === n - 1) nasdaqSourceLast = "QQQ + ^VXN (隔夜美股)";
    } else if (Number.isFinite(zQqqWash[i])) {
      f3Nasdaq[i] = zQqqWash[i];
      if (i === n - 1) nasdaqSourceLast = "QQQ (隔夜美股)";
    } else if (Number.isFinite(zHkNdqWash[i])) {
      f3Nasdaq[i] = zHkNdqWash[i];
      if (i === n - 1) nasdaqSourceLast = "3086.HK (港股纳指 ETF 备份)";
    }
  }

  const f4Vol = causalZ(vol15);
  const f5RsiExt = causalZ(Float64Array.from(rsi14, (v) => (Number.isFinite(v) ? Math.abs(v - 50.0) : NaN)));
  const tnxZ = causalZ(tnxD5);

  const scale5Arr = new Float64Array(n).fill(NaN);
  for (let i = 25; i < n; i += 1) {
    let pSum = 0;
    const r5f = [];
    for (let j = i - 19; j <= i; j += 1) {
      pSum += parkUnit[j];
      if (Number.isFinite(r5Mm[j])) r5f.push(r5Mm[j]);
    }
    const park20 = Math.sqrt(pSum / 20) * Math.sqrt(5.0) * 1.20;
    const rms5 = r5f.length >= 10 ? Math.sqrt(mean(r5f.map((x) => x * x))) : park20;
    scale5Arr[i] = Math.max(0.55 * rms5 + 0.45 * park20, 0.08);
  }
  const overheatStretch = new Float64Array(n).fill(NaN);
  for (let i = 0; i < n; i += 1) {
    if (Number.isFinite(r10Mm[i]) && Number.isFinite(scale5Arr[i])) {
      overheatStretch[i] = r10Mm[i] / Math.max(scale5Arr[i], 0.08);
    }
  }

  const ret5Fwd = new Float64Array(n).fill(NaN);
  const outcome5 = new Int32Array(n).fill(-1);
  const peak5Hit3 = new Int32Array(n);
  for (let i = 0; i < n - 5; i += 1) {
    ret5Fwd[i] = Math.log(closes[i + 5] / closes[i]);
    outcome5[i] = closes[i + 5] > closes[i] ? 1 : 0;
    let mx = -Infinity;
    for (let k = i + 1; k <= i + 5; k += 1) if (highs[k] > mx) mx = highs[k];
    if (mx >= closes[i] * 1.03) peak5Hit3[i] = 1;
  }

  const lockupFlags = new Uint8Array(n);
  const overheatFlags = new Uint8Array(n);
  const macroVetoFlags = new Uint8Array(n);
  for (let i = 0; i < n; i += 1) {
    const { active: lkActive } = lockupState(dates[i]);
    lockupFlags[i] = lkActive ? 1 : 0;
    const ov = (Number.isFinite(overheatStretch[i]) && overheatStretch[i] > 1.60)
      || (Number.isFinite(rsi14[i]) && rsi14[i] > 78.0);
    overheatFlags[i] = ov ? 1 : 0;
    const mv = (Number.isFinite(tnxZ[i]) && tnxZ[i] > 1.50)
      || (Number.isFinite(r5Hsi[i]) && r5Hsi[i] < -0.065 && Number.isFinite(rsi14[i]) && rsi14[i] > 45.0);
    macroVetoFlags[i] = mv ? 1 : 0;
  }

  const fCols = [f1Hstech, f2Peer, f3Nasdaq, f4Vol, f5RsiExt];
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
    if (!Number.isFinite(hstC[i]) || !(cnt === priorWeights.length || (warmedUp && cnt >= MIN_ACTIVE_FACTORS))) {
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
          yj.push(Math.max(-0.35, Math.min(0.35, ret5Fwd[k])));
        }
      }
      if (xj.length >= 15) {
        const sx = stdPop(xj);
        const sy = stdPop(yj);
        let ic = 0.0;
        if (sx > 1e-9 && sy > 1e-9) {
          const mx = mean(xj);
          const my = mean(yj);
          let cov = 0.0;
          for (let m = 0; m < xj.length; m += 1) cov += (xj[m] - mx) * (yj[m] - my);
          ic = (cov / xj.length) / (sx * sy);
        }
        const icClamped = Math.max(-0.35, Math.min(0.45, ic));
        wRaw[j] = (PRIOR_WEIGHT_PSEUDOCOUNT * priorWeights[j] + xj.length * icClamped)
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
      let b0 = 0.0;
      let b1 = 0.65;
      if (ck.length >= 15) {
        let sumY = 0.0;
        for (const y of yk) sumY += y;
        const pBase = (12.0 * 0.50 + sumY) / (12.0 + yk.length);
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
        const b1Emp = Math.max(-1.5, Math.min(2.0, (covCy / Math.max(varC, 0.05)) / Math.max(pBase * (1.0 - pBase), 0.15)));
        b1 = (25.0 * 0.65 + yk.length * b1Emp) / (25.0 + yk.length);
      }
      let rawP = 1.0 / (1.0 + Math.exp(-(b0 + b1 * composite[i])));
      if (lockupFlags[i]) rawP *= 0.84;
      if (overheatFlags[i]) rawP *= 0.88;
      if (cnt < priorWeights.length) rawP = 0.5 + (rawP - 0.5) * 0.88;
      probSeries[i] = Math.max(0.08, Math.min(0.92, rawP));
    }
  }

  let refDay = referenceDate;
  if (!refDay) {
    const todayHk = hkTodayStr();
    const capIso = addDaysIso(dates[n - 1], MAX_STALENESS_DAYS);
    const clampedToday = todayHk < capIso ? todayHk : capIso;
    refDay = dates[n - 1] > clampedToday ? dates[n - 1] : clampedToday;
  }
  const targetStalenessDays = dayDiff(refDay, dates[n - 1]);

  const buyFlags = new Int32Array(n);
  const sellFlags = new Int32Array(n);

  for (let i = 0; i < n; i += 1) {
    const lkActive = Boolean(lockupFlags[i]);
    const ov = Boolean(overheatFlags[i]);
    const mv = Boolean(macroVetoFlags[i]);
    const cVal = composite[i];
    if (i >= WARMUP_SESSIONS && Number.isFinite(cVal) && Number.isFinite(hstC[i])) {
      if (cVal >= BUY_THRESHOLD && !lkActive && !ov && !mv) {
        buyFlags[i] = 1;
      } else if (
        (lkActive && Number.isFinite(r10Mm[i]) && r10Mm[i] > 0.12)
        || (Number.isFinite(overheatStretch[i]) && overheatStretch[i] > 1.50 && Number.isFinite(rsi14[i]) && rsi14[i] > 72.0)
        || (cVal <= SELL_COMPOSITE_FLOOR && Number.isFinite(r10Hst[i]) && r10Hst[i] > 0.02)
      ) {
        sellFlags[i] = 1;
      }
    }
  }

  const lastI = n - 1;
  const blindReasons = [];
  if (targetStalenessDays > MAX_STALENESS_DAYS) {
    blindReasons.push(`0100.HK 日线停更 ${targetStalenessDays} 天 (> ${MAX_STALENESS_DAYS} 天上限)`);
  }
  if (activeCounts[lastI] < MIN_ACTIVE_FACTORS) {
    blindReasons.push(`有效子因子不足 (${activeCounts[lastI]}/5 < ${MIN_ACTIVE_FACTORS})`);
  }
  if (hstGap === null || hstGap > MAX_STALENESS_DAYS || !Number.isFinite(hstC[lastI])) {
    blindReasons.push("核心港股基准 3033.HK 缺失或超期");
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
  const buyPeak3Rate = buyEvalIdx.length ? mean(buyEvalIdx.map((i) => peak5Hit3[i])) : null;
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
    d1: buildHorizonCone(closes, highs, lows, 1, compLast, Boolean(lockupFlags[lastI]), round),
    d5: buildHorizonCone(closes, highs, lows, 5, compLast, Boolean(lockupFlags[lastI]), round),
    d15: buildHorizonCone(closes, highs, lows, 15, compLast, Boolean(lockupFlags[lastI]), round),
  };

  const annVol = sigma1d[lastI] * Math.sqrt(252.0);
  const volTargetCap = Math.min(SINGLE_STOCK_MAX_WEIGHT, TARGET_PORTFOLIO_VOL / Math.max(annVol, 0.25));
  const wins = buyRetsPct.filter((r) => r > 0);
  const losses = buyRetsPct.filter((r) => r <= 0).map((r) => Math.abs(r));
  const winLossB = wins.length && losses.length ? mean(wins) / Math.max(mean(losses), 1.0) : 1.25;
  const pKelly = probUp5d !== null ? probUp5d : 0.0;
  const fullKelly = Math.max(0.0, pKelly - (1.0 - pKelly) / Math.max(winLossB, 0.2));
  const quarterKelly = 0.25 * fullKelly;

  const { nearestEv: nextLockup } = lockupState(dates[lastI]);
  let verdictCode;
  let verdictLabel;
  let recWeight = 0.0;
  if (blindLive) {
    verdictCode = "BLIND_HOLD_OFF";
    verdictLabel = "数据盲区闭锁 · 暂停开仓";
  } else if (buyFlags[lastI] === 1) {
    verdictCode = "TACTICAL_BUY";
    verdictLabel = "战术低吸 / 相对强势共振（严格限仓）";
    recWeight = Math.min(volTargetCap, Math.max(0.04, quarterKelly));
  } else if (sellFlags[lastI] === 1) {
    verdictCode = "OVERHEAT_OR_LOCKUP_TRIM";
    verdictLabel = "短线过热 / 解禁窗口压制 · 逢高减仓 / 勿追高";
  } else {
    verdictCode = "NEUTRAL_WAIT";
    verdictLabel = "中性观望 · 等待板块洗盘或极值赔率";
    if (pKelly > 0.52 && !lockupFlags[lastI]) {
      recWeight = Math.min(volTargetCap * 0.35, quarterKelly * 0.5);
    }
  }
  if (degradedFactors.length && recWeight > 0) recWeight = Math.min(recWeight, 0.08);

  const spot = closes[lastI];
  let ath = -Infinity;
  let atl = Infinity;
  for (let i = 0; i < n; i += 1) {
    if (highs[i] > ath) ath = highs[i];
    if (lows[i] < atl) atl = lows[i];
  }
  let high20 = -Infinity;
  let low20 = Infinity;
  for (let i = Math.max(0, n - 20); i < n; i += 1) {
    if (highs[i] > high20) high20 = highs[i];
    if (lows[i] < low20) low20 = lows[i];
  }

  const signalEvents = [];
  for (let i = WARMUP_SESSIONS; i < n; i += 1) {
    if (buyFlags[i] === 1 || sellFlags[i] === 1) {
      const kind = buyFlags[i] === 1 ? "BUY" : "TRIM";
      const c5 = i + 5 < n ? closes[i + 5] : null;
      const r5Real = c5 !== null ? round((c5 / closes[i] - 1.0) * 100.0, 2) : null;
      const hit = c5 !== null ? (kind === "BUY" ? c5 > closes[i] : c5 < closes[i]) : null;
      const reasons = [];
      if (kind === "BUY") {
        if (Number.isFinite(f1Hstech[i]) && f1Hstech[i] >= 0.5) reasons.push("恒科超跌洗盘");
        if (Number.isFinite(f2Peer[i]) && f2Peer[i] >= 0.4) reasons.push("强于智谱 2513.HK");
        if (Number.isFinite(f3Nasdaq[i]) && f3Nasdaq[i] >= 0.4) reasons.push("隔夜纳指恐慌出清");
        if (Number.isFinite(rsi14[i]) && rsi14[i] <= 34) reasons.push(`RSI 超卖(${Math.round(rsi14[i])})`);
        else if (Number.isFinite(rsi14[i]) && rsi14[i] >= 62) reasons.push(`放量突破(RSI ${Math.round(rsi14[i])})`);
      } else {
        if (lockupFlags[i]) reasons.push("解禁窗口压制");
        if (overheatFlags[i]) reasons.push(Number.isFinite(rsi14[i]) ? `短线过热(RSI ${Math.round(rsi14[i])})` : "10D 涨幅过热");
        if (Number.isFinite(composite[i]) && composite[i] <= SELL_COMPOSITE_FLOOR) reasons.push("板块高位+相对同业掉队");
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
      source: spec.key === "nasdaq_washout" ? nasdaqSourceLast : spec.source,
      z: ok ? round(val, 3) : null,
      contribution: ok ? round(val * effW, 3) : null,
      active: ok,
      desc: spec.desc,
    };
  });

  const rList = (arr, d = 2) => Array.from(arr, (x) => (Number.isFinite(x) ? round(x, d) : null));
  const zpBase = Number.isFinite(zpC[0]) && zpC[0] > 0 ? zpC[0] : 1.0;
  const hstBase = Number.isFinite(hstC[0]) && hstC[0] > 0 ? hstC[0] : 1.0;

  return {
    ok: true,
    symbol: TARGET_SYMBOL,
    hkex_code: "00100",
    name: "MINIMAX-W · MiniMax Group Inc.（稀宇科技）",
    currency: "HKD",
    timezone: "Asia/Hong_Kong",
    ipo_date: IPO_DATE,
    ipo_offer_price: IPO_OFFER_PRICE_HKD,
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
      chg_5d_pct: Number.isFinite(r5Mm[lastI]) ? round((Math.exp(r5Mm[lastI]) - 1.0) * 100.0, 2) : null,
      chg_10d_pct: Number.isFinite(r10Mm[lastI]) ? round((Math.exp(r10Mm[lastI]) - 1.0) * 100.0, 2) : null,
      chg_20d_pct: Number.isFinite(r20Mm[lastI]) ? round((Math.exp(r20Mm[lastI]) - 1.0) * 100.0, 2) : null,
      vs_ipo_offer_pct: round((spot / IPO_OFFER_PRICE_HKD - 1.0) * 100.0, 2),
      ath_hkd: round(ath, 2),
      atl_hkd: round(atl, 2),
      dd_from_ath_pct: round((spot / ath - 1.0) * 100.0, 2),
      high_20d: round(high20, 2),
      low_20d: round(low20, 2),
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
    governance: {
      max_staleness_days: MAX_STALENESS_DAYS,
      min_active_factors: MIN_ACTIVE_FACTORS,
      active_factor_count: activeCounts[lastI],
      total_factor_count: FACTOR_SPECS.length,
      degraded_factors: degradedFactors,
      blind: blindLive,
      blind_reasons: blindReasons,
      feed_gaps_days: {
        "0100.HK": targetStalenessDays,
        "2513.HK": zpGap,
        "3033.HK": hstGap,
        "^HSI": hsiGap,
        "3086.HK": hkNdqGap,
        QQQ: qqqGap,
        "^VXN": vxnGap,
        "^TNX": tnxGap,
      },
    },
    gates: {
      lockup_veto: Boolean(lockupFlags[lastI]),
      overheat_veto: Boolean(overheatFlags[lastI]),
      macro_veto: Boolean(macroVetoFlags[lastI]),
      overheat_stretch_ratio: Number.isFinite(overheatStretch[lastI]) ? round(overheatStretch[lastI], 2) : null,
      next_lockup: nextLockup,
    },
    risk_wall: {
      target_portfolio_vol_pct: round(TARGET_PORTFOLIO_VOL * 100.0, 1),
      single_stock_hard_cap_pct: round(SINGLE_STOCK_MAX_WEIGHT * 100.0, 1),
      vol_budget_cap_pct: round(volTargetCap * 100.0, 1),
      quarter_kelly_pct: round(quarterKelly * 100.0, 1),
      recommended_max_position_pct: round(recWeight * 100.0, 1),
      stop_loss_5d_p25_hkd: cones.d5.hkd.p25,
      extreme_tail_5d_p10_hkd: cones.d5.hkd.p10,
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
      buy_peak_plus3pct_hit_rate: buyPeak3Rate !== null ? round(buyPeak3Rate * 100.0, 1) : null,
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
      lockup_veto: Array.from(lockupFlags),
      peer_zai_norm: rList(Float64Array.from(zpC, (v) => (v / zpBase) * closes[0]), 2),
      hstech_norm: rList(Float64Array.from(hstC, (v) => (v / hstBase) * closes[0]), 2),
    },
  };
}
