/**
 * Cross-asset & A-share signal recomputation for Cloudflare Worker.
 *
 * Mirrors Python's `forecast_log/cross.py`, `forecast_log/china.py`,
 * `forecast_log/stats.py`, and `forecast_log/artifacts_db.py::save_cross_market`
 * so `/api/refresh` on the edge can generate new trading-day `signals` rows
 * directly from `bars`, `_meta/events.json`, and `news` without waiting for a
 * local `make refresh && make supabase-sync`.
 */

const HORIZON = 5;
const QUANTILE = 0.9;
const SELL_QUANTILE = 0.1;
const MIN_HISTORY = 252;
const EXPANDING_Z_MIN_ROWS = 30;
const CPI_WINDOW = 3;
const NFP_LOW = 3;
const NFP_HIGH = 7;
const TNX_SURGE_5D_BP = 0.15;
const OIL_SURGE_20D_RET = 0.12;
const SKEW_TAIL_THRESHOLD = 145.0;
const SHORT_RESONANCE_Z20 = 1.0;
const SHORT_SQUEEZE_Z20 = 1.5;
const SPY_GAP_VETO_RET = 0.015;
const QQQ_GAP_VETO_RET = 0.02;
const STRETCH_S5_VETO = 1.25;
const STRETCH_WEAK_VOL_Z20 = 0.8;
const SSEC_GAP_VETO_RET = 0.01;
const SSEC_VOL_CONFIRM_Z20 = 1.0;
const SSEC_VOL_SURGE_Z20 = 1.5;
const SSEC_OVERSOLD_EXEMPT_S5 = -1.25;
const SSEC_DEEP_OVERSOLD_S5 = -1.75;
const HUIJIN_MIN_ACTIVE_ETFS = 3;
const HUIJIN_SHARE_Z20_THRESHOLD = 1.5;

export const NATIONAL_TEAM_ETFS = [
  ["510300.SS", "沪300"],
  ["510050.SS", "上证50"],
  ["510500.SS", "中证500"],
  ["159919.SZ", "深300"],
];

const FACTORS = [
  ["^TNX", "diff20", -1.0],
  ["^TNX", "diff5", -1.0],
  ["DX-Y.NYB", "ret20", -1.0],
  ["HYG/TLT", "ret20", 1.0],
  ["^VIX", "offset", 1.0],
];

const DEFAULT_US_CONTEXTS = [
  "composite",
  "cal_cpi",
  "cal_nfp",
  "tnx_surge_veto",
  "oil_surge_veto",
  "skew_tail_veto",
  "short_vol_resonance",
];

const DEFAULT_SSEC_CONTEXTS = [
  "composite",
  "cal_cpi",
  "cal_nfp",
  "huijin_etf_buy",
  "ssec_vol_confirm",
  "ssec_oversold_exempt",
  "ssec_gap_veto",
  "short_vol_resonance",
  "cny_deprec_confirm",
];

const SIGNAL_WRITE_COLS = [
  "market",
  "date",
  "entry",
  "entry_at",
  "base_close",
  "close3",
  "close5",
  "hit3",
  "flag",
  "flag_price_only",
  "sell_flag",
  "sell_threshold",
  "news_veto",
  "score",
  "threshold",
  "outcome",
  "target",
  "peak",
  "peak_at",
  "us_date",
  "factors_packed",
  "fetched_at",
];

const COMPARE_COLS = [
  "entry",
  "entry_at",
  "base_close",
  "close3",
  "close5",
  "hit3",
  "flag",
  "flag_price_only",
  "sell_flag",
  "sell_threshold",
  "news_veto",
  "score",
  "threshold",
  "outcome",
  "target",
  "peak",
  "peak_at",
  "us_date",
  "factors_packed",
];

export function lowerBound(arr, target) {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export function upperBound(arr, target) {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] <= target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function insertSorted(arr, val) {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] < val) lo = mid + 1;
    else hi = mid;
  }
  arr.splice(lo, 0, val);
}

function removeSorted(arr, val) {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] < val) lo = mid + 1;
    else hi = mid;
  }
  if (lo < arr.length && arr[lo] === val) arr.splice(lo, 1);
}

function quantileSorted(sorted, q) {
  const n = sorted.length;
  const pos = (n - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);
}

export function unpackSlot(packed, slot) {
  const num = Number(packed || 0);
  if (slot < 8) return Math.floor(num / 2 ** (4 * slot)) % 16;
  return Math.floor(num / 2 ** (32 + 2 * (slot - 8))) % 4;
}

export function packFactors(orderedKeys, valuesByKey) {
  let packed = 0;
  for (let slot = 0; slot < orderedKeys.length; slot += 1) {
    const raw = Math.trunc(Number(valuesByKey[orderedKeys[slot]] || 0));
    if (raw <= 0) continue;
    if (slot < 8) {
      packed += Math.min(15, raw) * 2 ** (4 * slot);
    } else {
      packed += Math.min(3, raw) * 2 ** (32 + 2 * (slot - 8));
    }
  }
  return packed;
}

const MAX_STALENESS_DAYS = 14;
const MIN_ACTIVE_COMPOSITE_FACTORS = 4;

function alignSeries(dates, bars, maxStalenessDays = MAX_STALENESS_DAYS) {
  const n = dates.length;
  const out = new Float64Array(n);
  out.fill(NaN);
  const src = (bars || []).filter((b) => b.is_closed === undefined || Number(b.is_closed) !== 0);
  if (!src.length) return out;
  let ptr = 0;
  let last = NaN;
  let lastEpoch = -1e9;
  for (let i = 0; i < n; i += 1) {
    const day = dates[i];
    // 严格开盘前口径：只取 bar.date < day 的已收盘前值，绝不回退未收盘 bar，且超 14 自然日未更新即置 NaN
    while (ptr < src.length && src[ptr].date < day) {
      last = Number(src[ptr].close);
      lastEpoch = isoToEpochDay(src[ptr].date);
      ptr += 1;
    }
    if (
      Number.isFinite(last) &&
      (maxStalenessDays === null || isoToEpochDay(day) - lastEpoch <= maxStalenessDays)
    ) {
      out[i] = last;
    }
  }
  return out;
}

function factorPrices(factorBars, symbol, dates) {
  if (symbol.includes("/")) {
    const [left, right] = symbol.split("/");
    const a = alignSeries(dates, factorBars.get(left) || []);
    const b = alignSeries(dates, factorBars.get(right) || []);
    const out = new Float64Array(dates.length);
    for (let i = 0; i < dates.length; i += 1) out[i] = a[i] / b[i];
    return out;
  }
  return alignSeries(dates, factorBars.get(symbol) || []);
}

function factorLeg(values, how) {
  const n = values.length;
  const out = new Float64Array(n);
  out.fill(NaN);
  if (how === "ret20") {
    for (let i = 20; i < n; i += 1) {
      out[i] = Math.log(values[i]) - Math.log(values[i - 20]);
    }
  } else if (how === "diff20") {
    for (let i = 20; i < n; i += 1) {
      out[i] = values[i] - values[i - 20];
    }
  } else if (how === "diff5") {
    for (let i = 5; i < n; i += 1) {
      out[i] = values[i] - values[i - 5];
    }
  } else if (how === "offset") {
    if (n <= 252) return out;
    // Matches Python: for i in range(252, n): window = values[i - 251 : i + 1] (252 elems)
    const sortedWin = [];
    let nanCount = 0;
    for (let k = 1; k <= 252; k += 1) {
      const v = values[k];
      if (Number.isFinite(v)) insertSorted(sortedWin, v);
      else nanCount += 1;
    }
    if (nanCount === 0) {
      const med = (sortedWin[125] + sortedWin[126]) * 0.5;
      out[252] = Math.log(values[252] / med);
    }
    for (let i = 253; i < n; i += 1) {
      const oldVal = values[i - 252];
      if (Number.isFinite(oldVal)) removeSorted(sortedWin, oldVal);
      else nanCount -= 1;
      const newVal = values[i];
      if (Number.isFinite(newVal)) insertSorted(sortedWin, newVal);
      else nanCount += 1;
      if (nanCount === 0) {
        const med = (sortedWin[125] + sortedWin[126]) * 0.5;
        out[i] = Math.log(newVal / med);
      }
    }
  } else {
    throw new Error(`unknown leg method: ${how}`);
  }
  return out;
}

/** O(N) Welford expanding z-score matching numpy population std (ddof=0). */
function expandingZ(values) {
  const n = values.length;
  const out = new Float64Array(n);
  out.fill(NaN);
  let count = 0;
  let mean = 0;
  let m2 = 0;
  for (let i = 0; i < n; i += 1) {
    const v = values[i];
    if (!Number.isFinite(v)) continue;
    count += 1;
    const delta = v - mean;
    mean += delta / count;
    const delta2 = v - mean;
    m2 += delta * delta2;
    if (count < EXPANDING_Z_MIN_ROWS) continue;
    const spread = Math.sqrt(m2 / count);
    if (spread <= 0) continue;
    out[i] = (v - mean) / spread;
  }
  return out;
}

export function computeComposite(dates, factorBars, minActive = null) {
  const n = dates.length;
  const parts = FACTORS.map(([symbol, how, sign]) => {
    const raw = factorLeg(factorPrices(factorBars, symbol, dates), how);
    const z = expandingZ(raw);
    if (sign !== 1.0) {
      for (let i = 0; i < n; i += 1) z[i] *= sign;
    }
    return z;
  });
  const out = new Float64Array(n);
  out.fill(NaN);
  const k = parts.length;
  const effMin = Math.max(
    1,
    Math.min(k, minActive === null ? (k >= 5 ? MIN_ACTIVE_COMPOSITE_FACTORS : k) : minActive),
  );
  let warmedUp = false;
  for (let i = 0; i < n; i += 1) {
    let sum = 0;
    let validCnt = 0;
    for (let j = 0; j < k; j += 1) {
      const v = parts[j][i];
      if (Number.isFinite(v)) {
        sum += v;
        validCnt += 1;
      }
    }
    if (validCnt === k) {
      warmedUp = true;
      out[i] = sum / k;
    } else if (warmedUp && validCnt >= effMin) {
      out[i] = sum / validCnt;
    }
  }
  return out;
}

function isoToEpochDay(iso) {
  return Math.floor(Date.parse(`${iso}T00:00:00Z`) / 86400000);
}

function addDaysIso(iso, deltaDays) {
  return new Date(Date.parse(`${iso}T00:00:00Z`) + deltaDays * 86400000).toISOString().slice(0, 10);
}

function nextWeekdayIso(iso) {
  let ms = Date.parse(`${iso}T00:00:00Z`) + 86400000;
  while (true) {
    const wd = new Date(ms).getUTCDay();
    if (wd !== 0 && wd !== 6) return new Date(ms).toISOString().slice(0, 10);
    ms += 86400000;
  }
}

function calendarDistances(calendar, dates) {
  if (!calendar || typeof calendar !== "object") return null;
  const dayEpochs = dates.map(isoToEpochDay);
  const out = {};
  for (const key of ["fomc", "cpi", "nfp"]) {
    const list = Array.isArray(calendar[key]) ? [...calendar[key]].sort() : [];
    const evEpochs = list.map(isoToEpochDay);
    const dists = new Float64Array(dates.length);
    let ptr = 0;
    for (let i = 0; i < dates.length; i += 1) {
      const d = dayEpochs[i];
      while (ptr < evEpochs.length && evEpochs[ptr] < d) ptr += 1;
      dists[i] = ptr < evEpochs.length ? evEpochs[ptr] - d : NaN;
    }
    out[key] = dists;
  }
  return out;
}

function buildRecentNewsLabelMap(newsIndicators) {
  const map = new Map();
  const list = Array.isArray(newsIndicators?.recent_days) ? newsIndicators.recent_days : [];
  for (const item of list) {
    if (!item || !item.as_of) continue;
    map.set(item.as_of, {
      bearish: item.deepseek?.veto ? 1 : 0,
      bullish: item.deepseek?.boost ? 1 : 0,
      qwenVeto: item.qwen?.veto ? 1 : 0,
    });
  }
  return map;
}

export function normSsecVolume(vol) {
  if (vol === null || vol === undefined) return null;
  const v = Number(vol);
  if (!Number.isFinite(v) || v <= 0) return null;
  return v > 50_000_000 ? v / 10000.0 : v;
}

/**
 * Mirrors Python `china.py::national_team_etf_history`.
 * Computes per-ETF 20-day rolling log(turnover_share) Z-scores across
 * 510300.SS, 510050.SS, 510500.SS, and 159919.SZ on closed bars only.
 */
export function computeNationalTeamHistory(ssecBars, factorBarsBySym) {
  const ssecDenom = new Map();
  for (const b of ssecBars || []) {
    if (b.is_closed !== undefined && Number(b.is_closed) === 0) continue;
    const c = Number(b.close);
    const nv = normSsecVolume(b.volume);
    if (Number.isFinite(c) && c > 0 && nv !== null && nv > 0) {
      ssecDenom.set(b.date, c * nv);
    }
  }
  const out = new Map();
  if (!ssecDenom.size) return out;

  const perEtfZ = new Map();
  const perEtfYi = new Map();
  for (const [sym] of NATIONAL_TEAM_ETFS) {
    const bars = factorBarsBySym.get(sym) || [];
    if (!bars.length) continue;
    const pts = [];
    const yiMap = new Map();
    for (const b of bars) {
      if (b.is_closed !== undefined && Number(b.is_closed) === 0) continue;
      const c = Number(b.close);
      const v = Number(b.volume);
      if (!Number.isFinite(c) || c <= 0 || !Number.isFinite(v) || v <= 0) continue;
      const dv = c * v;
      yiMap.set(b.date, dv / 1e8);
      const den = ssecDenom.get(b.date);
      if (den && den > 0) pts.push([b.date, Math.log(dv / den)]);
    }
    perEtfYi.set(sym, yiMap);
    if (pts.length < 20) continue;
    const zMap = new Map();
    for (let idx = 19; idx < pts.length; idx += 1) {
      let sum = 0;
      for (let k = idx - 19; k <= idx; k += 1) sum += pts[k][1];
      const mu = sum / 20;
      let sq = 0;
      for (let k = idx - 19; k <= idx; k += 1) sq += (pts[k][1] - mu) ** 2;
      const std = Math.sqrt(sq / 20);
      if (std > 0) zMap.set(pts[idx][0], (pts[idx][1] - mu) / std);
    }
    perEtfZ.set(sym, zMap);
  }

  const sortedDays = [...ssecDenom.keys()].sort();
  for (const dIso of sortedDays) {
    const zItems = [];
    let totalYi = 0;
    const yiBreakdown = {};
    const zBreakdown = {};
    for (const [sym] of NATIONAL_TEAM_ETFS) {
      const ym = perEtfYi.get(sym);
      if (ym && ym.has(dIso)) {
        const yiVal = ym.get(dIso);
        totalYi += yiVal;
        yiBreakdown[sym] = Math.round(yiVal * 100) / 100;
      }
      const zm = perEtfZ.get(sym);
      if (zm && zm.has(dIso)) {
        const zv = zm.get(dIso);
        zItems.push([sym, zv]);
        zBreakdown[sym] = Math.round(zv * 100) / 100;
      }
    }
    if (!zItems.length && totalYi <= 0) continue;
    let meanZ = null;
    let maxZ = null;
    let topSym = null;
    if (zItems.length) {
      let zSum = 0;
      maxZ = -Infinity;
      for (const [sym, zv] of zItems) {
        zSum += zv;
        if (zv > maxZ) {
          maxZ = zv;
          topSym = sym;
        }
      }
      meanZ = zSum / zItems.length;
    }
    const activeCnt = zItems.length;
    const triggered = Boolean(
      activeCnt >= HUIJIN_MIN_ACTIVE_ETFS && meanZ !== null && meanZ >= HUIJIN_SHARE_Z20_THRESHOLD,
    );
    out.set(dIso, {
      date: dIso,
      active_count: activeCnt,
      mean_z20: meanZ !== null ? Math.round(meanZ * 10000) / 10000 : null,
      max_z20: maxZ !== null ? Math.round(maxZ * 10000) / 10000 : null,
      top_symbol: topSym,
      total_rmb_yi: Math.round(totalYi * 100) / 100,
      etf_yi: yiBreakdown,
      etf_z20: zBreakdown,
      triggered,
    });
  }
  return out;
}

export function computeCnyDeprecFlags(dates, cnyBars, maxStalenessDays = MAX_STALENESS_DAYS) {
  const closed = (cnyBars || []).filter(
    (b) => (b.is_closed === undefined || Number(b.is_closed) !== 0) && Number(b.close) > 0,
  );
  if (closed.length < 21) return new Array(dates.length).fill(0);
  const cDates = closed.map((b) => b.date);
  const cEpochs = cDates.map(isoToEpochDay);
  const cVals = closed.map((b) => Number(b.close));
  const out = new Array(dates.length);
  for (let i = 0; i < dates.length; i += 1) {
    const idx = lowerBound(cDates, dates[i]) - 1;
    out[i] =
      idx >= 20 &&
      cVals[idx - 20] > 0 &&
      (maxStalenessDays === null || isoToEpochDay(dates[i]) - cEpochs[idx] <= maxStalenessDays) &&
      cVals[idx] > cVals[idx - 20]
        ? 1
        : 0;
  }
  return out;
}

export function computeSsecVolZ20Map(ssecBars) {
  const out = new Map();
  const closed = (ssecBars || []).filter(
    (b) => b.is_closed === undefined || Number(b.is_closed) !== 0,
  );
  if (closed.length < 20) return out;
  const bDates = closed.map((b) => b.date);
  const logs = new Float64Array(closed.length);
  for (let i = 0; i < closed.length; i += 1) {
    const nv = normSsecVolume(closed[i].volume);
    logs[i] = nv !== null && nv > 0 ? Math.log(nv) : NaN;
  }
  for (let idx = 19; idx < closed.length; idx += 1) {
    let sum = 0;
    let ok = true;
    for (let k = idx - 19; k <= idx; k += 1) {
      if (!Number.isFinite(logs[k])) { ok = false; break; }
      sum += logs[k];
    }
    if (!ok) continue;
    const mu = sum / 20;
    let sq = 0;
    for (let k = idx - 19; k <= idx; k += 1) sq += (logs[k] - mu) ** 2;
    const std = Math.sqrt(sq / 20);
    if (std > 0) {
      out.set(bDates[idx], Math.round(((logs[idx] - mu) / std) * 10000) / 10000);
    }
  }
  return out;
}

export function computeStretchVolSeries(bars, { normalizeSsec = false } = {}) {
  const closed = (bars || []).filter(
    (b) => (b.is_closed === undefined || Number(b.is_closed) !== 0) && Number(b.close) > 0,
  );
  const m = closed.length;
  const days = closed.map((b) => b.date);
  const closes = new Float64Array(m);
  const logC = new Float64Array(m);
  const logV = new Float64Array(m);
  const s5 = new Float64Array(m).fill(NaN);
  const volZ20 = new Float64Array(m).fill(NaN);
  const sigma1 = new Float64Array(m).fill(NaN);
  if (m < 21) return { days, closes, s5, volZ20, sigma1 };

  for (let i = 0; i < m; i += 1) {
    const c = Number(closed[i].close);
    closes[i] = c;
    logC[i] = Math.log(c);
    const rawV = normalizeSsec ? normSsecVolume(closed[i].volume) : Number(closed[i].volume);
    logV[i] = rawV !== null && Number.isFinite(rawV) && rawV > 0 ? Math.log(rawV) : NaN;
  }

  const sqrt5 = Math.sqrt(5.0);
  for (let idx = 19; idx < m; idx += 1) {
    let vSum = 0;
    let vOk = true;
    for (let k = idx - 19; k <= idx; k += 1) {
      if (!Number.isFinite(logV[k])) { vOk = false; break; }
      vSum += logV[k];
    }
    if (vOk) {
      const vMu = vSum / 20;
      let vSq = 0;
      for (let k = idx - 19; k <= idx; k += 1) vSq += (logV[k] - vMu) ** 2;
      const vStd = Math.sqrt(vSq / 20);
      if (vStd > 0) volZ20[idx] = (logV[idx] - vMu) / vStd;
    }
    if (idx >= 20) {
      let rSum = 0;
      const rets = new Float64Array(20);
      for (let k = 0; k < 20; k += 1) {
        const r = logC[idx - 19 + k] - logC[idx - 20 + k];
        rets[k] = r;
        rSum += r;
      }
      const rMu = rSum / 20;
      let rSq = 0;
      for (let k = 0; k < 20; k += 1) rSq += (rets[k] - rMu) ** 2;
      const sig = Math.sqrt(rSq / 20);
      if (sig > 0 && Number.isFinite(sig)) {
        sigma1[idx] = sig;
        s5[idx] = (logC[idx] - logC[idx - 5]) / (sqrt5 * sig);
      }
    }
  }
  return { days, closes, s5, volZ20, sigma1 };
}

export function computeSsecStretchS5Map(ssecBars, rndFn = null) {
  const out = new Map();
  const { days, s5 } = computeStretchVolSeries(ssecBars, { normalizeSsec: true });
  for (let i = 0; i < days.length; i += 1) {
    if (Number.isFinite(s5[i])) {
      out.set(days[i], rndFn ? rndFn(s5[i], 4) : Math.round(s5[i] * 10000) / 10000);
    }
  }
  return out;
}

export function computeShortZ20Pre(dates, factorBars, spyBars, qqqBars) {
  const needed = [
    ["SH", factorBars.get("SH") || []],
    ["SDS", factorBars.get("SDS") || []],
    ["PSQ", factorBars.get("PSQ") || []],
    ["QID", factorBars.get("QID") || []],
    ["SPY", spyBars || []],
    ["QQQ", qqqBars || []],
  ];
  const dvMaps = {};
  for (const [sym, bars] of needed) {
    const m = new Map();
    for (const b of bars) {
      if (b.is_closed !== undefined && Number(b.is_closed) === 0) continue;
      const c = Number(b.close);
      const v = Number(b.volume);
      if (Number.isFinite(c) && c > 0 && Number.isFinite(v) && v > 0) m.set(b.date, c * v);
    }
    if (!m.size) return new Float64Array(dates.length).fill(NaN);
    dvMaps[sym] = m;
  }
  const commonDays = [];
  for (const d of dvMaps.SPY.keys()) {
    if (dvMaps.QQQ.has(d) && dvMaps.SH.has(d) && dvMaps.SDS.has(d) && dvMaps.PSQ.has(d) && dvMaps.QID.has(d)) {
      commonDays.push(d);
    }
  }
  commonDays.sort();
  const mLen = commonDays.length;
  if (mLen < 20) return new Float64Array(dates.length).fill(NaN);
  const logs = new Float64Array(mLen);
  for (let i = 0; i < mLen; i += 1) {
    const d = commonDays[i];
    const num = dvMaps.SH.get(d) + 2 * dvMaps.SDS.get(d) + dvMaps.PSQ.get(d) + 2 * dvMaps.QID.get(d);
    const den = dvMaps.SPY.get(d) + dvMaps.QQQ.get(d);
    logs[i] = num > 0 && den > 0 ? Math.log(num / den) : NaN;
  }
  const z20 = new Float64Array(mLen).fill(NaN);
  for (let i = 19; i < mLen; i += 1) {
    let sum = 0;
    let ok = true;
    for (let k = i - 19; k <= i; k += 1) {
      if (!Number.isFinite(logs[k])) { ok = false; break; }
      sum += logs[k];
    }
    if (!ok) continue;
    const mu = sum / 20;
    let sq = 0;
    for (let k = i - 19; k <= i; k += 1) sq += (logs[k] - mu) ** 2;
    const std = Math.sqrt(sq / 20);
    if (std > 0) z20[i] = (logs[i] - mu) / std;
  }
  const out = new Float64Array(dates.length).fill(NaN);
  let ptr = 0;
  let last = NaN;
  let lastEpoch = -1e9;
  for (let i = 0; i < dates.length; i += 1) {
    while (ptr < mLen && commonDays[ptr] < dates[i]) {
      last = z20[ptr];
      lastEpoch = isoToEpochDay(commonDays[ptr]);
      ptr += 1;
    }
    if (Number.isFinite(last) && isoToEpochDay(dates[i]) - lastEpoch <= MAX_STALENESS_DAYS) {
      out[i] = last;
    }
  }
  return out;
}

/**
 * Pure computation of NDX, SPY, or QQQ signals (mirrors `cross.py::calls` + `document`).
 */
export function computeUsMarket({
  market,
  ndxBars,
  targetBars,
  scores,
  tnxBars = [],
  shyBars = [],
  usoBars = [],
  goldBars = [],
  skewBars = [],
  shortZ20Pre = null,
  calendar,
  contextKeys,
  existingByDate,
  recentNewsLabels,
  riskoffByDate,
  fetchedAt,
  rnd,
}) {
  const dates = ndxBars.map((b) => b.date);
  const n = dates.length;
  const opens = new Float64Array(n);
  const closes = new Float64Array(n);

  if (!targetBars) {
    for (let i = 0; i < n; i += 1) {
      opens[i] = ndxBars[i].open != null ? Number(ndxBars[i].open) : NaN;
      closes[i] = Number(ndxBars[i].close);
    }
  } else {
    const byDate = new Map(targetBars.map((b) => [b.date, b]));
    for (let i = 0; i < n; i += 1) {
      const b = byDate.get(dates[i]);
      opens[i] = b && b.open != null ? Number(b.open) : NaN;
      closes[i] = b && b.close != null ? Number(b.close) : NaN;
    }
  }

  // Strictly pre-open settlement (exact match to cross.py):
  // Entry & basis = day T open; 3rd session close = T+2; 5th session close = T+4.
  const entryArr = new Float64Array(n).fill(NaN);
  const entryAtArr = new Array(n).fill(null);
  const baseCloseArr = new Float64Array(n).fill(NaN);
  const close3Arr = new Float64Array(n).fill(NaN);
  const close5Arr = new Float64Array(n).fill(NaN);
  const peakArr = new Float64Array(n).fill(NaN);
  const peakAtArr = new Array(n).fill(null);

  for (let i = 0; i <= n - HORIZON; i += 1) {
    if (!Number.isFinite(opens[i])) continue;
    let allFinite = true;
    let maxVal = -Infinity;
    let maxOffset = 0;
    for (let k = 0; k < HORIZON; k += 1) {
      const c = closes[i + k];
      if (!Number.isFinite(c)) {
        allFinite = false;
        break;
      }
      if (c > maxVal) {
        maxVal = c;
        maxOffset = k;
      }
    }
    if (!allFinite) continue;
    entryArr[i] = opens[i];
    entryAtArr[i] = dates[i];
    baseCloseArr[i] = opens[i];
    close3Arr[i] = closes[i + 2];
    close5Arr[i] = closes[i + HORIZON - 1];
    peakArr[i] = maxVal;
    peakAtArr[i] = dates[i + maxOffset];
  }

  const calDists = calendarDistances(calendar, dates);
  const tnxPre = alignSeries(dates, tnxBars);
  const tnxD5 = factorLeg(tnxPre, "diff5");
  const usoR20 = usoBars.length ? factorLeg(alignSeries(dates, usoBars), "ret20") : null;
  const skewPre = skewBars.length ? alignSeries(dates, skewBars) : null;
  const hasShortHistory = Boolean(shortZ20Pre && shortZ20Pre.some((v) => Number.isFinite(v)));

  const orderedKeys = [...(contextKeys && contextKeys.length ? contextKeys : DEFAULT_US_CONTEXTS)];
  for (const k of ["tnx_surge_veto", "oil_surge_veto", "skew_tail_veto", "short_vol_resonance"]) {
    if (!orderedKeys.includes(k)) orderedKeys.push(k);
  }
  const targetPrefix = targetBars ? market : null;
  if (targetBars && !orderedKeys.includes(`${targetPrefix}_gap_veto`)) {
    orderedKeys.push(`${targetPrefix}_gap_veto`);
  }
  if (targetBars && !orderedKeys.includes(`${targetPrefix}_stretch_vol_veto`)) {
    orderedKeys.push(`${targetPrefix}_stretch_vol_veto`);
  }

  const sortedHistory = [];
  const rawRows = [];

  for (let i = 0; i < n; i += 1) {
    const sc = scores[i];
    if (!Number.isFinite(sc)) continue;
    insertSorted(sortedHistory, sc);
    if (i < MIN_HISTORY || sortedHistory.length < MIN_HISTORY) continue;

    const day = dates[i];
    const threshold = quantileSorted(sortedHistory, QUANTILE);
    const sellThreshold = quantileSorted(sortedHistory, SELL_QUANTILE);
    const middle = quantileSorted(sortedHistory, 0.5);

    const compositeFlag = sc >= threshold ? 1 : 0;
    const sellCompositeFlag = sc <= sellThreshold ? 1 : 0;

    let calCpi = 0;
    let calNfp = 0;
    if (calDists) {
      const aboveMiddle = sc >= middle;
      calCpi = aboveMiddle && calDists.cpi[i] <= CPI_WINDOW ? 1 : 0;
      calNfp = aboveMiddle && calDists.nfp[i] >= NFP_LOW && calDists.nfp[i] <= NFP_HIGH ? 1 : 0;
    }

    const d5 = tnxD5[i];
    const tnxOk = Number.isFinite(d5) && d5 < TNX_SURGE_5D_BP;
    const tnxSurgeVeto = Number.isFinite(d5) && d5 >= TNX_SURGE_5D_BP ? 1 : 0;
    const oilSurgeVeto = usoR20 && Number.isFinite(usoR20[i]) && usoR20[i] >= OIL_SURGE_20D_RET ? 1 : 0;
    const skewTailVeto = skewPre && Number.isFinite(skewPre[i]) && skewPre[i] >= SKEW_TAIL_THRESHOLD ? 1 : 0;
    const sz20 = shortZ20Pre ? shortZ20Pre[i] : NaN;
    const shortVolResonance = Number.isFinite(sz20)
      ? (sz20 >= SHORT_SQUEEZE_Z20 ? 2 : sz20 >= SHORT_RESONANCE_Z20 ? 1 : 0)
      : 0;

    const priceOnly = (compositeFlag || calCpi || calNfp) && tnxOk ? 1 : 0;
    const flag = priceOnly;
    const sellFlag = sellCompositeFlag && (!hasShortHistory || shortVolResonance >= 1) ? 1 : 0;
    const newsVeto = 0;

    const resolved = Number.isFinite(peakArr[i]) && Number.isFinite(entryArr[i]);
    const rawEntry = resolved ? entryArr[i] : null;
    const rawClose = closes[i];
    const rawOpen = opens[i];

    rawRows.push({
      date: day,
      rawClose,
      rawOpen,
      rawEntry,
      entry: resolved ? rnd(entryArr[i], 2) : null,
      entry_at: entryAtArr[i],
      base_close: resolved ? rnd(baseCloseArr[i], 2) : null,
      close3: resolved ? rnd(close3Arr[i], 2) : null,
      close5: resolved ? rnd(close5Arr[i], 2) : null,
      hit3: resolved ? (close3Arr[i] > baseCloseArr[i] ? 1 : 0) : null,
      flag,
      flag_price_only: priceOnly,
      sell_flag: sellFlag,
      sell_threshold: rnd(sellThreshold, 4),
      news_veto: newsVeto,
      score: rnd(sc, 4),
      threshold: rnd(threshold, 4),
      outcome: resolved ? (close5Arr[i] > baseCloseArr[i] ? 1 : 0) : null,
      target: resolved ? dates[i + HORIZON - 1] : null,
      peak: resolved ? rnd(peakArr[i], 2) : null,
      peak_at: peakAtArr[i],
      us_date: null,
      comp: {
        composite: compositeFlag,
        sell_composite: sellCompositeFlag,
        cal_cpi: calCpi,
        cal_nfp: calNfp,
        tnx_surge_veto: tnxSurgeVeto,
        oil_surge_veto: oilSurgeVeto,
        skew_tail_veto: skewTailVeto,
        short_vol_resonance: shortVolResonance,
      },
    });
  }

  // ETF open-gap anti-chase & high-stretch weak-volume vetoes (exact match to cross.py)
  if (targetBars) {
    const gapThr = targetPrefix === "qqq" ? QQQ_GAP_VETO_RET : SPY_GAP_VETO_RET;
    const sv = computeStretchVolSeries(targetBars);
    let ptr = 0;
    let lastS5 = NaN;
    let lastVz = NaN;
    let lastSvEpoch = -1e9;
    for (let idx = 0; idx < rawRows.length; idx += 1) {
      let gapVeto = 0;
      const r = rawRows[idx];
      if (idx > 0 && Number.isFinite(r.rawOpen) && Number.isFinite(rawRows[idx - 1].rawClose) && rawRows[idx - 1].rawClose > 0) {
        if (r.rawOpen / rawRows[idx - 1].rawClose - 1.0 > gapThr) gapVeto = 1;
      }
      while (ptr < sv.days.length && sv.days[ptr] < r.date) {
        lastS5 = sv.s5[ptr];
        lastVz = sv.volZ20[ptr];
        lastSvEpoch = isoToEpochDay(sv.days[ptr]);
        ptr += 1;
      }
      const svFresh = isoToEpochDay(r.date) - lastSvEpoch <= MAX_STALENESS_DAYS;
      const stretchVeto =
        svFresh && Number.isFinite(lastS5) && Number.isFinite(lastVz) && lastS5 >= STRETCH_S5_VETO && lastVz < STRETCH_WEAK_VOL_Z20
          ? 1
          : 0;
      r.comp[`${targetPrefix}_gap_veto`] = gapVeto;
      r.comp[`${targetPrefix}_stretch_vol_veto`] = stretchVeto;
    }
  }

  const rows = rawRows.map((r) => ({
    market,
    date: r.date,
    entry: r.entry,
    entry_at: r.entry_at,
    base_close: r.base_close,
    close3: r.close3,
    close5: r.close5,
    hit3: r.hit3,
    flag: r.flag,
    flag_price_only: r.flag_price_only,
    sell_flag: r.sell_flag,
    sell_threshold: r.sell_threshold,
    news_veto: r.news_veto,
    score: r.score,
    threshold: r.threshold,
    outcome: r.outcome,
    target: r.target,
    peak: r.peak,
    peak_at: r.peak_at,
    us_date: null,
    factors_packed: packFactors(orderedKeys, r.comp),
    fetched_at: fetchedAt,
  }));

  return { rows, rawRows, orderedKeys };
}

function buildTailPreopenRow({
  ndxBars,
  factorBarsBySym,
  spyBars,
  qqqBars,
  calendar,
  virtDay,
  rnd,
}) {
  if (!ndxBars || !ndxBars.length || !factorBarsBySym) return null;
  const extDates = [...ndxBars.map((b) => b.date), virtDay];
  const extScores = computeComposite(extDates, factorBarsBySym);
  const lastScore = extScores[extScores.length - 1];
  if (!Number.isFinite(lastScore)) return null;

  const sortedValid = [];
  for (let i = 0; i < extScores.length; i += 1) {
    if (Number.isFinite(extScores[i])) insertSorted(sortedValid, extScores[i]);
  }
  if (sortedValid.length < MIN_HISTORY) return null;

  const threshold = quantileSorted(sortedValid, QUANTILE);
  const sellThreshold = quantileSorted(sortedValid, SELL_QUANTILE);
  const middle = quantileSorted(sortedValid, 0.5);

  let calCpi = 0;
  let calNfp = 0;
  const calDists = calendarDistances(calendar, [virtDay]);
  if (calDists) {
    const aboveMid = lastScore >= middle;
    calCpi = aboveMid && calDists.cpi[0] <= CPI_WINDOW ? 1 : 0;
    calNfp = aboveMid && calDists.nfp[0] >= NFP_LOW && calDists.nfp[0] <= NFP_HIGH ? 1 : 0;
  }

  const compFlag = lastScore >= threshold ? 1 : 0;
  const sellCompFlag = lastScore <= sellThreshold ? 1 : 0;

  const tnxPre = alignSeries(extDates, factorBarsBySym.get("^TNX") || []);
  const tnxD5 = factorLeg(tnxPre, "diff5");
  const d5Last = tnxD5[tnxD5.length - 1];
  const tnxOk = Number.isFinite(d5Last) && d5Last < TNX_SURGE_5D_BP;
  const tnxSurge = Number.isFinite(d5Last) && d5Last >= TNX_SURGE_5D_BP ? 1 : 0;

  const hasShortUniverse = ["SH", "SDS", "PSQ", "QID"].every(
    (s) => (factorBarsBySym.get(s) || []).length > 0,
  );
  const szArr = computeShortZ20Pre([virtDay], factorBarsBySym, spyBars, qqqBars);
  const szVal = szArr[0];
  let shortRes = 0;
  let shortOk = !hasShortUniverse;
  if (Number.isFinite(szVal)) {
    shortOk = szVal >= SHORT_RESONANCE_Z20;
    if (szVal >= SHORT_SQUEEZE_Z20) shortRes = 2;
    else if (szVal >= SHORT_RESONANCE_Z20) shortRes = 1;
  }

  const flag = (compFlag || calCpi || calNfp) && tnxOk ? 1 : 0;
  const sellFlag = sellCompFlag && shortOk ? 1 : 0;
  return {
    date: virtDay,
    score: rnd(lastScore, 4),
    flag,
    sell_flag: sellFlag,
    comp: {
      composite: compFlag,
      cal_cpi: calCpi,
      cal_nfp: calNfp,
      tnx_surge_veto: tnxSurge,
      sell_composite: sellCompFlag,
      short_vol_resonance: shortRes,
    },
  };
}

/**
 * Pure computation of A-share (`ssec`) signals (mirrors `china.py::_build_session_state` + `document`).
 *
 * Strictly pre-open (`T-1`):
 *   - Maps `ndx` pre-open rows back to their closed US session `D_us < T`
 *   - Adds National Team broad-ETF stabilization surges (`huijin_etf_buy`, `Share Z20 >= +1.5`)
 *   - Settles at `Open[T] -> Close[T+2] / Close[T+4]`
 *   - Confirms `SELL` with `short_vol_resonance` (`Z20 >= +1.0`) and packs `cny_deprec_confirm` + `sell_composite`
 */
export function computeSsecMarket({
  ndxResult,
  ndxBars = [],
  ssecBars,
  factorBarsBySym = new Map(),
  spyBars = [],
  qqqBars = [],
  calendar = null,
  contextKeys,
  fetchedAt,
  rnd,
}) {
  const baseNdxRaw = ndxResult.rawRows || [];
  if (!baseNdxRaw.length || !ssecBars.length) return { rows: [] };

  const closedUs = (ndxBars || [])
    .filter((b) => b.is_closed === undefined || Number(b.is_closed) !== 0)
    .map((b) => b.date);

  const effNdxRaw = [...baseNdxRaw];
  const closeDays = [];
  for (let u = 0; u < baseNdxRaw.length; u += 1) {
    const openDay = baseNdxRaw[u].date;
    if (closedUs.length) {
      const pos = lowerBound(closedUs, openDay) - 1;
      if (pos >= 0) {
        closeDays.push(closedUs[pos]);
        continue;
      }
    }
    closeDays.push(u > 0 ? baseNdxRaw[u - 1].date : addDaysIso(openDay, -1));
  }

  if (ndxBars.length && closedUs.length && closeDays.length && closedUs[closedUs.length - 1] > closeDays[closeDays.length - 1]) {
    const virtDay = nextWeekdayIso(ndxBars[ndxBars.length - 1].date);
    if (virtDay > baseNdxRaw[baseNdxRaw.length - 1].date) {
      const tail = buildTailPreopenRow({
        ndxBars,
        factorBarsBySym,
        spyBars,
        qqqBars,
        calendar,
        virtDay,
        rnd,
      });
      if (tail) {
        effNdxRaw.push(tail);
        closeDays.push(closedUs[closedUs.length - 1]);
      }
    }
  }

  const dates = ssecBars.map((b) => b.date);
  const n = dates.length;
  const opens = new Float64Array(n);
  const closes = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    opens[i] = ssecBars[i].open != null ? Number(ssecBars[i].open) : NaN;
    closes[i] = Number(ssecBars[i].close);
  }

  // Exact match to china.py::_settlement_arrays (Open[T] -> Close[T+2] / Close[T+4])
  const peakArr = new Float64Array(n).fill(NaN);
  const peakAtArr = new Array(n).fill(null);
  const baseCloseArr = new Float64Array(n).fill(NaN);
  const close3Arr = new Float64Array(n).fill(NaN);
  const close5Arr = new Float64Array(n).fill(NaN);

  for (let i = 0; i <= n - HORIZON; i += 1) {
    if (!Number.isFinite(opens[i]) || opens[i] <= 0) continue;
    let allFinite = true;
    let maxVal = -Infinity;
    let maxOffset = 0;
    for (let k = 0; k < HORIZON; k += 1) {
      const c = closes[i + k];
      if (!Number.isFinite(c)) {
        allFinite = false;
        break;
      }
      if (c > maxVal) {
        maxVal = c;
        maxOffset = k;
      }
    }
    if (!allFinite) continue;
    peakArr[i] = maxVal;
    peakAtArr[i] = dates[i + maxOffset];
    baseCloseArr[i] = opens[i];
    close3Arr[i] = closes[i + 2];
    close5Arr[i] = closes[i + HORIZON - 1];
  }

  const firstUsClose = closeDays.length ? closeDays[0] : effNdxRaw[0].date;
  const first = upperBound(dates, firstUsClose);
  const kept = [];
  for (let i = first; i < n; i += 1) kept.push(i);
  const keptDates = kept.map((i) => dates[i]);

  const ntHist = computeNationalTeamHistory(ssecBars, factorBarsBySym);
  const volZ20Map = computeSsecVolZ20Map(ssecBars);
  const s5Map = computeSsecStretchS5Map(ssecBars, rnd);
  const closedADays = (ssecBars || [])
    .filter((b) => b.is_closed === undefined || Number(b.is_closed) !== 0)
    .map((b) => b.date);
  const cnyDeprec = computeCnyDeprecFlags(keptDates, factorBarsBySym.get("CNY=X") || []);

  const orderedKeys = [...(contextKeys && contextKeys.length ? contextKeys : DEFAULT_SSEC_CONTEXTS)];
  if (!orderedKeys.includes("ssec_oversold_exempt")) {
    const volIdx = orderedKeys.indexOf("ssec_vol_confirm");
    if (volIdx >= 0) orderedKeys.splice(volIdx + 1, 0, "ssec_oversold_exempt");
    else orderedKeys.push("ssec_oversold_exempt");
  }
  for (const k of DEFAULT_SSEC_CONTEXTS) {
    if (!orderedKeys.includes(k)) orderedKeys.push(k);
  }
  if (!orderedKeys.includes("sell_composite")) orderedKeys.push("sell_composite");

  const usCompKeys = ["composite", "cal_cpi", "cal_nfp", "short_vol_resonance", "sell_composite"];
  const rows = [];

  for (let pos = 0; pos < kept.length; pos += 1) {
    const i = kept[pos];
    const prevDate = pos > 0 ? dates[kept[pos - 1]] : null;
    const high = lowerBound(closeDays, dates[i]);
    let refUsDay = high > 0 ? closeDays[high - 1] : null;
    const low = prevDate === null ? Math.max(0, high - 1) : lowerBound(closeDays, prevDate);

    const compVals = {};
    if (high <= low) {
      for (const k of usCompKeys) compVals[k] = 0;
    } else {
      let chosen = high - 1;
      let foundFlag = false;
      for (let j = low; j < high; j += 1) {
        if (effNdxRaw[j].flag || effNdxRaw[j].sell_flag) {
          chosen = j;
          foundFlag = true;
          break;
        }
      }
      if (!foundFlag) {
        for (let j = high - 1; j >= low; j -= 1) {
          const c = effNdxRaw[j].comp || {};
          if (c.composite || c.cal_cpi || c.cal_nfp || c.sell_composite) {
            chosen = j;
            break;
          }
        }
      }
      const chosenComp = effNdxRaw[chosen].comp || {};
      for (const k of usCompKeys) compVals[k] = Number(chosenComp[k] || 0);
      refUsDay = closeDays[chosen];
    }

    const prevPos = lowerBound(closedADays, dates[i]) - 1;
    const prevADay = prevPos >= 0 ? closedADays[prevPos] : null;
    const ntRec = prevADay ? ntHist.get(prevADay) : null;
    const hjHit = ntRec && ntRec.triggered ? 1 : 0;
    const vz = prevADay && volZ20Map.has(prevADay) ? volZ20Map.get(prevADay) : null;
    const vc = vz !== null && vz >= SSEC_VOL_SURGE_Z20 ? 2 : vz !== null && vz >= SSEC_VOL_CONFIRM_Z20 ? 1 : 0;
    const s5Prev = prevADay && s5Map.has(prevADay) ? s5Map.get(prevADay) : null;
    const ovEx =
      s5Prev !== null && s5Prev <= SSEC_DEEP_OVERSOLD_S5
        ? 2
        : s5Prev !== null && s5Prev <= SSEC_OVERSOLD_EXEMPT_S5
          ? 1
          : 0;
    const gapVeto =
      i > 0 && Number.isFinite(opens[i]) && Number.isFinite(closes[i - 1]) && closes[i - 1] > 0 && opens[i] / closes[i - 1] - 1.0 > SSEC_GAP_VETO_RET
        ? 1
        : 0;

    compVals.huijin_etf_buy = hjHit;
    compVals.ssec_vol_confirm = vc;
    compVals.ssec_oversold_exempt = ovEx;
    compVals.ssec_gap_veto = gapVeto;
    compVals.cny_deprec_confirm = cnyDeprec[pos] || 0;

    const validOpen = Number.isFinite(opens[i]) && opens[i] > 0;
    const usBuyTrigger = Boolean(compVals.composite || compVals.cal_cpi || compVals.cal_nfp);
    const flagged = validOpen && ((usBuyTrigger && (vc >= 1 || ovEx >= 1)) || Boolean(hjHit)) && !gapVeto ? 1 : 0;
    const sellFlagged =
      validOpen && !flagged && Boolean(compVals.sell_composite) && Number(compVals.short_vol_resonance || 0) >= 1
        ? 1
        : 0;

    const anyCandidate = Boolean(
      flagged || sellFlagged || usBuyTrigger || compVals.sell_composite || hjHit || pos === kept.length - 1,
    );
    const resolved = Number.isFinite(peakArr[i]) && Number.isFinite(baseCloseArr[i]);

    rows.push({
      market: "ssec",
      date: dates[i],
      entry: anyCandidate && validOpen ? rnd(opens[i], 2) : null,
      entry_at: null,
      base_close: resolved ? rnd(baseCloseArr[i], 2) : null,
      close3: resolved ? rnd(close3Arr[i], 2) : null,
      close5: resolved ? rnd(close5Arr[i], 2) : null,
      hit3: resolved ? (close3Arr[i] > baseCloseArr[i] ? 1 : 0) : null,
      flag: flagged,
      flag_price_only: null,
      sell_flag: sellFlagged,
      sell_threshold: null,
      news_veto: null,
      score: null,
      threshold: null,
      outcome: resolved ? (close5Arr[i] > baseCloseArr[i] ? 1 : 0) : null,
      target: resolved ? dates[i + HORIZON - 1] : null,
      peak: resolved ? rnd(peakArr[i], 2) : null,
      peak_at: peakAtArr[i],
      us_date: anyCandidate ? refUsDay : null,
      factors_packed: packFactors(orderedKeys, compVals),
      fetched_at: fetchedAt,
    });
  }

  return { rows, orderedKeys };
}

function sameVal(a, b) {
  if (a === b) return true;
  if (a === null || a === undefined || b === null || b === undefined) return a == null && b == null;
  if (typeof a === "number" || typeof b === "number") return Number(a) === Number(b);
  return String(a) === String(b);
}

function rowChanged(prev, next) {
  if (!prev) return true;
  for (const col of COMPARE_COLS) {
    if (!sameVal(prev[col], next[col])) return true;
  }
  return false;
}

async function upsertSignalRows(db, rows) {
  if (!rows.length) return 0;
  // D1 has a 100 bound-parameter limit per query (22 cols * 4 = 88 <= 100).
  const chunkSize = db.dialect === "postgres" ? 50 : 4;
  const colList = SIGNAL_WRITE_COLS.join(", ");
  const updateCols = SIGNAL_WRITE_COLS.slice(2)
    .map((c) => `${c} = excluded.${c}`)
    .join(", ");
  const tupleSql = `(${SIGNAL_WRITE_COLS.map(() => "?").join(", ")})`;

  for (let offset = 0; offset < rows.length; offset += chunkSize) {
    const slice = rows.slice(offset, offset + chunkSize);
    const tuples = slice.map(() => tupleSql).join(", ");
    const params = [];
    for (const r of slice) {
      for (const col of SIGNAL_WRITE_COLS) params.push(r[col] ?? null);
    }
    await db.run(
      `INSERT INTO signals (${colList}) VALUES ${tuples}
       ON CONFLICT (market, date) DO UPDATE SET ${updateCols}`,
      params,
    );
  }
  return rows.length;
}

/**
 * Recompute `ndx`, `spy`, `qqq`, and `ssec` signals from `bars` + `_meta/events.json` + `news`
 * and incrementally upsert all new or changed rows (plus the latest watermark row).
 */
export async function recomputeAllSignals(
  db,
  { calendar = null, newsIndicators = null, contextsByMarket = {}, fetchedAt, rnd, scanKeywords, markets = null },
) {
  const targetMarkets =
    Array.isArray(markets) && markets.length
      ? markets.filter((m) => ["ndx", "spy", "qqq", "ssec"].includes(m))
      : ["ndx", "spy", "qqq", "ssec"];
  const needSsec = targetMarkets.includes("ssec");
  const targetSyms = needSsec ? ["^NDX", "SPY", "QQQ", "000001.SS"] : ["^NDX", "SPY", "QQQ"];
  const factorSyms = needSsec
    ? ["^TNX", "DX-Y.NYB", "HYG", "TLT", "^VIX", "SHY", "USO", "GC=F", "^SKEW", "SH", "SDS", "PSQ", "QID", "510300.SS", "510050.SS", "510500.SS", "159919.SZ", "ASHR", "FXI", "CNY=X"]
    : ["^TNX", "DX-Y.NYB", "HYG", "TLT", "^VIX", "SHY", "USO", "GC=F", "^SKEW", "SH", "SDS", "PSQ", "QID"];
  const tPh = targetSyms.map(() => "?").join(", ");
  const fPh = factorSyms.map(() => "?").join(", ");
  const mPh = targetMarkets.map(() => "?").join(", ");
  const [targetBarRows, factorBarRows, existingSignalRows] = await db.batch([
    {
      sql: `SELECT symbol, date, open, close, volume, is_closed FROM bars WHERE symbol IN (${tPh}) ORDER BY symbol ASC, date ASC`,
      params: targetSyms,
    },
    {
      sql: `SELECT symbol, date, close, volume, is_closed FROM bars WHERE symbol IN (${fPh}) ORDER BY symbol ASC, date ASC`,
      params: factorSyms,
    },
    {
      sql: `SELECT market, date, entry, entry_at, base_close, close3, close5, hit3,
                   flag, flag_price_only, sell_flag, sell_threshold, news_veto,
                   score, threshold, outcome, target, peak, peak_at, us_date,
                   factors_packed, fetched_at
            FROM signals
            WHERE market IN (${mPh})
            ORDER BY market ASC, date ASC`,
      params: targetMarkets,
    },
  ]);

  const targetBarsBySym = new Map();
  for (const r of targetBarRows) {
    if (!targetBarsBySym.has(r.symbol)) targetBarsBySym.set(r.symbol, []);
    targetBarsBySym.get(r.symbol).push(r);
  }
  const factorBarsBySym = new Map();
  for (const r of factorBarRows) {
    if (!factorBarsBySym.has(r.symbol)) factorBarsBySym.set(r.symbol, []);
    factorBarsBySym.get(r.symbol).push(r);
  }
  const existingByMarket = { ndx: new Map(), spy: new Map(), qqq: new Map(), ssec: new Map() };
  for (const r of existingSignalRows) {
    if (existingByMarket[r.market]) existingByMarket[r.market].set(r.date, r);
  }

  const ndxBars = targetBarsBySym.get("^NDX") || [];
  const spyBars = targetBarsBySym.get("SPY") || [];
  const qqqBars = targetBarsBySym.get("QQQ") || [];
  const ssecBars = targetBarsBySym.get("000001.SS") || [];
  if (!ndxBars.length) return { ndx: 0, spy: 0, qqq: 0, ssec: 0 };

  // Load recent news titles (last ~20 calendar days) for riskoff_hits on new/tail sessions
  const riskoffByDate = new Map();
  if (scanKeywords) {
    const latestNdxDate = ndxBars[ndxBars.length - 1].date;
    const tailCutoff = new Date(Date.parse(`${latestNdxDate}T00:00:00Z`) - 20 * 86400000).toISOString().slice(0, 10);
    const newsRows = await db.all("SELECT as_of, title FROM news WHERE as_of >= ? AND title <> ''", [tailCutoff]);
    const titlesByDay = new Map();
    for (const r of newsRows) {
      if (!titlesByDay.has(r.as_of)) titlesByDay.set(r.as_of, []);
      titlesByDay.get(r.as_of).push(r.title);
    }
    for (const [day, titles] of titlesByDay) {
      riskoffByDate.set(day, scanKeywords(titles).risk_off_hits.length);
    }
  }

  const dates = ndxBars.map((b) => b.date);
  const scores = computeComposite(dates, factorBarsBySym);
  const recentNewsLabels = buildRecentNewsLabelMap(newsIndicators);

  const tnxBars = factorBarsBySym.get("^TNX") || [];
  const shyBars = factorBarsBySym.get("SHY") || [];
  const usoBars = factorBarsBySym.get("USO") || [];
  const goldBars = factorBarsBySym.get("GC=F") || [];
  const skewBars = factorBarsBySym.get("^SKEW") || [];
  const shortZ20Pre = computeShortZ20Pre(dates, factorBarsBySym, spyBars, qqqBars);

  const sharedMacro = { tnxBars, shyBars, usoBars, goldBars, skewBars, shortZ20Pre };

  const needNdx = targetMarkets.includes("ndx") || needSsec;
  const needSpy = targetMarkets.includes("spy");
  const needQqq = targetMarkets.includes("qqq");

  const ndxRes = needNdx
    ? computeUsMarket({
        market: "ndx",
        ndxBars,
        targetBars: null,
        scores,
        ...sharedMacro,
        calendar,
        contextKeys: contextsByMarket.ndx || [],
        existingByDate: existingByMarket.ndx,
        recentNewsLabels,
        riskoffByDate,
        fetchedAt,
        rnd,
      })
    : { rows: [], rawRows: [] };

  const spyRes = needSpy
    ? computeUsMarket({
        market: "spy",
        ndxBars,
        targetBars: spyBars,
        scores,
        ...sharedMacro,
        calendar,
        contextKeys: contextsByMarket.spy || [],
        existingByDate: existingByMarket.spy,
        recentNewsLabels,
        riskoffByDate,
        fetchedAt,
        rnd,
      })
    : { rows: [] };

  const qqqRes = needQqq
    ? computeUsMarket({
        market: "qqq",
        ndxBars,
        targetBars: qqqBars,
        scores,
        ...sharedMacro,
        calendar,
        contextKeys: contextsByMarket.qqq || [],
        existingByDate: existingByMarket.qqq,
        recentNewsLabels,
        riskoffByDate,
        fetchedAt,
        rnd,
      })
    : { rows: [] };

  const ssecRes = needSsec
    ? computeSsecMarket({
        ndxResult: ndxRes,
        ndxBars,
        ssecBars,
        factorBarsBySym,
        spyBars,
        qqqBars,
        calendar,
        contextKeys: contextsByMarket.ssec || [],
        fetchedAt,
        rnd,
      })
    : { rows: [] };

  const written = {};
  const computed = { ndx: ndxRes.rows, spy: spyRes.rows, qqq: qqqRes.rows, ssec: ssecRes.rows };
  for (const market of targetMarkets) {
    const rows = computed[market];
    const existing = existingByMarket[market];
    const dirty = [];
    for (let i = 0; i < rows.length; i += 1) {
      const row = rows[i];
      const prev = existing.get(row.date);
      if (rowChanged(prev, row) || i === rows.length - 1) {
        dirty.push(row);
      }
    }
    written[market] = await upsertSignalRows(db, dirty);
  }

  return written;
}
