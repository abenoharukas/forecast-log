/**
 * Cloudflare Worker for forecast-log.
 *
 * Data model: the same six tables as the local `data/forecast.db`
 * (`bars`, `signals`, `news`, `news_labels`, `agent_eval`, `chat_messages`).
 * Supports Supabase PostgreSQL (via Cloudflare Hyperdrive or `DATABASE_URL`)
 * with automatic fallback to Cloudflare D1 (`env.DB`).
 *
 * What is read from the DB vs. served as an asset:
 *   - /api/cross/<market>  DB: signals + bars joined on (instrument, date). The per-day
 *                          series, hit-rate summaries and A-share bands are computed here.
 *                          `_meta/cross-<market>.json` only supplies the static bits
 *                          (question text, context switch definitions, provenance).
 *   - /api/agent/<dataset> DB: the flat `agent_eval` table. Brier / log-loss / ECE are
 *                          recomputed here, exactly like the local Python server.
 *   - /api/timeline        Asset: the VXN analogue-model fan charts are ~900 lines of
 *                          numpy and are built once at deploy time by
 *                          `scripts/build_d1_payloads.py`.
 *   - /api/state, /api/chat/*, /api/ingest, /api/refresh use the six tables directly.
 */

import { createDb } from "./db.mjs";
import { resolveStockSlug } from "./ashare_stocks.mjs";
import {
  STOCK_REGISTRY,
  computeStockSignalsFromDbMap,
  fetchSymbolsForStock,
  requiredSymbolsForStock,
} from "./stock_signals.mjs";
import {
  NATIONAL_TEAM_ETFS,
  computeNationalTeamHistory,
  computeSsecStretchS5Map,
  computeSsecVolZ20Map,
  computeStretchVolSeries,
  lowerBound,
  normSsecVolume,
  recomputeAllSignals,
  unpackSlot,
  upperBound,
} from "./signals.mjs";

const MARKET_BY_SLUG = {
  ndx: "ndx",
  spy: "spy",
  qqq: "qqq",
  ssec: "ssec",
  "a-shares": "ssec",
  minimax: "minimax",
  changjiang: "changjiang",
  xiangnong: "xiangnong",
  haiguang: "haiguang",
  changxin: "changxin",
  jushi: "jushi",
  shuguang: "shuguang",
  hudian: "hudian",
  tongfu: "tongfu",
  baiwei: "baiwei",
  zhaoshang: "zhaoshang",
  zhaoyi: "zhaoyi",
  dongshan: "dongshan",
  lixun: "lixun",
  pengding: "pengding",
  shenghong: "shenghong",
  jiuan: "jiuan",
  jingce: "jingce",
  changdian: "changdian",
  saiwei: "saiwei",
  changshan: "changshan",
  wangsu: "wangsu",
  sanhua: "sanhua",
  guojifucai: "guojifucai",
  fenghua: "fenghua",
};
const INSTRUMENT = {
  ndx: "^NDX",
  spy: "SPY",
  qqq: "QQQ",
  ssec: "000001.SS",
  minimax: "0100.HK",
  changjiang: "600900.SS",
  xiangnong: "300475.SZ",
  haiguang: "688041.SS",
  changxin: "688825.SS",
  jushi: "600176.SS",
  shuguang: "603019.SS",
  hudian: "002463.SZ",
  tongfu: "002156.SZ",
  baiwei: "688525.SS",
  zhaoshang: "601872.SS",
  zhaoyi: "603986.SS",
  dongshan: "002384.SZ",
  lixun: "002475.SZ",
  pengding: "002938.SZ",
  shenghong: "300476.SZ",
  jiuan: "002432.SZ",
  jingce: "300567.SZ",
  changdian: "600584.SS",
  saiwei: "300456.SZ",
  changshan: "000158.SZ",
  wangsu: "300017.SZ",
  sanhua: "002050.SZ",
  guojifucai: "301526.SZ",
  fenghua: "000636.SZ",
};
const HORIZON = 5;
const HOLDOUT = "2015-01-01";

const PAGES = {
  "/": "/web/points.html",
  "/signals": "/web/points.html",
  "/spy": "/web/points.html",
  "/qqq": "/web/points.html",
  "/a-shares": "/web/points.html",
  "/ssec": "/web/points.html",
  "/vxn": "/web/index.html",
  "/agent": "/web/agent.html",
  "/sim": "/web/sim.html",
  "/minimax": "/web/points.html",
  "/changjiang": "/web/points.html",
  "/xiangnong": "/web/points.html",
  "/haiguang": "/web/points.html",
  "/changxin": "/web/points.html",
  "/jushi": "/web/points.html",
  "/shuguang": "/web/points.html",
  "/hudian": "/web/points.html",
  "/tongfu": "/web/points.html",
  "/baiwei": "/web/points.html",
  "/zhaoshang": "/web/points.html",
  "/zhaoyi": "/web/points.html",
  "/dongshan": "/web/points.html",
  "/lixun": "/web/points.html",
  "/pengding": "/web/points.html",
  "/shenghong": "/web/points.html",
  "/jiuan": "/web/points.html",
  "/jingce": "/web/points.html",
  "/changdian": "/web/points.html",
  "/saiwei": "/web/points.html",
  "/changshan": "/web/points.html",
  "/wangsu": "/web/points.html",
  "/sanhua": "/web/points.html",
  "/guojifucai": "/web/points.html",
  "/fenghua": "/web/points.html",
};

const LEGACY_MARKET = { ndx: "/spy", spy: "/spy", qqq: "/qqq", ssec: "/a-shares" };

const LEGACY = {
  "/volatility": "/vxn",
  "/web": "/vxn",
  "/web/index.html": "/vxn",
  "/web/index": "/vxn",
  "/index.html": "/vxn",
  "/web/points": "/spy",
  "/points": "/spy",
  "/ndx": "/spy",
  "/web/qqq.html": "/qqq",
  "/web/qqq": "/qqq",
  "/qqq.html": "/qqq",
  "/web/ssec.html": "/a-shares",
  "/web/ssec": "/a-shares",
  "/ssec.html": "/a-shares",
  "/web/agent.html": "/agent",
  "/web/agent": "/agent",
  "/agent.html": "/agent",
  "/web/sim.html": "/sim",
  "/web/sim": "/sim",
  "/sim.html": "/sim",
  "/web/minimax.html": "/minimax",
  "/web/minimax": "/minimax",
  "/minimax.html": "/minimax",
  "/stocks/minimax": "/minimax",
  "/stocks/0100.hk": "/minimax",
  "/0100.hk": "/minimax",
  "/web/changjiang.html": "/changjiang",
  "/web/changjiang": "/changjiang",
  "/changjiang.html": "/changjiang",
  "/stocks/changjiang": "/changjiang",
  "/stocks/600900": "/changjiang",
  "/stocks/600900.ss": "/changjiang",
  "/600900": "/changjiang",
  "/600900.ss": "/changjiang",
  "/600900.sh": "/changjiang",
  "/web/xiangnong.html": "/xiangnong",
  "/web/xiangnong": "/xiangnong",
  "/xiangnong.html": "/xiangnong",
  "/stocks/xiangnong": "/xiangnong",
  "/stocks/300475": "/xiangnong",
  "/stocks/300475.sz": "/xiangnong",
  "/300475": "/xiangnong",
  "/300475.sz": "/xiangnong",
  "/shannon": "/xiangnong",
  "/web/haiguang.html": "/haiguang",
  "/web/haiguang": "/haiguang",
  "/haiguang.html": "/haiguang",
  "/stocks/haiguang": "/haiguang",
  "/stocks/688041": "/haiguang",
  "/stocks/688041.ss": "/haiguang",
  "/688041": "/haiguang",
  "/688041.ss": "/haiguang",
  "/688041.sh": "/haiguang",
  "/hygon": "/haiguang",
  "/web/changxin.html": "/changxin",
  "/web/changxin": "/changxin",
  "/changxin.html": "/changxin",
  "/stocks/changxin": "/changxin",
  "/stocks/688825": "/changxin",
  "/stocks/688825.ss": "/changxin",
  "/688825": "/changxin",
  "/688825.ss": "/changxin",
  "/688825.sh": "/changxin",
  "/cxmt": "/changxin",
  "/web/jushi.html": "/jushi",
  "/web/jushi": "/jushi",
  "/jushi.html": "/jushi",
  "/stocks/jushi": "/jushi",
  "/stocks/600176": "/jushi",
  "/stocks/600176.ss": "/jushi",
  "/600176": "/jushi",
  "/600176.ss": "/jushi",
  "/600176.sh": "/jushi",
  "/stocks/shuguang": "/shuguang",
  "/stocks/603019": "/shuguang",
  "/stocks/603019.ss": "/shuguang",
  "/603019": "/shuguang",
  "/603019.ss": "/shuguang",
  "/603019.sh": "/shuguang",
  "/sugon": "/shuguang",
  "/stocks/hudian": "/hudian",
  "/stocks/002463": "/hudian",
  "/stocks/002463.sz": "/hudian",
  "/002463": "/hudian",
  "/002463.sz": "/hudian",
  "/wus": "/hudian",
  "/stocks/tongfu": "/tongfu",
  "/stocks/002156": "/tongfu",
  "/stocks/002156.sz": "/tongfu",
  "/002156": "/tongfu",
  "/002156.sz": "/tongfu",
  "/tfme": "/tongfu",
  "/stocks/baiwei": "/baiwei",
  "/stocks/688525": "/baiwei",
  "/stocks/688525.ss": "/baiwei",
  "/688525": "/baiwei",
  "/688525.ss": "/baiwei",
  "/688525.sh": "/baiwei",
  "/biwin": "/baiwei",
  "/stocks/zhaoshang": "/zhaoshang",
  "/stocks/601872": "/zhaoshang",
  "/stocks/601872.ss": "/zhaoshang",
  "/601872": "/zhaoshang",
  "/601872.ss": "/zhaoshang",
  "/601872.sh": "/zhaoshang",
  "/cmes": "/zhaoshang",
  "/stocks/zhaoyi": "/zhaoyi",
  "/stocks/603986": "/zhaoyi",
  "/stocks/603986.ss": "/zhaoyi",
  "/603986": "/zhaoyi",
  "/603986.ss": "/zhaoyi",
  "/603986.sh": "/zhaoyi",
  "/gigadevice": "/zhaoyi",
  "/stocks/dongshan": "/dongshan",
  "/stocks/002384": "/dongshan",
  "/stocks/002384.sz": "/dongshan",
  "/002384": "/dongshan",
  "/002384.sz": "/dongshan",
  "/dsbj": "/dongshan",
  "/stocks/lixun": "/lixun",
  "/stocks/002475": "/lixun",
  "/stocks/002475.sz": "/lixun",
  "/002475": "/lixun",
  "/002475.sz": "/lixun",
  "/luxshare": "/lixun",
  "/lxjm": "/lixun",
  "/stocks/pengding": "/pengding",
  "/stocks/002938": "/pengding",
  "/stocks/002938.sz": "/pengding",
  "/002938": "/pengding",
  "/002938.sz": "/pengding",
  "/avary": "/pengding",
  "/pdkg": "/pengding",
  "/stocks/shenghong": "/shenghong",
  "/stocks/300476": "/shenghong",
  "/stocks/300476.sz": "/shenghong",
  "/300476": "/shenghong",
  "/300476.sz": "/shenghong",
  "/vgt": "/shenghong",
  "/stocks/jiuan": "/jiuan",
  "/stocks/002432": "/jiuan",
  "/stocks/002432.sz": "/jiuan",
  "/002432": "/jiuan",
  "/002432.sz": "/jiuan",
  "/andon": "/jiuan",
  "/stocks/jingce": "/jingce",
  "/stocks/300567": "/jingce",
  "/stocks/300567.sz": "/jingce",
  "/300567": "/jingce",
  "/300567.sz": "/jingce",
  "/stocks/changdian": "/changdian",
  "/stocks/600584": "/changdian",
  "/stocks/600584.ss": "/changdian",
  "/600584": "/changdian",
  "/600584.ss": "/changdian",
  "/600584.sh": "/changdian",
  "/jcet": "/changdian",
  "/stocks/saiwei": "/saiwei",
  "/stocks/300456": "/saiwei",
  "/stocks/300456.sz": "/saiwei",
  "/300456": "/saiwei",
  "/300456.sz": "/saiwei",
  "/silex": "/saiwei",
  "/stocks/changshan": "/changshan",
  "/stocks/000158": "/changshan",
  "/stocks/000158.sz": "/changshan",
  "/000158": "/changshan",
  "/000158.sz": "/changshan",
  "/csbm": "/changshan",
  "/stocks/wangsu": "/wangsu",
  "/stocks/300017": "/wangsu",
  "/stocks/300017.sz": "/wangsu",
  "/300017": "/wangsu",
  "/300017.sz": "/wangsu",
  "/ws": "/wangsu",
  "/stocks/sanhua": "/sanhua",
  "/stocks/002050": "/sanhua",
  "/stocks/002050.sz": "/sanhua",
  "/002050": "/sanhua",
  "/002050.sz": "/sanhua",
  "/shzk": "/sanhua",
  "/stocks/guojifucai": "/guojifucai",
  "/stocks/301526": "/guojifucai",
  "/stocks/301526.sz": "/guojifucai",
  "/301526": "/guojifucai",
  "/301526.sz": "/guojifucai",
  "/cpic": "/guojifucai",
  "/gjfc": "/guojifucai",
  "/stocks/fenghua": "/fenghua",
  "/stocks/000636": "/fenghua",
  "/stocks/000636.sz": "/fenghua",
  "/000636": "/fenghua",
  "/000636.sz": "/fenghua",
  "/fhgk": "/fenghua",
};

const ASSET_FILES = new Set(["/theme.css", "/theme.js", "/i18n.js", "/ctxbar.js", "/exit-strategies.js"]);
const ASSET_DIRS = ["/fonts/", "/vendor/"];
const LANGS = new Set(["zh", "en"]);

function detectPreferredLang(request) {
  const cookieHeader = request.headers.get("Cookie") || "";
  const m = cookieHeader.match(/(?:^|;\s*)fc_lang=(zh|en)\b/i);
  if (m) return m[1].toLowerCase();
  const accept = (request.headers.get("Accept-Language") || "").toLowerCase();
  if (accept) {
    const zhIdx = accept.search(/\bzh(?:-|\b)/);
    const enIdx = accept.search(/\ben(?:-|\b)/);
    if (enIdx !== -1 && (zhIdx === -1 || enIdx < zhIdx)) return "en";
    if (zhIdx !== -1) return "zh";
  }
  return "zh";
}

function localizedRedirect(lang, targetPath, search) {
  const cleanTarget = targetPath === "/" ? `/${lang}/` : `/${lang}${targetPath}`;
  return new Response(null, {
    status: 302,
    headers: {
      Location: cleanTarget + (search || ""),
      "Cache-Control": "no-store",
      Vary: "Cookie, Accept-Language",
    },
  });
}

const PRICE_COLUMNS = new Set(["open", "high", "low", "close"]);
const ARRAY_COLUMNS = [
  "open",
  "high",
  "low",
  "close",
  "volume",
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
  "is_closed",
];

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const clean = url.pathname.replace(/\/+$/, "") || "/";

    if (clean === "/api/timeline") {
      const res = await env.ASSETS.fetch(new Request(new URL("/_meta/timeline.json", url)));
      if (!res.ok) return json({ ok: false, error: "timeline payload missing; run make cf-supabase-deploy or make cf-worker-deploy" }, 404);
      return new Response(res.body, {
        status: 200,
        headers: { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" },
      });
    }

    if (clean === "/web/points.html" || clean === "/points.html") {
      const market = url.searchParams.get("market") || "";
      const lang = detectPreferredLang(request);
      return localizedRedirect(lang, LEGACY_MARKET[market] || "/spy", "");
    }

    // Parse optional /zh/... or /en/... language prefix
    let pageLang = null;
    let routePath = clean;
    const langMatch = clean.match(/^\/(zh|en)(\/.*)?$/i);
    if (langMatch) {
      pageLang = langMatch[1].toLowerCase();
      routePath = (langMatch[2] || "/").replace(/\/+$/, "") || "/";
    }

    if (LEGACY[routePath]) {
      const lang = pageLang || detectPreferredLang(request);
      return localizedRedirect(lang, LEGACY[routePath], url.search);
    }

    if (ASSET_FILES.has(clean) || ASSET_DIRS.some((d) => clean.startsWith(d))) {
      const res = await env.ASSETS.fetch(new Request(new URL(`/web${clean}`, url), request));
      const headers = new Headers(res.headers);
      headers.set("Cache-Control", "no-store, no-cache, must-revalidate");
      return new Response(res.body, { status: res.status, headers });
    }

    if (PAGES[routePath]) {
      if (!pageLang) {
        return localizedRedirect(detectPreferredLang(request), routePath, url.search);
      }
      const res = await env.ASSETS.fetch(new Request(new URL(PAGES[routePath], url), request));
      const headers = new Headers(res.headers);
      headers.set("Cache-Control", "no-store, no-cache, must-revalidate");
      headers.set("Content-Language", pageLang === "zh" ? "zh-CN" : "en");
      return new Response(res.body, { status: res.status, headers });
    }

    if (!clean.startsWith("/api/")) {
      return env.ASSETS.fetch(request);
    }

    const db = createDb(env);
    try {
      const api = clean.match(/^\/api\/cross\/([\w-]+)$/);
      if (api) {
        const market = MARKET_BY_SLUG[api[1]];
        if (!market) return json({ ok: false, error: "unknown market" }, 404);
        if (request.method === "POST") {
          const force = url.searchParams.get("force") === "1" || url.searchParams.get("refresh") === "1";
          const refRes = await refreshFromYahoo(db, env, url, force, market);
          if (!refRes.ok) return refRes;
          const refPayload = await refRes.json().catch(() => null);
          if (refPayload && refPayload.cached) {
            return json({ ok: true, cached: true, market });
          }
          const updatedDoc = await loadMarket(db, env, url, market);
          if (!updatedDoc) return json({ ok: false, error: `no rows for ${market}` }, 404);
          return json({ ok: true, cached: false, ...updatedDoc });
        }
        const doc = await loadMarket(db, env, url, market);
        if (!doc) return json({ ok: false, error: `no rows for ${market}; run sync first` }, 404);
        return json(doc);
      }

      const agentApi = clean.match(/^\/api\/agent\/([a-z0-9_-]+)$/);
      if (agentApi) {
        const doc = await loadAgentEval(db, agentApi[1]);
        if (!doc) return json({ ok: false, error: `no agent rows for ${agentApi[1]}; run sync first` }, 404);
        return json(doc);
      }

      if (clean === "/api/state") return await getDbState(db);

      if (clean === "/api/chat/threads") return await chatThreads(db, url);

      if (clean === "/api/chat/messages") return await chatMessages(db, url);

      if (clean === "/api/ingest") {
        if (request.method !== "POST") return json({ ok: false, error: "POST only" }, 405);
        return await ingest(request, db, env);
      }

      if (clean === "/api/refresh" || clean === "/api/fetch") {
        const force = url.searchParams.get("force") === "1";
        const market = url.searchParams.get("market") || url.searchParams.get("scope") || "";
        return await refreshFromYahoo(db, env, url, force, market);
      }

      if (clean === "/api/news") {
        const market = url.searchParams.get("market") || "ndx";
        const limit = Math.max(10, Math.min(Number(url.searchParams.get("limit") || 50) || 50, 120));
        return await loadNewsBundle(db, env, url, { market, limit, cached: true });
      }

      if (clean === "/api/news/refresh") {
        const force = url.searchParams.get("force") === "1";
        const market = url.searchParams.get("market") || "ndx";
        const limit = Math.max(10, Math.min(Number(url.searchParams.get("limit") || 50) || 50, 120));
        return await refreshNews(db, env, url, { force, market, limit });
      }

      if (clean === "/api/signal-detail") {
        const market = MARKET_BY_SLUG[url.searchParams.get("market") || "ndx"] || "ndx";
        const dateStr = (url.searchParams.get("date") || "").slice(0, 10);
        const usDateStr = (url.searchParams.get("us_date") || "").slice(0, 10) || null;
        if (!/^\d{4}-\d{2}-\d{2}$/.test(dateStr)) return json({ ok: false, error: "invalid date" }, 400);
        return await loadSignalDetail(db, env, url, { market, dateStr, usDateStr });
      }

      if (clean === "/api/extended-hours") {
        const market = (url.searchParams.get("market") || "spy").toLowerCase();
        return await fetchExtendedHoursResponse(market);
      }

      const stockApi = clean.match(/^\/api\/([a-z0-9.]+)$/i);
      if (stockApi) {
        const rawKey = stockApi[1].toLowerCase();
        const stockSlug = rawKey === "minimax"
          ? "minimax"
          : (rawKey === "changjiang" || rawKey === "600900")
            ? "changjiang"
            : resolveStockSlug(stockApi[1]);
        if (stockSlug) {
          const auto = url.searchParams.get("auto") === "1" && url.searchParams.get("force") !== "1" && url.searchParams.get("refresh") !== "1";
          const force = !auto && (url.searchParams.get("refresh") === "1" || url.searchParams.get("force") === "1" || request.method === "POST");
          return await loadStockForecast(db, env, url, stockSlug, { force, auto });
        }
      }

      return env.ASSETS.fetch(request);
    } finally {
      const closing = db.close();
      if (ctx && typeof ctx.waitUntil === "function") ctx.waitUntil(closing);
      else await closing;
    }
  },
};

// ------------------------------------------------------------------ utilities

function redirect(location) {
  return new Response(null, { status: 301, headers: { Location: location, "Cache-Control": "no-store" } });
}

function json(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" },
  });
}

/**
 * Python's round(value, digits): correctly-rounded decimal, ties to even.
 * `Math.round(x * 10**d)` is not the same thing — it rounds the scaled binary
 * product, which drifts by one cent on values such as 2941.115.
 */
function rnd(value, digits) {
  if (value === null || value === undefined) return null;
  const x = Number(value);
  if (!Number.isFinite(x)) return null;
  const negative = x < 0;
  const abs = Math.abs(x);
  const text = abs.toFixed(digits + 25);
  const dot = text.indexOf(".");
  const integerPart = text.slice(0, dot);
  const fraction = text.slice(dot + 1);
  const head = fraction.slice(0, digits);
  const rest = fraction.slice(digits);
  let scaled = BigInt(integerPart + head);
  const first = rest[0] || "0";
  const tail = rest.slice(1);
  let roundUp = false;
  if (first > "5") roundUp = true;
  else if (first === "5") {
    if (tail.replace(/0+$/, "") !== "") roundUp = true;
    else roundUp = scaled % 2n === 1n;
  }
  if (roundUp) scaled += 1n;
  const out = Number(scaled) / 10 ** digits;
  return negative ? -out : out;
}

/** math.fsum: exactly-rounded float summation (Python's `statistics.fmean` uses it). */
function fsum(values) {
  const partials = [];
  for (let value of values) {
    let x = Number(value);
    let index = 0;
    for (let j = 0; j < partials.length; j += 1) {
      let y = partials[j];
      if (Math.abs(x) < Math.abs(y)) {
        const swap = x;
        x = y;
        y = swap;
      }
      const hi = x + y;
      const lo = y - (hi - x);
      if (lo !== 0) {
        partials[index] = lo;
        index += 1;
      }
      x = hi;
    }
    partials.length = index;
    partials.push(x);
  }
  let n = partials.length - 1;
  let hi = partials[n] ?? 0;
  let lo = 0;
  while (n > 0) {
    const x = hi;
    n -= 1;
    hi = x + partials[n];
    lo = partials[n] - (hi - x);
    if (lo !== 0) break;
  }
  if (n > 0 && ((lo < 0 && partials[n - 1] < 0) || (lo > 0 && partials[n - 1] > 0))) {
    const y = lo * 2;
    const x = hi + y;
    if (y === x - hi) hi = x;
  }
  return hi;
}

function mean(values) {
  return values.length ? fsum(values) / values.length : null;
}

function sum(values) {
  return values.reduce((acc, value) => acc + value, 0);
}

function daysAgoStr(days) {
  return new Date(Date.now() - days * 86400 * 1000).toISOString().slice(0, 10);
}

function timingSafeEqualStr(a, b) {
  const enc = new TextEncoder();
  const ba = enc.encode(String(a || ""));
  const bb = enc.encode(String(b || ""));
  if (ba.length !== bb.length) return false;
  let diff = 0;
  for (let i = 0; i < ba.length; i += 1) diff |= ba[i] ^ bb[i];
  return diff === 0;
}

async function assetJson(env, url, path) {
  const res = await env.ASSETS.fetch(new Request(new URL(path, url)));
  if (!res.ok) return null;
  return res.json();
}

// ------------------------------------------------------------------ /api/cross

async function loadMarket(db, env, url, market) {
  const instrument = INSTRUMENT[market];
  const rows = await db.all(
    `SELECT s.*, b.open, b.high, b.low, b.close, b.volume,
            COALESCE(b.is_closed, 1) AS is_closed,
            COALESCE(NULLIF(s.fetched_at, ''), b.fetched_at, '') AS eff_fetched_at
     FROM signals s
     LEFT JOIN bars b ON b.symbol = ? AND b.date = s.date
     WHERE s.market = ?
     ORDER BY s.date ASC`,
    [instrument, market],
  );
  if (!rows.length) return null;

  const meta = (await assetJson(env, url, `/_meta/cross-${market}.json`)) || {};
  // Only load `ndx` when actually required (ssec mapping); `spy` never needs `ndx`
  const ndxDoc = market === "ssec" ? await loadMarketRows(db, "ndx") : null;

  const doc = {};
  if (meta.name) doc.name = meta.name;
  doc.instrument = meta.instrument || instrument;
  doc.question = meta.question;
  doc.fetched_at = String(rows[rows.length - 1].eff_fetched_at || "");
  doc.first_session = rows[0].date;
  doc.last_session = rows[rows.length - 1].date;
  doc.time = rows.map((row) => row.date);

  for (const column of ARRAY_COLUMNS) {
    if (!(column in rows[0])) continue;
    const values = rows.map((row) =>
      PRICE_COLUMNS.has(column) && row[column] !== null ? rnd(row[column], 2) : row[column],
    );
    if (values.some((value) => value !== null && value !== undefined)) doc[column] = values;
  }

  // 统一超短线区间收盘命中（主口径，Open[T] 入场 → Close[T..T+2] / Close[T..T+4]）
  const nRows = rows.length;
  const hit13Col = new Array(nRows).fill(null);
  const hit35Col = new Array(nRows).fill(null);
  const hit15Col = new Array(nRows).fill(null);
  const sellHit13Col = new Array(nRows).fill(null);
  const sellHit35Col = new Array(nRows).fill(null);
  const sellHit15Col = new Array(nRows).fill(null);
  for (let i = 0; i <= nRows - 5; i += 1) {
    const r0 = rows[i];
    if (r0.outcome === null || r0.outcome === undefined) continue;
    const b0Raw = r0.base_close != null ? r0.base_close : (r0.entry != null ? r0.entry : r0.open);
    if (b0Raw === null || b0Raw === undefined) continue;
    const b0 = Number(b0Raw);
    if (!Number.isFinite(b0) || b0 <= 0) continue;
    const winC = [];
    let okW = true;
    for (let off = 0; off < 5; off += 1) {
      const rw = rows[i + off];
      if (rw.close === null || rw.close === undefined || !Number(rw.is_closed)) {
        okW = false;
        break;
      }
      winC.push(Number(rw.close));
    }
    if (!okW) continue;
    hit13Col[i] = Math.max(winC[0], winC[1], winC[2]) > b0 ? 1 : 0;
    hit35Col[i] = Math.max(winC[2], winC[3], winC[4]) > b0 ? 1 : 0;
    hit15Col[i] = Math.max(...winC) > b0 ? 1 : 0;
    sellHit13Col[i] = Math.min(winC[0], winC[1], winC[2]) < b0 ? 1 : 0;
    sellHit35Col[i] = Math.min(winC[2], winC[3], winC[4]) < b0 ? 1 : 0;
    sellHit15Col[i] = Math.min(...winC) < b0 ? 1 : 0;
  }
  doc.hit_1_3 = hit13Col;
  doc.hit_3_5 = hit35Col;
  doc.hit_1_5 = hit15Col;
  doc.sell_hit_1_3 = sellHit13Col;
  doc.sell_hit_3_5 = sellHit35Col;
  doc.sell_hit_1_5 = sellHit15Col;

  const contexts = meta.contexts || [];
  doc.components = {};
  for (let position = 0; position < contexts.length; position += 1) {
    doc.components[contexts[position].key] = rows.map((row) =>
      unpackSlot(row.factors_packed, position),
    );
  }
  if (market === "ssec") {
    const sellSlot = contexts.length;
    const unpackedSell = rows.map((row) => unpackSlot(row.factors_packed, sellSlot));
    doc.components.sell_composite = unpackedSell.some((v) => v > 0)
      ? unpackedSell
      : rows.map((row) => Number(row.sell_flag || 0));
  } else {
    doc.components.sell_composite = rows.map((row) =>
      row.score !== null && row.score !== undefined && row.sell_threshold !== null && row.sell_threshold !== undefined && Number(row.score) <= Number(row.sell_threshold) ? 1 : 0,
    );
  }
  doc.contexts = contexts;

  const last = rows[rows.length - 1];
  if (market === "ssec") {
    const ssec = ssecSummary(rows, ndxDoc);
    doc.summary = ssec.summary;
    doc.summary_sell = ssecSellSummary(rows);
    doc.bands = ssec.bands;
    if (ssec.reference) doc.reference = ssec.reference;
    doc.signals_seen = ssec.signalsSeen;
    doc.latest = {
      date: last.date,
      open: rnd(last.open, 2),
      high: rnd(last.high, 2),
      low: rnd(last.low, 2),
      close: rnd(last.close, 2),
      volume: last.volume,
      us_date: last.us_date || previousSession(ndxDoc?.time, last.date),
      flag: Number(last.flag || 0),
      sell_flag: Number(last.sell_flag || 0),
      is_closed: Boolean(last.is_closed),
    };
  } else {
    doc.summary = usTally(rows, "flag");
    doc.summary_price_only = usTally(rows, "flag_price_only");
    doc.summary_sell = usSellTally(rows);
    if (meta.calendar) doc.calendar = meta.calendar;
    if (meta.news) {
      doc.news = {
        ...meta.news,
        vetoed_signals: sum(rows.filter((row) => row.outcome !== null).map((row) => Number(row.news_veto || 0))),
      };
    }
    if (meta.context) doc.context = meta.context;
    if (market === "qqq") {
      const spyDoc = await loadMarketRows(db, "spy");
      const refDoc =
        spyDoc && sameArray(spyDoc.time, doc.time)
          ? spyDoc
          : await loadMarketRows(db, "ndx");
      if (refDoc && sameArray(refDoc.time, doc.time)) {
        doc.comparison = comparison(refDoc, doc);
      }
    }
    doc.latest = {
      date: last.date,
      open: rnd(last.open, 2),
      high: rnd(last.high, 2),
      low: rnd(last.low, 2),
      close: rnd(last.close, 2),
      volume: last.volume,
      score: rnd(last.score, 4),
      threshold: rnd(last.threshold, 4),
      sell_threshold: rnd(last.sell_threshold, 4),
      flag: last.flag === null ? 0 : Number(last.flag || 0),
      sell_flag: last.sell_flag === null ? 0 : Number(last.sell_flag || 0),
      flag_price_only: last.flag_price_only === null ? 0 : Number(last.flag_price_only || 0),
      news_veto: Boolean(last.news_veto),
      is_closed: Boolean(last.is_closed),
    };
  }

  if (meta.champion && Array.isArray(meta.champion_time)) {
    const ch = meta.champion;
    const idxByDate = new Map();
    meta.champion_time.forEach((d, idx) => idxByDate.set(d, idx));
    const mapSeries = (arr, fallbackVal) =>
      Array.isArray(arr)
        ? doc.time.map((d, i) => {
            const ci = idxByDate.get(d);
            if (ci !== undefined) return arr[ci];
            return typeof fallbackVal === "function" ? fallbackVal(i) : fallbackVal;
          })
        : [];
    doc.champion = {
      model_version: ch.model_version,
      architecture: ch.architecture,
      p_up_5d: mapSeries(ch.p_up_5d, null),
      p_up_3d: mapSeries(ch.p_up_3d, null),
      p_tp_5d: mapSeries(ch.p_tp_5d, null),
      p_sniper_buy: mapSeries(ch.p_sniper_buy, null),
      buy_flag: mapSeries(ch.buy_flag, (i) => (doc.flag ? Number(doc.flag[i] || 0) : 0)),
      resonance_buy_flag: mapSeries(ch.resonance_buy_flag, (i) => (doc.flag ? Number(doc.flag[i] || 0) : 0)),
      sell_flag: mapSeries(ch.sell_flag, (i) => (doc.sell_flag ? Number(doc.sell_flag[i] || 0) : 0)),
      sniper_buy_flag: mapSeries(ch.sniper_buy_flag, 0),
      sniper_sell_flag: mapSeries(ch.sniper_sell_flag, 0),
      ai_gate_mask: Array.isArray(ch.ai_gate_mask) ? mapSeries(ch.ai_gate_mask, 0) : undefined,
      oos_metrics: ch.oos_metrics || {},
      latest: ch.latest || null,
    };
  }

  return doc;
}

/** Load only the per-session rows (no meta) — used for the NDX cross-reference. */
async function loadMarketRows(db, market) {
  const instrument = INSTRUMENT[market];
  const rows = await db.all(
    `SELECT s.*, b.open, b.high, b.low, b.close, b.volume,
            COALESCE(b.is_closed, 1) AS is_closed
     FROM signals s
     LEFT JOIN bars b ON b.symbol = ? AND b.date = s.date
     WHERE s.market = ?
     ORDER BY s.date ASC`,
    [instrument, market],
  );
  if (!rows.length) return null;
  const doc = {
    instrument,
    time: rows.map((row) => row.date),
    flag: rows.map((row) => row.flag),
    flag_price_only: rows.map((row) => row.flag_price_only),
    outcome: rows.map((row) => row.outcome),
    hit3: rows.map((row) => row.hit3),
    close: rows.map((row) => rnd(row.close, 2)),
    entry: rows.map((row) => row.entry),
    target: rows.map((row) => row.target),
    peak: rows.map((row) => rnd(row.peak, 2)),
    score: rows.map((row) => row.score),
    summary: usTally(rows, "flag"),
  };
  return doc;
}

function sameArray(a, b) {
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) if (a[i] !== b[i]) return false;
  return true;
}

function previousSession(days, day) {
  if (!days || !days.length) return null;
  let low = 0;
  let high = days.length;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (days[mid] < day) low = mid + 1;
    else high = mid;
  }
  return low > 0 ? days[low - 1] : null;
}

function usTally(rows, flagColumn) {
  const resolved = rows.filter((row) => row.outcome !== null && row.outcome !== undefined);

  const split = (sample) => {
    if (!sample.length) return { hit3: null, hit45: null, miss: null };
    const three = sample.filter((row) => Number(row.hit3) === 1).length / sample.length;
    const later = sample.filter((row) => Number(row.outcome) === 1 && row.hit3 != null && Number(row.hit3) === 0).length / sample.length;
    return { hit3: rnd(three, 4), hit45: rnd(later, 4), miss: rnd(1 - three - later, 4) };
  };

  const flagged = resolved.filter((row) => Number(row[flagColumn] || 0));
  const held = resolved.filter((row) => row.date >= HOLDOUT);
  const heldFlag = held.filter((row) => Number(row[flagColumn] || 0));
  const fSplit = split(flagged);
  const bSplit = split(resolved);

  return {
    n: resolved.length,
    base_rate: resolved.length ? rnd(mean(resolved.map((row) => Number(row.outcome))) , 4) : null,
    flagged: flagged.length,
    hit: flagged.length ? rnd(mean(flagged.map((row) => Number(row.outcome))), 4) : null,
    holdout_n: held.length,
    holdout_base_rate: held.length ? rnd(mean(held.map((row) => Number(row.outcome))), 4) : null,
    holdout_flagged: heldFlag.length,
    holdout_hit: heldFlag.length ? rnd(mean(heldFlag.map((row) => Number(row.outcome))), 4) : null,
    hit3: fSplit.hit3,
    hit45: fSplit.hit45,
    miss: fSplit.miss,
    base3: bSplit.hit3,
    base45: bSplit.hit45,
    holdout_from: HOLDOUT,
  };
}

function usSellTally(rows) {
  const usable = rows.filter((row) => row.base_close != null && row.close5 != null);
  const down5 = (row) => (Number(row.close5) < Number(row.base_close) ? 1 : 0);
  const down3 = (row) => (row.close3 != null && Number(row.close3) < Number(row.base_close) ? 1 : 0);
  const split = (sample) => {
    if (!sample.length) return { hit3: null, hit45: null, miss: null };
    const three = sample.filter((row) => down3(row) === 1).length / sample.length;
    const later = sample.filter((row) => down5(row) === 1 && down3(row) === 0).length / sample.length;
    return { hit3: rnd(three, 4), hit45: rnd(later, 4), miss: rnd(1 - three - later, 4) };
  };
  const flagged = usable.filter((row) => Number(row.sell_flag || 0));
  const held = usable.filter((row) => row.date >= HOLDOUT);
  const heldFlag = held.filter((row) => Number(row.sell_flag || 0));
  const fSplit = split(flagged);
  const bSplit = split(usable);
  return {
    n: usable.length,
    base_rate: usable.length ? rnd(mean(usable.map(down5)), 4) : null,
    flagged: flagged.length,
    hit: flagged.length ? rnd(mean(flagged.map(down5)), 4) : null,
    holdout_n: held.length,
    holdout_base_rate: held.length ? rnd(mean(held.map(down5)), 4) : null,
    holdout_flagged: heldFlag.length,
    holdout_hit: heldFlag.length ? rnd(mean(heldFlag.map(down5)), 4) : null,
    hit3: fSplit.hit3,
    hit45: fSplit.hit45,
    miss: fSplit.miss,
    base3: bSplit.hit3,
    base45: bSplit.hit45,
    holdout_from: HOLDOUT,
  };
}

function ssecSellSummary(rows) {
  const n = rows.length;
  const pair = (i) => {
    const r = rows[i];
    const base = r.base_close != null ? Number(r.base_close) : (r.close != null ? Number(r.close) : null);
    const c3 = r.close3 != null ? Number(r.close3) : (i + 3 < n && rows[i + 3].close != null ? Number(rows[i + 3].close) : null);
    const c5 = r.close5 != null ? Number(r.close5) : (i + 5 < n && rows[i + 5].close != null ? Number(rows[i + 5].close) : null);
    if (base == null || c5 == null) return null;
    return [base, c3 != null ? c3 : base, c5];
  };
  const split = (indices) => {
    if (!indices.length) return { hit3: null, hit45: null, miss: null };
    let three = 0;
    let later = 0;
    for (const i of indices) {
      const p = pair(i);
      if (!p) continue;
      if (p[1] < p[0]) three += 1;
      else if (p[2] < p[0]) later += 1;
    }
    const t = three / indices.length;
    const l = later / indices.length;
    return { hit3: rnd(t, 4), hit45: rnd(l, 4), miss: rnd(1 - t - l, 4) };
  };
  const win = (low) => {
    const usable = [];
    rows.forEach((r, i) => {
      if (r.date >= low && r.outcome != null && pair(i) != null) usable.push(i);
    });
    const chosen = usable.filter((i) => Number(rows[i].sell_flag || 0));
    const base = usable.length ? rnd(mean(usable.map((i) => (pair(i)[2] < pair(i)[0] ? 1 : 0))), 4) : null;
    const hit = chosen.length ? rnd(mean(chosen.map((i) => (pair(i)[2] < pair(i)[0] ? 1 : 0))), 4) : null;
    const cs = split(chosen);
    const us = split(usable);
    return {
      sessions: usable.length,
      signals: chosen.length,
      hit,
      base_rate: base,
      lift: hit == null || base == null ? null : rnd(hit - base, 4),
      hit3: cs.hit3,
      hit45: cs.hit45,
      miss: cs.miss,
      base3: us.hit3,
      base45: us.hit45,
    };
  };
  return { all: win("1900"), holdout: win(HOLDOUT), holdout_from: HOLDOUT };
}

function ssecSummary(rows, ndxDoc) {
  const n = rows.length;

  const hit3At = (index) => {
    const row = rows[index];
    if (row.hit3 !== null && row.hit3 !== undefined) return Number(row.hit3) === 1;
    if (index + 3 < n && row.close !== null && rows[index + 3].close !== null) {
      return Number(rows[index + 3].close) > Number(row.close);
    }
    return false;
  };

  const hit5At = (index) => {
    const row = rows[index];
    if (row.outcome !== null && row.outcome !== undefined) return Number(row.outcome) === 1;
    if (index + 5 < n && row.close !== null && rows[index + 5].close !== null) {
      return Number(rows[index + 5].close) > Number(row.close);
    }
    return false;
  };

  const split = (indices) => {
    if (!indices.length) return { hit3: null, hit45: null, miss: null };
    const three = indices.filter((index) => hit3At(index)).length / indices.length;
    const later = indices.filter((index) => !hit3At(index) && hit5At(index)).length / indices.length;
    return { hit3: rnd(three, 4), hit45: rnd(later, 4), miss: rnd(1 - three - later, 4) };
  };

  const windowSummary = (low) => {
    const usable = [];
    rows.forEach((row, index) => {
      if (row.date >= low && row.outcome !== null && row.outcome !== undefined) usable.push(index);
    });
    const chosen = usable.filter((index) => Number(rows[index].flag || 0));
    const base = usable.length ? rnd(mean(usable.map((index) => Number(rows[index].outcome))), 4) : null;
    const hit = chosen.length ? rnd(mean(chosen.map((index) => Number(rows[index].outcome))), 4) : null;
    const cSplit = split(chosen);
    const uSplit = split(usable);
    return {
      sessions: usable.length,
      signals: chosen.length,
      hit,
      base_rate: base,
      lift: hit === null || base === null ? null : rnd(hit - base, 4),
      hit3: cSplit.hit3,
      hit45: cSplit.hit45,
      miss: cSplit.miss,
      base3: uSplit.hit3,
      base45: uSplit.hit45,
    };
  };

  const bands = [];
  let reference = null;
  if (ndxDoc && ndxDoc.time && ndxDoc.time.length && ndxDoc.score) {
    const usDays = ndxDoc.time;
    const usScores = ndxDoc.score;
    const scored = [];
    for (const row of rows) {
      if (!Number(row.flag || 0) || row.outcome === null || row.outcome === undefined) continue;
      const pos = row.us_date
        ? Math.min(upperBound(usDays, String(row.us_date)), usDays.length - 1)
        : Math.max(0, lowerBound(usDays, String(row.date)) - 1);
      if (pos >= 0 && pos < usScores.length && usScores[pos] !== null && usScores[pos] !== undefined) {
        scored.push([Number(usScores[pos]), Number(row.outcome)]);
      }
    }
    if (scored.length) {
      const ordered = scored.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      const size = Math.floor(ordered.length / 10);
      if (size > 0) {
        for (let band = 0; band < 10; band += 1) {
          const chunk = band < 9 ? ordered.slice(band * size, (band + 1) * size) : ordered.slice(9 * size);
          bands.push({ band: band + 1, hit: rnd(mean(chunk.map(([, hit]) => hit)), 4) });
        }
      }
    }
    const ns = ndxDoc.summary || {};
    if (ns.hit !== null && ns.hit !== undefined && ns.base_rate !== null && ns.base_rate !== undefined) {
      reference = {
        instrument: "^NDX",
        signals: ns.flagged,
        hit: ns.hit,
        base_rate: ns.base_rate,
        lift: rnd(ns.hit - ns.base_rate, 4),
        holdout_signals: ns.holdout_flagged,
        holdout_hit: ns.holdout_hit,
        holdout_base_rate: ns.holdout_base_rate,
        holdout_lift:
          ns.holdout_hit !== null && ns.holdout_hit !== undefined &&
          ns.holdout_base_rate !== null && ns.holdout_base_rate !== undefined
            ? rnd(ns.holdout_hit - ns.holdout_base_rate, 4)
            : null,
      };
    }
  }

  return {
    summary: {
      all: windowSummary("1900"),
      holdout: windowSummary(HOLDOUT),
      holdout_from: HOLDOUT,
    },
    bands,
    reference,
    signalsSeen: rows.filter((row) => Number(row.flag || 0)).length,
  };
}

function instrumentRow(doc) {
  const summary = doc.summary;
  const hit = summary.hit;
  const base = summary.base_rate;
  const heldHit = summary.holdout_hit;
  const heldBase = summary.holdout_base_rate;
  return {
    instrument: doc.instrument,
    signals: summary.flagged,
    precision: hit,
    base_rate: base,
    lift: hit === null || base === null ? null : rnd(hit - base, 4),
    holdout_signals: summary.holdout_flagged,
    holdout_precision: heldHit,
    holdout_base_rate: heldBase,
    holdout_lift: heldHit === null || heldBase === null ? null : rnd(heldHit - heldBase, 4),
  };
}

function comparison(primary, other) {
  const disagreements = [];
  for (let index = 0; index < primary.time.length; index += 1) {
    if (!Number(primary.flag[index] || 0)) continue;
    if (primary.outcome[index] == null || other.outcome[index] == null) continue;
    if (Number(primary.outcome[index]) === Number(other.outcome[index])) continue;
    disagreements.push({
      date: primary.time[index],
      target: primary.target[index],
      a_return: rnd(Number(primary.peak[index]) / Number(primary.entry[index]) - 1, 6),
      b_return: rnd(Number(other.peak[index]) / Number(other.entry[index]) - 1, 6),
      a_hit: primary.outcome[index],
      b_hit: other.outcome[index],
    });
  }
  return {
    a: primary.instrument,
    b: other.instrument,
    rows: [instrumentRow(primary), instrumentRow(other)],
    same_days: sameArray(primary.time, other.time),
    same_flags: sameArray(primary.flag, other.flag),
    disagreements,
  };
}

// ------------------------------------------------------------------ /api/agent

async function loadAgentEval(db, dataset) {
  const rows = await db.all(
    "SELECT * FROM agent_eval WHERE dataset = ? ORDER BY as_of ASC, horizon ASC, question_id ASC",
    [dataset],
  );
  if (!rows.length) return null;

  const first = rows[0];
  const generatedAt = String(first.generated_at || "");
  const configModel = String(first.config_model || "");
  const mergedList = String(first.models_merged || "").split(",").filter(Boolean);

  const questionMeta = {};
  const answers = {};
  const telemetry = {};

  for (const row of rows) {
    const qid = String(row.question_id);
    const predictor = String(row.predictor);
    if (!(qid in questionMeta)) {
      questionMeta[qid] = {
        as_of: row.as_of,
        as_of_close: row.as_of_close,
        family: row.family,
        horizon: Number(row.horizon),
        outcome: Number(row.outcome),
        resolve_session: row.resolve_session,
        symbol: row.symbol,
        text: row.question_text,
        threshold: Number(row.threshold),
      };
    }
    answers[predictor] = answers[predictor] || {};
    if (!(predictor in telemetry)) telemetry[predictor] = row;
    if (row.probability !== null && row.probability !== undefined) {
      answers[predictor][qid] = Number(row.probability);
    }
  }

  const bench = Object.keys(questionMeta);
  const alive = Object.values(answers).filter((item) => Object.keys(item).length).map((item) => new Set(Object.keys(item)));
  let shared = alive.length ? [...alive[0]].filter((qid) => alive.every((set) => set.has(qid))) : [];
  shared.sort((a, b) => {
    const ra = questionMeta[a].resolve_session;
    const rb = questionMeta[b].resolve_session;
    if (ra !== rb) return ra < rb ? -1 : 1;
    return a < b ? -1 : a > b ? 1 : 0;
  });

  const outcomes = {};
  for (const qid of shared) outcomes[qid] = questionMeta[qid].outcome;

  const predictors = {};
  for (const name of Object.keys(answers).sort()) {
    const ans = answers[name];
    const tel = telemetry[name];
    if (!Object.keys(ans).length || !shared.length) {
      predictors[name] = {
        brier: null,
        log_loss: null,
        ece: null,
        hit_direction: null,
        mean_probability: null,
        observed_rate: Object.keys(outcomes).length ? rnd(mean(Object.values(outcomes)), 4) : null,
        cost_usd_total: Number(tel.cost_usd_total || 0),
        cost_usd_per_forecast: tel.cost_usd_per_forecast,
        latency_p50_s: tel.latency_p50_s,
        latency_p95_s: tel.latency_p95_s,
        tool_calls_mean: Number(tel.tool_calls_mean || 0),
        gate_hits: Number(tel.gate_hits || 0),
        failures: Number(tel.failures || 0),
        reliability: [],
        answers: {},
        pairs: {},
        by_family: {},
        n: 0,
      };
      continue;
    }

    const pairs = shared.map((qid) => [ans[qid], questionMeta[qid].outcome]);
    const families = [...new Set(shared.map((qid) => questionMeta[qid].family))].sort();
    const byFamily = {};
    for (const family of families) {
      const sample = shared
        .filter((qid) => questionMeta[qid].family === family)
        .map((qid) => [ans[qid], questionMeta[qid].outcome]);
      if (sample.length) {
        byFamily[family] = {
          n: sample.length,
          brier: rnd(brier(sample), 4),
          observed: rnd(mean(sample.map(([, outcome]) => outcome)), 3),
        };
      }
    }

    const answersRounded = {};
    for (const qid of Object.keys(ans)) answersRounded[qid] = rnd(ans[qid], 6);
    const pairsRounded = {};
    for (const qid of shared) pairsRounded[qid] = rnd(ans[qid], 6);

    predictors[name] = {
      brier: rnd(brier(pairs), 4),
      log_loss: rnd(logLoss(pairs), 4),
      ece: rnd(ece(pairs), 4),
      hit_direction: rnd(mean(pairs.map(([p, o]) => ((p >= 0.5) === (o === 1) ? 1 : 0))), 4),
      mean_probability: rnd(mean(pairs.map(([p]) => p)), 4),
      observed_rate: rnd(mean(pairs.map(([, o]) => o)), 4),
      cost_usd_total: Number(tel.cost_usd_total || 0),
      cost_usd_per_forecast: tel.cost_usd_per_forecast,
      latency_p50_s: tel.latency_p50_s,
      latency_p95_s: tel.latency_p95_s,
      tool_calls_mean: Number(tel.tool_calls_mean || 0),
      gate_hits: Number(tel.gate_hits || 0),
      failures: Number(tel.failures || 0),
      reliability: reliability(pairs),
      answers: answersRounded,
      pairs: pairsRounded,
      by_family: byFamily,
      n: shared.length,
    };
  }

  let references = {};
  if (shared.length) {
    const half = shared.map((qid) => [0.5, questionMeta[qid].outcome]);
    references = {
      "constant_0.5": { brier: rnd(brier(half), 4), log_loss: rnd(logLoss(half), 4) },
      observed_rate: rnd(mean(shared.map((qid) => questionMeta[qid].outcome)), 4),
    };
  }

  const modes = [...new Set(Object.values(questionMeta).map((item) => item.family))].sort();
  return {
    n: shared.length,
    scored_on_shared: shared.length,
    generated_at: generatedAt,
    bench,
    questions: shared,
    outcomes,
    question_meta: questionMeta,
    predictors,
    references,
    config: {
      symbol: String(first.symbol || "^VXN"),
      limit: bench.length,
      modes,
      model: configModel,
      models_merged: mergedList,
    },
  };
}

function brier(pairs) {
  return sum(pairs.map(([p, o]) => (p - o) ** 2)) / pairs.length;
}

function logLoss(pairs) {
  let total = 0;
  for (const [p, o] of pairs) {
    const clipped = Math.min(Math.max(p, 1e-6), 1 - 1e-6);
    total += -(o * Math.log(clipped) + (1 - o) * Math.log(1 - clipped));
  }
  return total / pairs.length;
}

function reliability(pairs, bins = 5) {
  const table = [];
  for (let index = 0; index < bins; index += 1) {
    const low = index / bins;
    const high = (index + 1) / bins;
    const bucket = pairs.filter(
      ([p]) => (low <= p && p < high) || (index === bins - 1 && p === 1.0),
    );
    if (!bucket.length) continue;
    table.push({
      bin: `${low.toFixed(1)}-${high.toFixed(1)}`,
      n: bucket.length,
      mean_predicted: rnd(mean(bucket.map(([p]) => p)), 4),
      observed: rnd(mean(bucket.map(([, o]) => o)), 4),
    });
  }
  return table;
}

function ece(pairs, bins = 5) {
  const table = reliability(pairs, bins);
  if (!table.length) return null;
  const total = sum(table.map((row) => row.n));
  return sum(table.map((row) => (row.n / total) * Math.abs(row.mean_predicted - row.observed)));
}

// ------------------------------------------------------------------ state / chat

async function getDbState(db) {
  try {
    const [marketRows, barRows, newsRows, newsLabelRows, agentRows, chatRows] = await db.batch([
      {
        sql: `SELECT s.market,
                COUNT(*) AS cnt,
                MAX(s.date) AS max_date,
                MIN(CASE WHEN s.outcome IS NULL THEN s.date END) AS first_unresolved,
                MAX(s.fetched_at) AS fetched_at,
                SUM(CASE WHEN COALESCE(b.is_closed, 1) = 0 THEN 1 ELSE 0 END) AS unclosed_count
         FROM signals s
         LEFT JOIN bars b ON b.symbol = CASE s.market WHEN 'ndx' THEN '^NDX' WHEN 'spy' THEN 'SPY' WHEN 'qqq' THEN 'QQQ' WHEN 'minimax' THEN '0100.HK' WHEN 'changjiang' THEN '600900.SS' WHEN 'xiangnong' THEN '300475.SZ' WHEN 'haiguang' THEN '688041.SS' WHEN 'changxin' THEN '688825.SS' WHEN 'jushi' THEN '600176.SS' WHEN 'shuguang' THEN '603019.SS' WHEN 'hudian' THEN '002463.SZ' WHEN 'tongfu' THEN '002156.SZ' WHEN 'baiwei' THEN '688525.SS' WHEN 'zhaoshang' THEN '601872.SS' WHEN 'zhaoyi' THEN '603986.SS' WHEN 'dongshan' THEN '002384.SZ' WHEN 'lixun' THEN '002475.SZ' WHEN 'pengding' THEN '002938.SZ' WHEN 'shenghong' THEN '300476.SZ' WHEN 'jiuan' THEN '002432.SZ' WHEN 'jingce' THEN '300567.SZ' WHEN 'changdian' THEN '600584.SS' WHEN 'saiwei' THEN '300456.SZ' WHEN 'changshan' THEN '000158.SZ' WHEN 'wangsu' THEN '300017.SZ' WHEN 'sanhua' THEN '002050.SZ' WHEN 'guojifucai' THEN '301526.SZ' WHEN 'fenghua' THEN '000636.SZ' ELSE '000001.SS' END
                          AND b.date = s.date
         GROUP BY s.market`,
      },
      { sql: "SELECT symbol, COUNT(*) AS cnt, MAX(date) AS max_date FROM bars GROUP BY symbol" },
      { sql: "SELECT COUNT(*) AS cnt, MAX(as_of) AS max_as_of FROM news" },
      { sql: "SELECT COUNT(*) AS cnt, MAX(as_of) AS max_as_of, MAX(generated_at) AS max_generated_at FROM news_labels" },
      { sql: "SELECT dataset, COUNT(*) AS cnt, MAX(generated_at) AS generated_at FROM agent_eval GROUP BY dataset" },
      { sql: "SELECT COUNT(*) AS cnt, MAX(created_at) AS max_created_at FROM chat_messages" },
    ]);

    const markets = {};
    for (const row of marketRows) {
      markets[row.market] = {
        count: row.cnt,
        max_date: row.max_date,
        first_unresolved: row.first_unresolved,
        fetched_at: row.fetched_at,
        unclosed_count: row.unclosed_count ?? 0,
      };
    }
    const bars = {};
    for (const row of barRows) bars[row.symbol] = { count: row.cnt, max_date: row.max_date };
    const news = newsRows[0] ?? { cnt: 0, max_as_of: null };
    const news_labels = newsLabelRows[0] ?? { cnt: 0, max_as_of: null, max_generated_at: null };
    const agents = {};
    for (const row of agentRows) agents[row.dataset] = { count: row.cnt, generated_at: row.generated_at };
    const chat = chatRows[0] ?? { cnt: 0, max_created_at: null };

    return json({ ok: true, backend: db.backend, markets, bars, news, news_labels, agents, chat });
  } catch (err) {
    return json({ ok: false, error: String(err && err.message ? err.message : err) }, 500);
  }
}

async function chatThreads(db, url) {
  const market = url.searchParams.get("market") || "ndx";
  try {
    const threads = await db.all(
      `SELECT thread_id, market, MAX(as_of) AS as_of, MIN(created_at) AS created_at,
              MAX(created_at) AS updated_at, COUNT(*) AS message_count
       FROM chat_messages WHERE market = ?
       GROUP BY thread_id, market ORDER BY updated_at DESC, thread_id DESC LIMIT 20`,
      [market],
    );
    let messages = [];
    if (threads.length) {
      messages = await db.all(
        "SELECT thread_id, seq, market, as_of, role, model, stance, content, created_at FROM chat_messages WHERE thread_id = ? ORDER BY seq ASC",
        [threads[0].thread_id],
      );
    }
    return json({
      ok: true,
      market,
      context: await chatContext(db, market),
      threads,
      active_thread_id: threads.length ? threads[0].thread_id : null,
      messages,
    });
  } catch (err) {
    return json({ ok: false, error: String(err && err.message ? err.message : err) }, 500);
  }
}

async function chatMessages(db, url) {
  const threadId = url.searchParams.get("thread_id") || "";
  if (!threadId) return json({ ok: true, thread_id: "", messages: [] });
  const messages = await db.all(
    "SELECT thread_id, seq, market, as_of, role, model, stance, content, created_at FROM chat_messages WHERE thread_id = ? ORDER BY seq ASC",
    [threadId],
  );
  return json({ ok: true, thread_id: threadId, messages });
}

/** Short market snapshot for the group-chat side panel (the full Python builder is not portable). */
function fmtPrice(value) {
  return value === null || value === undefined ? "-" : Number(value).toFixed(2);
}

async function chatContext(db, market) {
  const instrument = INSTRUMENT[market] || INSTRUMENT.ndx;
  try {
    const [[bars, sigRows, recentNews], crossAssets] = await Promise.all([
      db.batch([
        { sql: "SELECT date, open, high, low, close, is_closed FROM bars WHERE symbol = ? ORDER BY date DESC LIMIT 2", params: [instrument] },
        { sql: "SELECT date, flag, score, threshold FROM signals WHERE market = ? ORDER BY date DESC LIMIT 1", params: [market] },
        { sql: "SELECT published_at, title FROM news WHERE doc_id != '' ORDER BY substr(published_at,1,10) DESC, published_at DESC LIMIT 5" },
      ]),
      crossAssetsSnapshot(db),
    ]);
    const signal = sigRows[0];
    if (!bars.length) {
      return { market, symbol: instrument, as_of: "", text: `标的：${instrument}\n暂无行情数据。` };
    }
    const latest = bars[0];
    const prev = bars[1];
    const change = prev && prev.close ? latest.close / prev.close - 1 : 0;
    const pct = `${change >= 0 ? "+" : ""}${(change * 100).toFixed(2)}%`;
    const signalLine = signal
      ? `量化因子参考：${Number(signal.flag || 0) ? "触发买入信号 (BUY)" : "观望 / 无信号 (NO SIGNAL)"}` +
        (signal.score !== null && signal.threshold !== null
          ? `（合成得分 ${Number(signal.score).toFixed(3)} / 阈值 ${Number(signal.threshold).toFixed(3)}）`
          : "")
      : "";
    const shortNames = {
      "^TNX": "10Y美债 ^TNX",
      TLT: "20Y+美债 TLT",
      "DX-Y.NYB": "美元 DXY",
      "HYG/TLT": "信用 HYG/TLT",
      "^VIX": "恐慌 VIX",
    };
    const assetParts = (crossAssets || []).slice(0, 5).map((a) => {
      const name = shortNames[a.symbol] || a.symbol;
      if (a.unit === "diff") {
        const c5 = a.chg_5d != null ? `${a.chg_5d >= 0 ? "+" : ""}${Math.round(a.chg_5d * 100)}bp` : "—";
        const c20 = a.chg_20d != null ? ` / 20d ${a.chg_20d >= 0 ? "+" : ""}${Math.round(a.chg_20d * 100)}bp` : "";
        return `${name} ${Number(a.close).toFixed(2)}%(5d ${c5}${c20})`;
      }
      const c5 = a.chg_5d != null ? `${a.chg_5d >= 0 ? "+" : ""}${Number(a.chg_5d).toFixed(2)}%` : "—";
      return `${name} ${a.close}(5d ${c5})`;
    });
    const crossLine = assetParts.length
      ? `3. 开盘前跨资产(5因子已收盘前值)：${assetParts.join(" · ")}`
      : "";
    const mechScan = scanKeywords(recentNews.map((n) => String(n.title || "")));
    const cleanRecent = recentNews.filter((n) => !isPureNoiseHeadline(String(n.title || "")));
    const newsLine = recentNews.length
      ? `4. 隔夜事件机制归因（四大家族：${(mechScan.active_families_cn || []).join("、") || "无被迫交易机制"} · 已筛除 ${mechScan.noise_filtered || 0} 条常规杂讯）：` +
        (cleanRecent.length
          ? cleanRecent.map((n) => `[${String(n.published_at || "").slice(0, 10)}] ${String(n.title || "").slice(0, 80)}`).join("；")
          : "近期无明确被迫交易对手方的结构性冲击")
      : "";
    return {
      market,
      symbol: instrument,
      as_of: latest.date,
      text: [
        `【标的】${instrument} · 基准日 ${latest.date}（${Number(latest.is_closed) ? "已收盘" : "盘中未收盘"}）`,
        `1. 当前盘面：收/现价 ${Number(latest.close).toFixed(2)}（当日 ${pct}），开 ${fmtPrice(latest.open)} / 高 ${fmtPrice(latest.high)} / 低 ${fmtPrice(latest.low)}`,
        signalLine ? `2. ${signalLine}` : "",
        crossLine,
        newsLine,
      ]
        .filter(Boolean)
        .join("\n"),
    };
  } catch (err) {
    return { market, symbol: instrument, as_of: "", text: `上下文读取失败：${err.message || err}` };
  }
}

// ------------------------------------------------------------------ ingest

async function ingest(request, db, env) {
  const token = (request.headers.get("Authorization") || "").replace(/^Bearer\s+/i, "");
  if (!env.INGEST_TOKEN) return json({ ok: false, error: "INGEST_TOKEN is not set on the Worker" }, 500);
  if (!timingSafeEqualStr(token, env.INGEST_TOKEN)) return json({ ok: false, error: "bad token" }, 401);

  let body;
  try {
    body = await request.json();
  } catch {
    return json({ ok: false, error: "body must be JSON" }, 400);
  }

  try {
    if (body.op === "state") return getDbState(db);
    if (body.op !== "sql") return json({ ok: false, error: "unknown op" }, 400);
    if (typeof body.sql !== "string") return json({ ok: false, error: "sql must be a string" }, 400);
    if (body.sql.length > 95_000) return json({ ok: false, error: "sql too large; send fewer rows per statement" }, 400);
    if (db.dialect === "postgres" && /^\s*INSERT\s+OR\s+(REPLACE|IGNORE)\b/i.test(body.sql)) {
      return json({ ok: false, error: "Postgres backend active; use scripts/sync_supabase.py or Postgres INSERT ... ON CONFLICT syntax" }, 400);
    }
    if (
      !/^\s*INSERT\s+(OR\s+(REPLACE|IGNORE)\s+)?INTO\s+(bars|signals|news|news_labels|agent_eval|chat_messages)\b/i.test(body.sql)
    ) {
      return json({ ok: false, error: "INSERT only on bars/signals/news/news_labels/agent_eval/chat_messages" }, 400);
    }
    const result = await db.execRaw(body.sql);
    return json({ ok: true, op: "sql", count: result.count ?? null });
  } catch (error) {
    return json({ ok: false, error: String(error && error.message ? error.message : error) }, 400);
  }
}

// ------------------------------------------------------------------ /api/refresh

function tzForSymbol(symbol) {
  if (symbol === "CNY=X") return "Europe/London";
  if (symbol.endsWith(".HK") || symbol === "^HSI") return "Asia/Hong_Kong";
  return symbol.endsWith(".SS") || symbol.endsWith(".SZ") || symbol.endsWith(".EM") ? "Asia/Shanghai" : "America/New_York";
}

function localDateTimeParts(date, timeZone) {
  const parts = new Intl.DateTimeFormat("en-CA", {
    timeZone,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    weekday: "short",
    hour12: false,
  }).formatToParts(date);
  const get = (type) => parts.find((part) => part.type === type)?.value || "00";
  const wd = get("weekday");
  const isWeekday = wd !== "Sat" && wd !== "Sun";
  const hour = Number(get("hour")) % 24;
  const minute = Number(get("minute"));
  return {
    dateStr: `${get("year")}-${get("month")}-${get("day")}`,
    mins: hour * 60 + minute,
    isWeekday,
  };
}

function beijingDateStr(date = new Date()) {
  return localDateTimeParts(date, "Asia/Shanghai").dateStr;
}

function isSessionClosed(sessionDate, tzName = "America/New_York", now = new Date()) {
  const isChina = tzName === "Asia/Shanghai";
  const isHk = tzName === "Asia/Hong_Kong";
  const isLondon = tzName === "Europe/London";
  const targetTz = isChina ? "Asia/Shanghai" : isHk ? "Asia/Hong_Kong" : isLondon ? "Europe/London" : "America/New_York";
  const closeHm = isChina ? 15 * 60 + 5 : isLondon ? 23 * 60 + 55 : 16 * 60 + 15;
  const { dateStr: localDate, mins } = localDateTimeParts(now, targetTz);
  if (sessionDate < localDate) return 1;
  if (sessionDate > localDate) return 0;
  return mins >= closeHm ? 1 : 0;
}

const US_REFRESH_MARKETS = ["ndx", "spy", "qqq"];
const US_REFRESH_SYMBOLS = [
  "^NDX", "QQQ", "SPY",
  "^TNX", "DX-Y.NYB", "HYG", "TLT", "^VIX", "^VXN",
  "SHY", "USO", "GC=F", "^SKEW", "SH", "SDS", "PSQ", "QID",
];
const SSEC_REFRESH_MARKETS = ["ssec"];
const SSEC_REFRESH_SYMBOLS = [
  "000001.SS", "510300.SS", "510050.SS", "510500.SS", "159919.SZ", "ASHR", "FXI", "CNY=X",
];
// Closed-only US factor dependencies that `ssec` strategy reads on demand when overnight US closes are missing.
// Never triggers during US intraday trading and never writes `ndx`/`spy`/`qqq` signals.
const SSEC_US_CLOSED_DEPS = [
  "^NDX", "QQQ", "SPY",
  "^TNX", "DX-Y.NYB", "HYG", "TLT", "^VIX",
  "SHY", "USO", "GC=F", "^SKEW", "SH", "SDS", "PSQ", "QID",
];
const CORE_REFRESH_MARKETS = ["ndx", "spy", "qqq", "ssec"];
const CORE_REFRESH_SYMBOLS = [
  ...US_REFRESH_SYMBOLS,
  ...SSEC_REFRESH_SYMBOLS,
];

function normalizeRefreshScope(market) {
  const raw = String(market || "").trim().toLowerCase();
  if (["qqq", "spy", "ndx", "us", "vxn"].includes(raw)) return "us";
  if (["ssec", "a-shares", "cn"].includes(raw)) return "ssec";
  return "core";
}

function refreshPlanForScope(scope) {
  if (scope === "us") {
    return { markets: US_REFRESH_MARKETS, symbols: US_REFRESH_SYMBOLS };
  }
  if (scope === "ssec") {
    return { markets: SSEC_REFRESH_MARKETS, symbols: SSEC_REFRESH_SYMBOLS };
  }
  return { markets: CORE_REFRESH_MARKETS, symbols: CORE_REFRESH_SYMBOLS };
}

function expectedLastWeekday(tzName, now = new Date(), openHm = null) {
  const local = localDateTimeParts(now, tzName);
  const open = openHm ?? (tzName === "Asia/Shanghai" ? 9 * 60 + 25 : 9 * 60 + 30);
  if (local.isWeekday && local.mins >= open) return local.dateStr;
  const [y, m, d] = local.dateStr.split("-").map(Number);
  const cur = new Date(Date.UTC(y, m - 1, d));
  do {
    cur.setUTCDate(cur.getUTCDate() - 1);
  } while (cur.getUTCDay() === 0 || cur.getUTCDay() === 6);
  return cur.toISOString().slice(0, 10);
}

function barsNeedRefresh(existingRows, symbol, now = new Date(), { closedOnly = false, ignoreCooldown = false } = {}) {
  if (!existingRows || !existingRows.length) return true;
  const tz = tzForSymbol(symbol);
  const isChina = tz === "Asia/Shanghai";
  const openHm = isChina ? 9 * 60 + 25 : 9 * 60 + 30;
  const closeHm = isChina ? 15 * 60 + 5 : 16 * 60 + 15;
  const triggerHm = closedOnly ? closeHm : openHm;
  const intradayCdMs = ignoreCooldown ? 0 : 5 * 60 * 1000;
  const missingCdMs = ignoreCooldown ? 0 : 15 * 60 * 1000;
  const nowMs = now.getTime();
  const tail = existingRows.slice(-10);
  const last = existingRows[existingRows.length - 1];
  const fetchedMs = last.fetched_at ? Date.parse(last.fetched_at) : NaN;
  const ageMs = Number.isFinite(fetchedMs) ? nowMs - fetchedMs : Number.POSITIVE_INFINITY;

  for (let i = tail.length - 1; i >= 0; i -= 1) {
    const row = tail[i];
    if (Number(row.is_closed) === 0) {
      if (isSessionClosed(row.date, tz, now)) return true;
      const rowMs = row.fetched_at ? Date.parse(row.fetched_at) : fetchedMs;
      if (!closedOnly && (!Number.isFinite(rowMs) || nowMs - rowMs >= intradayCdMs)) return true;
    }
  }

  if (!Number.isFinite(fetchedMs)) return true;
  const localNow = localDateTimeParts(now, tz);
  const localFetched = localDateTimeParts(new Date(fetchedMs), tz);
  const lastDateStr = String(last.date);
  if (localFetched.dateStr < localNow.dateStr) {
    if (localFetched.dateStr <= lastDateStr && localFetched.mins < closeHm) return true;
    if (localNow.isWeekday && localNow.mins >= triggerHm) return true;
  } else if (localFetched.dateStr === localNow.dateStr) {
    if (localFetched.mins < closeHm && localNow.mins >= closeHm) return true;
  }

  const expDay = expectedLastWeekday(tz, now, triggerHm);
  if (lastDateStr < expDay && ageMs >= missingCdMs) return true;
  return false;
}

/**
 * Mirrors local `server.py::_needs_refresh` strictly scoped to the requested market domain:
 *   - US scope (`qqq`/`spy`/`ndx`/`vxn`): checks ONLY US core markets & symbols (zero A-share/stock coupling)
 *   - Core/SSEC scope: checks `ndx`/`spy`/`qqq`/`ssec` (zero single-stock coupling)
 */
async function checkNeedsRefresh(db, now = new Date(), market = "") {
  const scope = normalizeRefreshScope(market);
  const { markets: scopeMarkets, symbols: scopeSymbols } = refreshPlanForScope(scope);
  const freshCutMs = now.getTime() - 5 * 60 * 1000;
  const coreInstSyms = scopeMarkets.map((m) => INSTRUMENT[m]);
  const coreMktPlaceholders = scopeMarkets.map(() => "?").join(", ");
  const coreSymPlaceholders = scopeSymbols.map(() => "?").join(", ");
  const instPlaceholders = coreInstSyms.map(() => "?").join(", ");
  const [unclosed, markets, barHeads] = await db.batch([
    {
      sql: `SELECT symbol, date, fetched_at FROM bars WHERE is_closed = 0 AND symbol IN (${coreSymPlaceholders})`,
      params: scopeSymbols,
    },
    {
      sql: `SELECT market, MAX(date) AS last_session, MAX(fetched_at) AS fetched_at FROM signals WHERE market IN (${coreMktPlaceholders}) GROUP BY market`,
      params: scopeMarkets,
    },
    {
      sql: `SELECT symbol, MAX(date) AS max_date FROM bars WHERE symbol IN (${instPlaceholders}) GROUP BY symbol`,
      params: coreInstSyms,
    },
  ]);

  const sessions = Object.fromEntries(markets.map((row) => [row.market, row.last_session]));
  if (markets.length < scopeMarkets.length) return { needed: true, sessions };

  const barMaxBySym = new Map(barHeads.map((r) => [r.symbol, r.max_date]));
  for (const row of markets) {
    const sym = INSTRUMENT[row.market];
    const barMax = barMaxBySym.get(sym);
    if (!barMax || !row.last_session || row.last_session !== barMax) {
      return { needed: true, sessions };
    }
  }
  const ndxBarMax = barMaxBySym.get("^NDX");
  if (
    ndxBarMax &&
    ((barMaxBySym.get("QQQ") || "") < ndxBarMax || (barMaxBySym.get("SPY") || "") < ndxBarMax)
  ) {
    return { needed: true, sessions };
  }

  for (const row of unclosed) {
    if (isSessionClosed(row.date, tzForSymbol(row.symbol), now)) {
      return { needed: true, sessions };
    }
    const fetchedMs = row.fetched_at ? Date.parse(row.fetched_at) : NaN;
    if (!Number.isFinite(fetchedMs) || fetchedMs < freshCutMs) {
      return { needed: true, sessions };
    }
  }

  for (const row of markets) {
    const fetchedMs = row.fetched_at ? Date.parse(row.fetched_at) : NaN;
    if (!Number.isFinite(fetchedMs)) return { needed: true, sessions };
    const sym = INSTRUMENT[row.market] || "^NDX";
    const tz = tzForSymbol(sym);
    const isChina = tz === "Asia/Shanghai";
    const openHm = isChina ? 9 * 60 + 25 : 9 * 60 + 30;
    const closeHm = isChina ? 15 * 60 + 5 : 16 * 60 + 15;
    const localNow = localDateTimeParts(now, tz);
    const localFetched = localDateTimeParts(new Date(fetchedMs), tz);

    if (localFetched.dateStr < localNow.dateStr) {
      if (localFetched.mins < closeHm) return { needed: true, sessions };
      if (localNow.isWeekday && localNow.mins >= openHm) return { needed: true, sessions };
    } else if (localFetched.dateStr === localNow.dateStr) {
      if (localFetched.mins < closeHm && localNow.mins >= closeHm) return { needed: true, sessions };
    }

    const barMax = barMaxBySym.get(sym) || "";
    const expDay = expectedLastWeekday(tz, now, openHm);
    if (barMax < expDay && now.getTime() - fetchedMs >= 15 * 60 * 1000) {
      return { needed: true, sessions };
    }
  }

  // For `ssec`, also cascade-check whether overnight closed US factor dependencies are missing;
  // uses `closedOnly: true` so US intraday trading never perturbs A-share freshness.
  if (scope === "ssec") {
    const depPh = SSEC_US_CLOSED_DEPS.map(() => "?").join(", ");
    const cutoff = daysAgoStr(20);
    const depRows = await db.all(
      `SELECT symbol, date, is_closed, fetched_at FROM bars WHERE symbol IN (${depPh}) AND date >= ? ORDER BY symbol ASC, date ASC`,
      [...SSEC_US_CLOSED_DEPS, cutoff],
    );
    const depBySym = new Map();
    for (const r of depRows) {
      if (!depBySym.has(r.symbol)) depBySym.set(r.symbol, []);
      depBySym.get(r.symbol).push(r);
    }
    if (SSEC_US_CLOSED_DEPS.some((s) => barsNeedRefresh(depBySym.get(s), s, now, { closedOnly: true }))) {
      return { needed: true, sessions };
    }
  }

  return { needed: false, sessions };
}

const FUYAO_BASE_URL = "https://fuyao.aicubes.cn";
const FUYAO_SSEC_VOLUME_SCALE = 100000;
const FUYAO_MAX_HISTORY_YEARS = 5;
const FUYAO_MAX_STOCK_HISTORY_YEARS = 10;
const FUYAO_RETRYABLE_HTTP = new Set([429, 500, 502, 503, 504]);
const FUYAO_RETRYABLE_CODES = new Set([4001, 5001, 5002, 5003]);
const FUYAO_SYMBOL_MAP = {
  "000001.SS": ["index", "000001.SH"],
  "000300.SS": ["index", "000300.SH"],
  "399001.SZ": ["index", "399001.SZ"],
  "399006.SZ": ["index", "399006.SZ"],
  "510300.SS": ["etf", "510300.SH"],
  "510050.SS": ["etf", "510050.SH"],
  "510500.SS": ["etf", "510500.SH"],
  "159919.SZ": ["etf", "159919.SZ"],
  "510880.SS": ["etf", "510880.SH"],
  "512480.SS": ["etf", "512480.SH"],
  "515880.SS": ["etf", "515880.SH"],
  "512170.SS": ["etf", "512170.SH"],
  "512720.SS": ["etf", "512720.SH"],
  "515700.SS": ["etf", "515700.SH"],
  "159915.SZ": ["etf", "159915.SZ"],
  "159732.SZ": ["etf", "159732.SZ"],
};

function resolveFuyaoSpec(symbol) {
  if (FUYAO_SYMBOL_MAP[symbol]) return FUYAO_SYMBOL_MAP[symbol];
  const m = /^(\d{6})\.(SS|SZ)$/.exec(String(symbol || ""));
  if (!m) return null;
  const [, code, suffix] = m;
  if (suffix === "SS") {
    if (code.startsWith("51") || code.startsWith("56") || code.startsWith("58")) {
      return ["etf", `${code}.SH`];
    }
    if (code.startsWith("000")) return ["index", `${code}.SH`];
    if (code.startsWith("60") || code.startsWith("688") || code.startsWith("689")) {
      return ["stock", `${code}.SH`];
    }
  } else if (suffix === "SZ") {
    if (code.startsWith("15") || code.startsWith("16")) return ["etf", `${code}.SZ`];
    if (code.startsWith("399")) return ["index", `${code}.SZ`];
    if (code.startsWith("00") || code.startsWith("30")) return ["stock", `${code}.SZ`];
  }
  return null;
}

async function fetchEastMoneyRzrqBars() {
  const qs = new URLSearchParams({
    reportName: "RPTA_RZRQ_LSHJ",
    columns: "DIM_DATE,RZYE,RZMRE",
    pageNumber: "1",
    pageSize: "25",
    sortColumns: "DIM_DATE",
    sortTypes: "-1",
  }).toString();
  const res = await fetch(`https://datacenter-web.eastmoney.com/api/data/v1/get?${qs}`, {
    headers: { "User-Agent": "forecast-log/1.0", Accept: "application/json" },
  });
  if (!res.ok) throw new Error(`EastMoney HTTP ${res.status}`);
  const payload = await res.json();
  const rows = payload?.result?.data || [];
  const out = [];
  for (const row of rows) {
    const day = String(row?.DIM_DATE || "").slice(0, 10);
    const rzye = Number(row?.RZYE || 0);
    const rzmre = Number(row?.RZMRE || 0);
    if (!day || !Number.isFinite(rzye) || rzye <= 0) continue;
    const c = rnd(rzye / 1e8, 4);
    out.push({
      date: day,
      open: c,
      high: c,
      low: c,
      close: c,
      volume: Math.max(0, Math.round(rzmre / 1e4)),
      is_closed: 1,
    });
  }
  return out.sort((a, b) => a.date.localeCompare(b.date));
}
function resolveFuyaoApiKey(env) {
  return String(env?.FUYAO_API_KEY || env?.HITHINK_FINANCE_API_KEY || "").trim();
}

async function fetchFuyaoJson(path, params, apiKey) {
  const qs = new URLSearchParams(params).toString();
  const url = qs ? `${FUYAO_BASE_URL}${path}?${qs}` : `${FUYAO_BASE_URL}${path}`;
  let lastErr = null;
  // Cap at 2 attempts (1 initial + 1 retry) on Cloudflare Workers to preserve the 50-subrequest budget.
  for (let attempt = 0; attempt < 2; attempt += 1) {
    try {
      const res = await fetch(url, {
        headers: {
          "X-api-key": apiKey,
          Accept: "application/json",
          "User-Agent": "forecast-log/1.0",
        },
      });
      if (!res.ok) {
        const body = (await res.text()).slice(0, 200);
        lastErr = new Error(`Fuyao HTTP ${res.status} on ${path}: ${body}`);
        if (FUYAO_RETRYABLE_HTTP.has(res.status) && attempt < 1) {
          await new Promise((r) => setTimeout(r, 350));
          continue;
        }
        throw lastErr;
      }
      const payload = await res.json();
      if (payload?.code === 0) return payload;
      lastErr = new Error(`Fuyao code=${payload?.code} on ${path}: ${payload?.message || "unknown error"}`);
      if (FUYAO_RETRYABLE_CODES.has(Number(payload?.code)) && attempt < 1) {
        await new Promise((r) => setTimeout(r, 350));
        continue;
      }
      throw lastErr;
    } catch (err) {
      lastErr = err;
      if (attempt < 1 && !String(err?.message || "").startsWith("Fuyao code=")) {
        await new Promise((r) => setTimeout(r, 350));
        continue;
      }
      throw err;
    }
  }
  throw lastErr || new Error(`Fuyao request failed on ${path}`);
}

async function fetchFuyaoBars(symbol, startUnix, apiKey) {
  const spec = resolveFuyaoSpec(symbol);
  if (!spec) throw new Error(`Unsupported Fuyao symbol: ${symbol}`);
  const [kind, thscode] = spec;
  const now = new Date();
  const todaySh = beijingDateStr(now);
  const [yr, mo, dy] = todaySh.split("-").map(Number);
  const maxYears = kind === "stock" ? FUYAO_MAX_STOCK_HISTORY_YEARS : FUYAO_MAX_HISTORY_YEARS;
  const floorDate = new Date(Date.UTC(yr - maxYears, mo - 1, dy + 2));
  const floorMs = floorDate.getTime() - 8 * 3600 * 1000;
  const rawStartMs = startUnix * 1000;
  // 个股历史接口若传入未来时间戳会报 code=5003，统一截断至当前时刻
  const endMs = now.getTime();
  const startMs = Math.min(Math.max(rawStartMs, floorMs), endMs);

  let endpoint;
  const params = {
    thscode,
    interval: "1d",
    start: String(Math.floor(startMs)),
    end: String(Math.floor(endMs)),
  };
  if (kind === "stock") {
    endpoint = "/api/a-share/prices/historical";
    params.adjust = "forward";
  } else if (kind === "index") {
    endpoint = "/api/a-share-index/prices/historical";
  } else {
    endpoint = "/api/fund/market/historical";
  }
  const payload = await fetchFuyaoJson(endpoint, params, apiKey);
  const items = payload?.data?.item || [];
  const fmt = new Intl.DateTimeFormat("en-CA", {
    timeZone: "Asia/Shanghai",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
  });
  const byDate = new Map();
  for (const item of items) {
    const dateMs = item?.date_ms;
    const closeRaw = item?.close_price;
    if (dateMs == null || closeRaw == null) continue;
    const close = rnd(closeRaw, 4);
    if (!Number.isFinite(close) || close <= 0) continue;
    const day = fmt.format(new Date(Number(dateMs)));
    const open = item?.open_price != null && Number(item.open_price) > 0 ? rnd(item.open_price, 4) : null;
    let high = item?.high_price != null && Number(item.high_price) > 0 ? rnd(item.high_price, 4) : null;
    let low = item?.low_price != null && Number(item.low_price) > 0 ? rnd(item.low_price, 4) : null;
    if (high !== null && low !== null && low > high) [low, high] = [high, low];
    let volume = null;
    if (item?.volume != null && Number(item.volume) >= 0) {
      const v = Number(item.volume);
      volume = symbol === "000001.SS" ? Math.max(0, Math.round(v / FUYAO_SSEC_VOLUME_SCALE)) : Math.round(v);
    }
    byDate.set(day, {
      date: day,
      open,
      high,
      low,
      close,
      volume,
      is_closed: isSessionClosed(day, "Asia/Shanghai", now),
    });
  }
  const bars = [...byDate.values()].sort((a, b) => a.date.localeCompare(b.date));
  if (!bars.length) throw new Error(`Fuyao returned no bars for ${symbol} (${thscode})`);
  return bars;
}

async function fetchBarsPreferFuyao(symbol, startUnix, nowSec, fuyaoKey, opts = {}) {
  const spec = fuyaoKey ? resolveFuyaoSpec(symbol) : null;
  if (spec) {
    try {
      let bars = await fetchFuyaoBars(symbol, startUnix, fuyaoKey);
      const existing = opts.existing || null;
      if (spec[0] === "stock" && existing && existing.length) {
        const byDate = new Map(bars.map((b) => [b.date, b]));
        let shifted = false;
        for (const oldBar of existing) {
          if (Number(oldBar.is_closed) === 0) continue;
          const fresh = byDate.get(oldBar.date);
          if (fresh && Number(fresh.is_closed) !== 0 && Number(oldBar.close) > 0) {
            if (Math.abs(fresh.close - Number(oldBar.close)) / Number(oldBar.close) > 0.002) {
              shifted = true;
              break;
            }
          }
        }
        if (shifted) {
          const fullStart = opts.fullStartUnix ?? Math.floor(Date.parse("2020-01-01T00:00:00Z") / 1000);
          if (fullStart < startUnix) {
            bars = await fetchFuyaoBars(symbol, fullStart, fuyaoKey);
          }
        }
      }
      return bars;
    } catch {
      // Fallback to Yahoo if Fuyao is temporarily unavailable
    }
  }
  return fetchYahooBars(symbol, startUnix, nowSec);
}

async function fetchYahooBars(symbol, startUnix, endUnix) {
  const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(symbol)}?interval=1d&period1=${startUnix}&period2=${endUnix}`;
  const res = await fetch(url, { headers: { "User-Agent": "Mozilla/5.0 forecast-log/1.0" } });
  if (!res.ok) throw new Error(`Yahoo ${symbol} HTTP ${res.status}`);
  const payload = await res.json();
  let result = payload?.chart?.result?.[0];
  if (!result) return [];
  let stamps = result.timestamp || [];
  if (!stamps.length && startUnix) {
    // Yahoo futures (e.g. GC=F) occasionally return empty `timestamp` for narrow
    // holiday-spanning period1..period2 windows; fall back to a 1-month range query.
    const fbUrl = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(symbol)}?interval=1d&range=1mo`;
    const fbRes = await fetch(fbUrl, { headers: { "User-Agent": "Mozilla/5.0 forecast-log/1.0" } });
    if (fbRes.ok) {
      const fbPayload = await fbRes.json();
      const fbResult = fbPayload?.chart?.result?.[0];
      if (fbResult && Array.isArray(fbResult.timestamp) && fbResult.timestamp.length) {
        result = fbResult;
        stamps = fbResult.timestamp;
      }
    }
  }
  const tz = result?.meta?.exchangeTimezoneName || tzForSymbol(symbol);
  const quote = result.indicators?.quote?.[0] || {};
  const fmt = new Intl.DateTimeFormat("en-CA", {
    timeZone: tz,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
  });
  const startDay = startUnix ? fmt.format(new Date(startUnix * 1000)) : null;
  const now = new Date();
  const byDate = new Map();
  for (let i = 0; i < stamps.length; i += 1) {
    const closeRaw = quote.close?.[i];
    if (closeRaw === null || closeRaw === undefined) continue;
    const close = rnd(closeRaw, 4);
    if (!Number.isFinite(close) || close <= 0) continue;
    const day = fmt.format(new Date(stamps[i] * 1000));
    if (startDay && day < startDay) continue;
    const open = quote.open?.[i] != null && Number(quote.open[i]) > 0 ? rnd(quote.open[i], 4) : null;
    let high = quote.high?.[i] != null && Number(quote.high[i]) > 0 ? rnd(quote.high[i], 4) : null;
    let low = quote.low?.[i] != null && Number(quote.low[i]) > 0 ? rnd(quote.low[i], 4) : null;
    if (high !== null && low !== null && low > high) [low, high] = [high, low];
    const volRaw = quote.volume?.[i];
    const volume = volRaw != null && Number(volRaw) >= 0 ? Math.trunc(volRaw) : null;
    byDate.set(day, {
      date: day,
      // Same precision as forecast_log.yahoo: bars store 4 decimals; the API
      // rounds to 2 when it builds the chart series.
      open,
      high,
      low,
      close,
      volume,
      is_closed: isSessionClosed(day, tz, now),
    });
  }
  return [...byDate.values()].sort((a, b) => a.date.localeCompare(b.date));
}

async function mapConcurrent(items, limit, fn) {
  const results = new Array(items.length);
  let nextIdx = 0;
  const workers = Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (nextIdx < items.length) {
      const idx = nextIdx;
      nextIdx += 1;
      results[idx] = await fn(items[idx], idx);
    }
  });
  await Promise.all(workers);
  return results;
}

async function refreshStockSymbolSubset(db, fetchSyms, bySym, { defaultStartSec, fuyaoKey = "", useFuyao = true }) {
  const now = new Date();
  const nowSec = Math.floor(now.getTime() / 1000) + 172800;
  const chunkSize = db.dialect === "postgres" ? 50 : 10;
  const refreshMeta = { fetched: false, updated: {}, errors: {} };
  await mapConcurrent(fetchSyms, 5, async (sym) => {
    try {
      const existing = bySym.get(sym) || [];
      let startUnix = defaultStartSec;
      let minUnclosed = null;
      if (existing.length) {
        const unclosed = existing.find((b) => Number(b.is_closed) === 0);
        minUnclosed = unclosed ? unclosed.date : null;
        const anchor = minUnclosed || existing[existing.length - 1].date;
        startUnix = Math.floor(Date.parse(`${anchor}T00:00:00Z`) / 1000) - 86400 * 6;
      }
      const bars = useFuyao
        ? await fetchBarsPreferFuyao(sym, startUnix, nowSec, fuyaoKey, {
            existing,
            fullStartUnix: defaultStartSec,
          })
        : await fetchYahooBars(sym, startUnix, nowSec);
      if (!bars.length) return;
      const fetchedAt = new Date().toISOString();
      for (let offset = 0; offset < bars.length; offset += chunkSize) {
        const slice = bars.slice(offset, offset + chunkSize);
        const tuples = slice.map(() => "(?, ?, ?, ?, ?, ?, ?, ?, ?)").join(", ");
        const params = [];
        for (const bar of slice) {
          params.push(sym, bar.date, bar.open, bar.high, bar.low, bar.close, bar.volume, bar.is_closed, fetchedAt);
        }
        await db.run(
          `INSERT INTO bars (symbol, date, open, high, low, close, volume, is_closed, fetched_at)
           VALUES ${tuples}
           ON CONFLICT (symbol, date) DO UPDATE SET
             open = excluded.open,
             high = excluded.high,
             low = excluded.low,
             close = excluded.close,
             volume = excluded.volume,
             is_closed = excluded.is_closed,
             fetched_at = excluded.fetched_at`,
          params,
        );
      }
      const latestDate = bars[bars.length - 1].date;
      if (minUnclosed && minUnclosed < latestDate && isSessionClosed(minUnclosed, tzForSymbol(sym), now)) {
        await db.run(
          "UPDATE bars SET is_closed = 1, fetched_at = ? WHERE symbol = ? AND is_closed = 0 AND date < ?",
          [fetchedAt, sym, latestDate],
        );
      }
      refreshMeta.fetched = true;
      refreshMeta.updated[sym] = latestDate;
    } catch (err) {
      refreshMeta.errors[sym] = String(err && err.message ? err.message : err);
    }
  });
  return refreshMeta;
}

function patchPrecomputedStockDoc(doc, tailBars, { refreshMeta = null, cached = undefined } = {}) {
  if (!doc || !Array.isArray(doc.time) || !doc.time.length) return doc;
  const priceArrKeys = new Set(["open", "high", "low", "close"]);
  const zeroFlagRe = /(^flag$|_flag$|_block$|_weak$|_skip$|_confirm$|_exempt$|_veto$|_buy$|_resonance$)/;

  const appendRowToObj = (obj, prevLen, bar) => {
    for (const [k, v] of Object.entries(obj)) {
      if (!Array.isArray(v) || v.length !== prevLen) continue;
      if (k === "time") v.push(bar.date);
      else if (k === "open") v.push(bar.open != null ? rnd(bar.open, 2) : null);
      else if (k === "high") v.push(bar.high != null ? rnd(bar.high, 2) : null);
      else if (k === "low") v.push(bar.low != null ? rnd(bar.low, 2) : null);
      else if (k === "close") v.push(bar.close != null ? rnd(bar.close, 2) : null);
      else if (k === "volume") v.push(bar.volume != null ? Number(bar.volume) : null);
      else if (k === "is_closed") v.push(Number(bar.is_closed) ? 1 : 0);
      else if (k === "entry") v.push(bar.open != null ? rnd(bar.open, 2) : null);
      else if (k === "entry_at") v.push(bar.date);
      else if (zeroFlagRe.test(k)) v.push(0);
      else v.push(null);
    }
  };

  for (const bar of tailBars) {
    if (!bar || !bar.date) continue;
    const prevLen = doc.time.length;
    const lastIdx = prevLen - 1;
    const lastDate = doc.time[lastIdx];
    if (bar.date === lastDate) {
      for (const pk of priceArrKeys) {
        if (Array.isArray(doc[pk]) && bar[pk] != null) doc[pk][lastIdx] = rnd(bar[pk], 2);
      }
      if (Array.isArray(doc.volume) && bar.volume != null) doc.volume[lastIdx] = Number(bar.volume);
      if (Array.isArray(doc.is_closed)) doc.is_closed[lastIdx] = Number(bar.is_closed) ? 1 : 0;
    } else if (bar.date > lastDate) {
      appendRowToObj(doc, prevLen, bar);
      if (doc.components && typeof doc.components === "object") {
        for (const arr of Object.values(doc.components)) {
          if (Array.isArray(arr) && arr.length === prevLen) arr.push(0);
        }
      }
      if (doc.champion && typeof doc.champion === "object") {
        for (const [k, arr] of Object.entries(doc.champion)) {
          if (!Array.isArray(arr) || arr.length !== prevLen) continue;
          arr.push(zeroFlagRe.test(k) ? 0 : null);
        }
      }
    }
  }

  const newest = tailBars.length ? tailBars[tailBars.length - 1] : null;
  if (newest) {
    const isClosed = Boolean(Number(newest.is_closed));
    doc.last_session = newest.date;
    if (newest.fetched_at) doc.fetched_at = String(newest.fetched_at);
    if (doc.latest && typeof doc.latest === "object") {
      doc.latest.date = newest.date;
      if (newest.open != null) doc.latest.open = rnd(newest.open, 2);
      if (newest.high != null) doc.latest.high = rnd(newest.high, 2);
      if (newest.low != null) doc.latest.low = rnd(newest.low, 2);
      if (newest.close != null) doc.latest.close = rnd(newest.close, 2);
      if (newest.volume != null) doc.latest.volume = Number(newest.volume);
      doc.latest.is_closed = isClosed;
    }
    if (!isClosed) {
      doc.intraday_preview = {
        date: newest.date,
        open: newest.open != null ? rnd(newest.open, 2) : null,
        high: newest.high != null ? rnd(newest.high, 2) : null,
        low: newest.low != null ? rnd(newest.low, 2) : null,
        close: newest.close != null ? rnd(newest.close, 2) : null,
        volume: newest.volume != null ? Number(newest.volume) : null,
        fetched_at: newest.fetched_at ? String(newest.fetched_at) : doc.fetched_at || null,
      };
    } else {
      doc.intraday_preview = null;
    }
  }
  if (refreshMeta) doc.refresh_meta = refreshMeta;
  if (cached !== undefined) doc.cached = cached;
  return doc;
}

/**
 * Serve precomputed stock asset in <3ms CPU (well under CF Workers Free 10ms CPU limit),
 * transparently patching the latest DB bar(s) on top so fresh intraday/EOD refreshes are
 * always visible without pulling 168k rows into the Worker.
 */
async function servePrecomputedStockAsset(db, env, url, slug, symbol, { refreshMeta = null, cached = undefined } = {}) {
  try {
    const req = new Request(new URL(`/_meta/stock-${slug}.json`, url.origin).toString());
    const resp = await env.ASSETS.fetch(req);
    if (!resp.ok) return null;
    const raw = await resp.text();
    const mDate = raw.match(/"last_session":"([^"]+)"/);
    const snapLast = mDate ? mDate[1] : null;
    if (!snapLast) return null;
    const mFetched = raw.match(/"fetched_at":"([^"]*)"/);
    const snapFetchedAt = mFetched ? mFetched[1] : "";
    const mClosed = raw.match(/"latest":\{[^}]*"is_closed":(true|false)/);
    const snapIsClosed = mClosed ? mClosed[1] === "true" : null;

    const tailBars = await db.all(
      `SELECT date, open, high, low, close, volume, is_closed, fetched_at
       FROM bars
       WHERE symbol = ? AND date >= ?
       ORDER BY date ASC`,
      [symbol, snapLast],
    );

    const newest = tailBars.length ? tailBars[tailBars.length - 1] : null;
    const needsPatch = Boolean(
      cached !== undefined ||
      (refreshMeta && refreshMeta.fetched) ||
      (newest &&
        (String(newest.date) > snapLast ||
          (snapIsClosed === false && Number(newest.is_closed) === 1) ||
          (newest.fetched_at &&
            (!snapFetchedAt || Date.parse(newest.fetched_at) > Date.parse(snapFetchedAt) + 1000)))),
    );

    if (!needsPatch) {
      return new Response(raw, {
        status: 200,
        headers: {
          "Content-Type": "application/json; charset=utf-8",
          "Cache-Control": "no-store",
          "X-Stock-Source": "precomputed-meta",
        },
      });
    }

    const doc = patchPrecomputedStockDoc(JSON.parse(raw), tailBars, { refreshMeta, cached });
    return new Response(JSON.stringify(doc), {
      status: 200,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
        "X-Stock-Source": "precomputed-patched",
      },
    });
  } catch {
    return null;
  }
}

/**
 * Unified single-stock handler for all 25 stocks (`minimax`, `changjiang`, and all A-share desks).
 * - External refresh strictly touches ONLY `fetchSymbolsForStock(slug)` (13–22 symbols),
 *   never pulling the other 24 unrelated rotation stocks (stays well under the 50-subrequest cap).
 * - `?auto=1` checks freshness ONLY on `fetchSymbolsForStock(slug)` and short-circuits with
 *   `{ ok: true, cached: true }` without loading the full 52-symbol rotation history.
 * - After refreshing DB bars, responds via `servePrecomputedStockAsset` (<3ms CPU) so Cloudflare
 *   Workers Free (10ms CPU limit) never hits HTTP 503 on 6-year A-share histories.
 */
async function loadStockForecast(db, env, url, slug, opts = {}) {
  const { force = false, auto = false } = typeof opts === "boolean" ? { force: opts, auto: false } : opts;
  const cfg = STOCK_REGISTRY[slug];
  if (!cfg) return json({ ok: false, error: `unknown stock: ${slug}` }, 404);

  if (!force && !auto) {
    const fast = await servePrecomputedStockAsset(db, env, url, slug, cfg.symbol);
    if (fast) return fast;
  }

  try {
    const fetchScopeSyms = fetchSymbolsForStock(slug);
    const isHk = cfg.market_type === "hk";
    const defaultStartSec = Math.floor(Date.parse(isHk ? "2024-12-01T00:00:00Z" : "2020-01-01T00:00:00Z") / 1000);
    const now = new Date();

    // Fast path for `?auto=1`: inspect only this stock's own fetch symbols (recent tail)
    // before touching any external API.
    let toFetch = [];
    const fetchBySym = new Map();
    const localTz = isHk ? "Asia/Hong_Kong" : "Asia/Shanghai";
    if (force || auto) {
      const ph = fetchScopeSyms.map(() => "?").join(", ");
      const recentCutoff = daysAgoStr(20);
      const tailRows = await db.all(
        `SELECT symbol, date, close, is_closed, fetched_at
         FROM bars
         WHERE symbol IN (${ph}) AND date >= ?
         ORDER BY symbol ASC, date ASC`,
        [...fetchScopeSyms, recentCutoff],
      );
      for (const r of tailRows) {
        if (!fetchBySym.has(r.symbol)) fetchBySym.set(r.symbol, []);
        fetchBySym.get(r.symbol).push(r);
      }
      toFetch = fetchScopeSyms.filter((s) =>
        barsNeedRefresh(fetchBySym.get(s), s, now, {
          closedOnly: tzForSymbol(s) !== localTz,
          ignoreCooldown: force,
        }),
      );
      if (!toFetch.length) return json({ ok: true, cached: true, market: slug });
    } else {
      const ph = cfg.local_symbols.map(() => "?").join(", ");
      const existingCounts = await db.all(
        `SELECT symbol, COUNT(*) AS cnt FROM bars WHERE symbol IN (${ph}) GROUP BY symbol`,
        cfg.local_symbols,
      );
      const present = new Set(existingCounts.filter((r) => Number(r.cnt) > 0).map((r) => r.symbol));
      toFetch = cfg.local_symbols.filter((s) => !present.has(s));
    }

    let refreshMeta = { fetched: false, updated: {}, errors: {} };
    if (toFetch.length) {
      refreshMeta = await refreshStockSymbolSubset(db, toFetch, fetchBySym, {
        defaultStartSec,
        fuyaoKey: isHk ? "" : resolveFuyaoApiKey(env),
        useFuyao: !isHk,
      });
    }

    // Prefer <3ms precomputed-asset tail patch over 500ms+ 52-symbol full JS recomputation
    const patched = await servePrecomputedStockAsset(db, env, url, slug, cfg.symbol, {
      refreshMeta,
      cached: auto || force ? false : undefined,
    });
    if (patched) return patched;

    const reqSyms = requiredSymbolsForStock(slug);
    const reqPh = reqSyms.map(() => "?").join(", ");
    const rows = await db.all(
      `SELECT symbol, date, open, high, low, close, volume, is_closed, fetched_at
       FROM bars
       WHERE symbol IN (${reqPh})
       ORDER BY symbol ASC, date ASC`,
      reqSyms,
    );
    const bySym = new Map();
    for (const r of rows) {
      if (!bySym.has(r.symbol)) bySym.set(r.symbol, []);
      bySym.get(r.symbol).push(r);
    }

    const eventsMeta = await assetJson(env, url, "/_meta/events.json");
    const doc = computeStockSignalsFromDbMap(slug, bySym, {
      rnd,
      refreshMeta,
      calendar: eventsMeta?.calendar || null,
    });
    if (auto || force) doc.cached = false;
    return json(doc);
  } catch (err) {
    return json({ ok: false, error: String(err && err.message ? err.message : err) }, 500);
  }
}

async function refreshFromYahoo(db, env, url, force = false, market = "") {
  try {
    const now = new Date();
    const todayBj = beijingDateStr(now);
    const scope = normalizeRefreshScope(market);
    const { markets: scopeMarkets, symbols: scopeSymbols } = refreshPlanForScope(scope);
    const corePlaceholders = scopeSymbols.map(() => "?").join(", ");
    const dbStats = await db.all(
      `SELECT symbol,
              MAX(date) AS max_date,
              MIN(CASE WHEN is_closed = 0 THEN date END) AS min_unclosed
       FROM bars
       WHERE symbol IN (${corePlaceholders})
       GROUP BY symbol`,
      scopeSymbols,
    );
    if (!dbStats.length) return json({ ok: false, error: "数据库尚未初始化，请先同步数据" }, 404);

    const statsBySym = new Map(dbStats.map((r) => [r.symbol, r]));
    let hasMissingCoreSyms = false;
    const symbolStats = scopeSymbols.map((sym) => {
      const existing = statsBySym.get(sym);
      if (existing) return existing;
      hasMissingCoreSyms = true;
      return { symbol: sym, max_date: null, min_unclosed: null };
    });

    if (!force && !hasMissingCoreSyms) {
      const check = await checkNeedsRefresh(db, now, scope);
      if (!check.needed) {
        return json({
          ok: true,
          cached: true,
          scope,
          beijing_date: todayBj,
          sessions: check.sessions,
        });
      }
    }

    // For `ssec`, cascade-fetch ONLY missing/stale overnight-closed US factor dependencies (`closedOnly: true`).
    // Never touches US symbols that already have the latest closed session, and never writes US `signals`.
    let fetchList = symbolStats;
    if (scope === "ssec") {
      const depPh = SSEC_US_CLOSED_DEPS.map(() => "?").join(", ");
      const cutoff = daysAgoStr(20);
      const depRows = await db.all(
        `SELECT symbol, date, is_closed, fetched_at FROM bars WHERE symbol IN (${depPh}) AND date >= ? ORDER BY symbol ASC, date ASC`,
        [...SSEC_US_CLOSED_DEPS, cutoff],
      );
      const depBySym = new Map();
      for (const r of depRows) {
        if (!depBySym.has(r.symbol)) depBySym.set(r.symbol, []);
        depBySym.get(r.symbol).push(r);
      }
      const staleDeps = SSEC_US_CLOSED_DEPS.filter((s) =>
        barsNeedRefresh(depBySym.get(s), s, now, { closedOnly: true }),
      );
      if (staleDeps.length) {
        const sPh = staleDeps.map(() => "?").join(", ");
        const depStats = await db.all(
          `SELECT symbol, MAX(date) AS max_date, MIN(CASE WHEN is_closed = 0 THEN date END) AS min_unclosed
           FROM bars WHERE symbol IN (${sPh}) GROUP BY symbol`,
          staleDeps,
        );
        const depStatMap = new Map(depStats.map((r) => [r.symbol, r]));
        fetchList = [
          ...symbolStats,
          ...staleDeps.map((sym) => depStatMap.get(sym) || { symbol: sym, max_date: null, min_unclosed: null }),
        ];
      }
    }

    const updated = {};
    const errors = {};
    const nowSec = Math.floor(now.getTime() / 1000) + 172800;
    const chunkSize = db.dialect === "postgres" ? 50 : 10;
    const fuyaoKey = resolveFuyaoApiKey(env);

    await mapConcurrent(fetchList, 6, async ({ symbol, max_date: maxDate, min_unclosed: minUnclosed }) => {
      try {
        let startUnix;
        if (!maxDate) {
          const initIso = symbol.endsWith(".HK") || symbol === "^HSI" ? "2024-12-01T00:00:00Z" : "2020-01-01T00:00:00Z";
          startUnix = Math.floor(Date.parse(initIso) / 1000);
        } else {
          const anchor = minUnclosed && minUnclosed < maxDate ? minUnclosed : maxDate;
          startUnix = Math.floor(new Date(`${anchor}T00:00:00Z`).getTime() / 1000) - 86400 * 6;
        }
        let bars = null;
        if (symbol === "CN_RZRQ.EM") {
          bars = await fetchEastMoneyRzrqBars();
        } else {
          const spec = fuyaoKey ? resolveFuyaoSpec(symbol) : null;
          let existingClosed = null;
          if (spec && spec[0] === "stock" && maxDate) {
            existingClosed = await db.all(
              "SELECT date, close, is_closed FROM bars WHERE symbol = ? AND is_closed = 1 ORDER BY date DESC LIMIT 4",
              [symbol],
            );
          }
          bars = await fetchBarsPreferFuyao(symbol, startUnix, nowSec, fuyaoKey, {
            existing: existingClosed,
            fullStartUnix: Math.floor(Date.parse("2020-01-01T00:00:00Z") / 1000),
          });
        }
        if (!bars.length) return;
        const fetchedAt = new Date().toISOString();
        for (let offset = 0; offset < bars.length; offset += chunkSize) {
          const slice = bars.slice(offset, offset + chunkSize);
          const tuples = slice.map(() => "(?, ?, ?, ?, ?, ?, ?, ?, ?)").join(", ");
          const params = [];
          for (const bar of slice) {
            params.push(symbol, bar.date, bar.open, bar.high, bar.low, bar.close, bar.volume, bar.is_closed, fetchedAt);
          }
          await db.run(
            `INSERT INTO bars (symbol, date, open, high, low, close, volume, is_closed, fetched_at)
             VALUES ${tuples}
             ON CONFLICT (symbol, date) DO UPDATE SET
               open = excluded.open,
               high = excluded.high,
               low = excluded.low,
               close = excluded.close,
               volume = excluded.volume,
               is_closed = excluded.is_closed,
               fetched_at = excluded.fetched_at`,
            params,
          );
        }
        const latestDate = bars[bars.length - 1].date;
        if (minUnclosed && minUnclosed < latestDate) {
          // Close any stale historical intraday bar that Yahoo no longer emits
          const tz = tzForSymbol(symbol);
          if (isSessionClosed(minUnclosed, tz, now)) {
            await db.run(
              "UPDATE bars SET is_closed = 1, fetched_at = ? WHERE symbol = ? AND is_closed = 0 AND date < ?",
              [fetchedAt, symbol, latestDate],
            );
          }
        }
        updated[symbol] = latestDate;
      } catch (err) {
        errors[symbol] = String(err && err.message ? err.message : err);
      }
    });

    const [eventsMeta, newsIndicators, ndxMeta, spyMeta, qqqMeta, ssecMeta] = await Promise.all([
      assetJson(env, url, "/_meta/events.json"),
      assetJson(env, url, "/_meta/news-indicators.json"),
      assetJson(env, url, "/_meta/cross-ndx.json"),
      scope === "ssec" ? Promise.resolve(null) : assetJson(env, url, "/_meta/cross-spy.json"),
      scope === "ssec" ? Promise.resolve(null) : assetJson(env, url, "/_meta/cross-qqq.json"),
      scope === "us" ? Promise.resolve(null) : assetJson(env, url, "/_meta/cross-ssec.json"),
    ]);

    const refreshedAt = new Date().toISOString();
    const signalsUpdated = await recomputeAllSignals(db, {
      calendar: eventsMeta?.calendar || null,
      newsIndicators,
      contextsByMarket: {
        ndx: (ndxMeta?.contexts || []).map((c) => c.key),
        spy: (spyMeta?.contexts || []).map((c) => c.key),
        qqq: (qqqMeta?.contexts || []).map((c) => c.key),
        ssec: (ssecMeta?.contexts || []).map((c) => c.key),
      },
      fetchedAt: refreshedAt,
      rnd,
      scanKeywords,
      markets: scopeMarkets,
    });

    const mktPh = scopeMarkets.map(() => "?").join(", ");
    const sessions = await db.all(
      `SELECT market, MAX(date) AS last_session FROM signals WHERE market IN (${mktPh}) GROUP BY market`,
      scopeMarkets,
    );
    return json({
      ok: true,
      scope,
      refreshed_at: refreshedAt,
      beijing_date: beijingDateStr(),
      force,
      sessions: Object.fromEntries(sessions.map((row) => [row.market, row.last_session])),
      updated,
      signals_updated: signalsUpdated,
      errors,
    });
  } catch (err) {
    return json({ ok: false, error: String(err && err.message ? err.message : err) }, 500);
  }
}

// ------------------------------------------------------------------ /api/news & /api/news/refresh

const NEWS_COOLDOWN_MS = 15 * 60 * 1000;
const LIVE_NEWS_FEEDS = [
  ["wsj-markets", "https://feeds.a.dj.com/rss/RSSMarketsMain.xml"],
  ["cnbc-markets", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=20910258"],
  ["cnbc-world", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100727362"],
  ["fed-monetary", "https://www.federalreserve.gov/feeds/press_monetary.xml"],
  ["sec-press", "https://www.sec.gov/news/pressreleases.rss"],
  ["yahoo-ndx", "https://feeds.finance.yahoo.com/rss/2.0/headline?s=%5ENDX,QQQ,SPY&region=US&lang=en-US"],
  ["yahoo-ssec", "https://feeds.finance.yahoo.com/rss/2.0/headline?s=000001.SS,FXI,KWEB&region=US&lang=en-US"],
];

const KEYWORD_RULES = [
  ["fed", /\bfed\b|federal reserve|fomc/i],
  ["rate hike", /raise rates|rate hike|hike rates|tighten/i],
  ["rate cut", /cut rates|rate cut|easing|stimulus/i],
  ["inflation", /inflation|consumer prices/i],
  ["recession", /recession|downturn|slowdown/i],
  ["tariff", /tariff|trade war|trade dispute/i],
  ["jobs", /unemployment|payrolls|jobless|jobs report|job cuts/i],
  ["gdp", /\bgdp\b|economic growth/i],
  ["oil", /oil price|crude|opec|barrel/i],
  ["dollar", /dollar|currency market/i],
  ["bond yields", /bond yield|treasury yield|yields/i],
  ["stocks up", /record high|shares (rise|surge|gain)|rally|stocks (rise|jump|climb)/i],
  ["stocks down", /sell-?off|plunge|slump|crash|tumble|stocks (fall|drop|slide)/i],
  ["earnings", /earnings|profit warning|quarterly results/i],
  ["ipo", /\bipo\b|initial public offering/i],
  ["bankruptcy", /bankrupt|insolven|default/i],
  ["china", /\bchina\b|beijing|pboc/i],
  ["europe", /\becb\b|eurozone|european central bank/i],
  ["geopolitics", /sanction|invasion|missile|air ?strike|military operation|\bwar\b/i],
  ["trade deal", /trade deal|trade agreement|exports|imports/i],
  ["crypto", /bitcoin|crypto|blockchain/i],
  ["housing", /housing|home sales|mortgage/i],
  ["banks", /\bbank\b|banking crisis|lender/i],
  ["election", /election|referendum|vote/i],
];
const RISK_OFF_KEYS = new Set(["geopolitics", "recession", "bankruptcy", "tariff", "stocks down", "banks"]);
const RISK_ON_KEYS = new Set(["rate cut", "stocks up", "trade deal", "housing"]);

function decodeXml(str) {
  return String(str || "")
    .replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, "$1")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&#(\d+);/g, (_, n) => String.fromCharCode(Number(n)))
    .replace(/<[^>]+>/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function hashId(input) {
  let h1 = 0xdeadbeef ^ input.length;
  let h2 = 0x41c6ce57 ^ input.length;
  for (let i = 0; i < input.length; i += 1) {
    const ch = input.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 2654435761);
    h2 = Math.imul(h2 ^ ch, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  return ((h2 >>> 0).toString(16).padStart(8, "0") + (h1 >>> 0).toString(16).padStart(8, "0")).slice(0, 12);
}

function parseRssXml(name, url, xml) {
  const docs = [];
  const blocks = xml.match(/<(item|entry)\b[\s\S]*?<\/\1>/gi) || [];
  const fallbackDomain = url.split("/")[2] || name;
  for (const block of blocks) {
    const titleMatch = block.match(/<title\b[^>]*>([\s\S]*?)<\/title>/i);
    const linkHref = block.match(/<link\b[^>]*href=["']([^"']+)["'][^>]*\/?>/i);
    const linkBody = block.match(/<link\b[^>]*>([\s\S]*?)<\/link>/i);
    const guidMatch = block.match(/<guid\b[^>]*>([\s\S]*?)<\/guid>/i);
    const dateMatch = block.match(/<(pubDate|updated|published|dc:date)\b[^>]*>([\s\S]*?)<\/\1>/i);
    const title = decodeXml(titleMatch?.[1] || "").slice(0, 400);
    let link = decodeXml(linkHref?.[1] || linkBody?.[1] || "");
    if (!link && guidMatch?.[1] && /^https?:\/\//i.test(guidMatch[1].trim())) link = guidMatch[1].trim();
    const rawDate = decodeXml(dateMatch?.[2] || "");
    if (!title || !link || !rawDate) continue;
    const parsed = new Date(rawDate);
    const publishedAt = Number.isNaN(parsed.getTime())
      ? (/^\d{4}-\d{2}-\d{2}/.test(rawDate) ? rawDate.slice(0, 10) : "")
      : parsed.toISOString().replace(/\.\d{3}Z$/, "+00:00");
    if (!publishedAt) continue;
    let domain = fallbackDomain;
    try { domain = new URL(link).hostname; } catch {}
    docs.push({
      id: hashId(`${name}|${link}|${title}`),
      published_at: publishedAt,
      title,
      text: title,
      url: link,
      domain,
      source: name,
    });
  }
  return docs;
}

const NON_MARKET_NOISE_RE = /\b(gunmen|hostage|kidnap|murder|archaeolog|dinosaur|asteroid|fifa|world cup|olympic|grammy|oscar|celebrity|box office|train derail|ferry sinks|bus crash|wildfire kills)\b/i;
const PURE_CRYPTO_RE = /\b(bitcoin|btc|ethereum|dogecoin|solana|memecoin|altcoin|nft)\b/i;
const SYSTEMIC_RE = /\b(fed|sec|treasury|bank|banking|contagion|systemic|liquidity|margin call|nasdaq|s&p)\b/i;
const TAUTOLOGICAL_RECAP_RE = /\b(stocks (rise|fall|slip|gain|mixed|little changed)|futures (dip|edge|await|mixed|little changed)|wall street (awaits|eyes|watches|mixed)|investors (await|digest|weigh|eye))\b/i;
const HARD_CATALYST_RE = /\b(unexpectedly|emergency|surprise|shock|default|bankrupt|liquidat|margin call|short squeeze|intervention|rate cut|rate hike|tariff|sanction|cpi|payrolls|fomc|powell|pboc|stimulus|beat estimates|missed estimates|guidance|auction|credit spread)\b|(超预期|紧急|降准|降息|汇金|平准|强平|爆仓|跌停潮|关税|违约)/i;

const MECHANISM_FAMILY_RULES = [
  ["forced_flow", "被迫成交·刚性资金流", "高杠杆融资盘 / 拥挤空头 / 刚性护盘资金", "反向ETF做空比 Z20 / 宽基ETF成交 Z20", /\b(margin call|liquidat|forced sell|short squeeze|rebalanc|intervention|bailout|sovereign fund|tariff|sanction|redemption)\b|(汇金|国家队|宽基护盘|强平|平仓|逼空|赎回潮|被动调仓|两融|关税)/i],
  ["underreaction", "反应不足·预期差漂移", "滞后修正预期的主动机构盘", "CPI/NFP窗口 + 开盘跳空 GapZ + 10Y美债5d变动", /\b(unexpectedly|beat estimates|missed estimates|raises guidance|cuts guidance|emergency|surprise cut|surprise hike|hotter than expected|cooler than expected|fomc|powell|press conference|earnings call)\b|(超预期|不及预期|业绩暴雷|上调指引|紧急降息|央行发布会)/i],
  ["microstructure", "微观结构·流动性失衡", "撤单避险的做市商与交易商", "HYG/TLT 信用风险比 + 10Y美债急升(>=15bp)", /\b(liquidity crisis|credit spread|repo|treasury auction|bid-to-cover|bank run|default|insolven|bankrupt|halted|circuit breaker|funding stress)\b|(流动性枯竭|信用利差|国债拍卖|违约|破产|熔断|挤兑)/i],
  ["volatility_regime", "波动率扎堆·风控调仓", "Vol-Target / CTA 被动风控盘", "VIX Z20 / ^SKEW(>=145) / ATR20", /\b(vix|volatility spike|tail risk|put buying|panic sell-?off|capitulation|de-?risking|risk parity|cta selling|flash crash)\b|(恐慌抛售|波动率飙升|尾部风险|风控砍仓|情绪冰点)/i],
];

const FAMILY_LABELS_CN = {
  forced_flow: "被迫成交·刚性资金流",
  underreaction: "反应不足·预期差漂移",
  microstructure: "微观结构·流动性失衡",
  volatility_regime: "波动率扎堆·风控调仓",
  noise: "常规噪音·无被迫对手方",
};

function isPureNoiseHeadline(raw) {
  const t = String(raw || "").trim();
  if (!t) return true;
  const hasCat = HARD_CATALYST_RE.test(t);
  if (NON_MARKET_NOISE_RE.test(t) && !hasCat) return true;
  if (PURE_CRYPTO_RE.test(t) && !SYSTEMIC_RE.test(t)) return true;
  if (TAUTOLOGICAL_RECAP_RE.test(t) && !hasCat) return true;
  return false;
}

function scanKeywords(titles) {
  const joined = titles.join(" ");
  const hits = KEYWORD_RULES.filter(([, re]) => re.test(joined)).map(([k]) => k);
  const riskOff = hits.filter((k) => RISK_OFF_KEYS.has(k));
  const riskOn = hits.filter((k) => RISK_ON_KEYS.has(k));
  const kept = [];
  let noiseFiltered = 0;
  for (const t of titles) {
    if (isPureNoiseHeadline(t)) noiseFiltered += 1;
    else kept.push(t);
  }
  const activeFamilies = [];
  const activeFamiliesCn = [];
  let forcedActor = "无（常规媒体噪音）";
  let verifyMetric = "无需验证（以纯量价模型为准）";
  for (const [fam, famCn, actor, metric, re] of MECHANISM_FAMILY_RULES) {
    if (kept.some((t) => re.test(t))) {
      activeFamilies.push(fam);
      activeFamiliesCn.push(famCn);
      if (forcedActor.startsWith("无")) {
        forcedActor = actor;
        verifyMetric = metric;
      }
    }
  }
  const primary = activeFamilies[0] || "noise";
  return {
    items: titles.length,
    kept_items: kept.length,
    noise_filtered: noiseFiltered,
    hits,
    risk_off_hits: riskOff,
    risk_on_hits: riskOn,
    tone: rnd((riskOn.length - riskOff.length) / Math.max(titles.length, 1), 4),
    actionable: activeFamilies.length > 0,
    primary_family: primary,
    primary_family_cn: FAMILY_LABELS_CN[primary],
    active_families: activeFamilies,
    active_families_cn: activeFamiliesCn,
    forced_actor: forcedActor,
    verify_metric: verifyMetric,
    mechanism_watch: activeFamilies.length >= 1,
    veto_watch: activeFamilies.length >= 2,
  };
}

function classifyNewsRow(row) {
  const title = String(row.title || "");
  const tags = KEYWORD_RULES.filter(([, re]) => re.test(title)).map(([k]) => k);
  const off = tags.filter((k) => RISK_OFF_KEYS.has(k));
  const on = tags.filter((k) => RISK_ON_KEYS.has(k));
  const sentiment = off.length && !on.length ? "risk-off" : on.length && !off.length ? "risk-on" : off.length && on.length ? "mixed" : "neutral";
  const src = String(row.source || "");
  const dom = String(row.domain || "").toLowerCase();
  let category = "global";
  if (src.includes("fuyao-ashare") || src.includes("yahoo-ssec") || /\b(china|chinese|beijing|pboc|shanghai|csi|hang seng|alibaba|tencent)\b/i.test(title)) category = "china";
  else if (src.includes("fed-monetary") || src.includes("sec-press") || dom.includes("federalreserve.gov") || dom.includes("sec.gov")) category = "macro";
  else if (src.includes("wikipedia") || dom.includes("wikipedia.org")) category = "global";
  else if (/wsj|cnbc-markets|yahoo-ndx/.test(src) || /wsj\.com|cnbc\.com|yahoo\.com/.test(dom)) category = "us";
  return { ...row, category, tags: tags.slice(0, 5), sentiment };
}

function computeShortSeriesFromMap(bySym, mode = "us") {
  const needed = mode === "spy"
    ? ["SH", "SDS", "SPY"]
    : mode === "qqq"
      ? ["PSQ", "QID", "QQQ"]
      : ["SH", "SDS", "PSQ", "QID", "SPY", "QQQ"];
  const dvMaps = {};
  for (const sym of needed) {
    const raw = bySym.get(sym) || [];
    const m = new Map();
    for (const r of raw) {
      if (Number(r.is_closed) === 0) continue;
      const c = Number(r.close);
      const v = Number(r.volume);
      if (Number.isFinite(c) && c > 0 && Number.isFinite(v) && v > 0) m.set(r.date, c * v);
    }
    if (!m.size) return null;
    dvMaps[sym] = m;
  }
  const anchor = dvMaps[needed[needed.length - 1]];
  const days = [];
  for (const d of anchor.keys()) {
    if (needed.every((s) => dvMaps[s].has(d))) days.push(d);
  }
  days.sort();
  if (!days.length) return null;
  const n = days.length;
  const ratios = new Float64Array(n);
  const logs = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    const d = days[i];
    const num = mode === "spy"
      ? dvMaps.SH.get(d) + 2 * dvMaps.SDS.get(d)
      : mode === "qqq"
        ? dvMaps.PSQ.get(d) + 2 * dvMaps.QID.get(d)
        : dvMaps.SH.get(d) + 2 * dvMaps.SDS.get(d) + dvMaps.PSQ.get(d) + 2 * dvMaps.QID.get(d);
    const den = mode === "spy"
      ? dvMaps.SPY.get(d)
      : mode === "qqq"
        ? dvMaps.QQQ.get(d)
        : dvMaps.SPY.get(d) + dvMaps.QQQ.get(d);
    const r = den > 0 ? num / den : NaN;
    ratios[i] = r;
    logs[i] = r > 0 ? Math.log(r) : NaN;
  }
  const z20 = new Float64Array(n).fill(NaN);
  for (let i = 19; i < n; i += 1) {
    let s = 0;
    let ok = true;
    for (let k = i - 19; k <= i; k += 1) {
      if (!Number.isFinite(logs[k])) { ok = false; break; }
      s += logs[k];
    }
    if (!ok) continue;
    const mu = s / 20;
    let sq = 0;
    for (let k = i - 19; k <= i; k += 1) sq += (logs[k] - mu) ** 2;
    const std = Math.sqrt(sq / 20);
    if (std > 0) z20[i] = (logs[i] - mu) / std;
  }
  return { days, ratios, z20 };
}

function buildShortPositioningFromMap(bySym) {
  const modeItem = (mode, label) => {
    const ser = computeShortSeriesFromMap(bySym, mode);
    if (!ser || !ser.days.length) return null;
    const n = ser.days.length;
    const r0 = ser.ratios[n - 1] * 100;
    if (!Number.isFinite(r0)) return null;
    const r1 = n >= 2 ? ser.ratios[n - 2] * 100 : null;
    const r5 = n >= 6 ? ser.ratios[n - 6] * 100 : null;
    const r20 = n >= 21 ? ser.ratios[n - 21] * 100 : null;
    const zRaw = ser.z20[n - 1];
    const zVal = Number.isFinite(zRaw) ? rnd(zRaw, 2) : null;
    let status = "常规区间";
    let tone = "neutral";
    if (zVal != null && zVal >= 1.5) {
      status = "做空拥挤（买入逼空燃料 / 卖出共振）";
      tone = "squeeze";
    } else if (zVal != null && zVal >= 1.0) {
      status = "做空放量（确认卖出共振）";
      tone = "bear";
    }
    return {
      mode,
      label,
      date: ser.days[n - 1],
      ratio_pct: rnd(r0, 2),
      z20: zVal,
      chg_1d: r1 != null ? rnd(r0 - r1, 2) : null,
      chg_5d: r5 != null ? rnd(r0 - r5, 2) : null,
      chg_20d: r20 != null ? rnd(r0 - r20, 2) : null,
      status,
      tone,
      hint: zVal != null ? `Z20 ${zVal >= 0 ? "+" : ""}${zVal.toFixed(2)} · ${status}` : status,
    };
  };
  const spyItem = modeItem("spy", "标普反向ETF (SH+2×SDS)/SPY");
  const qqqItem = modeItem("qqq", "纳指反向ETF (PSQ+2×QID)/QQQ");
  const usItem = modeItem("us", "全美合计反向ETF做空比");

  let skewItem = null;
  const rawSkew = (bySym.get("^SKEW") || []).filter((r) => Number(r.is_closed) !== 0);
  if (rawSkew.length) {
    const n = rawSkew.length;
    const c0 = Number(rawSkew[n - 1].close);
    const c1 = n >= 2 ? Number(rawSkew[n - 2].close) : null;
    const c5 = n >= 6 ? Number(rawSkew[n - 6].close) : null;
    const c20 = n >= 21 ? Number(rawSkew[n - 21].close) : null;
    const veto = c0 >= 145.0;
    skewItem = {
      date: rawSkew[n - 1].date,
      close: rnd(c0, 2),
      threshold: 145.0,
      veto_active: veto,
      chg_1d: c1 != null ? rnd(c0 - c1, 2) : null,
      chg_5d: c5 != null ? rnd(c0 - c5, 2) : null,
      chg_20d: c20 != null ? rnd(c0 - c20, 2) : null,
      status: veto ? "≥145 触发买入尾部否决" : "低于 145 警戒线",
      hint: veto ? "机构重度买远端暴跌 Put 保护（否决买入）" : "尾部期权偏度未超 145 警戒线",
    };
  }
  const asOf = (usItem || spyItem || qqqItem)?.date || skewItem?.date || null;
  return {
    available: Boolean(usItem || spyItem || qqqItem || skewItem),
    as_of: asOf,
    spy: spyItem,
    qqq: qqqItem,
    us: usItem,
    skew: skewItem,
  };
}

function buildChinaPositioningFromMap(bySym) {
  const closedPositive = (symbol) =>
    (bySym.get(symbol) || []).filter((r) => Number(r.is_closed) !== 0 && Number(r.close) > 0);
  const pct = (a, b) => (b ? rnd((a / b - 1) * 100, 2) : null);

  let huijinItem = null;
  const ntHist = computeNationalTeamHistory(bySym.get("000001.SS") || [], bySym);
  if (ntHist && ntHist.size) {
    const keys = [...ntHist.keys()].sort();
    const rec = ntHist.get(keys[keys.length - 1]);
    if (rec) {
      const zVal = rec.mean_z20 != null ? rnd(rec.mean_z20, 2) : null;
      const trig = Boolean(rec.triggered);
      const zMap = rec.etf_z20 || {};
      const breakdown = NATIONAL_TEAM_ETFS
        .filter(([sym]) => zMap[sym] !== undefined)
        .map(([sym, tag]) => `${tag} ${zMap[sym] >= 0 ? "+" : ""}${Number(zMap[sym]).toFixed(2)}`)
        .join(" · ");
      const status = trig
        ? "触发国家队宽基护盘买点 (≥+1.5)"
        : zVal != null && zVal >= 1.0
          ? "宽基放量偏高"
          : "常规成交区间";
      huijinItem = {
        date: rec.date,
        total_rmb_yi: rec.total_rmb_yi,
        active_count: rec.active_count,
        mean_z20: zVal,
        max_z20: rec.max_z20 != null ? rnd(rec.max_z20, 2) : null,
        triggered: trig,
        status,
        breakdown,
        etf_yi: rec.etf_yi || {},
        etf_z20: zMap,
      };
    }
  }

  const buildOffshore = (symbol, label) => {
    const bars = closedPositive(symbol);
    if (!bars.length) return null;
    const n = bars.length;
    const c0 = Number(bars[n - 1].close);
    const c1 = n >= 2 ? Number(bars[n - 2].close) : null;
    const c5 = n >= 6 ? Number(bars[n - 6].close) : null;
    const c20 = n >= 21 ? Number(bars[n - 21].close) : null;
    return {
      symbol,
      label,
      date: bars[n - 1].date,
      close: rnd(c0, 2),
      chg_1d: c1 != null ? pct(c0, c1) : null,
      chg_5d: c5 != null ? pct(c0, c5) : null,
      chg_20d: c20 != null ? pct(c0, c20) : null,
    };
  };

  const ashrItem = buildOffshore("ASHR", "夜盘沪深300 (ASHR)");
  const fxiItem = buildOffshore("FXI", "夜盘中国大盘 (FXI)");

  let cnyItem = null;
  const cnyBars = closedPositive("CNY=X");
  if (cnyBars.length) {
    const n = cnyBars.length;
    const c0 = Number(cnyBars[n - 1].close);
    const c1 = n >= 2 ? Number(cnyBars[n - 2].close) : null;
    const c5 = n >= 6 ? Number(cnyBars[n - 6].close) : null;
    const c20 = n >= 21 ? Number(cnyBars[n - 21].close) : null;
    const p5 = c5 != null ? pct(c0, c5) : null;
    const p20 = c20 != null ? pct(c0, c20) : null;
    const deprec = Boolean(p20 != null && p20 > 0);
    cnyItem = {
      symbol: "CNY=X",
      label: "美元兑人民币 (USD/CNY)",
      date: cnyBars[n - 1].date,
      close: rnd(c0, 4),
      chg_1d: c1 != null ? pct(c0, c1) : null,
      chg_5d: p5,
      chg_20d: p20,
      deprec_20d: deprec,
      status: deprec ? "20日贬值通道（做空共振项）" : "20日升值/企稳（偏多环境）",
    };
  }

  const asOf = huijinItem?.date || ashrItem?.date || fxiItem?.date || cnyItem?.date || null;
  return {
    available: Boolean(huijinItem || ashrItem || fxiItem || cnyItem),
    as_of: asOf,
    huijin: huijinItem,
    ashr: ashrItem,
    fxi: fxiItem,
    cny: cnyItem,
  };
}

async function crossAssetsAndShortSnapshot(db) {
  const syms = [
    "^TNX", "DX-Y.NYB", "HYG", "TLT", "^VIX", "^VXN", "GC=F", "^SKEW",
    "SPY", "QQQ", "SH", "SDS", "PSQ", "QID",
    "000001.SS", "510300.SS", "510050.SS", "510500.SS", "159919.SZ", "ASHR", "FXI", "CNY=X",
  ];
  const placeholders = syms.map(() => "?").join(",");
  const cutoff = daysAgoStr(400);
  const rows = await db.all(
    `SELECT symbol, date, close, volume, is_closed FROM bars WHERE symbol IN (${placeholders}) AND date >= ? ORDER BY symbol ASC, date ASC`,
    [...syms, cutoff],
  );
  const bySym = new Map();
  for (const r of rows) {
    if (!bySym.has(r.symbol)) bySym.set(r.symbol, []);
    bySym.get(r.symbol).push(r);
  }
  const closedFor = (symbol) => {
    const raw = bySym.get(symbol) || [];
    const closed = raw.filter((r) => Number(r.is_closed) !== 0);
    return closed.length ? closed : raw;
  };
  const pct = (a, b) => (b ? rnd((a / b - 1) * 100, 2) : null);
  const buildSingle = (symbol, label, unit, dir) => {
    const arr = closedFor(symbol);
    if (!arr || !arr.length) return null;
    const last = arr[arr.length - 1];
    const c0 = Number(last.close);
    const c1 = arr.length >= 2 ? Number(arr[arr.length - 2].close) : null;
    const c5 = arr.length >= 6 ? Number(arr[arr.length - 6].close) : null;
    const c20 = arr.length >= 21 ? Number(arr[arr.length - 21].close) : null;
    const chg1 = c1 != null ? (unit === "diff" ? rnd(c0 - c1, 3) : pct(c0, c1)) : null;
    const chg5 = c5 != null ? (unit === "diff" ? rnd(c0 - c5, 3) : pct(c0, c5)) : null;
    const chg20 = c20 != null ? (unit === "diff" ? rnd(c0 - c20, 3) : pct(c0, c20)) : null;
    let hint = "中性";
    if ((symbol === "^VIX" || symbol === "^VXN") && arr.length >= 60) {
      const w = arr.slice(-252).map((x) => Number(x.close)).sort((a, b) => a - b);
      const med = w[Math.floor(w.length / 2)];
      const ratio = med ? (c0 / med - 1) * 100 : 0;
      hint = `较年均中位 ${ratio >= 0 ? "+" : ""}${ratio.toFixed(1)}%` + (ratio > 5 ? "（偏高→恐慌反向偏多）" : ratio < -5 ? "（偏低→平静）" : "");
    } else if (chg20 != null) {
      if (dir === "down") hint = chg20 < 0 ? "20日下行（偏多因子）" : "20日上行（偏空压力）";
      else if (dir === "up") hint = chg20 > 0 ? "20日走强（偏多因子）" : "20日走弱（偏空压力）";
    }
    return { symbol, label, date: last.date, close: rnd(c0, 2), unit, chg_1d: chg1, chg_5d: chg5, chg_20d: chg20, is_closed: Boolean(last.is_closed), hint };
  };

  const out = [];
  for (const spec of [
    ["^TNX", "10Y 美债收益率", "diff", "down"],
    ["TLT", "20Y+ 长债 ETF (TLT)", "pct", "up"],
    ["DX-Y.NYB", "美元指数 DXY", "pct", "down"],
    ["^VIX", "标普波动率 VIX", "pct", "high"],
    ["^VXN", "纳指波动率 VXN", "pct", "high"],
    ["GC=F", "黄金期货 GC=F", "pct", "neutral"],
  ]) {
    const item = buildSingle(...spec);
    if (item) out.push(item);
  }
  const hyg = closedFor("HYG");
  const tlt = closedFor("TLT");
  if (hyg.length && tlt.length) {
    const tltMap = new Map(tlt.map((r) => [r.date, Number(r.close)]));
    const ratios = hyg.filter((r) => tltMap.get(r.date) > 0).map((r) => [r.date, Number(r.close) / tltMap.get(r.date)]);
    if (ratios.length) {
      const [d0, r0] = ratios[ratios.length - 1];
      const r1 = ratios.length >= 2 ? ratios[ratios.length - 2][1] : null;
      const r5 = ratios.length >= 6 ? ratios[ratios.length - 6][1] : null;
      const r20 = ratios.length >= 21 ? ratios[ratios.length - 21][1] : null;
      const c20 = r20 != null ? pct(r0, r20) : null;
      out.splice(3, 0, {
        symbol: "HYG/TLT",
        label: "信用风险偏好 (HYG/TLT)",
        date: d0,
        close: rnd(r0, 4),
        unit: "pct",
        chg_1d: r1 != null ? pct(r0, r1) : null,
        chg_5d: r5 != null ? pct(r0, r5) : null,
        chg_20d: c20,
        is_closed: Boolean(hyg[hyg.length - 1].is_closed && tlt[tlt.length - 1].is_closed),
        hint: (c20 || 0) > 0 ? "20日走强（偏多因子）" : "20日走弱（避险偏空）",
      });
    }
  }
  const shortPositioning = buildShortPositioningFromMap(bySym);
  if (shortPositioning.us) {
    const u = shortPositioning.us;
    out.push({
      symbol: "SHORT_US",
      label: "昨日反向ETF做空比 (全美)",
      date: u.date,
      close: u.ratio_pct,
      unit: "ratio_pct",
      z20: u.z20,
      chg_1d: u.chg_1d,
      chg_5d: u.chg_5d,
      chg_20d: u.chg_20d,
      is_closed: true,
      hint: u.hint,
    });
  }
  if (shortPositioning.skew) {
    const sk = shortPositioning.skew;
    out.push({
      symbol: "^SKEW",
      label: "昨日尾部期权偏度 ^SKEW",
      date: sk.date,
      close: sk.close,
      unit: "pts",
      chg_1d: sk.chg_1d,
      chg_5d: sk.chg_5d,
      chg_20d: sk.chg_20d,
      is_closed: true,
      hint: sk.hint,
    });
  }
  const chinaPositioning = buildChinaPositioningFromMap(bySym);
  return { crossAssets: out, shortPositioning, chinaPositioning };
}

async function crossAssetsSnapshot(db) {
  const { crossAssets } = await crossAssetsAndShortSnapshot(db);
  return crossAssets;
}

async function macroCalendarSnapshot(env, url, todayStr) {
  const evDoc = await assetJson(env, url, "/_meta/events.json");
  const cal = evDoc?.calendar;
  if (!cal) return { available: false, as_of: todayStr, events: [] };
  const todayMs = new Date(`${todayStr}T00:00:00Z`).getTime();
  const specs = [
    ["cpi", "CPI 通胀数据", "CPI 前 0–3 天且复合分 ≥ 中位触发买入增补"],
    ["nfp", "NFP 非农就业", "NFP 前 3–7 天且复合分 ≥ 中位触发买入增补"],
    ["fomc", "FOMC 联储决议", "FOMC 议息观察日（历史偏多漂移，不作硬否决）"],
  ];
  return {
    available: true,
    as_of: todayStr,
    events: specs.map(([key, label, ruleHint]) => {
      const nextDate = (cal[key] || []).find((d) => d >= todayStr) || null;
      const daysAway = nextDate ? Math.round((new Date(`${nextDate}T00:00:00Z`).getTime() - todayMs) / 86400000) : null;
      let inWindow = false;
      let windowStatus = "常规期";
      if (daysAway != null) {
        if (key === "cpi" && daysAway >= 0 && daysAway <= 3) { inWindow = true; windowStatus = "触发窗口（临近 CPI）"; }
        else if (key === "nfp" && daysAway >= 3 && daysAway <= 7) { inWindow = true; windowStatus = "触发窗口（NFP 前 3–7 天）"; }
        else if (key === "fomc" && daysAway === 0) { windowStatus = "FOMC 决议日（观察）"; }
        else if (key === "fomc" && daysAway >= 1 && daysAway <= 3) { windowStatus = "临近决议（观察）"; }
      }
      return { key, label, next_date: nextDate, days_away: daysAway, in_window: inWindow, window_status: windowStatus, rule_hint: ruleHint };
    }),
  };
}

async function loadNewsBundle(db, env, url, { market = "ndx", limit = 50, cached = true, fetchMeta = {} } = {}) {
  const todayBj = beijingDateStr();
  const newsCutoff = daysAgoStr(20);
  const [aggRows, recentDays, itemRows, crossSnap, macroCalendar, ndxMeta, llmIndicators] = await Promise.all([
    db.all("SELECT COUNT(*) AS total_rows, MAX(CASE WHEN doc_id != '' THEN as_of END) AS latest_as_of, MAX(CASE WHEN doc_id != '' THEN fetched_at END) AS latest_fetched_at FROM news"),
    db.all("SELECT as_of, COUNT(*) AS count, MAX(source) AS source, MAX(fetched_at) AS fetched_at FROM news WHERE doc_id != '' GROUP BY as_of ORDER BY as_of DESC LIMIT 7"),
    db.all(
      "SELECT as_of, doc_id AS id, published_at, title, text, url, domain, source, fetched_at FROM news WHERE doc_id != '' AND as_of >= ? ORDER BY substr(published_at,1,10) DESC, published_at DESC, as_of DESC, fetched_at DESC LIMIT ?",
      [newsCutoff, Math.max(limit * 3, 120)],
    ),
    crossAssetsAndShortSnapshot(db),
    macroCalendarSnapshot(env, url, todayBj),
    assetJson(env, url, "/_meta/cross-ndx.json"),
    assetJson(env, url, "/_meta/news-indicators.json"),
  ]);

  const agg = aggRows[0] || {};
  const seen = new Set();
  const deduped = [];
  for (const row of itemRows) {
    const title = String(row.title || "").trim();
    if (!title) continue;
    const u = String(row.url || "").trim();
    const key = u && !u.includes("en.wikipedia.org") ? u.toLowerCase() : title.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    deduped.push(classifyNewsRow(row));
    if (deduped.length >= limit) break;
  }

  const kw = scanKeywords(deduped.slice(0, 40).map((it) => it.title));
  const sourcesSeen = [];
  for (const it of deduped) {
    for (const s of String(it.source || "").split("+")) {
      const clean = s.trim();
      if (clean && clean !== "none" && !sourcesSeen.includes(clean)) sourcesSeen.push(clean);
    }
  }

  return json({
    ok: true,
    cached,
    market,
    beijing_date: todayBj,
    refreshed_at: fetchMeta.refreshed_at || agg.latest_fetched_at || new Date().toISOString(),
    news: {
      latest_as_of: agg.latest_as_of || null,
      fetched_at: agg.latest_fetched_at || "",
      total_rows: Number(agg.total_rows || 0),
      latest_day_docs: recentDays[0]?.as_of === agg.latest_as_of ? Number(recentDays[0].count || 0) : 0,
      recent_days: recentDays,
      sources: fetchMeta.providers || sourcesSeen,
      backfilled_days: fetchMeta.backfilled_days || [],
      new_count: fetchMeta.new_count || 0,
      errors: fetchMeta.errors || [],
      items: deduped,
    },
    keywords: kw,
    llm_indicators: llmIndicators || { running: false, deepseek: null, qwen: null, recent_days: [], errors: [] },
    macro_calendar: macroCalendar,
    cross_assets: crossSnap.crossAssets,
    short_positioning: crossSnap.shortPositioning,
    china_positioning: crossSnap.chinaPositioning,
    daily_llm: ndxMeta?.context || null,
  });
}

async function sha1Hex12(text) {
  const buf = await crypto.subtle.digest("SHA-1", new TextEncoder().encode(text));
  return Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, "0")).join("").slice(0, 12);
}

async function fetchFuyaoNewsFlash(apiKey) {
  const payload = await fetchFuyaoJson("/api/news/flash/list", { tag_id: "21103", seq: "0" }, apiKey);
  const items = payload?.data?.items || [];
  const docs = [];
  for (const item of items) {
    const title = String(item?.title || "").replace(/\s+/g, " ").trim().slice(0, 400);
    const summary = String(item?.summary || "").replace(/\s+/g, " ").trim().slice(0, 400);
    const url = String(item?.encoded_url || "").trim();
    const tsMs = item?.create_time_ms || item?.update_time_ms;
    if (!title || !url || tsMs == null) continue;
    const publishedAt = new Date(Number(tsMs)).toISOString().replace(/\.\d{3}Z$/, "+00:00");
    const id = await sha1Hex12(`fuyao-ashare|${item?.id || url}|${title}`);
    const domain = url.includes("://") ? url.split("/")[2] : "news.10jqka.com.cn";
    docs.push({
      id,
      published_at: publishedAt,
      title,
      text: summary || title,
      url,
      domain,
      source: "fuyao-ashare",
    });
  }
  return docs;
}

async function refreshNews(db, env, url, { force = false, market = "ndx", limit = 50 } = {}) {
  try {
    const todayBj = beijingDateStr();
    if (!force) {
      const agg = await db.first(
        "SELECT MAX(CASE WHEN doc_id != '' THEN as_of END) AS latest_as_of, MAX(CASE WHEN doc_id != '' THEN fetched_at END) AS latest_fetched_at FROM news",
      );
      const latestDate = agg?.latest_as_of || "";
      const fetchedMs = agg?.latest_fetched_at ? new Date(agg.latest_fetched_at).getTime() : 0;
      if (latestDate >= todayBj && fetchedMs && Date.now() - fetchedMs < NEWS_COOLDOWN_MS) {
        return loadNewsBundle(db, env, url, { market, limit, cached: true });
      }
    }

    const fetchedUtc = new Date().toISOString().replace(/\.\d{3}Z$/, "+00:00");
    const providersOk = [];
    const errors = [];
    const allDocs = [];
    const fuyaoKey = resolveFuyaoApiKey(env);

    const [results, fuyaoRes] = await Promise.all([
      Promise.allSettled(
        LIVE_NEWS_FEEDS.map(async ([name, feedUrl]) => {
          const res = await fetch(feedUrl, { headers: { "User-Agent": "forecast-log/1.0 (+market news)" } });
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          const xml = await res.text();
          return { name, docs: parseRssXml(name, feedUrl, xml) };
        }),
      ),
      fuyaoKey ? fetchFuyaoNewsFlash(fuyaoKey).then((docs) => ({ ok: true, docs }), (err) => ({ ok: false, err })) : Promise.resolve(null),
    ]);

    for (let i = 0; i < results.length; i += 1) {
      const [name] = LIVE_NEWS_FEEDS[i];
      const r = results[i];
      if (r.status === "fulfilled") {
        if (r.value.docs.length) {
          providersOk.push(name);
          allDocs.push(...r.value.docs);
        }
      } else {
        errors.push(`${name}: ${String(r.reason?.message || r.reason)}`);
      }
    }
    if (fuyaoRes) {
      if (fuyaoRes.ok && fuyaoRes.docs.length) {
        providersOk.push("fuyao-ashare");
        allDocs.push(...fuyaoRes.docs);
      } else if (!fuyaoRes.ok) {
        errors.push(`fuyao-ashare: ${String(fuyaoRes.err?.message || fuyaoRes.err)}`);
      }
    }

    const seenUrl = new Set();
    const seenId = new Set();
    const unique = [];
    allDocs.sort((a, b) => (b.published_at || "").localeCompare(a.published_at || ""));
    for (const doc of allDocs) {
      const k = doc.url.toLowerCase();
      if (seenUrl.has(k) || seenId.has(doc.id)) continue;
      seenUrl.add(k);
      seenId.add(doc.id);
      unique.push(doc);
      if (unique.length >= 100) break;
    }

    if (unique.length) {
      await db.run("DELETE FROM news WHERE as_of = ? AND doc_id = ''", [todayBj]);
      const chunkSize = db.dialect === "postgres" ? 50 : 8;
      for (let offset = 0; offset < unique.length; offset += chunkSize) {
        const slice = unique.slice(offset, offset + chunkSize);
        const tuples = slice.map(() => "(?, ?, ?, ?, ?, ?, ?, NULL, ?, '', ?)").join(", ");
        const params = [];
        for (const doc of slice) {
          params.push(todayBj, doc.id, doc.published_at, doc.title, doc.text, doc.url, doc.domain, doc.source, fetchedUtc);
        }
        await db.run(
          `INSERT INTO news (as_of, doc_id, published_at, title, text, url, domain, depth, source, page, fetched_at)
           VALUES ${tuples}
           ON CONFLICT (as_of, doc_id) DO UPDATE SET
             published_at = excluded.published_at,
             title = excluded.title,
             text = excluded.text,
             url = excluded.url,
             domain = excluded.domain,
             depth = excluded.depth,
             source = excluded.source,
             page = excluded.page,
             fetched_at = excluded.fetched_at`,
          params,
        );
      }
    }

    return loadNewsBundle(db, env, url, {
      market,
      limit,
      cached: false,
      fetchMeta: {
        refreshed_at: fetchedUtc,
        providers: providersOk,
        backfilled_days: [],
        new_count: unique.length,
        errors,
      },
    });
  } catch (err) {
    return json({ ok: false, error: String(err && err.message ? err.message : err) }, 500);
  }
}

async function loadSignalDetail(db, env, url, { market = "ndx", dateStr, usDateStr = null }) {
  try {
    const sigRow = await db.first("SELECT * FROM signals WHERE market = ? AND date = ?", [market, dateStr]);
    let sigIso = dateStr;
    if (market === "ssec" && (usDateStr || sigRow?.us_date)) {
      sigIso = String(usDateStr || sigRow.us_date).slice(0, 10);
    }
    let score = sigRow?.score ?? null;
    let threshold = sigRow?.threshold ?? null;
    let sellThreshold = sigRow?.sell_threshold ?? null;
    if (market === "ssec" && sigIso !== dateStr) {
      const usRow =
        (await db.first("SELECT score, threshold, sell_threshold FROM signals WHERE market = 'ndx' AND date > ? ORDER BY date ASC LIMIT 1", [sigIso])) ||
        (await db.first("SELECT score, threshold, sell_threshold FROM signals WHERE market = 'ndx' AND date = ?", [sigIso]));
      if (usRow) {
        score = usRow.score;
        threshold = usRow.threshold;
        sellThreshold = usRow.sell_threshold;
      }
    }

    const startCutoff = new Date(new Date(`${sigIso}T00:00:00Z`).getTime() - 400 * 86400000).toISOString().slice(0, 10);
    const syms = [
      "^TNX", "DX-Y.NYB", "HYG", "TLT", "^VIX", "SHY", "USO", "GC=F", "^SKEW",
      "SPY", "QQQ", "SH", "SDS", "PSQ", "QID",
      "000001.SS", "510300.SS", "510050.SS", "510500.SS", "159919.SZ", "ASHR", "FXI", "CNY=X",
    ];
    const maxDay = dateStr > sigIso ? dateStr : sigIso;
    const newsDays = market === "ssec" && dateStr !== sigIso ? [sigIso, dateStr] : [sigIso];
    const newsPlaceholders = newsDays.map(() => "?").join(",");

    const [barRows, newsRows, labelRows, evDoc, llmInd, polyMeta] = await Promise.all([
      db.all(
        `SELECT symbol, date, close, volume, is_closed FROM bars WHERE symbol IN (${syms.map(() => "?").join(",")}) AND date >= ? AND date <= ? ORDER BY symbol ASC, date ASC`,
        [...syms, startCutoff, maxDay],
      ),
      db.all(
        `SELECT as_of, title, url, domain, source FROM news WHERE doc_id != '' AND as_of IN (${newsPlaceholders}) ORDER BY as_of DESC`,
        newsDays,
      ),
      db.all(
        "SELECT model, prompt_version, label FROM news_labels WHERE as_of = ? ORDER BY model ASC",
        [sigIso],
      ),
      assetJson(env, url, "/_meta/events.json"),
      assetJson(env, url, "/_meta/news-indicators.json"),
      assetJson(env, url, "/_meta/polymarket.json"),
    ]);

    const sigPlus1Iso = new Date(Date.parse(`${sigIso}T00:00:00Z`) + 86400000).toISOString().slice(0, 10);
    const usCutoffIso = market === "ssec" ? (dateStr < sigPlus1Iso ? dateStr : sigPlus1Iso) : sigIso;
    const chinaSyms = new Set(["000001.SS", "510300.SS", "510050.SS", "510500.SS", "159919.SZ", "ASHR", "FXI", "CNY=X"]);
    const bySym = new Map();
    for (const r of barRows) {
      if (Number(r.is_closed) === 0) continue;
      if (chinaSyms.has(r.symbol)) {
        if (r.date >= dateStr) continue;
      } else if (r.date >= usCutoffIso) {
        continue;
      }
      if (!bySym.has(r.symbol)) bySym.set(r.symbol, []);
      bySym.get(r.symbol).push(r);
    }
    const pct = (a, b) => (b ? rnd((a / b - 1) * 100, 2) : null);
    const crossFactors = [];

    const tnx = bySym.get("^TNX") || [];
    if (tnx.length) {
      const c0 = Number(tnx[tnx.length - 1].close);
      const d5Bp = tnx.length >= 6 ? Math.round((c0 - Number(tnx[tnx.length - 6].close)) * 100) : null;
      const d20Bp = tnx.length >= 21 ? Math.round((c0 - Number(tnx[tnx.length - 21].close)) * 100) : null;
      const parts = [];
      if (d5Bp != null) parts.push(`5d ${d5Bp >= 0 ? "+" : ""}${d5Bp}bp`);
      if (d20Bp != null) parts.push(`20d ${d20Bp >= 0 ? "+" : ""}${d20Bp}bp`);
      crossFactors.push({
        symbol: "^TNX",
        label: "10Y 美债收益率（开盘前）",
        date: tnx[tnx.length - 1].date,
        close: rnd(c0, 3),
        metric: parts.length ? parts.join(" · ") : "—",
        tone: d20Bp != null && d20Bp < 0 ? "bull" : d20Bp != null && d20Bp > 0 ? "bear" : "neutral",
        note:
          d5Bp != null && d5Bp >= 15
            ? "5日急升 ≥ +15bp（利率冲击偏空）"
            : d5Bp != null && d5Bp <= -20
              ? "5日急降 ≤ -20bp（贴现率下行催化）"
              : d20Bp != null && d20Bp < 0
                ? "收益率下行 → 估值偏多"
                : "收益率上行 → 贴现偏空",
      });
    }
    const tlt = bySym.get("TLT") || [];
    if (tlt.length) {
      const c0 = Number(tlt[tlt.length - 1].close);
      const p5 = tlt.length >= 6 ? pct(c0, Number(tlt[tlt.length - 6].close)) : null;
      const p20 = tlt.length >= 21 ? pct(c0, Number(tlt[tlt.length - 21].close)) : null;
      crossFactors.push({
        symbol: "TLT",
        label: "20Y+ 长债 ETF（开盘前）",
        date: tlt[tlt.length - 1].date,
        close: rnd(c0, 2),
        metric:
          p5 != null && p20 != null
            ? `5d ${p5 >= 0 ? "+" : ""}${p5.toFixed(2)}% · 20d ${p20 >= 0 ? "+" : ""}${p20.toFixed(2)}%`
            : p20 != null
              ? `20d ${p20 >= 0 ? "+" : ""}${p20.toFixed(2)}%`
              : "—",
        tone: p5 != null && p5 > 0 ? "bull" : p5 != null && p5 < 0 ? "bear" : "neutral",
        note: p5 != null && p5 > 0 ? "长债走强 → 长端利率缓和" : "长债承压 → 利率上行压力",
      });
    }
    const dxy = bySym.get("DX-Y.NYB") || [];
    if (dxy.length) {
      const c0 = Number(dxy[dxy.length - 1].close);
      const p20 = dxy.length >= 21 ? pct(c0, Number(dxy[dxy.length - 21].close)) : null;
      crossFactors.push({
        symbol: "DX-Y.NYB",
        label: "美元指数 DXY（开盘前）",
        date: dxy[dxy.length - 1].date,
        close: rnd(c0, 2),
        metric: p20 != null ? `20d ${p20 >= 0 ? "+" : ""}${p20.toFixed(2)}%` : "—",
        tone: p20 != null && p20 < 0 ? "bull" : p20 != null && p20 > 0 ? "bear" : "neutral",
        note: p20 != null && p20 < 0 ? "美元走弱 → 风险偏好偏多" : "美元走强 → 流动性收紧",
      });
    }
    const hyg = bySym.get("HYG") || [];
    if (hyg.length && tlt.length) {
      const tltMap = new Map(tlt.map((r) => [r.date, Number(r.close)]));
      const ratios = hyg.filter((r) => tltMap.get(r.date) > 0).map((r) => [r.date, Number(r.close) / tltMap.get(r.date)]);
      if (ratios.length) {
        const [d0, r0] = ratios[ratios.length - 1];
        const p20 = ratios.length >= 21 ? pct(r0, ratios[ratios.length - 21][1]) : null;
        crossFactors.push({
          symbol: "HYG/TLT",
          label: "信用利差比 HYG/TLT",
          date: d0,
          close: rnd(r0, 4),
          metric: p20 != null ? `20d ${p20 >= 0 ? "+" : ""}${p20.toFixed(2)}%` : "—",
          tone: p20 != null && p20 > 0 ? "bull" : p20 != null && p20 < 0 ? "bear" : "neutral",
          note: p20 != null && p20 > 0 ? "高收益债跑赢长债 → 信用偏多" : "信用利差走弱 → 避险偏空",
        });
      }
    }
    const vix = bySym.get("^VIX") || [];
    if (vix.length) {
      const c0 = Number(vix[vix.length - 1].close);
      let vsMed = null;
      if (vix.length >= 60) {
        const w = vix.slice(-252).map((x) => Number(x.close)).sort((a, b) => a - b);
        vsMed = pct(c0, w[Math.floor(w.length / 2)]);
      }
      crossFactors.push({
        symbol: "^VIX",
        label: "恐慌指数 VIX（开盘前）",
        date: vix[vix.length - 1].date,
        close: rnd(c0, 2),
        metric: vsMed != null ? `vs年均中位 ${vsMed >= 0 ? "+" : ""}${vsMed.toFixed(1)}%` : "—",
        tone: vsMed != null && vsMed > 0 ? "bull" : "neutral",
        note: vsMed != null && vsMed > 0 ? "高于年均中位 → 恐慌溢价补偿偏多" : "低于年均中位 → 波动平静",
      });
    }
    if (market === "ndx" || market === "spy" || market === "qqq") {
      const uso = bySym.get("USO") || [];
      if (uso.length) {
        const c0 = Number(uso[uso.length - 1].close);
        const p20 = uso.length >= 21 ? pct(c0, Number(uso[uso.length - 21].close)) : null;
        crossFactors.push({
          symbol: "USO",
          label: "原油 WTI · USO（开盘前）",
          date: uso[uso.length - 1].date,
          close: rnd(c0, 2),
          metric: p20 != null ? `20d ${p20 >= 0 ? "+" : ""}${p20.toFixed(2)}%` : "—",
          tone: p20 != null && p20 >= 12.0 ? "bear" : "neutral",
          note: p20 != null && p20 >= 12.0 ? "20日大涨 ≥ +12%（油价通胀冲击否决）" : "油价波动处于常规区间",
        });
      }
    }
    const usShortSer = computeShortSeriesFromMap(bySym, "us");
    const mktShortSer = (market === "spy" || market === "qqq") ? (computeShortSeriesFromMap(bySym, market) || usShortSer) : usShortSer;
    if (mktShortSer && mktShortSer.days.length) {
      const mLen = mktShortSer.days.length;
      const ratioPct = rnd(mktShortSer.ratios[mLen - 1] * 100, 2);
      const zLocalRaw = mktShortSer.z20[mLen - 1];
      const zLocal = Number.isFinite(zLocalRaw) ? rnd(zLocalRaw, 2) : null;
      const uLen = usShortSer ? usShortSer.days.length : 0;
      const zUsRaw = uLen ? usShortSer.z20[uLen - 1] : NaN;
      const zUs = Number.isFinite(zUsRaw) ? rnd(zUsRaw, 2) : zLocal;
      const shortSym = market === "spy" ? "SHORT·SPY" : market === "qqq" ? "SHORT·QQQ" : "SHORT·US";
      const shortLabel = market === "spy"
        ? "昨日反向ETF做空占比 (SH+2×SDS)"
        : market === "qqq"
          ? "昨日反向ETF做空占比 (PSQ+2×QID)"
          : "昨日美股反向ETF做空占比";
      const fmtZ = (z) => `${z >= 0 ? "+" : ""}${z.toFixed(2)}`;
      const metricStr = (zLocal != null && zUs != null && (market === "spy" || market === "qqq"))
        ? `Z20 ${fmtZ(zLocal)} · 全美 ${fmtZ(zUs)}`
        : zLocal != null
          ? `Z20 ${fmtZ(zLocal)}`
          : "—";
      const refZ = zUs != null ? zUs : zLocal;
      const isBuySig = Boolean(sigRow && Number(sigRow.flag || 0));
      let shortTone = "neutral";
      let shortNote = "昨日反向 ETF 名义做空成交占比处于常规区间";
      if (refZ != null && refZ >= 1.5) {
        shortTone = isBuySig ? "bull" : "bear";
        shortNote = "做空拥挤 Z20 ≥ +1.5：买入侧为逼空燃料（保留不否决），卖出侧为放量激增共振";
      } else if (refZ != null && refZ >= 1.0) {
        shortTone = "bear";
        shortNote = "昨日反向 ETF 做空放量 Z20 ≥ +1.0 → 触发卖出放量共振确认";
      }
      crossFactors.push({
        symbol: shortSym,
        label: shortLabel,
        date: mktShortSer.days[mLen - 1],
        close: ratioPct,
        display: `${ratioPct.toFixed(2)}%`,
        z20: zLocal,
        us_z20: zUs,
        metric: metricStr,
        tone: shortTone,
        note: shortNote,
      });
    }
    const skew = bySym.get("^SKEW") || [];
    if (skew.length) {
      const c0 = Number(skew[skew.length - 1].close);
      const d20 = skew.length >= 21 ? rnd(c0 - Number(skew[skew.length - 21].close), 1) : null;
      const vetoed = c0 >= 145.0;
      const d20Part = d20 != null ? `${d20 >= 0 ? "+" : ""}${d20.toFixed(1)}` : null;
      const skewMetric = vetoed
        ? `≥145 尾部否决${d20Part ? ` (20d ${d20Part})` : ""}`
        : `${d20Part ? `20d ${d20Part} · ` : ""}警戒 145`;
      crossFactors.push({
        symbol: "^SKEW",
        label: "昨日尾部期权偏度 ^SKEW",
        date: skew[skew.length - 1].date,
        close: rnd(c0, 2),
        metric: skewMetric,
        tone: vetoed ? "bear" : "neutral",
        note: vetoed ? "^SKEW ≥ 145：机构重度买远端暴跌 Put 保护（触发买入尾部否决）" : "低于 145 尾部期权警戒线（未触发买入否决）",
      });
    }

    if (market === "spy" || market === "qqq") {
      const tgtSym = market === "qqq" ? "QQQ" : "SPY";
      const sv = computeStretchVolSeries(bySym.get(tgtSym) || []);
      if (sv.days.length) {
        const lastIdx = sv.days.length - 1;
        const s5V = sv.s5[lastIdx];
        const vzV = sv.volZ20[lastIdx];
        if (Number.isFinite(s5V)) {
          const hasVz = Number.isFinite(vzV);
          const vetoSv = hasVz && s5V >= 1.25 && vzV < 0.8;
          const hiBreak = hasVz && s5V >= 1.25 && vzV >= 0.8;
          crossFactors.push({
            symbol: `${tgtSym}·S5`,
            label: `昨日${tgtSym}势能×冲量 (T-1)`,
            date: sv.days[lastIdx],
            close: rnd(s5V, 2),
            display: `S5 ${s5V >= 0 ? "+" : ""}${s5V.toFixed(2)}`,
            z20: hasVz ? rnd(vzV, 2) : null,
            metric: hasVz ? `Vol Z20 ${vzV >= 0 ? "+" : ""}${vzV.toFixed(2)}` : "—",
            tone: vetoSv ? "bear" : (hiBreak || s5V <= -1.25) ? "bull" : "neutral",
            note: vetoSv
              ? "S5 ≥ +1.25 且 Vol Z20 < +0.8：高位无量虚涨耗竭（触发追高否决）"
              : hiBreak
                ? "S5 ≥ +1.25 且 Vol Z20 ≥ +0.8：放量真突破接力（保留买点不否决）"
                : s5V <= -1.25
                  ? "S5 ≤ -1.25：前5日深跌释放负势能（均值回归弹性充足）"
                  : "前5日无量纲涨幅与量能处于常规慢牛区间（未触发耗竭否决）",
          });
        }
      }
    }

    if (market === "ssec") {
      const ssecClosed = bySym.get("000001.SS") || [];
      if (ssecClosed.length) {
        const volZMap = computeSsecVolZ20Map(ssecClosed);
        const s5Map = computeSsecStretchS5Map(ssecClosed, rnd);
        const bLast = ssecClosed[ssecClosed.length - 1];
        const dV = bLast.date;
        const nv0 = normSsecVolume(bLast.volume);
        const vz = volZMap.has(dV) ? volZMap.get(dV) : null;
        const s5Val = s5Map.has(dV) ? s5Map.get(dV) : null;
        const nv20List = ssecClosed
          .slice(Math.max(0, ssecClosed.length - 20))
          .map((x) => normSsecVolume(x.volume))
          .filter((v) => v !== null && v > 0);
        const vsAvg20 = nv0 && nv20List.length >= 10
          ? pct(nv0, nv20List.reduce((a, b) => a + b, 0) / nv20List.length)
          : null;
        const volConfirmed = vz !== null && vz >= 1.0;
        const ovExempted = s5Val !== null && s5Val <= -1.25;
        crossFactors.push({
          symbol: "SSEC·VOL",
          label: "昨日上证量能（T-1）",
          date: dV,
          close: vz !== null ? rnd(vz, 2) : 0.0,
          display: vz !== null ? `Z20 ${vz >= 0 ? "+" : ""}${Number(vz).toFixed(2)}` : "—",
          z20: vz !== null ? rnd(vz, 2) : null,
          metric: vsAvg20 !== null ? `较20d均量 ${vsAvg20 >= 0 ? "+" : ""}${vsAvg20.toFixed(1)}%` : (volConfirmed ? "放量确认" : "常规量能"),
          tone: (volConfirmed || ovExempted) ? "bull" : "neutral",
          note: volConfirmed
            ? "★ 触发本土放量买点共振（SSEC Vol Z20 ≥ +1.0 → 放行美股盘前买点）"
            : ovExempted
              ? `量能未超 +1.0，但昨日 S5 = ${s5Val >= 0 ? "+" : ""}${Number(s5Val).toFixed(2)} ≤ -1.25 触发缩量地量坑豁免（放行买点）`
              : "未达 +1.0 放量门槛（拦截缩量一日游，仅深跌地量坑与国家队护盘豁免）",
        });
        if (s5Val !== null) {
          const p5Ssec = ssecClosed.length >= 6
            ? pct(Number(bLast.close), Number(ssecClosed[ssecClosed.length - 6].close))
            : null;
          crossFactors.push({
            symbol: "SSEC·S5",
            label: "昨日上证势能 S5（T-1）",
            date: dV,
            close: rnd(s5Val, 2),
            display: `S5 ${s5Val >= 0 ? "+" : ""}${Number(s5Val).toFixed(2)}`,
            metric: p5Ssec !== null ? `5d ${p5Ssec >= 0 ? "+" : ""}${p5Ssec.toFixed(2)}%` : (ovExempted ? "深跌豁免" : "常规势能"),
            tone: ovExempted ? "bull" : "neutral",
            note: ovExempted
              ? "★ 触发深跌负势能地量豁免（S5 ≤ -1.25 → 豁免放量要求挽救黄金坑）"
              : "未达 -1.25 深跌豁免线（维持 Vol Z20 ≥ +1.0 放量门槛）",
          });
        }
      }

      const ntHist = computeNationalTeamHistory(bySym.get("000001.SS") || [], bySym);
      if (ntHist && ntHist.size) {
        const ntDays = [...ntHist.keys()].sort();
        const ntPos = lowerBound(ntDays, dateStr) - 1;
        if (ntPos >= 0) {
          const rec = ntHist.get(ntDays[ntPos]);
          const mz = rec.mean_z20;
          const cnt = Number(rec.active_count || 0);
          const yi = Number(rec.total_rmb_yi || 0);
          const trig = Boolean(rec.triggered);
          const zMap = rec.etf_z20 || {};
          const subParts = NATIONAL_TEAM_ETFS
            .filter(([sym]) => zMap[sym] !== undefined)
            .map(([sym, tag]) => `${tag} ${zMap[sym] >= 0 ? "+" : ""}${Number(zMap[sym]).toFixed(2)}`);
          crossFactors.push({
            symbol: "HUIJIN·ETF",
            label: "昨日四大宽基护盘（T-1）",
            date: rec.date,
            close: rnd(yi, 2),
            display: `${yi.toFixed(1)}亿`,
            z20: mz != null ? rnd(mz, 2) : null,
            metric: mz != null ? `均值 Z20 ${mz >= 0 ? "+" : ""}${Number(mz).toFixed(2)} (${cnt}只)` : `${cnt}只有效`,
            tone: trig ? "bull" : "neutral",
            note:
              (trig ? "★ 触发国家队宽基护盘买点（均值 Z20 ≥ +1.5）· " : "未达 +1.5 护盘阈值 · ") +
              subParts.join(" / "),
          });
        }
      }

      for (const [sym, lbl] of [["ASHR", "夜盘沪深300 · ASHR"], ["FXI", "夜盘中国大盘 · FXI"]]) {
        const arr = (bySym.get(sym) || []).filter((r) => Number(r.close) > 0);
        if (arr.length) {
          const n = arr.length;
          const c0 = Number(arr[n - 1].close);
          const p1 = n >= 2 ? pct(c0, Number(arr[n - 2].close)) : null;
          const p5 = n >= 6 ? pct(c0, Number(arr[n - 6].close)) : null;
          const p20 = n >= 21 ? pct(c0, Number(arr[n - 21].close)) : null;
          const mParts = [];
          if (p1 != null) mParts.push(`1d ${p1 >= 0 ? "+" : ""}${p1.toFixed(2)}%`);
          if (p5 != null) mParts.push(`5d ${p5 >= 0 ? "+" : ""}${p5.toFixed(2)}%`);
          crossFactors.push({
            symbol: sym,
            label: lbl,
            date: arr[n - 1].date,
            close: rnd(c0, 2),
            metric: mParts.length ? mParts.join(" · ") : "—",
            tone: p1 != null && p1 > 0 ? "bull" : p1 != null && p1 < 0 ? "bear" : "neutral",
            note: p20 != null ? `20d ${p20 >= 0 ? "+" : ""}${p20.toFixed(2)}% · 隔夜海外中国资产风向标（观察参考）` : "隔夜海外中国资产风向标（观察参考）",
          });
        }
      }

      const cnyArr = (bySym.get("CNY=X") || []).filter((r) => Number(r.close) > 0);
      if (cnyArr.length) {
        const n = cnyArr.length;
        const c0 = Number(cnyArr[n - 1].close);
        const p5 = n >= 6 ? pct(c0, Number(cnyArr[n - 6].close)) : null;
        const p20 = n >= 21 ? pct(c0, Number(cnyArr[n - 21].close)) : null;
        const deprec = p20 != null && p20 > 0;
        const mParts = [];
        if (p5 != null) mParts.push(`5d ${p5 >= 0 ? "+" : ""}${p5.toFixed(2)}%`);
        if (p20 != null) mParts.push(`20d ${p20 >= 0 ? "+" : ""}${p20.toFixed(2)}%`);
        crossFactors.push({
          symbol: "CNY=X",
          label: "美元兑人民币 · USD/CNY",
          date: cnyArr[n - 1].date,
          close: rnd(c0, 4),
          display: c0.toFixed(4),
          metric: mParts.length ? mParts.join(" · ") : "—",
          tone: deprec ? "bear" : p20 != null && p20 < 0 ? "bull" : "neutral",
          note: deprec ? "20日上行（人民币贬值通道 → 触发卖出汇率共振项）" : "20日下行（人民币升值 → 外资汇率环境偏多）",
        });
      }
    }

    const cal = evDoc?.calendar || {};
    const sigMs = new Date(`${sigIso}T00:00:00Z`).getTime();
    const macroCalendar = [
      ["cpi", "CPI 通胀"],
      ["nfp", "NFP 非农"],
      ["fomc", "FOMC 决议"],
    ].map(([key, label]) => {
      const nextDate = (cal[key] || []).find((d) => d >= sigIso) || null;
      const daysAway = nextDate ? Math.round((new Date(`${nextDate}T00:00:00Z`).getTime() - sigMs) / 86400000) : null;
      let status = "常规期";
      let activeKind = "";
      if (daysAway != null) {
        if (key === "cpi" && daysAway <= 3) { status = "买入触发窗口 (0-3d)"; activeKind = "trigger"; }
        else if (key === "nfp" && daysAway >= 3 && daysAway <= 7) { status = "买入触发窗口 (3-7d)"; activeKind = "trigger"; }
        else if (key === "fomc" && daysAway === 0) { status = "决议日否决窗口"; activeKind = "veto"; }
      }
      return { key, label, next_date: nextDate, days_away: daysAway, status, active_kind: activeKind };
    });

    const seenNews = new Set();
    const enrichedNews = [];
    for (const r of newsRows) {
      const title = String(r.title || "").trim();
      if (!title || seenNews.has(title.toLowerCase())) continue;
      seenNews.add(title.toLowerCase());
      const cls = classifyNewsRow(r);
      const isFin = /wsj|cnbc|yahoo|federalreserve|sec\.gov|reuters|bloomberg/i.test(String(r.domain || ""));
      enrichedNews.push({
        as_of: r.as_of,
        title,
        url: String(r.url || ""),
        domain: String(r.domain || r.source || ""),
        tags: cls.tags.slice(0, 4),
        sentiment: cls.sentiment,
        _rel: (isFin ? 3 : 0) + cls.tags.length * 2,
      });
    }
    const kw = scanKeywords(enrichedNews.map((x) => x.title));
    enrichedNews.sort((a, b) => b._rel - a._rel);
    const dayRec = (llmInd?.recent_days || []).find((d) => d.as_of === sigIso) || {};
    let dsLabel = dayRec.deepseek || null;
    let qwLabel = dayRec.qwen || null;
    for (const lr of labelRows || []) {
      let parsed = lr.label;
      if (typeof parsed === "string") {
        try { parsed = JSON.parse(parsed); } catch { parsed = null; }
      }
      if (!parsed || typeof parsed !== "object") continue;
      if (lr.prompt_version === "inefficiency-v2") {
        const fam = FAMILY_LABELS_CN[parsed.primary_family] ? parsed.primary_family : "noise";
        const actionable = Boolean(parsed.actionable && fam !== "noise");
        const shock = actionable ? Number(parsed.shock_score || 0) : 0;
        const norm = {
          model: lr.model || "deepseek-chat",
          prompt_version: "inefficiency-v2",
          actionable,
          primary_family: actionable ? fam : "noise",
          primary_family_cn: FAMILY_LABELS_CN[actionable ? fam : "noise"],
          forced_actor: actionable ? String(parsed.forced_actor || "刚性交易盘") : "无（常规媒体噪音）",
          verify_metric: String(parsed.verify_metric || "纯量价因子"),
          shock_score: rnd(shock, 3),
          structural_alert: actionable && shock >= 0.65,
          veto: actionable && shock >= 0.65,
          evidence: String(parsed.evidence || ""),
          note: String(parsed.note || ""),
        };
        if (String(lr.model || "").toLowerCase().includes("qwen")) qwLabel = norm;
        else dsLabel = norm;
      } else if (lr.prompt_version === "surprise-v1" && (!dsLabel || dsLabel.prompt_version !== "inefficiency-v2")) {
        const sur = String(parsed.surprise || "none");
        const ev = String(parsed.evidence || "");
        const isNoise = sur === "none" || isPureNoiseHeadline(ev);
        const cat = String(parsed.category || "");
        const fam = isNoise ? "noise" : (cat === "trade" ? "forced_flow" : cat === "credit" ? "microstructure" : ["monetary", "inflation", "growth"].includes(cat) ? "underreaction" : "volatility_regime");
        const shock = isNoise ? 0 : (sur === "strong" ? 0.72 : 0.42);
        dsLabel = {
          model: lr.model || "deepseek-chat",
          prompt_version: "surprise-v1",
          actionable: !isNoise,
          primary_family: fam,
          primary_family_cn: FAMILY_LABELS_CN[fam],
          forced_actor: isNoise ? "无（常规媒体噪音）" : "历史旧记录映射",
          verify_metric: "跨资产5因子与开盘跳空",
          shock_score: shock,
          structural_alert: !isNoise && shock >= 0.65,
          veto: !isNoise && shock >= 0.65,
          evidence: ev,
          note: `[旧版记录映射] ${cat || "other"} / ${sur}`,
          legacy: true,
        };
      } else if (lr.prompt_version === "news-label-v1" && String(lr.model || "").includes("qwen") && (!qwLabel || qwLabel.prompt_version !== "inefficiency-v2")) {
        const sev = Number(parsed.severity || 0);
        const noteTxt = String(parsed.note || "");
        const isNoise = sev < 0.45 || isPureNoiseHeadline(noteTxt);
        const fam = isNoise ? "noise" : "volatility_regime";
        qwLabel = {
          model: lr.model || "qwen3.8-flash",
          prompt_version: "news-label-v1",
          actionable: !isNoise,
          primary_family: fam,
          primary_family_cn: FAMILY_LABELS_CN[fam],
          forced_actor: isNoise ? "无（常规媒体噪音）" : "历史旧记录映射",
          verify_metric: "波动率 VIX/ATR 与信用利差",
          shock_score: isNoise ? 0 : rnd(sev, 3),
          structural_alert: !isNoise && sev >= 0.65,
          veto: !isNoise && sev >= 0.65,
          note: noteTxt,
          legacy: true,
        };
      }
    }
    const polyOut = sigIso < "2023-01-01"
      ? { available: false, as_of: sigIso, mode: "pre_polymarket", note: `该信号日（${sigIso}）早于 Polymarket 宏观与利率 CLOB 盘口覆盖期（2023+）。`, items: [] }
      : (polyMeta && Array.isArray(polyMeta.items) && sigIso >= daysAgoStr(3)
        ? { available: polyMeta.items.length > 0, as_of: sigIso, mode: "snapshot", items: polyMeta.items.slice(0, 6), note: "" }
        : { available: false, as_of: sigIso, mode: "edge_static", note: "历史按日 CLOB 赔率在本地服务实时回溯。", items: [] });

    return json({
      ok: true,
      market,
      market_date: dateStr,
      signal_date: sigIso,
      signal_row: {
        score: score != null ? rnd(score, 4) : null,
        threshold: threshold != null ? rnd(threshold, 4) : null,
        sell_threshold: sellThreshold != null ? rnd(sellThreshold, 4) : null,
        entry: sigRow?.entry != null ? rnd(sigRow.entry, 2) : null,
        entry_at: sigRow?.entry_at || null,
        base_close: sigRow?.base_close != null ? rnd(sigRow.base_close, 2) : null,
        close3: sigRow?.close3 != null ? rnd(sigRow.close3, 2) : null,
        close5: sigRow?.close5 != null ? rnd(sigRow.close5, 2) : null,
        outcome: sigRow?.outcome ?? null,
        hit3: sigRow?.hit3 ?? null,
      },
      cross_factors: crossFactors,
      macro_calendar: macroCalendar,
      news: {
        as_of: sigIso,
        total_count: enrichedNews.length,
        keywords: { risk_off_hits: kw.risk_off_hits, risk_on_hits: kw.risk_on_hits, hits: kw.hits.slice(0, 8) },
        llm: { deepseek: dsLabel, qwen: qwLabel },
        items: enrichedNews.slice(0, 10).map(({ _rel, ...rest }) => rest),
      },
      polymarket: polyOut,
    });
  } catch (err) {
    return json({ ok: false, error: String(err && err.message ? err.message : err) }, 500);
  }
}

async function fetchExtendedHoursResponse(market) {
  const usSymbols = { spy: "SPY", qqq: "QQQ", ndx: "QQQ" };
  const symbol = usSymbols[market];
  if (!symbol) return json({ ok: true, supported: false, market });
  try {
    const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(symbol)}?interval=1m&range=1d&includePrePost=true`;
    const res = await fetch(url, { headers: { "User-Agent": "forecast-log" } });
    if (!res.ok) return json({ ok: false, supported: true, market, error: `Yahoo HTTP ${res.status}` });
    const payload = await res.json();
    const result = payload?.chart?.result?.[0];
    if (!result) return json({ ok: false, supported: true, market, error: "Empty Yahoo chart result" });
    const meta = result.meta || {};
    const periods = meta.currentTradingPeriod || {};
    const preP = periods.pre || {};
    const regP = periods.regular || {};
    const postP = periods.post || {};
    const inPeriod = (ts, p, incEnd = false) => p.start != null && p.end != null && (incEnd ? (ts >= p.start && ts <= p.end) : (ts >= p.start && ts < p.end));
    const stamps = result.timestamp || [];
    const q = result.indicators?.quote?.[0] || {};
    const closes = q.close || [];
    const vols = q.volume || [];
    const nyPartsFmt = new Intl.DateTimeFormat("en-CA", {
      timeZone: "America/New_York",
      year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hour12: false,
    });
    const parseNy = (ts) => {
      const parts = nyPartsFmt.formatToParts(new Date(ts * 1000));
      const get = (t) => parts.find((p) => p.type === t).value;
      return {
        day: `${get("year")}-${get("month")}-${get("day")}`,
        hm: Number(get("hour")) * 60 + Number(get("minute")),
      };
    };
    const valid = [];
    for (let i = 0; i < stamps.length; i++) {
      const ts = stamps[i];
      const c = closes[i];
      if (ts == null || c == null || c <= 0) continue;
      const ny = parseNy(Number(ts));
      valid.push([Number(ts), ny.day, ny.hm, Math.round(Number(c) * 10000) / 10000, Math.max(0, Number(vols[i] || 0))]);
    }
    const latestDay = valid.length ? valid[valid.length - 1][1] : null;
    const buckets = { pre: [], regular: [], post: [] };
    for (const [ts, day, hm, c, v] of valid) {
      if (day !== latestDay) continue;
      const item = [ts, c, v];
      if (hm >= 240 && hm < 570) buckets.pre.push(item);
      else if (hm >= 570 && hm < 960) buckets.regular.push(item);
      else if (hm >= 960 && hm <= 1200) buckets.post.push(item);
    }
    const nowEpoch = Math.floor(Date.now() / 1000);
    let sessionPhase = "closed";
    if (inPeriod(nowEpoch, preP)) sessionPhase = "pre";
    else if (inPeriod(nowEpoch, regP)) sessionPhase = "regular";
    else if (inPeriod(nowEpoch, postP, true)) sessionPhase = "post";

    const regClose = buckets.regular.length
      ? buckets.regular[buckets.regular.length - 1][1]
      : (meta.regularMarketPrice > 0 ? Math.round(Number(meta.regularMarketPrice) * 10000) / 10000
        : (meta.chartPreviousClose > 0 ? Math.round(Number(meta.chartPreviousClose) * 10000) / 10000 : null));

    const summarize = (items) => {
      if (!items.length) return null;
      const [ts, price] = items[items.length - 1];
      const volume = items.reduce((a, b) => a + b[2], 0);
      const dt = new Date(ts * 1000);
      const etStr = new Intl.DateTimeFormat("sv-SE", { timeZone: "America/New_York", year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" }).format(dt) + " ET";
      const bjStr = new Intl.DateTimeFormat("sv-SE", { timeZone: "Asia/Shanghai", year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" }).format(dt) + " BJT";
      return {
        price,
        change: regClose ? Math.round((price - regClose) * 10000) / 10000 : null,
        change_pct: regClose ? Math.round((price / regClose - 1) * 1e6) / 1e6 : null,
        volume,
        timestamp: ts,
        time_et: etStr,
        time_bj: bjStr,
      };
    };
    const preInfo = summarize(buckets.pre);
    const postInfo = summarize(buckets.post);
    let extSession = "none";
    let extInfo = null;
    if (sessionPhase === "pre" && preInfo) { extSession = "pre"; extInfo = preInfo; }
    else if (sessionPhase === "post" || sessionPhase === "closed") {
      if (postInfo) { extSession = "post"; extInfo = postInfo; }
      else if (preInfo) { extSession = "pre"; extInfo = preInfo; }
    } else if (sessionPhase === "regular") {
      extSession = "regular";
    }
    return json({
      ok: true,
      supported: true,
      market,
      symbol,
      session_phase: sessionPhase,
      regular_close: regClose,
      extended_session: extSession,
      extended_price: extInfo ? extInfo.price : null,
      extended_change: extInfo ? extInfo.change : null,
      extended_change_pct: extInfo ? extInfo.change_pct : null,
      extended_volume: extInfo ? extInfo.volume : null,
      extended_time_et: extInfo ? extInfo.time_et : null,
      extended_time_bj: extInfo ? extInfo.time_bj : null,
      pre: preInfo,
      post: postInfo,
    });
  } catch (err) {
    return json({ ok: false, supported: true, market, error: String(err && err.message ? err.message : err) });
  }
}
