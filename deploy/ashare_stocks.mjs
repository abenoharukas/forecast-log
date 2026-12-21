/**
 * Edge JavaScript mirror of `src/forecast_log/ashare_stocks.py` for:
 * - `/api/xiangnong` (`/api/300475`) — 300475.SZ 香农芯创
 * - `/api/haiguang`  (`/api/688041`) — 688041.SS 海光信息
 * - `/api/changxin`  (`/api/688825`) — 688825.SS 长鑫科技
 * - `/api/jushi`     (`/api/600176`) — 600176.SS 中国巨石
 *
 * Enforces 100% bit-for-bit parity with Python (`k <= i - H` causal Bayesian IC shrinkage,
 * Platt calibration, 1D/5D/15D block-conformal CNY price cones, V6.2 14-day staleness cap
 * & fail-closed BLIND governance, and Quarter-Kelly single-stock risk wall).
 */

export const MAX_STALENESS_DAYS = 14;
export const MIN_ACTIVE_FACTORS = 4;

export const STOCK_CONFIGS = {
  xiangnong: {
    slug: "xiangnong",
    symbol: "300475.SZ",
    code: "300475",
    exchange: "SZSE",
    short_name: "香农芯创",
    name: "香农芯创 · 香农芯创科技股份有限公司",
    badge: "SZSE 300475 · SK海力士HBM/DRAM代理 + 海普存储",
    route_hint: "独立路径 /xiangnong (别名 /300475) · 不在主看板展示",
    warmup: 65,
    z_window: 120,
    z_min_periods: 25,
    rsi_period: 14,
    bb_window: 20,
    buy_threshold: 0.72,
    trim_threshold: -0.65,
    peak_tp_pct: 2.0,
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.18,
    shrink_k: 60.0,
    cn_symbols: ["300475.SZ", "688008.SS", "001309.SZ", "688525.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["MU", "SOXX", "^TNX", "CNY=X"],
    peers: ["688008.SS", "001309.SZ", "688525.SS"],
    cmp1: { symbol: "688008.SS", label: "688008.SS 澜起科技" },
    cmp2: { symbol: "512480.SS", label: "512480.SS 半导体ETF" },
    fundamentals: {
      total_shares_billion: 4.5754,
      rev_2026_q1_q3_yi: 1064.26,
      rev_yoy_pct: 303.14,
      profit_2026_q1_q3_yi: 53.4,
      profit_yoy_pct: 1386.13,
      net_profit_2026e_yi: 66.5,
      target_pe_anchor: 9.0,
      anchor_label: "9x 26E PE 估值锚",
      summary_note: "2026Q1–Q3 营收 1,064.26 亿元（+303.14%），归母净利 53.40 亿元（+1386.13%）；单 Q3 归母净利 16.99 亿元（+743.02%），受益 AI 服务器 HBM/DDR5 涨价与海普企业级 SSD 放量。",
    },
    milestones: [
      { month_day: "01-31", label: "创业板年度业绩预告窗口（核验 Q4 存储分销毛利率与海普存储出货）" },
      { month_day: "04-28", label: "年报与一季报同步披露窗口（核验存货周转与大客户长协备货）" },
      { month_day: "08-28", label: "半年报与 AI 服务器企业级存储放量验证窗口" },
      { month_day: "10-27", label: "三季报与北美/国内云厂商次年存储资本开支指引窗口" },
    ],
    factors: [
      {
        key: "us_mu_overnight",
        label: "隔夜美光 MU 存储风向 (D_us < T)",
        weight: 0.28,
        source: "MU (美光科技隔夜收盘)",
        desc: "严格取 T 日 A 股开盘前已收盘的美光科技 1D 对数收益 Z 分数；全球 DRAM/HBM 现货与合约预期先行映射。",
      },
      {
        key: "quiet_pullback",
        label: "5D 缩量回调与筹码惜售度",
        weight: 0.24,
        source: "300475.SZ 量价衰竭",
        desc: "股价 5D 回撤叠加 20D 成交量萎缩（Vol Z20 < 0）时得分走高；过滤放量破位、捕捉缩量洗盘后的 5D 弹性。",
      },
      {
        key: "us_soxx_lead",
        label: "隔夜费城半导体 SOXX 3D 动量",
        weight: 0.18,
        source: "SOXX (隔夜 3D 动量)",
        desc: "严格取 < T 日的费城半导体 ETF 3D 动量 Z 分数；刻画全球 AI 算力硬件链共振顺风。",
      },
      {
        key: "mkt_panic_rescue",
        label: "大盘急跌错杀与宽基放量护盘",
        weight: 0.18,
        source: "000001.SS + 510300/159915",
        desc: "上证 5D 急跌幅度叠加沪深 300/创业板 ETF 异常放量 Z20；捕捉系统性恐慌出清后的高 Beta 领涨修复。",
      },
      {
        key: "storage_peer_lag",
        label: "A 股存储模组同业 5D 补涨差",
        weight: 0.12,
        source: "mean(688008,001309,688525) - 300475",
        desc: "澜起科技、德明利、佰维存储 5D 均值收益减香农芯创 5D 收益；存储板块先动而个股滞后时具备补涨收敛。",
      },
    ],
  },
  haiguang: {
    slug: "haiguang",
    symbol: "688041.SS",
    code: "688041",
    exchange: "SSE",
    short_name: "海光信息",
    name: "海光信息 · 海光信息技术股份有限公司",
    badge: "SSE 688041 · 国产 x86 CPU + 深算 DCU 算力龙头",
    route_hint: "独立路径 /haiguang (别名 /688041) · 不在主看板展示",
    warmup: 65,
    z_window: 120,
    z_min_periods: 25,
    rsi_period: 14,
    bb_window: 20,
    buy_threshold: 0.75,
    trim_threshold: -0.68,
    peak_tp_pct: 2.0,
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.2,
    shrink_k: 60.0,
    cn_symbols: ["688041.SS", "603019.SS", "688256.SS", "688008.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["SOXX", "^TNX", "CNY=X"],
    peers: ["603019.SS", "688256.SS", "688008.SS"],
    cmp1: { symbol: "603019.SS", label: "603019.SS 中科曙光" },
    cmp2: { symbol: "512480.SS", label: "512480.SS 半导体ETF" },
    fundamentals: {
      total_shares_billion: 23.2434,
      rev_2026_q1_q3_yi: 149.55,
      rev_yoy_pct: 57.58,
      profit_2026_q1_q3_yi: 28.47,
      profit_yoy_pct: 45.12,
      net_profit_2026e_yi: 41.5,
      target_pe_anchor: 115.0,
      anchor_label: "115x 26E PE 算力中枢锚",
      summary_note: "2026Q1–Q3 营收 149.55 亿元（+57.58%），归母净利 28.47 亿元（+45.12%），剔除股份支付后归母净利 35.86 亿元（+76.90%）；信创服务器 CPU 与深算三号 DCU 持续放量。",
    },
    milestones: [
      { month_day: "02-26", label: "科创板年度业绩快报窗口（核验深算 DCU 与高端 CPU 交付放量）" },
      { month_day: "04-20", label: "年报与一季报窗口（核验合同负债、存货备货与研发资本化率）" },
      { month_day: "08-22", label: "半年报与运营商/金融信创智算招标落地窗口" },
      { month_day: "10-21", label: "三季报与下一代深算架构流片/商业化进展窗口" },
    ],
    factors: [
      {
        key: "quiet_pullback",
        label: "5D 缩量回撤蓄力 (Quiet Pullback)",
        weight: 0.26,
        source: "688041.SS 缩量洗盘度",
        desc: "5D 回调伴随 20D 量能显著收缩（Vol Z20 < 0）时触发高分；科创算力机构重仓股在缩量回踩时胜率显著优于放量追涨。",
      },
      {
        key: "mkt_panic_rescue",
        label: "大盘急跌错杀与宽基 ETF 护盘",
        weight: 0.24,
        source: "000001.SS + 510300/159915",
        desc: "市场系统性回调叠加沪深 300/创业板 ETF 放量承接 Z20；海光作为科创 50 核心权重在宽基护盘期具备强反弹确定性。",
      },
      {
        key: "compute_peer_lag",
        label: "国产算力生态同业 5D 补涨差",
        weight: 0.2,
        source: "mean(603019,688256,688008) - 688041",
        desc: "中科曙光、寒武纪、澜起科技 5D 均值收益减海光信息 5D 收益；算力产业链启动而海光短线滞涨时均值收敛。",
      },
      {
        key: "us_soxx_lead",
        label: "隔夜费城半导体 SOXX 2D 映射",
        weight: 0.15,
        source: "SOXX (< T 日收盘)",
        desc: "严格按 < T 日对齐的海外 AI 芯片指数 2D 涨跌幅因果 Z 分数。",
      },
      {
        key: "vsumd5_clv",
        label: "Qlib158 5D 卖盘衰竭与下影承接",
        weight: 0.15,
        source: "688041.SS VSUMD5 + CLV",
        desc: "近 5 日下跌成交占比极值耗竭叠加当日收盘位置（CLV）企稳回升，确认短线抛压枯竭。",
      },
    ],
  },
  changxin: {
    slug: "changxin",
    symbol: "688825.SS",
    code: "688825",
    exchange: "SSE",
    short_name: "长鑫科技",
    name: "长鑫科技 · 长鑫科技集团股份有限公司",
    badge: "SSE 688825 · 2026-07-27 IPO (发行价 ¥8.66) · 国产 DRAM 龙头",
    route_hint: "独立路径 /changxin (别名 /688825) · 不在主看板展示",
    warmup: 12,
    z_window: 25,
    z_min_periods: 8,
    rsi_period: 7,
    bb_window: 10,
    buy_threshold: 0.78,
    trim_threshold: -0.58,
    peak_tp_pct: 2.5,
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.15,
    shrink_k: 18.0,
    ipo_offer_price: 8.66,
    ipo_date: "2026-07-27",
    lockups: [
      { date: "2027-01-27", label: "首发网下配售 6 个月限售股解禁窗口（次新流动性扩容关键节点）" },
      { date: "2027-07-27", label: "首发战略配售及 12 个月限售股解禁窗口" },
    ],
    cn_symbols: ["688825.SS", "688008.SS", "300475.SZ", "688525.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["MU", "SOXX", "^TNX", "CNY=X"],
    peers: ["688008.SS", "300475.SZ", "688525.SS"],
    cmp1: { symbol: "688008.SS", label: "688008.SS 澜起科技" },
    cmp2: { symbol: "300475.SZ", label: "300475.SZ 香农芯创" },
    fundamentals: {
      total_shares_billion: 669.75,
      rev_2026_q1_q3_yi: 2690.24,
      rev_yoy_pct: 738.51,
      profit_2026_q1_q3_yi: 1320.4,
      profit_yoy_pct: 1993.0,
      net_profit_2026e_yi: 1800.0,
      target_pe_anchor: 16.0,
      anchor_label: "16x 26E PE 周期中枢锚",
      summary_note: "2026-07-27 科创板上市（发行价 ¥8.66）；2026Q1–Q3 营收 2,690.24 亿元（+738.51%），归母净利 1,320.40 亿元（单 Q3 归母净利 544.35 亿元，环比 +19.38%），并公告拟以 25–50 亿元回购股份。需重点盯防 2027-01-27 首发 6 个月网下限售股解禁。",
    },
    milestones: [
      { month_day: "01-27", label: "首发网下配售 6 个月限售股解禁窗口（T-12d ~ T+5d 自动激活次新解禁门控）" },
      { month_day: "04-29", label: "上市后首份年报与一季报窗口（核验 DRAM 晶圆出货均价与 HBM 良率）" },
      { month_day: "07-27", label: "上市满一周年战略配售限售股解禁窗口" },
      { month_day: "10-30", label: "三季报与全球存储周期资本开支核验窗口" },
    ],
    factors: [
      {
        key: "memory_peer_lag",
        label: "A 股存储链 3D 领涨补涨差",
        weight: 0.26,
        source: "mean(688008,300475,688525) - 688825",
        desc: "澜起科技、香农芯创、佰维存储 3D 均值收益减长鑫科技 3D 收益的 25 日因果 Z 分数；捕捉存储同业先行反弹后的次新收敛。",
      },
      {
        key: "rsi7_oversold",
        label: "次新短周期 RSI(7) 超卖赔率",
        weight: 0.24,
        source: "688825.SS (50 - RSI_7)",
        desc: "针对上市百日内高换手次新股采用 7 日短周期 RSI 偏离度；过滤上市初期单边降温段的过早抄底。",
      },
      {
        key: "bb10_pullback",
        label: "10D 布林带与 5D 波动率回撤回归",
        weight: 0.22,
        source: "688825.SS (-0.65*BB_Z10 - 0.35*R5_scaled)",
        desc: "刻画股价回踩 10D 布林下轨且经日内振幅尺度标准化后的短线超跌弹性。",
      },
      {
        key: "semi_regime",
        label: "半导体 ETF 相对沪深 300 景气顺风",
        weight: 0.15,
        source: "512480.SS - 510300.SS (8D)",
        desc: "半导体板块相对大盘宽基的 8D 超额动量 Z 分数；仅在硬科技资金回流期提高低吸权重。",
      },
      {
        key: "us_mu_lead",
        label: "隔夜美光 MU 相对收敛差 (D_us < T)",
        weight: 0.13,
        source: "0.6*MU_3D - 0.4*688825_3D",
        desc: "严格取 < T 日的美光科技 3D 涨跌幅与长鑫科技 3D 表现差；连接全球 DRAM 定价锚。",
      },
    ],
  },
  jushi: {
    slug: "jushi",
    symbol: "600176.SS",
    code: "600176",
    exchange: "SSE",
    short_name: "中国巨石",
    name: "中国巨石 · 中国巨石股份有限公司",
    badge: "SSE 600176 · 全球玻纤龙头 + AI 高频覆铜板 Low-Dk 电子布",
    route_hint: "独立路径 /jushi (别名 /600176) · 不在主看板展示",
    warmup: 85,
    z_window: 120,
    z_min_periods: 25,
    rsi_period: 14,
    bb_window: 20,
    buy_threshold: 0.65,
    trim_threshold: -0.72,
    peak_tp_pct: 2.0,
    target_portfolio_vol: 0.16,
    single_stock_max_weight: 0.22,
    shrink_k: 55.0,
    cn_symbols: ["600176.SS", "002080.SZ", "301526.SZ", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["^TNX", "CNY=X", "SOXX"],
    peers: ["002080.SZ", "301526.SZ"],
    cmp1: { symbol: "002080.SZ", label: "002080.SZ 中材科技" },
    cmp2: { symbol: "510300.SS", label: "510300.SS 沪深300ETF" },
    fundamentals: {
      total_shares_billion: 40.0314,
      rev_2026_q1_q3_yi: 180.78,
      rev_yoy_pct: 30.02,
      profit_2026_q1_q3_yi: 53.13,
      profit_yoy_pct: 102.11,
      net_profit_2026e_yi: 70.5,
      target_pe_anchor: 18.0,
      anchor_label: "18x 26E PE 景气中枢锚",
      summary_note: "2026Q1–Q3 营收 180.78 亿元（+30.02%），利润总额 65.33 亿元（+102.11%），归母净利 53.13 亿元（同比翻倍）；电子布连续复价兑现至报表，AI 高速覆铜板用低介电玻纤布需求旺盛。",
    },
    milestones: [
      { month_day: "03-21", label: "年报与年度分红预案窗口（核验粗纱/电子布吨净利与冷修技改产能）" },
      { month_day: "04-25", label: "一季报与春季玻纤池窑复价函落地核验窗口" },
      { month_day: "08-24", label: "半年报与 AI 覆铜板 Low-Dk 电子布出货占比披露窗口" },
      { month_day: "10-22", label: "三季报与四季度风电纱/电子布库存天数核验窗口" },
    ],
    factors: [
      {
        key: "inst_vol_accum",
        label: "机构放量建仓吸筹脉冲 (+Vol Z20)",
        weight: 0.3,
        source: "600176.SS 20D 量比 Z 分数",
        desc: "千亿市值周期成长龙头在玻纤/电子布提价拐点出现机构放量流入时具备显著 5D 动量延续性（2020–2023 与 2024–2026 双样本外 IC 均为强正值）。",
      },
      {
        key: "cycle_mom_60d",
        label: "玻纤与电子布 60D 中期景气趋势",
        weight: 0.22,
        source: "600176.SS 60D 趋势动量",
        desc: "60 交易日中期对数收益因果 Z 分数；顺应工业品提价景气主升段，规避降价去库下行周期的左侧接刀。",
      },
      {
        key: "rel_hs300_lag20",
        label: "20D 相对沪深 300 阶段歇脚蓄力",
        weight: 0.2,
        source: "-(600176_20D - 510300_20D)",
        desc: "在 60D 中期景气向上前提下，捕捉个股近 20D 相对沪深 300 阶段休整消化获利盘后的二次启动点。",
      },
      {
        key: "mkt_dip_huijin",
        label: "大盘 5D 回调错杀与宽基护盘共振",
        weight: 0.16,
        source: "510300.SS 5D 回调 + 宽基放量 Z20",
        desc: "沪深 300 近 5D 回调叠加宽基 ETF 放量护盘；提供顺周期蓝筹的低吸安全垫。",
      },
      {
        key: "macro_peer_sync",
        label: "海外利率汇率缓和与中材同业放量",
        weight: 0.12,
        source: "-Δ^TNX - ΔCNY (< T) + 002080 量能",
        desc: "10Y 美债与美元兑人民币 10D 回落（外资顺周期偏好改善）叠加玻纤双雄中材科技同步放量。",
      },
    ],
  },
};

export const SLUG_ALIASES = {
  xiangnong: "xiangnong",
  shannon: "xiangnong",
  "300475": "xiangnong",
  "300475.sz": "xiangnong",
  haiguang: "haiguang",
  hygon: "haiguang",
  "688041": "haiguang",
  "688041.ss": "haiguang",
  "688041.sh": "haiguang",
  changxin: "changxin",
  cxmt: "changxin",
  "688825": "changxin",
  "688825.ss": "changxin",
  "688825.sh": "changxin",
  jushi: "jushi",
  "600176": "jushi",
  "600176.ss": "jushi",
  "600176.sh": "jushi",
};

export function resolveStockSlug(key) {
  return SLUG_ALIASES[String(key || "").trim().toLowerCase()] || null;
}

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

function quantileSorted(s, q) {
  const m = s.length;
  if (!m) return NaN;
  if (q <= 0) return s[0];
  if (q >= 1) return s[m - 1];
  const pos = (m - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return s[lo];
  const frac = pos - lo;
  return s[lo] * (1 - frac) + s[hi] * frac;
}

function median(vals) {
  if (!vals.length) return NaN;
  return quantileSorted([...vals].sort((a, b) => a - b), 0.5);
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

function alignClosedSeries(targetDates, rows, strictPrev = false, withVolume = false, maxStalenessDays = MAX_STALENESS_DAYS) {
  const n = targetDates.length;
  const outC = new Float64Array(n).fill(NaN);
  const outV = new Float64Array(n).fill(NaN);
  const bars = closedBars(rows);
  if (!bars.length) return { closes: outC, volumes: outV, lastGap: null };
  const odates = bars.map((b) => b.date);
  const ocloses = bars.map((b) => Number(b.close));
  const ovols = bars.map((b) => Number(b.volume ?? 0));
  let lastGap = null;
  for (let i = 0; i < n; i += 1) {
    const td = targetDates[i];
    const idx = (strictPrev ? bisectLeft(odates, td) : bisectRight(odates, td)) - 1;
    if (idx >= 0) {
      const gap = dayDiff(td, odates[idx]);
      if (i === n - 1) lastGap = gap;
      if (gap <= maxStalenessDays) {
        outC[i] = ocloses[idx];
        if (withVolume) outV[i] = ovols[idx];
      }
    }
  }
  return { closes: outC, volumes: outV, lastGap };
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

function causalZ(arr, window, minPeriods) {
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
    else out[i] = Math.max(-3.2, Math.min(3.2, (v - m) / sd));
  }
  return out;
}

function nextMilestone(dayIso, cfg) {
  const lockups = cfg.lockups || [];
  for (const lk of lockups) {
    const delta = dayDiff(lk.date, dayIso);
    if (delta >= -5) {
      return {
        date: lk.date,
        label: lk.label,
        days_to: delta,
        in_window: delta >= -5 && delta <= 12,
        is_lockup: true,
      };
    }
  }
  const yr0 = Number(dayIso.slice(0, 4));
  const cands = [];
  for (const yr of [yr0, yr0 + 1]) {
    for (const ev of cfg.milestones) {
      const evIso = `${yr}-${ev.month_day}`;
      const delta = dayDiff(evIso, dayIso);
      if (delta >= -3) cands.push({ delta, date: evIso, label: ev.label });
    }
  }
  cands.sort((a, b) => a.delta - b.delta);
  const top = cands[0];
  return {
    date: top.date,
    label: top.label,
    days_to: top.delta,
    in_window: top.delta >= -3 && top.delta <= 10,
    is_lockup: false,
  };
}

function lockupVetoAt(dayIso, cfg) {
  for (const lk of cfg.lockups || []) {
    const delta = dayDiff(lk.date, dayIso);
    if (delta >= -3 && delta <= 12) return true;
  }
  return false;
}

function buildHorizonCone(closes, highs, lows, horizon, compositeLast, warmup, rnd) {
  const n = closes.length;
  const logC = Float64Array.from(closes, (x) => Math.log(x));
  const rH = logRet(closes, horizon);
  const parkUnit = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    parkUnit[i] = (Math.log(Math.max(highs[i], lows[i]) / Math.max(lows[i], 1e-9)) ** 2) / (4 * Math.log(2));
  }

  const winV = n < 130 ? 10 : 20;
  const minCal = n < 130 ? 8 : 15;
  const scaleH = new Float64Array(n).fill(NaN);
  const startIdx = winV + horizon;
  for (let i = startIdx; i < n; i += 1) {
    let pSum = 0;
    const rhF = [];
    for (let j = i - winV + 1; j <= i; j += 1) {
      pSum += parkUnit[j];
      if (Number.isFinite(rH[j])) rhF.push(rH[j]);
    }
    const parkW = Math.sqrt(pSum / winV) * Math.sqrt(horizon) * 1.15;
    const rmsW = rhF.length >= Math.max(5, Math.floor(winV / 2)) ? Math.sqrt(mean(rhF.map((x) => x * x))) : parkW;
    scaleH[i] = Math.max(0.55 * rmsW + 0.45 * parkW, 0.01 * Math.sqrt(horizon));
  }

  const zReal = new Float64Array(n).fill(NaN);
  for (let i = 0; i < n - horizon; i += 1) {
    if (Number.isFinite(scaleH[i]) && scaleH[i] > 0) {
      zReal[i] = (logC[i + horizon] - logC[i]) / scaleH[i];
    }
  }

  const quantilesAt = (idx) => {
    const hiK = idx - horizon;
    if (hiK < startIdx + minCal) return null;
    const loK = Math.max(startIdx, hiK - 504);
    const pastF = [];
    for (let k = loK; k <= hiK; k += 1) {
      if (Number.isFinite(zReal[k])) pastF.push(zReal[k]);
    }
    if (pastF.length < minCal) return null;
    pastF.sort((a, b) => a - b);
    const mEff = Math.max(pastF.length / horizon, 6.0);
    const pad50 = Math.min(0.1, 0.8 / mEff);
    const pad80 = Math.min(0.06, 0.6 / mEff);
    return [
      quantileSorted(pastF, Math.max(0.01, 0.1 - pad80)),
      quantileSorted(pastF, Math.max(0.04, 0.25 - pad50)),
      quantileSorted(pastF, 0.5),
      quantileSorted(pastF, Math.min(0.96, 0.75 + pad50)),
      quantileSorted(pastF, Math.min(0.99, 0.9 + pad80)),
    ];
  };

  let in50 = 0;
  let in80 = 0;
  let evalN = 0;
  for (let i = Math.max(warmup, startIdx + minCal + horizon); i < n - horizon; i += 1) {
    const q = quantilesAt(i);
    const zi = zReal[i];
    if (!q || !Number.isFinite(zi)) continue;
    evalN += 1;
    if (zi >= q[1] && zi <= q[3]) in50 += 1;
    if (zi >= q[0] && zi <= q[4]) in80 += 1;
  }

  const lastIdx = n - 1;
  const spot = closes[lastIdx];
  const curScale = Number.isFinite(scaleH[lastIdx]) ? scaleH[lastIdx] : 0.022 * Math.sqrt(horizon);
  const qLive = quantilesAt(lastIdx) || [-1.2816, -0.6745, 0.0, 0.6745, 1.2816];
  const compClamped = compositeLast !== null && Number.isFinite(compositeLast) ? Math.max(-1.5, Math.min(1.5, compositeLast)) : 0.0;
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

export function computeAshareStockFromRows(slugOrCode, rowsBySymbol, { rnd, referenceDate = null, refreshMeta = null } = {}) {
  const slug = resolveStockSlug(slugOrCode);
  if (!slug || !STOCK_CONFIGS[slug]) {
    throw new Error(`Unsupported A-share stock slug: ${slugOrCode}`);
  }
  const cfg = STOCK_CONFIGS[slug];
  const round = rnd || ((v, d) => (Number.isFinite(v) ? Number(v.toFixed(d)) : null));

  const targetSym = cfg.symbol;
  const warmup = cfg.warmup;
  const zWin = cfg.z_window;
  const zMin = cfg.z_min_periods;
  const rsiP = cfg.rsi_period;
  const bbW = cfg.bb_window;
  const buyTh = cfg.buy_threshold;
  const trimTh = cfg.trim_threshold;
  const peakTpPct = cfg.peak_tp_pct;

  const tgtAll = rowsBySymbol.get(targetSym) || [];
  const bars = closedBars(tgtAll);
  if (bars.length < warmup + 6) {
    throw new Error(`${targetSym} 已收盘日线不足（当前 ${bars.length} 根，至少需要 ${warmup + 6} 根）`);
  }

  const n = bars.length;
  const dates = bars.map((b) => b.date);
  const opens = Float64Array.from(bars, (b) => Number(b.open ?? b.close));
  const highs = Float64Array.from(bars, (b) => Number(b.high ?? b.close));
  const lows = Float64Array.from(bars, (b) => Number(b.low ?? b.close));
  const closes = Float64Array.from(bars, (b) => Number(b.close));
  const volumes = Float64Array.from(bars, (b) => Number(b.volume ?? 0));
  const fetchedAt = tgtAll[tgtAll.length - 1]?.fetched_at || null;

  let intraday = null;
  if (tgtAll.length) {
    const tail = tgtAll[tgtAll.length - 1];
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

  const feedGaps = {};
  const cnC = {};
  const cnV = {};
  for (const sym of cfg.cn_symbols) {
    if (sym === targetSym) continue;
    const needVol = sym === "510300.SS" || sym === "159915.SZ" || sym === "002080.SZ";
    const aligned = alignClosedSeries(dates, rowsBySymbol.get(sym), false, needVol);
    cnC[sym] = aligned.closes;
    cnV[sym] = aligned.volumes;
    feedGaps[sym] = aligned.lastGap;
  }

  const macC = {};
  for (const sym of cfg.macro_symbols) {
    const aligned = alignClosedSeries(dates, rowsBySymbol.get(sym), true, false);
    macC[sym] = aligned.closes;
    feedGaps[sym] = aligned.lastGap;
  }

  const logC = Float64Array.from(closes, (x) => Math.log(x));
  const ret1 = new Float64Array(n);
  for (let i = 1; i < n; i += 1) ret1[i] = logC[i] - logC[i - 1];
  const r3Self = logRet(closes, 3);
  const r5Self = logRet(closes, 5);
  const r10Self = logRet(closes, 10);
  const r20Self = logRet(closes, 20);
  const r60Self = logRet(closes, 60);

  const parkUnit = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    parkUnit[i] = (Math.log(Math.max(highs[i], lows[i]) / Math.max(lows[i], 1e-9)) ** 2) / (4 * Math.log(2));
  }
  const ewmaVar = new Float64Array(n);
  ewmaVar[0] = Math.max(parkUnit[0], 0.02 ** 2);
  for (let i = 1; i < n; i += 1) {
    ewmaVar[i] = 0.92 * ewmaVar[i - 1] + 0.08 * (0.5 * (ret1[i] ** 2) + 0.5 * parkUnit[i]);
  }
  const sigma1d = Float64Array.from(ewmaVar, (v) => Math.sqrt(v));

  const rsiArr = new Float64Array(n).fill(NaN);
  for (let i = rsiP; i < n; i += 1) {
    let up = 0;
    let dn = 0;
    for (let j = i - rsiP + 1; j <= i; j += 1) {
      const d = closes[j] - closes[j - 1];
      if (d > 0) up += d;
      else dn -= d;
    }
    rsiArr[i] = (100.0 * up) / Math.max(up + dn, 1e-9);
  }

  const bbZ = new Float64Array(n).fill(NaN);
  for (let i = bbW - 1; i < n; i += 1) {
    const w = [];
    for (let j = i - bbW + 1; j <= i; j += 1) w.push(closes[j]);
    bbZ[i] = (closes[i] - mean(w)) / Math.max(stdPop(w), 1e-6);
  }

  const volWin = slug === "changxin" ? 10 : 20;
  const volZ20 = new Float64Array(n).fill(NaN);
  for (let i = volWin - 1; i < n; i += 1) {
    const lv = [];
    for (let j = i - volWin + 1; j <= i; j += 1) lv.push(Math.log(Math.max(1.0, volumes[j])));
    volZ20[i] = (lv[lv.length - 1] - mean(lv)) / Math.max(stdPop(lv), 1e-6);
  }

  const nanArr = new Float64Array(n).fill(NaN);
  const hsC = cnC["510300.SS"] || nanArr;
  const hsV = cnV["510300.SS"] || nanArr;
  const cyC = cnC["159915.SZ"] || nanArr;
  const cyV = cnV["159915.SZ"] || nanArr;
  const ssecC = cnC["000001.SS"] || nanArr;
  const r5Ssec = logRet(ssecC, 5);
  const r5Hs300 = logRet(hsC, 5);
  const r20Hs300 = logRet(hsC, 20);

  const dvBroad = new Float64Array(n).fill(NaN);
  for (let i = 0; i < n; i += 1) {
    if (Number.isFinite(hsC[i]) && Number.isFinite(hsV[i]) && Number.isFinite(cyC[i]) && Number.isFinite(cyV[i])) {
      dvBroad[i] = hsC[i] * hsV[i] + cyC[i] * cyV[i];
    }
  }
  const huijinZ20 = new Float64Array(n).fill(NaN);
  for (let i = 19; i < n; i += 1) {
    const sub = [];
    for (let j = i - 19; j <= i; j += 1) if (Number.isFinite(dvBroad[j])) sub.push(dvBroad[j]);
    if (sub.length >= 15 && Number.isFinite(dvBroad[i])) {
      huijinZ20[i] = (dvBroad[i] - mean(sub)) / Math.max(stdPop(sub), 1e-6);
    }
  }

  const rawFactors = Array.from({ length: 5 }, () => new Float64Array(n).fill(NaN));

  if (slug === "xiangnong") {
    const muR1 = logRet(macC.MU, 1);
    const soxxR3 = logRet(macC.SOXX, 3);
    const peerR5s = cfg.peers.map((p) => logRet(cnC[p], 5));
    for (let i = 0; i < n; i += 1) {
      rawFactors[0][i] = muR1[i];
      if (Number.isFinite(r5Self[i]) && Number.isFinite(volZ20[i])) {
        const mult = volZ20[i] < 0 ? 1.15 : 0.25;
        rawFactors[1][i] = (-r5Self[i] * 10.0) * mult - 0.45 * volZ20[i];
      }
      rawFactors[2][i] = soxxR3[i];
      if (Number.isFinite(r5Ssec[i])) {
        const hz = Number.isFinite(huijinZ20[i]) ? Math.max(0.0, huijinZ20[i]) : 0.0;
        rawFactors[3][i] = -r5Ssec[i] * 12.0 + 0.3 * hz;
      }
      if (Number.isFinite(r5Self[i])) {
        const pv = [];
        for (const pr of peerR5s) if (Number.isFinite(pr[i])) pv.push(pr[i]);
        if (pv.length) rawFactors[4][i] = mean(pv) - r5Self[i];
      }
    }
  } else if (slug === "haiguang") {
    const soxxR2 = logRet(macC.SOXX, 2);
    const peerR5s = cfg.peers.map((p) => logRet(cnC[p], 5));
    for (let i = 0; i < n; i += 1) {
      if (Number.isFinite(r5Self[i]) && Number.isFinite(volZ20[i])) {
        const mult = volZ20[i] < 0 ? 1.15 : 0.25;
        rawFactors[0][i] = (-r5Self[i] * 10.0) * mult - 0.45 * volZ20[i];
      }
      if (Number.isFinite(r5Ssec[i])) {
        const hz = Number.isFinite(huijinZ20[i]) ? Math.max(0.0, huijinZ20[i]) : 0.0;
        rawFactors[1][i] = -r5Ssec[i] * 12.0 + 0.3 * hz;
      }
      if (Number.isFinite(r5Self[i])) {
        const pv = [];
        for (const pr of peerR5s) if (Number.isFinite(pr[i])) pv.push(pr[i]);
        if (pv.length) rawFactors[2][i] = mean(pv) - r5Self[i];
      }
      rawFactors[3][i] = soxxR2[i];
      if (i >= 5) {
        let upV = 0;
        let dnV = 0;
        for (let k = i - 4; k <= i; k += 1) {
          if (closes[k] >= closes[k - 1]) upV += volumes[k];
          else dnV += volumes[k];
        }
        const rng = Math.max(1e-6, highs[i] - lows[i]);
        const clv = (closes[i] - lows[i] - (highs[i] - closes[i])) / rng;
        rawFactors[4][i] = 0.65 * ((dnV - upV) / (dnV + upV + 1.0)) + 0.35 * clv;
      }
    }
  } else if (slug === "changxin") {
    const peerR3s = cfg.peers.map((p) => logRet(cnC[p], 3));
    const semiR8 = logRet(cnC["512480.SS"], 8);
    const hsR8 = logRet(hsC, 8);
    const muR3 = logRet(macC.MU, 3);
    for (let i = 0; i < n; i += 1) {
      if (Number.isFinite(r3Self[i])) {
        const pv = [];
        for (const pr of peerR3s) if (Number.isFinite(pr[i])) pv.push(pr[i]);
        if (pv.length) rawFactors[0][i] = mean(pv) - r3Self[i];
      }
      if (Number.isFinite(rsiArr[i])) rawFactors[1][i] = 50.0 - rsiArr[i];
      if (Number.isFinite(bbZ[i])) {
        const r5v = Number.isFinite(r5Self[i]) ? r5Self[i] : 0.0;
        rawFactors[2][i] = -0.65 * bbZ[i] - 0.35 * (r5v / Math.max(sigma1d[i] * Math.sqrt(5.0), 0.015));
      }
      if (Number.isFinite(semiR8[i]) && Number.isFinite(hsR8[i])) {
        rawFactors[3][i] = semiR8[i] - hsR8[i];
      }
      if (Number.isFinite(muR3[i]) && Number.isFinite(r3Self[i])) {
        rawFactors[4][i] = 0.6 * muR3[i] - 0.4 * r3Self[i];
      }
    }
  } else if (slug === "jushi") {
    const tnxD10 = diffK(macC["^TNX"], 10);
    const cnyD10 = diffK(macC["CNY=X"], 10);
    const zcV = cnV["002080.SZ"];
    const zcVz20 = new Float64Array(n).fill(NaN);
    for (let i = 19; i < n; i += 1) {
      const subZv = [];
      for (let j = i - 19; j <= i; j += 1) {
        if (Number.isFinite(zcV[j])) subZv.push(Math.log(Math.max(1.0, zcV[j])));
      }
      if (subZv.length >= 15 && Number.isFinite(zcV[i])) {
        zcVz20[i] = (Math.log(Math.max(1.0, zcV[i])) - mean(subZv)) / Math.max(stdPop(subZv), 1e-6);
      }
    }
    for (let i = 0; i < n; i += 1) {
      rawFactors[0][i] = volZ20[i];
      rawFactors[1][i] = r60Self[i];
      if (Number.isFinite(r20Self[i]) && Number.isFinite(r20Hs300[i])) {
        rawFactors[2][i] = -(r20Self[i] - r20Hs300[i]);
      }
      if (Number.isFinite(r5Hs300[i])) {
        const hz = Number.isFinite(huijinZ20[i]) ? Math.max(0.0, huijinZ20[i]) : 0.0;
        rawFactors[3][i] = -r5Hs300[i] * 12.0 + 0.3 * hz;
      }
      let v5 = 0.0;
      let has5 = false;
      if (Number.isFinite(tnxD10[i])) { v5 += -tnxD10[i]; has5 = true; }
      if (Number.isFinite(cnyD10[i])) { v5 += -2.0 * cnyD10[i]; has5 = true; }
      if (Number.isFinite(zcVz20[i])) { v5 += 0.35 * zcVz20[i]; has5 = true; }
      if (has5) rawFactors[4][i] = v5;
    }
  }

  const zCols = rawFactors.map((col) => causalZ(col, zWin, zMin));
  const priorWeights = cfg.factors.map((f) => f.weight);
  const factorKeys = cfg.factors.map((f) => f.key);
  const shrinkK = cfg.shrink_k;
  const minIcObs = slug === "changxin" ? 10 : 35;

  const ret5Fwd = new Float64Array(n).fill(NaN);
  const outcome5 = new Int32Array(n).fill(-1);
  const peak5Hit = new Int32Array(n);
  const tpMult = 1.0 + peakTpPct / 100.0;
  for (let i = 0; i < n - 5; i += 1) {
    ret5Fwd[i] = Math.log(closes[i + 5] / closes[i]);
    outcome5[i] = closes[i + 5] > closes[i] ? 1 : 0;
    let mxH = -Infinity;
    for (let k = i + 1; k <= i + 5; k += 1) if (highs[k] > mxH) mxH = highs[k];
    if (mxH >= closes[i] * tpMult) peak5Hit[i] = 1;
  }

  const overheatFlags = new Uint8Array(n);
  const breakdownFlags = new Uint8Array(n);
  const lockupFlags = new Uint8Array(n);
  const ma20 = new Float64Array(n).fill(NaN);
  const ma60 = new Float64Array(n).fill(NaN);
  for (let i = 19; i < n; i += 1) {
    let s = 0;
    for (let j = i - 19; j <= i; j += 1) s += closes[j];
    ma20[i] = s / 20;
  }
  for (let i = 59; i < n; i += 1) {
    let s = 0;
    for (let j = i - 59; j <= i; j += 1) s += closes[j];
    ma60[i] = s / 60;
  }

  for (let i = 0; i < n; i += 1) {
    const r5Pct = i >= 5 ? (closes[i] / closes[i - 5] - 1.0) * 100.0 : 0.0;
    const r1Pct = i >= 1 ? (closes[i] / closes[i - 1] - 1.0) * 100.0 : 0.0;
    lockupFlags[i] = lockupVetoAt(dates[i], cfg) ? 1 : 0;
    if (slug === "jushi") {
      overheatFlags[i] = r5Pct >= 11.0 || (Number.isFinite(rsiArr[i]) && rsiArr[i] >= 78.0) ? 1 : 0;
      breakdownFlags[i] = r1Pct < -5.5 && Number.isFinite(volZ20[i]) && volZ20[i] > 1.5 ? 1 : 0;
    } else if (slug === "changxin") {
      overheatFlags[i] = r5Pct >= 14.0 || (Number.isFinite(rsiArr[i]) && rsiArr[i] >= 72.0) ? 1 : 0;
      breakdownFlags[i] = r1Pct < -7.5 && Number.isFinite(volZ20[i]) && volZ20[i] > 1.2 ? 1 : 0;
    } else {
      overheatFlags[i] = r5Pct >= 14.0 || (Number.isFinite(rsiArr[i]) && rsiArr[i] >= 74.0) ? 1 : 0;
      const hiVolCrash = r1Pct < -5.5 && Number.isFinite(volZ20[i]) && volZ20[i] > 1.0;
      let trendBreak = false;
      if (i >= 60 && Number.isFinite(ma20[i]) && Number.isFinite(ma60[i])) {
        if (!(closes[i] >= 0.95 * ma60[i] || ma20[i] >= 0.99 * ma60[i] || closes[i] <= 0.88 * ma20[i])) {
          trendBreak = true;
        }
      }
      breakdownFlags[i] = hiVolCrash || trendBreak ? 1 : 0;
    }
  }

  const composite = new Float64Array(n).fill(NaN);
  const probSeries = new Float64Array(n).fill(NaN);
  const activeCounts = new Int32Array(n);
  let effWeightsLast = [...priorWeights];
  let warmedUp = false;

  for (let i = 0; i < n; i += 1) {
    const mask = [];
    let cnt = 0;
    for (let j = 0; j < 5; j += 1) {
      const ok = Number.isFinite(zCols[j][i]);
      mask.push(ok);
      if (ok) cnt += 1;
    }
    activeCounts[i] = cnt;
    if (cnt === 5) warmedUp = true;
    if (!(cnt === 5 || (warmedUp && cnt >= MIN_ACTIVE_FACTORS))) continue;

    const hiK = i - 5;
    const loK = Math.max(zMin, hiK - 450);
    const wRaw = new Float64Array(5);
    for (let j = 0; j < 5; j += 1) {
      if (!mask[j]) continue;
      const xs = [];
      const ys = [];
      if (hiK >= loK) {
        for (let k = loK; k <= hiK; k += 1) {
          if (Number.isFinite(zCols[j][k]) && Number.isFinite(ret5Fwd[k])) {
            xs.push(zCols[j][k]);
            ys.push(Math.max(-0.22, Math.min(0.22, ret5Fwd[k])));
          }
        }
      }
      const m = xs.length;
      let ic = 0.0;
      if (m >= minIcObs) {
        const sx = stdPop(xs);
        const sy = stdPop(ys);
        if (sx > 1e-9 && sy > 1e-9) {
          const mx = mean(xs);
          const my = mean(ys);
          let cov = 0.0;
          for (let idx = 0; idx < m; idx += 1) cov += (xs[idx] - mx) * (ys[idx] - my);
          ic = cov / m / (sx * sy);
        }
      }
      const emp = Math.max(0.02, priorWeights[j] + 0.9 * ic);
      const lam = m / (m + shrinkK);
      wRaw[j] = (1.0 - lam) * priorWeights[j] + lam * emp;
    }

    let denom = 0.0;
    for (let j = 0; j < 5; j += 1) if (mask[j]) denom += Math.abs(wRaw[j]);
    if (denom > 1e-9) {
      const wNorm = new Float64Array(5);
      let wx = 0.0;
      for (let j = 0; j < 5; j += 1) {
        if (mask[j]) {
          wNorm[j] = wRaw[j] / denom;
          wx += zCols[j][i] * wNorm[j];
        }
      }
      composite[i] = wx;
      if (i === n - 1) effWeightsLast = Array.from(wNorm);
    }

    if (Number.isFinite(composite[i])) {
      const ck = [];
      const yk = [];
      if (hiK >= warmup) {
        for (let k = warmup; k <= hiK; k += 1) {
          if (Number.isFinite(composite[k]) && outcome5[k] >= 0) {
            ck.push(composite[k]);
            yk.push(outcome5[k]);
          }
        }
      }
      let b0 = 0.02;
      let b1 = 0.42;
      if (ck.length >= minIcObs) {
        let sumY = 0;
        for (const y of yk) sumY += y;
        const pBase = (16.0 * 0.5 + sumY) / (16.0 + yk.length);
        b0 = Math.log(pBase / (1.0 - pBase));
        const mc = mean(ck);
        const my = mean(yk);
        let varC = 0.0;
        let covCy = 0.0;
        for (let idx = 0; idx < ck.length; idx += 1) {
          varC += (ck[idx] - mc) ** 2;
          covCy += (ck[idx] - mc) * (yk[idx] - my);
        }
        varC /= ck.length;
        covCy /= ck.length;
        const b1Emp = Math.max(-0.8, Math.min(1.5, (covCy / Math.max(varC, 0.05)) / Math.max(pBase * (1.0 - pBase), 0.18)));
        b1 = (30.0 * 0.42 + yk.length * b1Emp) / (30.0 + yk.length);
      }
      let rawP = 1.0 / (1.0 + Math.exp(-(b0 + b1 * composite[i])));
      if (overheatFlags[i]) rawP *= 0.85;
      if (breakdownFlags[i] || lockupFlags[i]) rawP *= 0.88;
      if (cnt < 5) rawP = 0.5 + (rawP - 0.5) * 0.88;
      probSeries[i] = Math.max(0.12, Math.min(0.88, rawP));
    }
  }

  let refDay = referenceDate;
  if (!refDay) {
    const todaySh = shTodayStr();
    const capIso = addDaysIso(dates[n - 1], MAX_STALENESS_DAYS);
    const clamped = todaySh < capIso ? todaySh : capIso;
    refDay = dates[n - 1] > clamped ? dates[n - 1] : clamped;
  }
  const targetStalenessDays = dayDiff(refDay, dates[n - 1]);
  feedGaps[targetSym] = targetStalenessDays;

  const buyFlags = new Int32Array(n);
  const sellFlags = new Int32Array(n);
  for (let i = warmup; i < n; i += 1) {
    const cVal = composite[i];
    if (!Number.isFinite(cVal)) continue;
    if (cVal >= buyTh && !overheatFlags[i] && !breakdownFlags[i] && !lockupFlags[i]) {
      buyFlags[i] = 1;
    } else if (slug === "xiangnong") {
      const rngI = Math.max(1e-6, highs[i] - lows[i]);
      const clvI = (closes[i] - lows[i] - (highs[i] - closes[i])) / rngI;
      if (Number.isFinite(rsiArr[i]) && rsiArr[i] >= 78.0 && clvI <= 0.2) {
        sellFlags[i] = 1;
      }
    } else if (slug === "haiguang") {
      const r1P = i >= 1 ? (closes[i] / closes[i - 1] - 1.0) * 100.0 : 0.0;
      if (
        i >= 60
        && Number.isFinite(ma20[i])
        && Number.isFinite(ma60[i])
        && closes[i] < ma20[i]
        && ma20[i] < ma60[i]
        && r1P <= -2.0
        && Number.isFinite(volZ20[i])
        && volZ20[i] >= 0.4
      ) {
        sellFlags[i] = 1;
      }
    } else if (
      (cVal <= trimTh && Number.isFinite(rsiArr[i]) && rsiArr[i] >= (slug === "changxin" ? 64.0 : 68.0))
      || (overheatFlags[i] && cVal <= -0.35)
      || (lockupFlags[i] && cVal <= -0.25)
    ) {
      sellFlags[i] = 1;
    }
  }

  const lastI = n - 1;
  const blindReasons = [];
  if (targetStalenessDays > MAX_STALENESS_DAYS) {
    blindReasons.push(`${targetSym} 日线停更 ${targetStalenessDays} 天 (> ${MAX_STALENESS_DAYS} 天上限)`);
  }
  if (activeCounts[lastI] < MIN_ACTIVE_FACTORS) {
    blindReasons.push(`有效子因子不足 (${activeCounts[lastI]}/5 < ${MIN_ACTIVE_FACTORS})`);
  }
  const blindLive = blindReasons.length > 0;
  if (blindLive) {
    buyFlags[lastI] = 0;
    sellFlags[lastI] = 0;
    probSeries[lastI] = NaN;
  }

  const degradedFactors = [];
  for (let j = 0; j < 5; j += 1) {
    if (!Number.isFinite(zCols[j][lastI])) degradedFactors.push(factorKeys[j]);
  }

  const evalSlice = [];
  for (let i = warmup; i < n - 5; i += 1) evalSlice.push(i);
  const baseUpRate = evalSlice.length ? mean(evalSlice.map((i) => outcome5[i])) : 0.5;
  const baseMedRet = evalSlice.length ? (Math.exp(median(evalSlice.map((i) => ret5Fwd[i]))) - 1.0) * 100.0 : 0.0;

  const buyEvalIdx = evalSlice.filter((i) => buyFlags[i] === 1);
  const buyClusters = nonOverlappingClusters(buyEvalIdx, 5);
  const sellEvalIdx = evalSlice.filter((i) => sellFlags[i] === 1);
  const sellClusters = nonOverlappingClusters(sellEvalIdx, 5);

  const buyPrecision = buyEvalIdx.length ? mean(buyEvalIdx.map((i) => outcome5[i])) : null;
  const buyClusterPrec = buyClusters.length ? mean(buyClusters.map((i) => outcome5[i])) : null;
  const buyPeakRate = buyEvalIdx.length ? mean(buyEvalIdx.map((i) => peak5Hit[i])) : null;
  const buyRetsPct = buyEvalIdx.map((i) => (Math.exp(ret5Fwd[i]) - 1.0) * 100.0);
  const buyMedRet = buyRetsPct.length ? median(buyRetsPct) : null;
  const buyMeanRet = buyRetsPct.length ? mean(buyRetsPct) : null;

  const sellDownPrec = sellEvalIdx.length ? mean(sellEvalIdx.map((i) => 1 - outcome5[i])) : null;
  const sellClusterPrec = sellClusters.length ? mean(sellClusters.map((i) => 1 - outcome5[i])) : null;
  const sellRetsPct = sellEvalIdx.map((i) => (Math.exp(ret5Fwd[i]) - 1.0) * 100.0);
  const sellMedRet = sellRetsPct.length ? median(sellRetsPct) : null;

  const compLast = Number.isFinite(composite[lastI]) ? composite[lastI] : null;
  const probUp5d = !blindLive && Number.isFinite(probSeries[lastI]) ? round(probSeries[lastI], 4) : null;

  const cones = {
    d1: buildHorizonCone(closes, highs, lows, 1, compLast, warmup, round),
    d5: buildHorizonCone(closes, highs, lows, 5, compLast, warmup, round),
    d15: buildHorizonCone(closes, highs, lows, 15, compLast, warmup, round),
  };

  const annVol = sigma1d[lastI] * Math.sqrt(252.0);
  const tgtVol = cfg.target_portfolio_vol;
  const maxW = cfg.single_stock_max_weight;
  const volTargetCap = Math.min(maxW, tgtVol / Math.max(annVol, 0.15));
  const wins = buyRetsPct.filter((r) => r > 0);
  const losses = buyRetsPct.filter((r) => r <= 0).map((r) => Math.abs(r));
  const winLossB = wins.length && losses.length ? mean(wins) / Math.max(mean(losses), 0.5) : 1.15;
  const pKelly = probUp5d !== null ? probUp5d : 0.0;
  const fullKelly = Math.max(0.0, pKelly - (1.0 - pKelly) / Math.max(winLossB, 0.2));
  const quarterKelly = 0.25 * fullKelly;

  const nextMs = nextMilestone(dates[lastI], cfg);
  let verdictCode;
  let verdictLabel;
  let recWeight = 0.0;
  if (blindLive) {
    verdictCode = "BLIND_HOLD_OFF";
    verdictLabel = "数据盲区闭锁 · 暂停开仓";
  } else if (buyFlags[lastI] === 1) {
    verdictCode = "TACTICAL_BUY";
    verdictLabel = `战术低吸 BUY · 5因子共振越过 +${buyTh.toFixed(2)} 阈值`;
    recWeight = Math.min(volTargetCap, Math.max(0.05, quarterKelly));
  } else if (sellFlags[lastI] === 1) {
    verdictCode = "OVERHEAT_TRIM";
    verdictLabel = "短线过热 / 解禁或动能衰竭 · 逢高减仓 TRIM";
  } else {
    verdictCode = "NEUTRAL_WAIT";
    if (breakdownFlags[lastI]) {
      verdictLabel = "风控观望 · 中期趋势待修复或放量调整未企稳";
    } else if (lockupFlags[lastI]) {
      verdictLabel = "解禁窗口观望 · 临近限售解禁门控保护期";
    } else if (compLast !== null && compLast >= 0.3) {
      verdictLabel = `偏多蓄力观察 · 合成 +${compLast.toFixed(2)}（等待 ≥ +${buyTh.toFixed(2)} 右侧触发）`;
    } else {
      verdictLabel = "中性观望 · 等待缩量企稳或跨市场共振买点";
    }
    if (pKelly > 0.54 && !breakdownFlags[lastI] && !lockupFlags[lastI]) {
      recWeight = Math.min(volTargetCap * 0.35, quarterKelly);
    }
  }
  if (degradedFactors.length && recWeight > 0) recWeight = Math.min(recWeight, 0.08);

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

  const fCfg = cfg.fundamentals;
  const sharesB = fCfg.total_shares_billion;
  const mktCapYi = round(spot * sharesB, 1);
  const np26e = fCfg.net_profit_2026e_yi;
  const pe2026e = round(mktCapYi / np26e, 2);
  const eps2026e = round(np26e / sharesB, 3);
  const fairAnchorPx = round(eps2026e * fCfg.target_pe_anchor, 2);
  const ipoOffer = cfg.ipo_offer_price ?? null;
  const vsIpoPct = ipoOffer ? round((spot / ipoOffer - 1.0) * 100.0, 2) : null;

  const signalEvents = [];
  for (let i = warmup; i < n; i += 1) {
    if (buyFlags[i] === 1 || sellFlags[i] === 1) {
      const kind = buyFlags[i] === 1 ? "BUY" : "TRIM";
      const c5 = i + 5 < n ? closes[i + 5] : null;
      const r5Real = c5 !== null ? round((c5 / closes[i] - 1.0) * 100.0, 2) : null;
      const hit = c5 !== null ? (kind === "BUY" ? c5 > closes[i] : c5 < closes[i]) : null;
      const reasons = [];
      if (kind === "BUY") {
        for (let j = 0; j < 5; j += 1) {
          if (Number.isFinite(zCols[j][i]) && zCols[j][i] >= 0.55) {
            reasons.push(cfg.factors[j].label.split(" (")[0]);
          }
        }
      } else {
        if (overheatFlags[i]) reasons.push(Number.isFinite(rsiArr[i]) ? `短线拉伸过热(RSI ${round(rsiArr[i], 0)})` : "5D涨幅过热");
        if (lockupFlags[i]) reasons.push("限售解禁窗口风控");
        if (Number.isFinite(composite[i]) && composite[i] <= trimTh) reasons.push("5因子合成动能转负");
      }
      signalEvents.push({
        date: dates[i],
        kind,
        close: round(closes[i], 2),
        composite: Number.isFinite(composite[i]) ? round(composite[i], 3) : null,
        rsi14: Number.isFinite(rsiArr[i]) ? round(rsiArr[i], 1) : null,
        close_t5: c5 !== null ? round(c5, 2) : null,
        ret_5d_pct: r5Real,
        hit,
        reasons: reasons.length ? reasons.slice(0, 3).join(" · ") : kind,
      });
    }
  }
  signalEvents.reverse();

  const factorBreakdown = cfg.factors.map((spec, j) => {
    const val = zCols[j][lastI];
    const ok = Number.isFinite(val);
    const effW = ok ? effWeightsLast[j] : 0.0;
    return {
      key: spec.key,
      label: spec.label,
      weight: round(Math.abs(effW), 3),
      signed_weight: round(effW, 3),
      prior_weight: spec.weight,
      source: spec.source,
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
    slug,
    symbol: targetSym,
    code: cfg.code,
    exchange: cfg.exchange,
    short_name: cfg.short_name,
    name: cfg.name,
    badge: cfg.badge,
    route_hint: cfg.route_hint,
    currency: "CNY",
    timezone: "Asia/Shanghai",
    warmup_sessions: warmup,
    buy_threshold: buyTh,
    trim_threshold: trimTh,
    peak_tp_pct: peakTpPct,
    ipo_offer_price: ipoOffer,
    ipo_date: cfg.ipo_date || null,
    fetched_at: fetchedAt,
    refresh: refreshMeta || { fetched: false, updated: {}, errors: {} },
    intraday_preview: intraday,
    comparisons: {
      cmp1: cfg.cmp1,
      cmp2: cfg.cmp2,
    },
    latest: {
      date: dates[lastI],
      open: round(opens[lastI], 2),
      high: round(highs[lastI], 2),
      low: round(lows[lastI], 2),
      close: round(spot, 2),
      volume: Math.trunc(volumes[lastI]),
      chg_1d_pct: n >= 2 ? round((Math.exp(ret1[lastI]) - 1.0) * 100.0, 2) : 0.0,
      chg_5d_pct: Number.isFinite(r5Self[lastI]) ? round((Math.exp(r5Self[lastI]) - 1.0) * 100.0, 2) : null,
      chg_10d_pct: Number.isFinite(r10Self[lastI]) ? round((Math.exp(r10Self[lastI]) - 1.0) * 100.0, 2) : null,
      chg_20d_pct: Number.isFinite(r20Self[lastI]) ? round((Math.exp(r20Self[lastI]) - 1.0) * 100.0, 2) : null,
      ytd_pct: ytdPct,
      vs_ipo_offer_pct: vsIpoPct,
      high_52w_cny: round(high52, 2),
      low_52w_cny: round(low52, 2),
      dd_from_52w_high_pct: round((spot / high52 - 1.0) * 100.0, 2),
      high_20d: round(high20, 2),
      low_20d: round(low20, 2),
      bb_z20: Number.isFinite(bbZ[lastI]) ? round(bbZ[lastI], 2) : null,
      rsi14: Number.isFinite(rsiArr[lastI]) ? round(rsiArr[lastI], 1) : null,
      rsi_period: rsiP,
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
      total_shares_billion: sharesB,
      market_cap_yi_cny: mktCapYi,
      rev_2026_q1_q3_yi: fCfg.rev_2026_q1_q3_yi,
      rev_yoy_pct: fCfg.rev_yoy_pct,
      profit_2026_q1_q3_yi: fCfg.profit_2026_q1_q3_yi,
      profit_yoy_pct: fCfg.profit_yoy_pct,
      net_profit_2026e_yi: np26e,
      eps_2026e_cny: eps2026e,
      pe_2026e: pe2026e,
      target_pe_anchor: fCfg.target_pe_anchor,
      anchor_label: fCfg.anchor_label,
      fair_anchor_price_cny: fairAnchorPx,
      summary_note: fCfg.summary_note,
    },
    governance: {
      max_staleness_days: MAX_STALENESS_DAYS,
      min_active_factors: MIN_ACTIVE_FACTORS,
      active_factor_count: activeCounts[lastI],
      total_factor_count: 5,
      degraded_factors: degradedFactors,
      blind: blindLive,
      blind_reasons: blindReasons,
      feed_gaps_days: feedGaps,
    },
    gates: {
      overheat_veto: Boolean(overheatFlags[lastI]),
      breakdown_veto: Boolean(breakdownFlags[lastI]),
      lockup_veto: Boolean(lockupFlags[lastI]),
      next_milestone: nextMs,
    },
    risk_wall: {
      target_portfolio_vol_pct: round(tgtVol * 100.0, 1),
      single_stock_hard_cap_pct: round(maxW * 100.0, 1),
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
      peak_tp_threshold_pct: peakTpPct,
      total_closed_bars: n,
      evaluated_sessions: evalSlice.length,
      base_up_rate_pct: round(baseUpRate * 100.0, 1),
      base_median_ret_5d_pct: round(baseMedRet, 2),
      buy_signals: buyEvalIdx.length,
      buy_independent_episodes: buyClusters.length,
      buy_precision_5d_pct: buyPrecision !== null ? round(buyPrecision * 100.0, 1) : null,
      buy_episode_precision_5d_pct: buyClusterPrec !== null ? round(buyClusterPrec * 100.0, 1) : null,
      buy_peak_tp_hit_rate: buyPeakRate !== null ? round(buyPeakRate * 100.0, 1) : null,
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
      rsi14: rList(rsiArr, 1),
      buy_flag: Array.from(buyFlags),
      sell_flag: Array.from(sellFlags),
      cmp1_norm: normToSpot0(cnC[cfg.cmp1.symbol]),
      cmp2_norm: normToSpot0(cnC[cfg.cmp2.symbol]),
    },
  };
}
