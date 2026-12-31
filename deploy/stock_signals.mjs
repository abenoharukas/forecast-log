/**
 * Unified pre-open (`< T` closed bars + `Open[T]` entry -> `d3 Close[T+2]` / `d5 Close[T+4]`)
 * 5-day rise/fall prediction & walk-forward backtest engine for all 17 single-stock pages.
 *
 * 1:1 deterministic port of `src/forecast_log/stock_signals.py`.
 */

import rotation from "../src/forecast_log/rotation.json" with { type: "json" };
import { SECTOR_ARCHETYPES_MODEL } from "./sector_archetypes_weights.mjs";
import { GLOBAL_CRASH_RISK_MODEL } from "./global_crash_risk_weights.mjs";
import { GLOBAL_TAIL_ALPHA_V4_MODEL } from "./global_tail_alpha_v4_weights.mjs";

export const HORIZON = 5;
export const HOLDOUT_DEFAULT = "2020-01-01";
export const MAX_STALENESS_DAYS = 14;
export const MIN_ACTIVE_FACTORS = 4;
export const TNX_SURGE_5D_BP = 0.15;
export const SHORT_RESONANCE_Z20 = 1.0;
export const SHORT_SQUEEZE_Z20 = 1.5;
export const HUIJIN_SHARE_Z20_THRESHOLD = 1.5;
export const VOL_CONFIRM_Z20 = 0.80;
export const VOL_SURGE_Z20 = 1.35;
export const OVERSOLD_EXEMPT_S5 = -1.15;
export const DEEP_OVERSOLD_S5 = -1.65;
export const GAP_VETO_Z = 1.25;
export const STRETCH_VETO_S5 = 1.25;
export const STRETCH_WEAK_VOL_Z20 = 0.80;

export const NATIONAL_TEAM_ETFS = ["510300.SS", "510050.SS", "510500.SS", "159919.SZ"];
export const US_CORE_MACRO_SYMBOLS = [
  "SPY",
  "QQQ",
  "^TNX",
  "DX-Y.NYB",
  "HYG",
  "TLT",
  "^VIX",
  "SH",
  "SDS",
  "PSQ",
  "QID",
];

export const STOCK_REGISTRY = {
  minimax: {
    slug: "minimax",
    symbol: "0100.HK",
    code: "00100",
    exchange: "HKEX",
    market_type: "hk",
    currency: "HKD",
    timezone: "Asia/Hong_Kong",
    short_name: "MiniMax",
    name: "MiniMax (0100.HK)",
    full_name: "MINIMAX-W · MiniMax Group Inc.（稀宇科技）",
    holdout_from: "2026-01-09",
    bench_symbol: "3033.HK",
    bench_name: "恒生科技ETF (3033.HK)",
    broad_symbol: "^HSI",
    broad_name: "恒生指数 (^HSI)",
    peers: ["2513.HK", "3086.HK"],
    peer_labels: "2513.HK 智谱 / 3086.HK 纳指ETF",
    us_lead_symbol: "QQQ",
    us_lead_label: "纳指100 QQQ",
    local_symbols: ["0100.HK", "2513.HK", "3033.HK", "^HSI", "3086.HK"],
    macro_symbols: ["QQQ", "^VXN", "^TNX", "SPY", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.20,
    ipo_date: "2026-01-09",
    ipo_offer_price: 165.0,
    lockups: [
      { date: "2026-07-09", label: "上市满 6 个月基石/Pre-IPO 解禁窗口", pre: 12, post: 3 },
      { date: "2027-01-09", label: "上市满 12 个月禁售期满窗口", pre: 12, post: 3 },
    ],
  },
  changjiang: {
    slug: "changjiang",
    symbol: "600900.SS",
    code: "600900",
    exchange: "SSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "长江电力",
    name: "长江电力 (600900.SS)",
    full_name: "长江电力 · 中国长江电力股份有限公司",
    holdout_from: "2022-01-01",
    bench_symbol: "510880.SS",
    bench_name: "红利ETF (510880.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["600025.SS", "600886.SS"],
    peer_labels: "600025.SS 华能水电 / 600886.SS 国投电力",
    us_lead_symbol: "TLT",
    us_lead_label: "20Y+美债 TLT",
    local_symbols: ["600900.SS", "600025.SS", "600886.SS", "510880.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["^TNX", "CNY=X", "TLT", "SPY", "QQQ", "DX-Y.NYB", "HYG", "^VIX"],
    target_portfolio_vol: 0.15,
    single_stock_max_weight: 0.25,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  xiangnong: {
    slug: "xiangnong",
    symbol: "300475.SZ",
    code: "300475",
    exchange: "SZSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "香农芯创",
    name: "香农芯创 (300475.SZ)",
    full_name: "香农芯创 · 香农芯创科技股份有限公司",
    holdout_from: "2022-01-01",
    bench_symbol: "512480.SS",
    bench_name: "半导体ETF (512480.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["688008.SS", "001309.SZ", "688525.SS"],
    peer_labels: "688008 澜起 / 001309 德明利 / 688525 佰维",
    us_lead_symbol: "MU",
    us_lead_label: "美光科技 MU",
    local_symbols: ["300475.SZ", "688008.SS", "001309.SZ", "688525.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["MU", "SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.18,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  haiguang: {
    slug: "haiguang",
    symbol: "688041.SS",
    code: "688041",
    exchange: "SSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "海光信息",
    name: "海光信息 (688041.SS)",
    full_name: "海光信息 · 海光信息技术股份有限公司",
    holdout_from: "2023-01-01",
    bench_symbol: "512480.SS",
    bench_name: "半导体ETF (512480.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["603019.SS", "688256.SS", "688008.SS"],
    peer_labels: "603019 中科曙光 / 688256 寒武纪 / 688008 澜起",
    us_lead_symbol: "SOXX",
    us_lead_label: "费城半导体 SOXX",
    local_symbols: ["688041.SS", "603019.SS", "688256.SS", "688008.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.20,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  changxin: {
    slug: "changxin",
    symbol: "688825.SS",
    code: "688825",
    exchange: "SSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "长鑫科技",
    name: "长鑫科技 (688825.SS)",
    full_name: "长鑫科技 · 长鑫科技集团股份有限公司",
    holdout_from: "2026-07-27",
    bench_symbol: "512480.SS",
    bench_name: "半导体ETF (512480.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["688008.SS", "300475.SZ", "688525.SS"],
    peer_labels: "688008 澜起 / 300475 香农 / 688525 佰维",
    us_lead_symbol: "MU",
    us_lead_label: "美光科技 MU",
    local_symbols: ["688825.SS", "688008.SS", "300475.SZ", "688525.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["MU", "SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.15,
    ipo_date: "2026-07-27",
    ipo_offer_price: 8.66,
    lockups: [
      { date: "2027-01-27", label: "首发网下配售 6 个月限售股解禁窗口", pre: 12, post: 3 },
      { date: "2027-07-27", label: "首发战略配售 12 个月解禁窗口", pre: 12, post: 3 },
    ],
  },
  jushi: {
    slug: "jushi",
    symbol: "600176.SS",
    code: "600176",
    exchange: "SSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "中国巨石",
    name: "中国巨石 (600176.SS)",
    full_name: "中国巨石 · 中国巨石股份有限公司",
    holdout_from: "2022-01-01",
    bench_symbol: "510300.SS",
    bench_name: "沪深300ETF (510300.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["002080.SZ", "301526.SZ"],
    peer_labels: "002080.SZ 中材科技 / 301526.SZ 国际复材",
    us_lead_symbol: "SOXX",
    us_lead_label: "费城半导体 SOXX",
    local_symbols: ["600176.SS", "002080.SZ", "301526.SZ", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["^TNX", "CNY=X", "SOXX", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.16,
    single_stock_max_weight: 0.22,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  shuguang: {
    slug: "shuguang",
    symbol: "603019.SS",
    code: "603019",
    exchange: "SSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "中科曙光",
    name: "中科曙光 (603019.SS)",
    full_name: "中科曙光 · 曙光信息产业股份有限公司",
    holdout_from: "2022-01-01",
    bench_symbol: "512480.SS",
    bench_name: "半导体ETF (512480.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["688041.SS", "000977.SZ", "000938.SZ"],
    peer_labels: "688041 海光 / 000977 浪潮 / 000938 紫光",
    us_lead_symbol: "SOXX",
    us_lead_label: "费城半导体 SOXX",
    local_symbols: ["603019.SS", "688041.SS", "000977.SZ", "000938.SZ", "688256.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.20,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  hudian: {
    slug: "hudian",
    symbol: "002463.SZ",
    code: "002463",
    exchange: "SZSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "沪电股份",
    name: "沪电股份 (002463.SZ)",
    full_name: "沪电股份 · 沪士电子股份有限公司",
    holdout_from: "2022-01-01",
    bench_symbol: "515880.SS",
    bench_name: "通信ETF (515880.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["300476.SZ", "002916.SZ", "600183.SS"],
    peer_labels: "300476 胜宏 / 002916 深南 / 600183 生益",
    us_lead_symbol: "SOXX",
    us_lead_label: "费城半导体 SOXX",
    local_symbols: ["002463.SZ", "300476.SZ", "002916.SZ", "600183.SS", "002384.SZ", "600176.SS", "515880.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.20,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  tongfu: {
    slug: "tongfu",
    symbol: "002156.SZ",
    code: "002156",
    exchange: "SZSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "通富微电",
    name: "通富微电 (002156.SZ)",
    full_name: "通富微电 · 通富微电子股份有限公司",
    holdout_from: "2022-01-01",
    bench_symbol: "512480.SS",
    bench_name: "半导体ETF (512480.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["600584.SS", "002185.SZ", "688525.SS"],
    peer_labels: "600584 长电 / 002185 华天 / 688525 佰维",
    us_lead_symbol: "SOXX",
    us_lead_label: "费城半导体 SOXX",
    local_symbols: ["002156.SZ", "600584.SS", "002185.SZ", "688525.SS", "688041.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.20,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  baiwei: {
    slug: "baiwei",
    symbol: "688525.SS",
    code: "688525",
    exchange: "SSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "佰维存储",
    name: "佰维存储 (688525.SS)",
    full_name: "佰维存储 · 深圳佰维存储科技股份有限公司",
    holdout_from: "2023-01-01",
    bench_symbol: "512480.SS",
    bench_name: "半导体ETF (512480.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["300475.SZ", "603986.SS", "001309.SZ"],
    peer_labels: "300475 香农 / 603986 兆易 / 001309 德明利",
    us_lead_symbol: "MU",
    us_lead_label: "美光科技 MU",
    local_symbols: ["688525.SS", "300475.SZ", "603986.SS", "001309.SZ", "688825.SS", "002156.SZ", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["MU", "SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.18,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  zhaoshang: {
    slug: "zhaoshang",
    symbol: "601872.SS",
    code: "601872",
    exchange: "SSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "招商轮船",
    name: "招商轮船 (601872.SS)",
    full_name: "招商轮船 · 招商局能源运输股份有限公司",
    holdout_from: "2022-01-01",
    bench_symbol: "510880.SS",
    bench_name: "红利ETF (510880.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["600026.SS", "601975.SS", "601919.SS"],
    peer_labels: "600026 中远海能 / 601975 招商南油 / 601919 中远海控",
    us_lead_symbol: "USO",
    us_lead_label: "原油 WTI · USO",
    local_symbols: ["601872.SS", "600026.SS", "601975.SS", "601919.SS", "600900.SS", "510880.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["USO", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.17,
    single_stock_max_weight: 0.22,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  zhaoyi: {
    slug: "zhaoyi",
    symbol: "603986.SS",
    code: "603986",
    exchange: "SSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "兆易创新",
    name: "兆易创新 (603986.SS)",
    full_name: "兆易创新 · 兆易创新科技集团股份有限公司",
    holdout_from: "2022-01-01",
    bench_symbol: "512480.SS",
    bench_name: "半导体ETF (512480.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["300223.SZ", "688008.SS", "688525.SS"],
    peer_labels: "300223 北京君正 / 688008 澜起 / 688525 佰维",
    us_lead_symbol: "MU",
    us_lead_label: "美光科技 MU",
    local_symbols: ["603986.SS", "300223.SZ", "688008.SS", "688525.SS", "300475.SZ", "688825.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["MU", "SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.20,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  dongshan: {
    slug: "dongshan",
    symbol: "002384.SZ",
    code: "002384",
    exchange: "SZSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "东山精密",
    name: "东山精密 (002384.SZ)",
    full_name: "东山精密 · 苏州东山精密制造股份有限公司",
    holdout_from: "2022-01-01",
    bench_symbol: "515880.SS",
    bench_name: "通信ETF (515880.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["002938.SZ", "002475.SZ", "002241.SZ", "300433.SZ"],
    peer_labels: "002938 鹏鼎 / 002475 立讯 / 002241 歌尔 / 300433 蓝思",
    us_lead_symbol: "AAPL",
    us_lead_label: "苹果 AAPL",
    local_symbols: ["002384.SZ", "002938.SZ", "002475.SZ", "002241.SZ", "300433.SZ", "002600.SZ", "002463.SZ", "300476.SZ", "515880.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["AAPL", "QQQ", "SOXX", "^TNX", "CNY=X", "SPY", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.20,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  lixun: {
    slug: "lixun",
    symbol: "002475.SZ",
    code: "002475",
    exchange: "SZSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "立讯精密",
    name: "立讯精密 (002475.SZ)",
    full_name: "立讯精密 · 立讯精密工业股份有限公司",
    holdout_from: "2022-01-01",
    bench_symbol: "515880.SS",
    bench_name: "通信ETF (515880.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["002938.SZ", "002384.SZ", "002241.SZ", "300433.SZ"],
    peer_labels: "002938 鹏鼎 / 002384 东山 / 002241 歌尔 / 300433 蓝思",
    us_lead_symbol: "AAPL",
    us_lead_label: "苹果 AAPL",
    local_symbols: ["002475.SZ", "002938.SZ", "002384.SZ", "002241.SZ", "300433.SZ", "002600.SZ", "515880.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["AAPL", "QQQ", "SOXX", "^TNX", "CNY=X", "SPY", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.20,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  pengding: {
    slug: "pengding",
    symbol: "002938.SZ",
    code: "002938",
    exchange: "SZSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "鹏鼎控股",
    name: "鹏鼎控股 (002938.SZ)",
    full_name: "鹏鼎控股 · 鹏鼎控股(深圳)股份有限公司",
    holdout_from: "2022-01-01",
    bench_symbol: "515880.SS",
    bench_name: "通信ETF (515880.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["002384.SZ", "002475.SZ", "002241.SZ", "300433.SZ"],
    peer_labels: "002384 东山 / 002475 立讯 / 002241 歌尔 / 300433 蓝思",
    us_lead_symbol: "AAPL",
    us_lead_label: "苹果 AAPL",
    local_symbols: ["002938.SZ", "002384.SZ", "002475.SZ", "002241.SZ", "300433.SZ", "002600.SZ", "002463.SZ", "300476.SZ", "515880.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["AAPL", "QQQ", "SOXX", "^TNX", "CNY=X", "SPY", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.20,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  shenghong: {
    slug: "shenghong",
    symbol: "300476.SZ",
    code: "300476",
    exchange: "SZSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "胜宏科技",
    name: "胜宏科技 (300476.SZ)",
    full_name: "胜宏科技 · 胜宏科技(惠州)股份有限公司",
    holdout_from: "2022-01-01",
    bench_symbol: "515880.SS",
    bench_name: "通信ETF (515880.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["002463.SZ", "002916.SZ", "603228.SS"],
    peer_labels: "002463 沪电 / 002916 深南 / 603228 景旺",
    us_lead_symbol: "SOXX",
    us_lead_label: "费城半导体 SOXX",
    local_symbols: ["300476.SZ", "002463.SZ", "002916.SZ", "603228.SS", "002384.SZ", "600183.SS", "515880.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.18,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  jiuan: {
    slug: "jiuan",
    symbol: "002432.SZ",
    code: "002432",
    exchange: "SZSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "九安医疗",
    name: "九安医疗 (002432.SZ)",
    full_name: "九安医疗 · 天津九安医疗电子股份有限公司",
    holdout_from: "2022-01-01",
    bench_symbol: "512170.SS",
    bench_name: "医疗ETF (512170.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["002223.SZ", "300760.SZ"],
    peer_labels: "002223 鱼跃医疗 / 300760 迈瑞医疗",
    us_lead_symbol: "TLT",
    us_lead_label: "20Y+美债 TLT",
    local_symbols: ["002432.SZ", "002223.SZ", "300760.SZ", "512170.SS", "510880.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["TLT", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "^VIX"],
    target_portfolio_vol: 0.17,
    single_stock_max_weight: 0.20,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  jingce: {
    slug: "jingce",
    symbol: "300567.SZ",
    code: "300567",
    exchange: "SZSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "精测电子",
    name: "精测电子 (300567.SZ)",
    full_name: "精测电子 · 武汉精测电子集团股份有限公司",
    holdout_from: "2022-01-01",
    bench_symbol: "512480.SS",
    bench_name: "半导体ETF (512480.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["688361.SS", "300604.SZ", "002371.SZ"],
    peer_labels: "688361 中科飞测 / 300604 长川 / 002371 北方华创",
    us_lead_symbol: "SOXX",
    us_lead_label: "费城半导体 SOXX",
    local_symbols: ["300567.SZ", "688361.SS", "300604.SZ", "002371.SZ", "688825.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.18,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  changdian: {
    slug: "changdian",
    symbol: "600584.SS",
    code: "600584",
    exchange: "SSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "长电科技",
    name: "长电科技 (600584.SS)",
    full_name: "长电科技 · 江苏长电科技股份有限公司",
    holdout_from: "2022-01-01",
    bench_symbol: "512480.SS",
    bench_name: "半导体ETF (512480.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["002156.SZ", "002185.SZ", "688525.SS"],
    peer_labels: "002156 通富 / 002185 华天 / 688525 佰维",
    us_lead_symbol: "SOXX",
    us_lead_label: "费城半导体 SOXX",
    local_symbols: ["600584.SS", "002156.SZ", "002185.SZ", "688525.SS", "603986.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.20,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  saiwei: {
    slug: "saiwei",
    symbol: "300456.SZ",
    code: "300456",
    exchange: "SZSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "赛微电子",
    name: "赛微电子 (300456.SZ)",
    full_name: "赛微电子 · 北京赛微电子股份有限公司",
    holdout_from: "2022-01-01",
    bench_symbol: "512480.SS",
    bench_name: "半导体ETF (512480.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["688981.SS", "688396.SS", "002156.SZ", "600584.SS"],
    peer_labels: "688981 中芯 / 688396 华润微 / 002156 通富 / 600584 长电",
    us_lead_symbol: "SOXX",
    us_lead_label: "费城半导体 SOXX",
    local_symbols: ["300456.SZ", "688981.SS", "688396.SS", "002156.SZ", "600584.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.18,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  changshan: {
    slug: "changshan",
    symbol: "000158.SZ",
    code: "000158",
    exchange: "SZSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "常山北明",
    name: "常山北明 (000158.SZ)",
    full_name: "常山北明 · 石家庄常山北明科技股份有限公司",
    holdout_from: "2022-01-01",
    bench_symbol: "512720.SS",
    bench_name: "计算机ETF (512720.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["300339.SZ", "002261.SZ", "301236.SZ", "600536.SS"],
    peer_labels: "300339 润和 / 002261 拓维 / 301236 软通 / 600536 中国软件",
    us_lead_symbol: "IGV",
    us_lead_label: "北美软件ETF IGV",
    local_symbols: ["000158.SZ", "300339.SZ", "002261.SZ", "301236.SZ", "600536.SS", "300017.SZ", "512720.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["IGV", "QQQ", "^TNX", "CNY=X", "SPY", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.16,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  wangsu: {
    slug: "wangsu",
    symbol: "300017.SZ",
    code: "300017",
    exchange: "SZSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "网宿科技",
    name: "网宿科技 (300017.SZ)",
    full_name: "网宿科技 · 网宿科技股份有限公司",
    holdout_from: "2022-01-01",
    bench_symbol: "512720.SS",
    bench_name: "计算机ETF (512720.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["300383.SZ", "300738.SZ", "300442.SZ", "000158.SZ"],
    peer_labels: "300383 光环 / 300738 奥飞 / 300442 润泽 / 000158 常山",
    us_lead_symbol: "IGV",
    us_lead_label: "北美软件ETF IGV",
    local_symbols: ["300017.SZ", "300383.SZ", "300738.SZ", "300442.SZ", "000158.SZ", "512720.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["IGV", "QQQ", "^TNX", "CNY=X", "SPY", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.18,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  sanhua: {
    slug: "sanhua",
    symbol: "002050.SZ",
    code: "002050",
    exchange: "SZSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "三花智控",
    name: "三花智控 (002050.SZ)",
    full_name: "三花智控 · 浙江三花智能控制股份有限公司",
    holdout_from: "2022-01-01",
    bench_symbol: "515700.SS",
    bench_name: "新能车ETF (515700.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["601689.SS", "002126.SZ", "300124.SZ", "603728.SS"],
    peer_labels: "601689 拓普 / 002126 银轮 / 300124 汇川 / 603728 鸣志",
    us_lead_symbol: "TSLA",
    us_lead_label: "特斯拉 TSLA",
    local_symbols: ["002050.SZ", "601689.SS", "002126.SZ", "300124.SZ", "603728.SS", "688017.SS", "515700.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["TSLA", "QQQ", "^TNX", "CNY=X", "SPY", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.18,
    single_stock_max_weight: 0.20,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  guojifucai: {
    slug: "guojifucai",
    symbol: "301526.SZ",
    code: "301526",
    exchange: "SZSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "国际复材",
    name: "国际复材 (301526.SZ)",
    full_name: "国际复材 · 重庆国际复合材料股份有限公司",
    holdout_from: "2024-01-01",
    bench_symbol: "510300.SS",
    bench_name: "沪深300ETF (510300.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["600176.SS", "002080.SZ", "600183.SS"],
    peer_labels: "600176 巨石 / 002080 中材 / 600183 生益",
    us_lead_symbol: "SOXX",
    us_lead_label: "费城半导体 SOXX",
    local_symbols: ["301526.SZ", "600176.SS", "002080.SZ", "600183.SS", "002463.SZ", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.17,
    single_stock_max_weight: 0.18,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
  fenghua: {
    slug: "fenghua",
    symbol: "000636.SZ",
    code: "000636",
    exchange: "SZSE",
    market_type: "cn",
    currency: "CNY",
    timezone: "Asia/Shanghai",
    short_name: "风华高科",
    name: "风华高科 (000636.SZ)",
    full_name: "风华高科 · 广东风华高新科技股份有限公司",
    holdout_from: "2022-01-01",
    bench_symbol: "512480.SS",
    bench_name: "半导体ETF (512480.SS)",
    broad_symbol: "000001.SS",
    broad_name: "上证综指 (000001.SS)",
    peers: ["300408.SZ", "002138.SZ", "600563.SS", "002859.SZ"],
    peer_labels: "300408 三环 / 002138 顺络 / 600563 法拉 / 002859 洁美",
    us_lead_symbol: "SOXX",
    us_lead_label: "费城半导体 SOXX",
    local_symbols: ["000636.SZ", "300408.SZ", "002138.SZ", "600563.SS", "002859.SZ", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"],
    macro_symbols: ["SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"],
    target_portfolio_vol: 0.17,
    single_stock_max_weight: 0.18,
    ipo_date: null,
    ipo_offer_price: null,
    lockups: [],
  },
};

export const ALL_STOCK_ALIASES = {
  minimax: "minimax",
  "0100.hk": "minimax",
  "00100": "minimax",
  "0100": "minimax",
  changjiang: "changjiang",
  "600900": "changjiang",
  "600900.ss": "changjiang",
  "600900.sh": "changjiang",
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
  shuguang: "shuguang",
  sugon: "shuguang",
  "603019": "shuguang",
  "603019.ss": "shuguang",
  "603019.sh": "shuguang",
  hudian: "hudian",
  wus: "hudian",
  "002463": "hudian",
  "002463.sz": "hudian",
  tongfu: "tongfu",
  tfme: "tongfu",
  "002156": "tongfu",
  "002156.sz": "tongfu",
  baiwei: "baiwei",
  biwin: "baiwei",
  "688525": "baiwei",
  "688525.ss": "baiwei",
  "688525.sh": "baiwei",
  zhaoshang: "zhaoshang",
  cmes: "zhaoshang",
  "601872": "zhaoshang",
  "601872.ss": "zhaoshang",
  "601872.sh": "zhaoshang",
  zhaoyi: "zhaoyi",
  gigadevice: "zhaoyi",
  "603986": "zhaoyi",
  "603986.ss": "zhaoyi",
  "603986.sh": "zhaoyi",
  dongshan: "dongshan",
  dsbj: "dongshan",
  "002384": "dongshan",
  "002384.sz": "dongshan",
  lixun: "lixun",
  luxshare: "lixun",
  lxjm: "lixun",
  "002475": "lixun",
  "002475.sz": "lixun",
  pengding: "pengding",
  avary: "pengding",
  pdkg: "pengding",
  "002938": "pengding",
  "002938.sz": "pengding",
  shenghong: "shenghong",
  vgt: "shenghong",
  "300476": "shenghong",
  "300476.sz": "shenghong",
  jiuan: "jiuan",
  andon: "jiuan",
  "002432": "jiuan",
  "002432.sz": "jiuan",
  jingce: "jingce",
  "300567": "jingce",
  "300567.sz": "jingce",
  changdian: "changdian",
  jcet: "changdian",
  "600584": "changdian",
  "600584.ss": "changdian",
  "600584.sh": "changdian",
  saiwei: "saiwei",
  silex: "saiwei",
  "300456": "saiwei",
  "300456.sz": "saiwei",
  changshan: "changshan",
  csbm: "changshan",
  "000158": "changshan",
  "000158.sz": "changshan",
  wangsu: "wangsu",
  ws: "wangsu",
  "300017": "wangsu",
  "300017.sz": "wangsu",
  sanhua: "sanhua",
  shzk: "sanhua",
  "002050": "sanhua",
  "002050.sz": "sanhua",
  guojifucai: "guojifucai",
  cpic: "guojifucai",
  gjfc: "guojifucai",
  "301526": "guojifucai",
  "301526.sz": "guojifucai",
  fenghua: "fenghua",
  fhgk: "fenghua",
  "000636": "fenghua",
  "000636.sz": "fenghua",
};

export const UNIFIED_FACTOR_SPECS = [
  {
    key: "cross_macro",
    label: "盘前跨资产风险偏好与海外映射 (D_us < T)",
    prior_weight: 0.24,
    desc: "融合 10Y 美债(20d/5d)、美元 DXY、HYG/TLT 信用利差、VIX 年均中位偏离与隔夜海外关联指数（严格 < T 收盘）。",
  },
  {
    key: "broad_liquidity",
    label: "本土宽基护盘资金流与市场洗盘度 (T-1)",
    prior_weight: 0.22,
    desc: "A 股采用昨日四大宽基 ETF (510300/510050/510500/159919) 成交占比 Z20 与大盘洗盘度；港股采用昨日恒科/恒指超跌洗盘与量能脉冲。",
  },
  {
    key: "peer_convergence",
    label: "板块与同业 T-1 领涨补涨收敛差 (T-1)",
    prior_weight: 0.18,
    desc: "同赛道可比公司昨日已收盘 5D 均值收益减个股昨日 5D 收益的因果 Z 分数（严格 < T）。",
  },
  {
    key: "pullback_elasticity",
    label: "个股 T-1 超跌势能释放与中周期回归 (T-1)",
    prior_weight: 0.20,
    desc: "融合昨日 20D/60D 涨幅均值回归、5D 波动率标准化伸展度 -S5 与 (50 - RSI) 超卖赔率（严格 < T）。",
  },
  {
    key: "micro_calendar",
    label: "个股 T-1 量价承接与月末流动性窗口 (T-1)",
    prior_weight: 0.16,
    desc: "融合昨日成交量 Z20、下影线/收盘重心 CLV 承接强度及月末月初机构调仓窗口（Turn-of-Month）。",
  },
];

export const SECTOR_AND_PEER_SPECS = {
  minimax: {
    sector_name: "港股 AI 大模型与云原生应用",
    sub_industry: "多模态通用大模型 · B2C/B2B 原生 AI 应用",
    chain_position: "基础模型研发与全球化 AI 应用变现层（商业化层）",
    core_drivers: [
      "全球 AI 推理 Token 消耗与海外订阅 ARR 商业化增速",
      "港股恒生科技流动性与外资风险偏好 (3033.HK)",
      "美股纳指 AI 软件与算力估值映射 (QQQ)",
    ],
    peers: [
      { symbol: "2513.HK", name: "智谱华章", relation: "港股大模型双雄（直接同业）", sub_tag: "GLM 基座模型 + 政企/API", path: null },
      { symbol: "3033.HK", name: "恒生科技ETF", relation: "港股科技核心指数载体", sub_tag: "港股互联网与 AI 应用龙头篮子", path: null },
      { symbol: "3086.HK", name: "博时纳指100 ETF", relation: "港股交易美股 AI 科技锚", sub_tag: "映射海外大模型与算力链估值", path: null },
    ],
  },
  changjiang: {
    sector_name: "A 股大型水电与高股息红利公用事业",
    sub_industry: "清洁能源水力发电 · 梯级水库联调",
    chain_position: "长江干流六座巨型梯级水电站运营龙头（现金流红利锚）",
    core_drivers: [
      "长端无风险利率下行与股息率利差定价 (10Y国债 / TLT)",
      "乌东德-白鹤滩-溪洛渡-向家坝-三峡-葛洲坝六库来水与蓄能",
      "险资与长线宽基红利低波防御配置资金流 (510880.SS)",
    ],
    peers: [
      { symbol: "600025.SS", name: "华能水电", relation: "澜沧江流域水电龙头（直接同业）", sub_tag: "大型水电 + 藏东南清洁能源", path: null },
      { symbol: "600886.SS", name: "国投电力", relation: "雅砻江水电核心运营方（直接同业）", sub_tag: "水火风光协同高股息电力", path: null },
      { symbol: "510880.SS", name: "红利ETF", relation: "A 股高股息红利核心基准", sub_tag: "高分红低波动防御资产锚", path: null },
    ],
  },
  xiangnong: {
    sector_name: "A 股 AI 存储芯片与企业级半导体产业链",
    sub_industry: "HBM/企业级存储授权分销 + 海普存储自研模组",
    chain_position: "AI 服务器存储渠道分销枢纽 + 国产企业级 SSD/DRAM 模组（中下游应用层）",
    core_drivers: [
      "全球 HBM / 企业级 DDR5 合约价周期与美光映射 (MU)",
      "国内智算中心服务器采购与海普国产企业级存储放量",
      "A 股半导体板块景气情绪与存储库存周转周期 (512480.SS)",
    ],
    peers: [
      { symbol: "688825.SS", name: "长鑫科技", relation: "上游国产 DRAM 晶圆制造龙头", sub_tag: "DDR5/LPDDR5 本土存储原厂", path: "/changxin" },
      { symbol: "688008.SS", name: "澜起科技", relation: "服务器内存接口芯片龙头", sub_tag: "DDR5 RCD/MRCD 全球核心供应商", path: null },
      { symbol: "688525.SS", name: "佰维存储", relation: "嵌入式与企业级存储封测模组", sub_tag: "存储模组 + 先进封测一体化", path: "/baiwei" },
      { symbol: "603986.SS", name: "兆易创新", relation: "国产 NOR/利基 DRAM 存储设计龙头", sub_tag: "存储芯片设计白马联动", path: "/zhaoyi" },
      { symbol: "001309.SZ", name: "德明利", relation: "存储主控芯片与固态存储模组", sub_tag: "NAND 主控自研 + 企业级存储", path: null },
      { symbol: "688041.SS", name: "海光信息", relation: "AI 服务器国产 CPU+DCU 算力配套", sub_tag: "智算服务器存算一体同频锚", path: "/haiguang" },
    ],
  },
  haiguang: {
    sector_name: "A 股国产高端算力芯片与信创服务器半导体",
    sub_industry: "x86 架构国产服务器 CPU + 类 CUDA 通用 DCU 加速卡",
    chain_position: "国产智算中心与金融电信信创核心算力底座（上游芯片设计层）",
    core_drivers: [
      "国内运营商/金融/互联网智算中心国产 AI 芯片招标份额",
      "DCU 深算系列迭代与生态兼容性驱动的毛利扩张",
      "全球 AI 算力芯片景气度 (SOXX) 与科创半导体资金共振 (512480.SS)",
    ],
    peers: [
      { symbol: "688256.SS", name: "寒武纪", relation: "国产云端 AI 训练/推理芯片（直接同业）", sub_tag: "思元系列云端智能加速卡", path: null },
      { symbol: "603019.SS", name: "中科曙光", relation: "核心股东与智算液冷服务器龙头", sub_tag: "海光服务器整机与算力中心下游", path: "/shuguang" },
      { symbol: "688008.SS", name: "澜起科技", relation: "服务器高速互连与内存接口芯片", sub_tag: "PCIe Retimer / CXL / DDR5 算力配套", path: null },
      { symbol: "688825.SS", name: "长鑫科技", relation: "国产服务器 DRAM 存储芯片核心同业", sub_tag: "算力 + 存力国产化双核心", path: "/changxin" },
      { symbol: "300475.SZ", name: "香农芯创", relation: "AI 服务器高端存储分销与模组配套", sub_tag: "智算服务器供应链下游联动", path: "/xiangnong" },
    ],
  },
  changxin: {
    sector_name: "A 股科创板国产 DRAM 存储晶圆制造与半导体核心资产",
    sub_industry: "通用型/服务器 DRAM 晶圆研发制造 (IDM)",
    chain_position: "中国大陆规模化量产通用 DRAM 晶圆原厂（产业链最上游核心制造层）",
    core_drivers: [
      "全球 DRAM 供需格局、HBM 挤占通用产能与美光价格周期 (MU)",
      "DDR5/LPDDR5X 良率爬坡、先进制程扩产与国产服务器导入率",
      "下游模组/接口芯片协同景气度及次新科创龙头流动性溢价",
    ],
    peers: [
      { symbol: "300475.SZ", name: "香农芯创", relation: "下游企业级存储分销与海普模组", sub_tag: "AI 服务器存储渠道与国产模组联动", path: "/xiangnong" },
      { symbol: "688525.SS", name: "佰维存储", relation: "下游存储模组与先进晶圆级封测", sub_tag: "国产 DRAM 颗粒封测与终端应用", path: "/baiwei" },
      { symbol: "603986.SS", name: "兆易创新", relation: "战略合作利基 DRAM 与 NOR 存储设计龙头", sub_tag: "DRAM 代工生态紧密协同", path: "/zhaoyi" },
      { symbol: "688008.SS", name: "澜起科技", relation: "DDR5 内存接口与模组配套芯片龙头", sub_tag: "服务器内存世代升级直接共振", path: null },
      { symbol: "001309.SZ", name: "德明利", relation: "下游存储控制芯片与模组厂商", sub_tag: "本土存储周期价格弹性同业", path: null },
      { symbol: "688041.SS", name: "海光信息", relation: "国产服务器算力 CPU/DCU 核心龙头", sub_tag: "国产智算服务器存算一体景气锚", path: "/haiguang" },
    ],
  },
  jushi: {
    sector_name: "A 股玻纤新材料与 AI 高频高速电子布产业链",
    sub_industry: "粗纱/细纱电子纱 · Low-Dk 低介电电子布",
    chain_position: "全球玻璃纤维成本与产能龙头 + AI 服务器 CCL 电子布上游核心材料",
    core_drivers: [
      "玻纤粗纱/电子纱行业冷修供需拐点与提价复价落地节奏",
      "风电叶片、新能源汽车轻量化与热塑短切顺周期需求修复",
      "AI 高速覆铜板 (CCL/PCB) 对电子级细纱与 Low-Dk 玻纤布的结构性拉动",
    ],
    peers: [
      { symbol: "002080.SZ", name: "中材科技", relation: "泰山玻纤母公司 + Low-Dk 电子布龙头（直接同业）", sub_tag: "全球第二大玻纤 + 风电叶片 + 特种电子布", path: null },
      { symbol: "301526.SZ", name: "国际复材", relation: "全球前四玻纤及细纱电子布同业（直接同业）", sub_tag: "风电高模玻纤 + 电子级细纱弹性标的", path: "/guojifucai" },
      { symbol: "002463.SZ", name: "沪电股份", relation: "下游 AI 服务器高速 PCB 核心龙头", sub_tag: "Low-Dk 电子布终端算力需求锚", path: "/hudian" },
    ],
  },
  shuguang: {
    sector_name: "A 股智算液冷服务器与国产算力基础设施",
    sub_industry: "高端 AI/信创服务器 · 浸没式液冷算力中心",
    chain_position: "国产智算中心整机与液冷集群总包龙头 + 海光信息第一大股东（算力中游整机层）",
    core_drivers: [
      "国家级智算中心、政务云与运营商国产 AI 服务器集采落地",
      "参股海光信息 CPU+DCU 算力芯片协同效应与液冷数据中心渗透率提升",
      "海外 AI 算力景气映射 (SOXX) 与国内信创半导体板块资金共振 (512480.SS)",
    ],
    peers: [
      { symbol: "688041.SS", name: "海光信息", relation: "核心参股国产 CPU+DCU 算力芯片龙头", sub_tag: "上游核心芯片底座与利润协同", path: "/haiguang" },
      { symbol: "000977.SZ", name: "浪潮信息", relation: "国内 AI 服务器整机龙头（直接同业）", sub_tag: "通用与 AI 训练服务器整机对标", path: null },
      { symbol: "000938.SZ", name: "紫光股份", relation: "新华三 ICT 算力网络与服务器龙头（直接同业）", sub_tag: "交换机 + AI 服务器算力一体化", path: null },
      { symbol: "688256.SS", name: "寒武纪", relation: "国产云端 AI 加速芯片核心标的", sub_tag: "国产智算生态上游芯片联动", path: null },
    ],
  },
  hudian: {
    sector_name: "A 股 AI 服务器与 800G/1.6T 交换机高速 PCB 产业链",
    sub_industry: "高多层高速印制电路板 (PCB) · AI 算力与数据中心交换机板",
    chain_position: "北美与国内 AI GPU 服务器及 800G 高速交换机 PCB 核心主力供应商（算力硬件中游）",
    core_drivers: [
      "北美云厂商 AI 资本开支、GPU 加速卡基板与 800G/1.6T 以太网交换机升级",
      "高层数高阶 HDI 良率壁垒与高端产能爬坡带来的产品结构毛利升级",
      "费城半导体算力硬件映射 (SOXX) 与光通信/算力网络板块联动 (515880.SS)",
    ],
    peers: [
      { symbol: "300476.SZ", name: "胜宏科技", relation: "AI GPU 加速卡高阶 HDI/高多层 PCB 核心同业", sub_tag: "AI 算力板直接竞争与强共振", path: "/shenghong" },
      { symbol: "002916.SZ", name: "深南电路", relation: "通信与服务器高多层 PCB + ABF 载板龙头", sub_tag: "高速数通板直接同业", path: null },
      { symbol: "002384.SZ", name: "东山精密", relation: "FPC 软板 + AI 服务器硬板精密制造龙头", sub_tag: "PCB 产业链横向同业", path: "/dongshan" },
      { symbol: "600183.SS", name: "生益科技", relation: "上游高频高速覆铜板 (CCL) 核心龙头", sub_tag: "极低损耗 CCL 原材料联动", path: null },
      { symbol: "600176.SS", name: "中国巨石", relation: "上游 AI 电子级细纱与 Low-Dk 电子布龙头", sub_tag: "PCB 玻纤基材上游锚", path: "/jushi" },
    ],
  },
  tongfu: {
    sector_name: "A 股半导体先进封装测试 (Chiplet / 2.5D / FCBGA) 产业链",
    sub_industry: "集成电路先进封测 (OSAT) · Chiplet 大尺寸多芯片封装",
    chain_position: "AMD 核心封测主力工厂（槟城+苏州）+ 国内高性能算力/存储先进封测龙头（半导体后道核心层）",
    core_drivers: [
      "AMD PC/服务器 CPU 与 AI GPU 出货周期及 Chiplet 先进封装产能稼动率",
      "国内算力芯片、高带宽存储与车规芯片本土化先进封测需求放量",
      "全球半导体周期复苏 (SOXX) 与国内半导体设备封测板块共振 (512480.SS)",
    ],
    peers: [
      { symbol: "600584.SS", name: "长电科技", relation: "国内第一、全球前三大半导体封测龙头（直接同业）", sub_tag: "XDFOI 先进封装直接对标", path: "/changdian" },
      { symbol: "002185.SZ", name: "华天科技", relation: "国内封测三巨头之一（直接同业）", sub_tag: "传统与先进封装稼动率同步锚", path: null },
      { symbol: "688525.SS", name: "佰维存储", relation: "存储模组 + 晶圆级先进封测一体化同业", sub_tag: "存储先进封测联动", path: "/baiwei" },
      { symbol: "688041.SS", name: "海光信息", relation: "国产 x86 CPU + DCU 算力芯片设计龙头", sub_tag: "上游高性能芯片封测需求锚", path: "/haiguang" },
    ],
  },
  baiwei: {
    sector_name: "A 股 AI 端侧/企业级存储模组与晶圆级先进封测",
    sub_industry: "嵌入式存储 (ePOP/UFS) · 企业级存储 + 晶圆级先进封测",
    chain_position: "研发封测一体化存储模组龙头（AI 穿戴/手机端侧存储 + 服务器企业级存储中游）",
    core_drivers: [
      "AI 手机、AI 穿戴眼镜高集成度 ePOP/LPDDR5 存储放量与库存成本弹性",
      "全球 NAND / DRAM 现货与合约价周期及美光价格映射 (MU)",
      "晶圆级先进封测项目产能释放与国产存储供应链景气共振 (512480.SS)",
    ],
    peers: [
      { symbol: "300475.SZ", name: "香农芯创", relation: "AI 企业级存储分销与海普模组（直接同业）", sub_tag: "存储周期高弹性双子星", path: "/xiangnong" },
      { symbol: "603986.SS", name: "兆易创新", relation: "国内 NOR Flash 与利基 DRAM 存储设计龙头", sub_tag: "上游国产存储芯片设计锚", path: "/zhaoyi" },
      { symbol: "688825.SS", name: "长鑫科技", relation: "上游国产通用 DRAM 晶圆原厂龙头", sub_tag: "本土 DRAM 颗粒上游核心", path: "/changxin" },
      { symbol: "001309.SZ", name: "德明利", relation: "自研主控与固态存储模组直接同业", sub_tag: "存储模组价格弹性同业", path: null },
      { symbol: "002156.SZ", name: "通富微电", relation: "先进半导体封测龙头", sub_tag: "晶圆级先进封测估值联动", path: "/tongfu" },
    ],
  },
  zhaoshang: {
    sector_name: "A 股远洋油运 (VLCC) 与干散货航运高股息周期",
    sub_industry: "VLCC 超大型油轮 + VLOC/干散货 + LNG 与汽车滚装船队",
    chain_position: "全球最大 VLCC 油轮与 VLOC 船东之一（油散双核驱动 + 央企红利现金牛）",
    core_drivers: [
      "全球 VLCC 船队老龄化供给刚性约束、长航距原油海运运价 (TD3C) 与油价映射 (USO)",
      "BDI 干散货景气周期、LNG 长约稳定现金流与汽车出海滚装船利润托底",
      "央企高分红回报与 A 股红利周期资源资产配置资金共振 (510880.SS)",
    ],
    peers: [
      { symbol: "600026.SS", name: "中远海能", relation: "国内油运与 LNG 运输双寡头（最直接同业）", sub_tag: "VLCC 外贸油运弹性高度同步", path: null },
      { symbol: "601975.SS", name: "招商南油", relation: "招商系中小船型成品油轮龙头", sub_tag: "内外贸成品油运价联动", path: null },
      { symbol: "601919.SS", name: "中远海控", relation: "全球集装箱航运央企高股息龙头", sub_tag: "远洋航运板块估值与红利风向标", path: null },
      { symbol: "600900.SS", name: "长江电力", relation: "央企大盘红利现金流基准锚", sub_tag: "高股息红利风格温度计", path: "/changjiang" },
    ],
  },
  zhaoyi: {
    sector_name: "A 股存储芯片设计 (NOR Flash / 利基 DRAM) 与通用 MCU 半导体",
    sub_industry: "NOR Flash 全球龙头 · 自研利基型 DRAM · 32 位通用/车规 MCU",
    chain_position: "中国大陆存储与 MCU Fabless 芯片设计白马龙头（上游芯片设计层）",
    core_drivers: [
      "海外大厂退出 DDR3/DDR4 利基产能带来的自研利基 DRAM 量价齐升与美光映射 (MU)",
      "AI PC / AIoT / 车规电子驱动高容量 NOR Flash 与 32 位 MCU 补库复苏",
      "与长鑫科技在 DRAM 代工生态的深度协同及半导体 ETF 主力资金配置 (512480.SS)",
    ],
    peers: [
      { symbol: "688825.SS", name: "长鑫科技", relation: "战略协同国产 DRAM 晶圆制造龙头", sub_tag: "DRAM 代工与生态合作紧密锚", path: "/changxin" },
      { symbol: "300223.SZ", name: "北京君正", relation: "车规/工业 SRAM 与利基 DRAM 芯片设计直接同业", sub_tag: "存储 Fabless 直接对标", path: null },
      { symbol: "688525.SS", name: "佰维存储", relation: "下游嵌入式与企业级存储模组封测龙头", sub_tag: "存储周期中下游联动", path: "/baiwei" },
      { symbol: "300475.SZ", name: "香农芯创", relation: "AI 服务器存储分销与企业级模组龙头", sub_tag: "存储涨价周期弹性联动", path: "/xiangnong" },
      { symbol: "688008.SS", name: "澜起科技", relation: "服务器 DDR5 内存接口芯片白马龙头", sub_tag: "A 股存储芯片机构核心重仓锚", path: null },
    ],
  },
  dongshan: {
    sector_name: "A 股消费电子果链 FPC 软板、新能源精密结构件与算力硬板",
    sub_industry: "全球前二 FPC 柔性电路板 · 果链精密制造 · 新能源车结构件与算力 PCB",
    chain_position: "苹果端侧 FPC 软板核心主力 + 北美新能源大客户精密制造双轮驱动龙头（消费电子果链中游）",
    core_drivers: [
      "苹果 AI 手机与穿戴终端换机周期带来的高价值量 FPC 软板规格升级 (AAPL / QQQ)",
      "北美新能源车企电池结构件/水冷板放量及 AI 服务器硬板/光模块业务拓展",
      "消费电子果链核心龙头（鹏鼎/立讯/歌尔/蓝思）与通信硬件板块景气共振 (515880.SS)",
    ],
    peers: [
      { symbol: "002938.SZ", name: "鹏鼎控股", relation: "全球第一大 FPC 软板与果链 PCB 龙头（最直接同业）", sub_tag: "果链软板份额与稼动率同步锚", path: "/pengding" },
      { symbol: "002475.SZ", name: "立讯精密", relation: "果链 AI 终端整机与高速铜连接精密制造总龙头", sub_tag: "消费电子果链核心风向标", path: "/lixun" },
      { symbol: "002241.SZ", name: "歌尔股份", relation: "果链声学微电子与 AI/XR 智能穿戴整机精密制造同业", sub_tag: "消费电子果链稼动率联动", path: null },
      { symbol: "300433.SZ", name: "蓝思科技", relation: "果链外观玻璃盖板与消费电子精密结构件龙头", sub_tag: "果链新机备货周期同步锚", path: null },
      { symbol: "300476.SZ", name: "胜宏科技", relation: "英伟达链 AI 算力高阶 HDI 与高多层 PCB 龙头", sub_tag: "AI 硬板 PCB 跨链估值参考", path: "/shenghong" },
    ],
  },
  lixun: {
    sector_name: "A 股苹果消费电子整机组装、精密零组件与 AI 高速互连总龙头",
    sub_industry: "果链消费电子整机/声学/模组 · AI 服务器高速铜连接/光模块 · 汽车电子",
    chain_position: "中国消费电子果链平台型总龙头（iPhone/Watch/AirPods/Vision 核心组装与零组件 + AI 通信互连第二曲线）",
    core_drivers: [
      "苹果 AI 终端换机周期、新机整机组装份额提升与垂直整合零组件毛利扩张 (AAPL)",
      "北美数据中心高速铜缆 (DAC/ACC)、液冷散热与汽车智能座舱/线束业务放量",
      "消费电子果链核心龙头（鹏鼎/东山/歌尔/蓝思）景气度与外资科技风险偏好共振 (515880.SS)",
    ],
    peers: [
      { symbol: "002938.SZ", name: "鹏鼎控股", relation: "全球第一大果链 FPC/SLP 软硬板核心龙头（直接同链）", sub_tag: "果链核心零件稼动率同步锚", path: "/pengding" },
      { symbol: "002384.SZ", name: "东山精密", relation: "全球前二果链 FPC 软板与新能源精密结构件龙头", sub_tag: "果链精密制造双核联动", path: "/dongshan" },
      { symbol: "002241.SZ", name: "歌尔股份", relation: "果链声学器件与 XR/穿戴智能硬件整机同业", sub_tag: "消费电子穿戴与声学直接对标", path: null },
      { symbol: "300433.SZ", name: "蓝思科技", relation: "果链外观玻璃盖板与结构件核心供应商", sub_tag: "果链新机备货周期风向标", path: null },
      { symbol: "002600.SZ", name: "领益智造", relation: "果链精密功能件、模切件与 AI 手机散热模组同业", sub_tag: "消费电子精密功能件同业", path: null },
    ],
  },
  pengding: {
    sector_name: "A 股全球第一大果链 PCB（FPC 软板 / SLP 类载板 / 高阶 HDI）龙头",
    sub_industry: "全球营收第一 PCB 厂商 · 苹果 FPC 软板与 SLP 类载板 · AI 端侧/服务器高阶 HDI",
    chain_position: "苹果核心软板 (FPC) 与类载板 (SLP) 绝对主力供应商（纯度最高的高端果链 PCB 龙头）",
    core_drivers: [
      "苹果 AI 手机主板 SLP 升级、电池/显示/折叠屏 FPC 单机价值量提升与季度备货周期 (AAPL)",
      "AI 端侧硬件（AI 眼镜/AI PC）与高阶 AI 服务器 HDI 软硬结合板产能爬坡",
      "消费电子果链龙头（立讯/东山/歌尔/蓝思）稼动率与美元汇率/科技风险偏好联动 (515880.SS)",
    ],
    peers: [
      { symbol: "002384.SZ", name: "东山精密", relation: "全球前二果链 FPC 软板核心龙头（最直接同业）", sub_tag: "果链 FPC 软板双寡头直接对标", path: "/dongshan" },
      { symbol: "002475.SZ", name: "立讯精密", relation: "果链消费电子整机组装与精密零组件总龙头", sub_tag: "消费电子果链总景气风向标", path: "/lixun" },
      { symbol: "002241.SZ", name: "歌尔股份", relation: "果链声学微电子与 XR 智能穿戴核心供应商", sub_tag: "果链消费电子旺季备货联动", path: null },
      { symbol: "300433.SZ", name: "蓝思科技", relation: "果链精密结构件与外观防护玻璃盖板龙头", sub_tag: "苹果终端出货弹性同步锚", path: null },
      { symbol: "002463.SZ", name: "沪电股份", relation: "AI 服务器与高速交换机数通硬板 PCB 龙头", sub_tag: "高端 PCB 板块跨链估值参考", path: "/hudian" },
    ],
  },
  shenghong: {
    sector_name: "A 股 AI 算力加速卡高阶 HDI 与高多层 PCB 产业链",
    sub_industry: "高阶高密度互连板 (HDI) · 超高多层 AI 服务器加速卡 PCB",
    chain_position: "全球 AI GPU 加速卡高阶 HDI 与高多层服务器 PCB 核心弹性龙头（算力硬件中游）",
    core_drivers: [
      "北美 AI 芯片龙头新一代 GPU 架构对 5 阶/6 阶高阶 HDI 算力板的需求爆发",
      "AI 服务器主板、高速交换机与智驾汽车电子 PCB 订单结构高毛利化",
      "海外 AI 芯片资本开支 (SOXX) 与国内算力通信硬件板块共振 (515880.SS)",
    ],
    peers: [
      { symbol: "002463.SZ", name: "沪电股份", relation: "AI 服务器与高速交换机 PCB 双龙头（最直接同业）", sub_tag: "AI 数通 PCB 最强共振锚", path: "/hudian" },
      { symbol: "002916.SZ", name: "深南电路", relation: "高速通信与服务器高多层 PCB 龙头", sub_tag: "数通 PCB 行业景气同业", path: null },
      { symbol: "603228.SS", name: "景旺电子", relation: "车规与服务器高多层/HDI 电路板同业", sub_tag: "高阶 HDI 扩产直接同业", path: null },
      { symbol: "002384.SZ", name: "东山精密", relation: "FPC 软板 + AI 算力硬板精密制造同业", sub_tag: "PCB 板块横向估值联动", path: "/dongshan" },
      { symbol: "600183.SS", name: "生益科技", relation: "上游极低损耗高频高速覆铜板 (CCL) 龙头", sub_tag: "高端基材供应链联动", path: null },
    ],
  },
  jiuan: {
    sector_name: "A 股家用医疗器械出海 (iHealth) 与高现金储备资产管理",
    sub_industry: "家用慢病检测/POCT 体外诊断 · 美元固收与科技大类资产配置",
    chain_position: "欧美家用医疗健康品牌 iHealth 运营方 + 超百亿净现金低估值医疗器械标的",
    core_drivers: [
      "北美呼吸道多联检 POCT 试剂、家用血压血糖慢病管理及 CGM 持续血糖监测新品进展",
      "大额美元国债/固收与科技资产组合投资收益对美债利率与汇率的映射 (TLT / USD/CNY)",
      "高现金安全垫、股份回购分红与医疗器械板块估值修复联动 (512170.SS)",
    ],
    peers: [
      { symbol: "002223.SZ", name: "鱼跃医疗", relation: "国内家用医疗器械与慢病健康管理龙头（最直接同业）", sub_tag: "血压/血糖/呼吸家用器械对标", path: null },
      { symbol: "300760.SZ", name: "迈瑞医疗", relation: "A 股医疗器械与体外诊断出海总龙头", sub_tag: "医疗器械板块机构定价锚", path: null },
      { symbol: "512170.SS", name: "医疗ETF", relation: "A 股医疗器械与医疗服务核心指数载体", sub_tag: "医疗板块整体贝塔基准", path: null },
    ],
  },
  jingce: {
    sector_name: "A 股半导体前道量检测设备与新型显示检测装备",
    sub_industry: "半导体前道膜厚/OCD/电子束量检测 + 存储老化测试 + 显示检测",
    chain_position: "对标 KLA 的国产晶圆厂前道光学/电子束量检测核心突破者（半导体设备上游卡脖子层）",
    core_drivers: [
      "国内先进逻辑与存储晶圆厂扩产对前道膜厚、明暗场缺陷检测与电子束设备国产替代订单",
      "子公司武汉精鸿在 DRAM/HBM 存储晶圆老化与 CP/FT 测试设备的批量交付",
      "OLED/Micro-OLED 显示检测需求回暖与半导体设备板块景气共振 (512480.SS)",
    ],
    peers: [
      { symbol: "688361.SS", name: "中科飞测", relation: "国产半导体前道光学量检测纯正龙头（最直接同业）", sub_tag: "前道无图形/图形缺陷检测直接对标", path: null },
      { symbol: "300604.SZ", name: "长川科技", relation: "国产半导体后道测试机与分选机龙头", sub_tag: "半导体测试装备联动同业", path: null },
      { symbol: "002371.SZ", name: "北方华创", relation: "国产半导体晶圆制造平台型设备总龙头", sub_tag: "晶圆厂资本开支核心锚", path: null },
      { symbol: "688825.SS", name: "长鑫科技", relation: "下游国产 DRAM 存储晶圆扩产核心客户代表", sub_tag: "存储产线设备招标景气锚", path: "/changxin" },
    ],
  },
  changdian: {
    sector_name: "A 股半导体先进封装测试全球龙头 (XDFOI / SiP / 存储封测)",
    sub_industry: "全球第三、中国大陆第一集成电路封测 (OSAT) · XDFOI 2.5D/3D Chiplet",
    chain_position: "华润入主央企赋能的全球 OSAT 封测巨头 + 晟碟上海企业级闪存封测（半导体封测龙头层）",
    core_drivers: [
      "XDFOI 高密度多维异构集成在高性能 AI 算力、网络交换芯片与 HBM 协同封装的量产放量",
      "并表晟碟半导体（上海）切入全球高端企业级/消费级 NAND 闪存封测增量",
      "全球智能手机 SiP 射频模组、车规芯片补库与半导体封测稼动率上行周期 (SOXX / 512480.SS)",
    ],
    peers: [
      { symbol: "002156.SZ", name: "通富微电", relation: "国内第二大先进封测龙头（最直接同业）", sub_tag: "AI 算力 Chiplet 先进封测双雄", path: "/tongfu" },
      { symbol: "002185.SZ", name: "华天科技", relation: "国内封测三巨头之一（直接同业）", sub_tag: "本土封测行业稼动率与调价联动", path: null },
      { symbol: "688525.SS", name: "佰维存储", relation: "存储模组 + 晶圆级先进封测同业", sub_tag: "企业级与端侧存储封测共振", path: "/baiwei" },
      { symbol: "603986.SS", name: "兆易创新", relation: "上游国产存储与 MCU 芯片设计白马龙头", sub_tag: "本土 Fabless 投片封测需求锚", path: "/zhaoyi" },
    ],
  },
  saiwei: {
    sector_name: "A 股 MEMS 微机电芯片纯晶圆代工与氮化镓半导体",
    sub_industry: "全球领先 MEMS 纯代工 (Pure-Foundry) · 硅光子/BAW 滤波器/微振镜晶圆制造",
    chain_position: "北京亦庄 FAB3 本土稀缺 8 英寸 MEMS 特色工艺纯代工龙头（半导体晶圆制造核心层）",
    core_drivers: [
      "北京 FAB3 产线在硅麦克风、BAW 射频滤波器、车载激光雷达微振镜与医疗生物芯片的良率爬坡放量",
      "AI 数据中心光互连硅光子芯片与高频通信 MEMS 器件国产替代订单导入",
      "全球半导体制造景气周期 (SOXX) 与本土晶圆代工/封测板块联动共振 (512480.SS)",
    ],
    peers: [
      { symbol: "688981.SS", name: "中芯国际", relation: "国内晶圆代工总龙头（特色与先进工艺核心锚）", sub_tag: "本土晶圆厂稼动率与定价风向标", path: null },
      { symbol: "688396.SS", name: "华润微", relation: "本土 MEMS 传感器与功率半导体特色工艺 IDM/代工龙头", sub_tag: "8英寸特色工艺代工直接对标", path: null },
      { symbol: "002156.SZ", name: "通富微电", relation: "下游高端算力与 MEMS/SiP 先进封测龙头", sub_tag: "晶圆制造与封测稼动率联动", path: "/tongfu" },
      { symbol: "600584.SS", name: "长电科技", relation: "全球第三先进封测与 SiP 微系统集成巨头", sub_tag: "传感器与射频微系统封测协同", path: "/changdian" },
    ],
  },
  changshan: {
    sector_name: "A 股华为鸿蒙/鲲鹏/昇腾全栈生态与政企信创软件服务",
    sub_industry: "国产信创系统集成 · 华为原生鸿蒙与昇腾智算行业解决方案",
    chain_position: "剥离纺织聚焦软件主业的华为钻石级全栈合作伙伴与政务国资云核心实施商（信创软件应用层）",
    core_drivers: [
      "华为鲲鹏/昇腾智算中心建设、原生鸿蒙政企应用迁移与央国企信创替代招标加速",
      "北明软件在金融、政务、能源及智慧城市数字化综合解决方案的订单转化",
      "全球云软件情绪映射 (IGV) 与 A 股国产软件/计算机信创板块资金抱团共振 (512720.SS)",
    ],
    peers: [
      { symbol: "300339.SZ", name: "润和软件", relation: "开源鸿蒙 OpenHarmony 与欧拉操作系统核心龙头（最直接同业）", sub_tag: "华为鸿蒙软件生态最强情绪共振锚", path: null },
      { symbol: "002261.SZ", name: "拓维信息", relation: "华为昇腾 AI 服务器 + 开源鸿蒙软硬一体核心伙伴（直接同业）", sub_tag: "昇腾算力+鸿蒙双主线直接对标", path: null },
      { symbol: "301236.SZ", name: "软通动力", relation: "国内 IT 软件技术服务与鸿蒙生态总龙头", sub_tag: "华为生态软件研发与信创整机联动", path: null },
      { symbol: "600536.SS", name: "中国软件", relation: "麒麟国产操作系统与党政信创国家队核心旗舰", sub_tag: "国产基础软件信创板块定价锚", path: null },
      { symbol: "300017.SZ", name: "网宿科技", relation: "边缘云计算、CDN 安全与智算液冷 IDC 服务龙头", sub_tag: "云计算与 AI 应用基础设施横向联动", path: "/wangsu" },
    ],
  },
  wangsu: {
    sector_name: "A 股全球边缘云计算、CDN 安全与浸没式液冷智算中心",
    sub_industry: "CDN 及边缘计算平台 · 云安全零信任 · 绿色液冷 IDC 算力服务",
    chain_position: "拥有全球分布式边缘节点网络的 AI 边缘推理加速、出海分发与液冷算力服务龙头（云算力服务层）",
    core_drivers: [
      "中国互联网短剧/游戏/电商与多模态 AI 应用出海带来的海外 CDN 分发、边缘计算及安全高毛利增长",
      "子公司绿色云图浸没式液冷技术在智算中心节能改造及边缘 GPU 推理节点的商业化落地",
      "北美云计算软件景气映射 (IGV) 与国内计算机/IDC 算力服务板块共振 (512720.SS)",
    ],
    peers: [
      { symbol: "300383.SZ", name: "光环新网", relation: "一线城市核心 IDC 数据中心与 AWS 云计算运营龙头（直接同业）", sub_tag: "云计算与算力中心上架率直接对标", path: null },
      { symbol: "300738.SZ", name: "奥飞数据", relation: "高弹性 AI 智算 IDC 数据中心与海外云节点同业", sub_tag: "智算租赁与出海网络基础设施共振", path: null },
      { symbol: "300442.SZ", name: "润泽科技", relation: "园区级超大规模液冷智算中心 (AIDC) 龙头", sub_tag: "液冷智算中心景气风向标", path: null },
      { symbol: "000158.SZ", name: "常山北明", relation: "国产智算系统集成与信创云软件服务代表", sub_tag: "计算机信创与算力应用情绪联动", path: "/changshan" },
    ],
  },
  sanhua: {
    sector_name: "A 股全球新能源汽车热管理与人形机器人机电执行器总龙头",
    sub_industry: "车规热管理阀泵集成组件 · 人形机器人旋转/直线机电执行器 · 制冷智控部件",
    chain_position: "深度绑定北美电动车与人形机器人巨头的全球热管理流体控制霸主（特斯拉链精密制造核心层）",
    core_drivers: [
      "北美新能源车大客户全球排产交付与人形机器人 Optimus 机电执行器定点量产推进 (TSLA)",
      "全球变频空调/热泵能效升级及储能/智算中心液冷温控阀门出海高确定性现金流 (USD/CNY)",
      "新能源汽车热管理与人形机器人核心零部件板块机构资金共振 (515700.SS)",
    ],
    peers: [
      { symbol: "601689.SS", name: "拓普集团", relation: "特斯拉汽车底盘热管理 + 人形机器人执行器双寡头（最直接同业）", sub_tag: "T链汽零+机器人执行器最强双生锚", path: null },
      { symbol: "002126.SZ", name: "银轮股份", relation: "新能源汽车热管理与数据中心算力液冷龙头（直接同业）", sub_tag: "车规与储能/算力热管理直接对标", path: null },
      { symbol: "300124.SZ", name: "汇川技术", relation: "国内工业伺服系统、新能源车电控与机器人核心部件总龙头", sub_tag: "高端机电控制与自动化制造业定价锚", path: null },
      { symbol: "603728.SS", name: "鸣志电器", relation: "人形机器人灵巧手空心杯电机与精密运动控制核心龙头", sub_tag: "人形机器人板块高弹性共振标的", path: null },
      { symbol: "002475.SZ", name: "立讯精密", relation: "北美科技大客户全球精密制造出海白马龙头", sub_tag: "出海精密制造大白马跨链估值参考", path: "/lixun" },
    ],
  },
  guojifucai: {
    sector_name: "A 股玻璃纤维新材料、风电高模纱与 AI 电子级细纱电子布",
    sub_industry: "无碱玻纤粗纱 · LD 低介电特种电子细纱与超薄电子布",
    chain_position: "全球前四玻璃纤维制造商 + 风电高模玻纤与 AI 高频高速 PCB 电子布高弹性供应商（新材料上游层）",
    core_drivers: [
      "行业池窑冷修控产与粗纱/电子纱多轮复价提价带来的吨净利底部反转弹性",
      "5G/AI 高速服务器 PCB/CCL 用 LD 低介电电子细纱与超薄电子布国产替代放量 (SOXX)",
      "大型海陆风电装机高模玻纤需求与玻纤新材料龙头联动修复 (600176.SS / 510300.SS)",
    ],
    peers: [
      { symbol: "600176.SS", name: "中国巨石", relation: "全球第一大玻璃纤维与电子布绝对龙头（最直接同业）", sub_tag: "玻纤行业提价周期与成本定价总锚", path: "/jushi" },
      { symbol: "002080.SZ", name: "中材科技", relation: "全球第二大玻纤 + Low-Dk 特种电子布核心龙头（直接同业）", sub_tag: "风电玻纤与 AI 特种电子布直接对标", path: null },
      { symbol: "600183.SS", name: "生益科技", relation: "下游高频高速覆铜板 (CCL) 核心客户代表", sub_tag: "电子级玻纤布下游稼动率需求锚", path: null },
      { symbol: "002463.SZ", name: "沪电股份", relation: "终端 AI 服务器高速 PCB 核心龙头", sub_tag: "AI 算力硬板上游电子布景气映射", path: "/hudian" },
    ],
  },
  fenghua: {
    sector_name: "A 股高端被动电子元器件与车规/AI 服务器高容 MLCC 龙头",
    sub_industry: "片式多层陶瓷电容器 (MLCC) · 片式电阻器 · 电感与电子功能材料",
    chain_position: "广晟控股旗下大陆第一大 MLCC 制造商，突破高端车规、工控与 AI 算力高容阻容元件（电子元器件基础层）",
    core_drivers: [
      "全球被动元件库存出清后的稼动率回升、MLCC/片式电阻结构性涨价周期与村田/三星高端份额替代",
      "AI 服务器主板/电源单机 MLCC 用量翻倍及新能源汽车三电/智驾车规级高可靠阻容放量",
      "全球半导体电子硬件周期 (SOXX) 与国内被动元件同业景气共振 (512480.SS)",
    ],
    peers: [
      { symbol: "300408.SZ", name: "三环集团", relation: "国内高容 MLCC 与电子陶瓷劈刀/基座龙头（最直接同业）", sub_tag: "国产高容 MLCC 扩产与涨价最强共振锚", path: null },
      { symbol: "002138.SZ", name: "顺络电子", relation: "国内片式电感与 AI 服务器一体成型电感龙头（直接同业）", sub_tag: "被动元器件稼动率与端侧/算力需求对标", path: null },
      { symbol: "600563.SS", name: "法拉电子", relation: "全球新能源车与光伏风电薄膜电容器绝对龙头", sub_tag: "电容元器件细分白马估值锚", path: null },
      { symbol: "002859.SZ", name: "洁美科技", relation: "上游 MLCC 纸质载带与高端离型膜全球龙头", sub_tag: "MLCC 行业下游开工率高频先行指标", path: null },
    ],
  },
};

export function resolveAnyStockSlug(key) {
  if (!key) return null;
  return ALL_STOCK_ALIASES[String(key).trim().toLowerCase()] || null;
}

const SECTOR_ARCHETYPE_EXTRA_SYMBOLS = [
  "USO",
  "TLT",
  "CNY=X",
  "510880.SS",
  "512480.SS",
  "512720.SS",
  "515700.SS",
  "IGV",
  "TSLA",
];

function clipVal(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function erfApprox(x) {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * Math.exp(-ax * ax);
  return sign * y;
}

function normCdfApprox(z) {
  return 0.5 * (1 + erfApprox(z / Math.SQRT2));
}

function selectArchetypeFold(archObj, dateIso) {
  const folds = archObj.folds;
  if (!folds) return archObj;
  const liveAfter = String(archObj.live_after || "2026-12-21");
  if (dateIso > liveAfter && folds.live) return folds.live;
  if (dateIso >= "2026-07-01" && folds["2026H2"]) return folds["2026H2"];
  const yr = String(dateIso).slice(0, 4);
  if (folds[yr]) return folds[yr];
  if (yr < "2022" && folds["2022"]) return folds["2022"];
  return folds["2026"] || folds.live || Object.values(folds)[0];
}

function evalArchetypeScores(archObj, x32, dateIso) {
  const fold = selectArchetypeFold(archObj, dateIso);
  const idxs = archObj.feature_indices;
  const mu = fold.scaler_mean;
  const sd = fold.scaler_std;
  const d = idxs.length;
  const xs = new Array(d);
  const xc = new Array(d);
  for (let k = 0; k < d; k += 1) {
    const sVal = (x32[idxs[k]] - mu[k]) / sd[k];
    xs[k] = sVal;
    xc[k] = clipVal(sVal, -4, 4);
  }

  const wb = fold.ridge_buy_w;
  const ws = fold.ridge_sell_w;
  let linB = Number(fold.ridge_buy_b);
  let linS = Number(fold.ridge_sell_b);
  for (let k = 0; k < d; k += 1) {
    linB += xs[k] * wb[k];
    linS += xs[k] * ws[k];
  }

  const alpha = Number(archObj.alpha_linear ?? 1.0);
  const lcb = Number(archObj.lcb_lambda ?? 0.0);
  const nets = fold.mlp_nets || [];
  if (!nets.length || alpha >= 0.999) return [linB, linS];

  const bPreds = [];
  const sPreds = [];
  for (const net of nets) {
    const { W1, b1, W2, b2, W3, b3 } = net;
    const h1Len = b1.length;
    const h1 = new Array(h1Len);
    for (let j = 0; j < h1Len; j += 1) {
      let acc = b1[j];
      for (let k = 0; k < d; k += 1) acc += xc[k] * W1[k][j];
      const cAcc = clipVal(acc, -20, 20);
      h1[j] = acc / (1 + Math.exp(-cAcc));
    }
    const h2Len = b2.length;
    const h2 = new Array(h2Len);
    for (let j = 0; j < h2Len; j += 1) {
      let acc = b2[j];
      for (let k = 0; k < h1Len; k += 1) acc += h1[k] * W2[k][j];
      const cAcc = clipVal(acc, -20, 20);
      h2[j] = acc / (1 + Math.exp(-cAcc));
    }
    const out = [0, 0, 0, 0];
    for (let j = 0; j < 4; j += 1) {
      let acc = b3[j];
      for (let k = 0; k < h2Len; k += 1) acc += h2[k] * W3[k][j];
      out[j] = acc;
    }
    const bRaw = 0.55 * out[0] + 0.3 * out[1] + 0.15 * out[2];
    const sRaw = out[3];
    bPreds.push((bRaw - Number(net.buy_mu)) / Number(net.buy_sd));
    sPreds.push((sRaw - Number(net.sell_mu)) / Number(net.sell_sd));
  }

  const mb = meanArr(bPreds);
  const sb = stdPop(bPreds);
  const ms = meanArr(sPreds);
  const ss = stdPop(sPreds);
  const buySc = alpha * linB + (1 - alpha) * (mb - lcb * sb);
  const sellSc = alpha * linS + (1 - alpha) * (ms - lcb * ss);
  return [buySc, sellSc];
}

function safeCorrTail(xs, ys) {
  const n = xs.length;
  if (n < 4) return 0;
  let sx = 0;
  let sy = 0;
  for (let k = 0; k < n; k += 1) {
    sx += xs[k];
    sy += ys[k];
  }
  const mx = sx / n;
  const my = sy / n;
  let vx = 0;
  let vy = 0;
  let cov = 0;
  for (let k = 0; k < n; k += 1) {
    const dx = xs[k] - mx;
    const dy = ys[k] - my;
    vx += dx * dx;
    vy += dy * dy;
    cov += dx * dy;
  }
  if (vx <= 1e-12 || vy <= 1e-12) return 0;
  return clipVal(cov / Math.sqrt(vx * vy), -1, 1);
}

function tsRankScaledTail(arr) {
  const n = arr.length;
  if (n < 3) return 0;
  const cur = arr[n - 1];
  let less = 0;
  let eq = 0;
  for (let k = 0; k < n; k += 1) {
    if (arr[k] < cur) less += 1;
    else if (arr[k] === cur) eq += 1;
  }
  const rk = (less + 0.5 * Math.max(eq - 1, 0)) / Math.max(n - 1, 1);
  return clipVal(2 * rk - 1, -1, 1);
}

function limitPctAshare(sym) {
  if (!sym.endsWith(".SS") && !sym.endsWith(".SZ")) return null;
  if (sym.startsWith("000001")) return null;
  const code = sym.split(".")[0];
  if (code.startsWith("300") || code.startsWith("301") || code.startsWith("688") || code.startsWith("689")) {
    return 0.195;
  }
  return 0.095;
}

const ADAPTIVE_EXIT_POLICY = {
  version: "adaptive-regime-v3",
  init_stop_atr_mult: 2.8,
  init_stop_min_pct: 6.0,
  init_stop_max_pct: 14.0,
  be_trigger_atr_mult: 2.2,
  be_trigger_max_pct: 11.0,
  be_lock_pct: 0.8,
  trail_trigger_atr_mult: 3.2,
  trail_trigger_max_pct: 15.5,
  trail_atr_mult: 3.2,
  trail_min_pct: 8.5,
  trail_max_pct: 17.0,
  stagnation_days: 15,
  bear_init_stop_atr_mult: 2.4,
  bear_init_stop_min_pct: 5.5,
  bear_init_stop_max_pct: 11.0,
  bear_be_trigger_atr_mult: 1.5,
  bear_be_trigger_min_pct: 3.5,
  bear_be_trigger_max_pct: 7.0,
  bear_trail_trigger_atr_mult: 2.2,
  bear_trail_trigger_min_pct: 6.5,
  bear_trail_trigger_max_pct: 11.5,
  bear_trail_atr_mult: 2.2,
  bear_trail_min_pct: 6.0,
  bear_trail_max_pct: 12.0,
  bear_stagnation_days: 10,
  bear_require_sniper_buy: false,
  recede_runup_120d_min: 0.65,
  recede_drawdown_120d_min: 0.18,
  crash_quick_cut_z: 0.9,
  dividend_disable_stagnation: true,
  risk_budget_pct: 1.6,
  sector_cap_pct: 45.0,
  ...rotation.policy,
};

export const ROTATION_GROUP_LABELS = rotation.labels;
export const ROTATION_GROUPS = rotation.groups;

const ROLE_CN = {
  breakout: "放量先锋",
  leader: "龙头",
  mid: "中段",
  laggard: "弱势补涨",
};

function pyRound(val, ndigits = 0) {
  if (!Number.isFinite(val)) return val;
  const f = 10 ** ndigits;
  const scaled = val * f;
  const floor = Math.floor(scaled);
  const diff = scaled - floor;
  let r;
  if (Math.abs(diff - 0.5) < 1e-12) {
    r = floor % 2 === 0 ? floor : floor + 1;
  } else {
    r = Math.round(scaled);
  }
  return r / f;
}

export function computeSectorRotation(slug, rowsBySym, { cutoffIso, targetRows = null, alignDates = null, seriesOut = null } = {}) {
  const group = Object.prototype.hasOwnProperty.call(ROTATION_GROUPS, slug) ? ROTATION_GROUPS[slug] : "def_other";
  const groupLabel = ROTATION_GROUP_LABELS[group] || ROTATION_GROUP_LABELS.def_other;
  const pol = ADAPTIVE_EXIT_POLICY;

  if (seriesOut && Array.isArray(alignDates)) {
    seriesOut.rot_entry_block = new Array(alignDates.length).fill(0);
    seriesOut.rot_hold_weak = new Array(alignDates.length).fill(0);
  }

  const fallback = (note) => ({
    group,
    group_label: groupLabel,
    as_of: cutoffIso,
    rs_rank: null,
    rs_total: 0,
    n_stocks: 0,
    ret20_pct: null,
    ret60_pct: null,
    breadth20: null,
    breadth20_pct: null,
    is_sector_turn: false,
    stock_role: "mid",
    stock_role_cn: ROLE_CN.mid,
    entry_size_mult: 1.0,
    entry_blocked: false,
    hold_tighten: false,
    trim_fraction: 0.0,
    tighten_mult: 1.0,
    risk_status: "正常开仓",
    policy_version: String(pol.rot_policy_version),
    degraded: true,
    action_note_cn: note,
  });

  if (!pol.rot_enabled) return fallback("板块轮动已关闭");
  const techs = {};
  const dmaps = {};
  const dateSet = new Set();

  const candidateSlugs = Object.keys(ROTATION_GROUPS);
  if (!Object.prototype.hasOwnProperty.call(ROTATION_GROUPS, slug)) {
    candidateSlugs.push(slug);
  }

  for (const s of candidateSlugs) {
    let raw;
    if (s === slug && targetRows !== null) {
      raw = targetRows;
    } else {
      const cfgS = STOCK_REGISTRY[s];
      if (!cfgS) continue;
      raw = (rowsBySym && rowsBySym[cfgS.symbol]) || [];
    }
    const bars = (raw || []).filter((r) => r && r.date && String(r.date) <= cutoffIso && Number(r.close || 0) > 0);
    if (!bars.length) continue;

    const opens = bars.map((r) => Number(r.open || r.close));
    const closes = bars.map((r) => Number(r.close));
    const vols = bars.map((r) => Number(r.volume || 0));
    const datesS = bars.map((r) => String(r.date));
    const m = closes.length;
    const ma20 = new Array(m).fill(0);
    const ret20 = new Array(m).fill(null);
    const ret60 = new Array(m).fill(null);
    const volRatio = new Array(m).fill(1.0);

    for (let i = 0; i < m; i += 1) {
      const loM = Math.max(0, i - 19);
      let sWc = 0;
      let nWc = 0;
      for (let j = loM; j <= i; j += 1) {
        if (closes[j] > 0) {
          sWc += closes[j];
          nWc += 1;
        }
      }
      ma20[i] = nWc > 0 ? sWc / nWc : closes[i];
      if (i >= 20 && closes[i - 20] > 0 && closes[i] > 0) {
        ret20[i] = closes[i] / closes[i - 20] - 1.0;
      }
      if (i >= 60 && closes[i - 60] > 0 && closes[i] > 0) {
        ret60[i] = closes[i] / closes[i - 60] - 1.0;
      }
      if (i >= 20) {
        let sPv = 0;
        let nPv = 0;
        for (let j = i - 20; j < i; j += 1) {
          if (vols[j] > 0) {
            sPv += vols[j];
            nPv += 1;
          }
        }
        if (nPv > 0 && vols[i] > 0) {
          volRatio[i] = vols[i] / (sPv / nPv);
        }
      }
    }

    const dm = {};
    for (let i = 0; i < m; i += 1) {
      dm[datesS[i]] = i;
      dateSet.add(datesS[i]);
    }
    techs[s] = { opens, closes, ma20, ret20, ret60, volRatio };
    dmaps[s] = dm;
  }

  if (!dateSet.size || !Object.prototype.hasOwnProperty.call(techs, slug)) {
    return fallback("板块样本不足，按个股原生风控执行");
  }

  const calendar = Array.from(dateSet).sort();
  const groups = Object.keys(ROTATION_GROUP_LABELS);
  const groupSlugs = {};
  for (const g of groups) groupSlugs[g] = [];
  for (const s of Object.keys(techs)) {
    const g = Object.prototype.hasOwnProperty.call(ROTATION_GROUPS, s) ? ROTATION_GROUPS[s] : "def_other";
    if (!groupSlugs[g]) groupSlugs[g] = [];
    groupSlugs[g].push(s);
  }

  const ret20Hist = {};
  const lastTurnT = {};
  for (const g of groups) {
    ret20Hist[g] = [];
    lastTurnT[g] = -999;
  }
  const finalRaw = {};
  const alignIdxMap = Array.isArray(alignDates) ? new Map(alignDates.map((dd, idx) => [dd, idx])) : null;

  for (let tIdx = 0; tIdx < calendar.length; tIdx += 1) {
    const d = calendar[tIdx];
    const dayRawG = {};
    for (const g of groups) {
      const r20s = [];
      const r60s = [];
      let aboveMa = 0;
      let nMa = 0;
      const perStkR20 = [];
      for (const s of groupSlugs[g] || []) {
        const i = dmaps[s][d];
        if (i === undefined) continue;
        const c = techs[s].closes[i];
        const ma = techs[s].ma20[i];
        if (ma > 0) {
          nMa += 1;
          if (c > ma) aboveMa += 1;
        }
        const r20 = techs[s].ret20[i];
        const r60 = techs[s].ret60[i];
        if (r20 !== null) {
          r20s.push(r20);
          perStkR20.push([s, r20]);
        }
        if (r60 !== null) {
          r60s.push(r60);
        }
      }

      const sR20 = r20s.length ? r20s.reduce((a, b) => a + b, 0) / r20s.length : null;
      const sR60 = r60s.length ? r60s.reduce((a, b) => a + b, 0) / r60s.length : null;
      const breadth = nMa > 0 ? aboveMa / nMa : 0.5;

      const hist = ret20Hist[g];
      const prevR20 = hist.length ? hist[hist.length - 1] : null;
      let isTurn = false;
      if (sR20 !== null && prevR20 !== null && prevR20 < 0.0 && sR20 >= 0.0) {
        const recent = hist.slice(-10).filter((x) => x !== null);
        if (recent.length && Math.min(...recent) <= -0.03 && tIdx - lastTurnT[g] >= 20) {
          isTurn = true;
          lastTurnT[g] = tIdx;
        }
      }
      hist.push(sR20);

      dayRawG[g] = {
        ret20: sR20,
        ret60: sR60,
        breadth20: breadth,
        is_turn: isTurn,
        n_stocks: nMa,
        per_stk_r20: perStkR20,
      };
      if (tIdx === calendar.length - 1) {
        finalRaw[g] = dayRawG[g];
      }
    }
    if (seriesOut && alignIdxMap) {
      const ai = alignIdxMap.get(d);
      if (ai !== undefined) {
        const dRanked = groups
          .filter((gg) => dayRawG[gg] && dayRawG[gg].n_stocks > 0)
          .sort((a, b) => {
            const aNone = dayRawG[a].ret20 === null ? 1 : 0;
            const bNone = dayRawG[b].ret20 === null ? 1 : 0;
            if (aNone !== bNone) return aNone - bNone;
            const av = -(dayRawG[a].ret20 !== null ? dayRawG[a].ret20 : -999.0);
            const bv = -(dayRawG[b].ret20 !== null ? dayRawG[b].ret20 : -999.0);
            if (av !== bv) return av - bv;
            return a < b ? -1 : a > b ? 1 : 0;
          });
        const dTot = dRanked.length;
        const dIdx = dRanked.indexOf(group);
        if (dTot >= 2 && dIdx >= 0) {
          const dRank = dIdx + 1;
          const dGd = dayRawG[group];
          const dBr = Number(dGd.breadth20);
          const dR60 = dGd.ret60;
          const topKD = Number(pol.rot_top_k);
          if (
            dRank > topKD &&
            (dBr < Number(pol.rot_weak_breadth_entry) || (dR60 !== null && dR60 < Number(pol.rot_weak_ret60_entry)))
          ) {
            seriesOut.rot_entry_block[ai] = 1;
          }
          if (dRank > topKD && dBr < Number(pol.rot_hold_weak_breadth)) {
            seriesOut.rot_hold_weak[ai] = 1;
          }
        }
      }
    }
  }

  const ranked = groups
    .filter((g) => finalRaw[g] && finalRaw[g].n_stocks > 0)
    .sort((a, b) => {
      const aNone = finalRaw[a].ret20 === null ? 1 : 0;
      const bNone = finalRaw[b].ret20 === null ? 1 : 0;
      if (aNone !== bNone) return aNone - bNone;
      const av = -(finalRaw[a].ret20 !== null ? finalRaw[a].ret20 : -999.0);
      const bv = -(finalRaw[b].ret20 !== null ? finalRaw[b].ret20 : -999.0);
      if (av !== bv) return av - bv;
      return a < b ? -1 : a > b ? 1 : 0;
    });
  const rsTotal = ranked.length;
  const rankIdx = ranked.indexOf(group);
  if (rankIdx < 0) {
    return fallback("板块样本不足，按个股原生风控执行");
  }
  const rsRank = rankIdx + 1;
  const gd = finalRaw[group];
  const lastD = calendar[calendar.length - 1];
  const ti = dmaps[slug][lastD];
  if (ti === undefined) {
    return fallback("目标股最新日缺数据，按个股原生风控执行");
  }

  const oLast = techs[slug].opens[ti];
  const cLast = techs[slug].closes[ti];
  const maLast = techs[slug].ma20[ti];
  const vrLast = techs[slug].volRatio[ti];
  const r20Last = techs[slug].ret20[ti];
  const isBreakout = cLast > oLast && vrLast >= 1.3 && maLast > 0 && cLast > maLast;

  const perStkR20 = gd.per_stk_r20;
  let isLeader = false;
  let isLaggard = false;
  if (perStkR20.length >= 2) {
    const sortedP = perStkR20.slice().sort((a, b) => {
      if (b[1] !== a[1]) return b[1] - a[1];
      return a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0;
    });
    isLeader = sortedP[0][0] === slug;
    isLaggard = sortedP[sortedP.length - 1][0] === slug;
  } else if (perStkR20.length === 1 && r20Last !== null && r20Last > 0) {
    isLeader = true;
  }

  let stockRole = "mid";
  if (isBreakout) stockRole = "breakout";
  else if (isLeader) stockRole = "leader";
  else if (isLaggard) stockRole = "laggard";

  const sR20 = gd.ret20;
  const sR60 = gd.ret60;
  const breadth = Number(gd.breadth20);
  const isTurn = Boolean(gd.is_turn);

  const topK = Number(pol.rot_top_k);
  const weakEntry =
    rsTotal >= 2 &&
    rsRank > topK &&
    (breadth < Number(pol.rot_weak_breadth_entry) || (sR60 !== null && sR60 < Number(pol.rot_weak_ret60_entry)));
  const holdWeak = rsTotal >= 2 && rsRank > topK && breadth < Number(pol.rot_hold_weak_breadth);
  const trimFrac = holdWeak ? Number(pol.rot_trim_fraction) : 0.0;
  const tightenMult = holdWeak ? Number(pol.rot_tighten_mult) : 1.0;

  let riskStatus;
  let actionNote;
  if (weakEntry) {
    riskStatus = "弱板块半仓";
    if (holdWeak) {
      actionNote = `${groupLabel} RS ${rsRank}/${rsTotal} 偏弱（宽度 ${pyRound(breadth * 100, 1).toFixed(1)}%）：照常保留买卖点，新开仓控半仓(50%)；满仓首次转弱时减半，持仓止损/吊灯距离收紧30%`;
    } else {
      actionNote = `${groupLabel} RS ${rsRank}/${rsTotal} 偏弱：照常保留买卖点，新开仓控半仓(50%)，持仓止损距离不变`;
    }
  } else if (holdWeak) {
    riskStatus = "新开半仓，持仓收紧止盈";
    actionNote = `${groupLabel} RS ${rsRank}/${rsTotal} 宽度 ${pyRound(breadth * 100, 1).toFixed(1)}% < 50%：新开半仓，满仓首次转弱时减半，持仓止损/吊灯距离收紧30%`;
  } else if (isTurn && (stockRole === "breakout" || stockRole === "leader")) {
    riskStatus = "正常开仓";
    actionNote = `${groupLabel} 触发由弱转强拐点且个股为${ROLE_CN[stockRole]}：正常仓位执行`;
  } else {
    riskStatus = "正常开仓";
    if (rsTotal < 2) {
      actionNote = `${groupLabel} 单板块样本模式（${ROLE_CN[stockRole]}），按个股原生风控执行`;
    } else {
      actionNote = `${groupLabel} RS ${rsRank}/${rsTotal} · 宽度 ${pyRound(breadth * 100, 1).toFixed(1)}% · ${ROLE_CN[stockRole]}：正常开仓`;
    }
  }

  return {
    group,
    group_label: groupLabel,
    as_of: lastD,
    rs_rank: rsRank,
    rs_total: rsTotal,
    n_stocks: Number(gd.n_stocks),
    ret20_pct: sR20 !== null ? pyRound(sR20 * 100, 2) : null,
    ret60_pct: sR60 !== null ? pyRound(sR60 * 100, 2) : null,
    breadth20: pyRound(breadth, 4),
    breadth20_pct: pyRound(breadth * 100, 1),
    is_sector_turn: isTurn,
    stock_role: stockRole,
    stock_role_cn: ROLE_CN[stockRole],
    entry_size_mult: weakEntry || holdWeak ? 0.5 : 1.0,
    entry_blocked: false,
    hold_tighten: Boolean(holdWeak),
    trim_fraction: trimFrac,
    tighten_mult: tightenMult,
    risk_status: riskStatus,
    policy_version: String(pol.rot_policy_version),
    degraded: rsTotal < 2,
    action_note_cn: actionNote,
  };
}

function computeStockRegimeCol(closes, isDividendStock = false) {
  const n = closes.length;
  const ma20C = new Array(n).fill(0);
  const ma60C = new Array(n).fill(0);
  const m60Slp = new Array(n).fill(0);
  const regCol = new Array(n).fill("range");
  for (let i = 0; i < n; i += 1) {
    const lo20 = i < 19 ? 0 : i - 19;
    let acc20 = 0;
    let cnt20 = 0;
    for (let j = lo20; j <= i; j += 1) {
      if (closes[j] > 0) {
        acc20 += closes[j];
        cnt20 += 1;
      }
    }
    ma20C[i] = cnt20 > 0 ? acc20 / cnt20 : closes[i];

    const lo60 = i < 59 ? 0 : i - 59;
    let acc60 = 0;
    let cnt60 = 0;
    for (let j = lo60; j <= i; j += 1) {
      if (closes[j] > 0) {
        acc60 += closes[j];
        cnt60 += 1;
      }
    }
    ma60C[i] = cnt60 > 0 ? acc60 / cnt60 : closes[i];
    if (i >= 10 && ma60C[i - 10] > 0) {
      m60Slp[i] = ma60C[i] / ma60C[i - 10] - 1;
    }

    const cR = closes[i];
    const m20R = ma20C[i];
    const m60R = ma60C[i];
    const slpR = m60Slp[i];
    let isRecede = false;
    if (
      !isDividendStock &&
      i >= 20 &&
      cR > 0 &&
      m60R > 0 &&
      cR < m60R &&
      m20R >= m60R &&
      cR < m20R &&
      slpR < -0.005 &&
      ma20C[i - 5] > 0 &&
      m20R / ma20C[i - 5] - 1 < 0
    ) {
      const lo120 = i < 119 ? 0 : i - 119;
      let hi120 = 0;
      let pIdx = lo120;
      for (let j = lo120; j <= i; j += 1) {
        if (closes[j] > hi120) {
          hi120 = closes[j];
          pIdx = j;
        }
      }
      let preLo = hi120;
      const loPre = pIdx < 90 ? 0 : pIdx - 90;
      for (let j = loPre; j <= pIdx; j += 1) {
        if (closes[j] > 0 && closes[j] < preLo) preLo = closes[j];
      }
      const run120 = preLo > 0 ? hi120 / preLo - 1 : 0;
      const dd120 = hi120 > 0 ? cR / hi120 - 1 : 0;
      if (run120 >= 0.65 && dd120 <= -0.18) isRecede = true;
    }

    if ((cR > 0 && m60R > 0 && cR < m60R && m20R < m60R && slpR < -0.005) || isRecede) {
      regCol[i] = "bear";
    } else if (isDividendStock) {
      regCol[i] = "dividend";
    } else if (cR >= m60R && (m20R >= m60R || slpR >= 0)) {
      regCol[i] = "bull";
    } else {
      regCol[i] = "range";
    }
  }
  return [regCol, ma20C, ma60C];
}

function computeAdaptiveExitSeries({
  targetSym,
  opens,
  highs,
  lows,
  closes,
  trRawArr,
  buyFlags,
  sellFlags,
  vol20AnnCol,
  crashRiskZCol,
  maxCap,
  riskVolTarget,
  crashDampZ,
  startIdx,
  atOpen,
  rnd,
  sniperBuyFlags = null,
  isDividendStock = false,
  rotEntryBlockCol = null,
  rotHoldWeakCol = null,
  trimFlagsOut = null,
  posFracOut = null,
}) {
  const n = closes.length;
  const exitFlags = new Array(n).fill(0);
  const exitReasons = new Array(n).fill(null);
  const dynWCol = new Array(n).fill(0);
  const portWCol = new Array(n).fill(0);

  const atr20C = new Array(n).fill(0.025);
  for (let i = 0; i < n; i += 1) {
    if (i >= 1) {
      const loA = i < 20 ? 1 : i - 19;
      let accA = 0;
      const cntA = i - loA + 1;
      for (let j = loA; j <= i; j += 1) accA += trRawArr[j];
      atr20C[i] = cntA > 0 ? accA / cntA : 0.025;
    }
  }
  const [regCol, ma20C] = computeStockRegimeCol(closes, isDividendStock);

  const isAshare = targetSym.endsWith(".SS") || targetSym.endsWith(".SZ");
  const limBase = limitPctAshare(targetSym);
  const limExec = limBase !== null ? (limBase > 0.15 ? 0.197 : 0.097) : null;

  const isLimUp = (idx) => {
    if (limExec === null || idx <= 0 || closes[idx - 1] <= 0) return false;
    const pc = closes[idx - 1];
    if (atOpen) {
      const oV = opens[idx] > 0 ? opens[idx] : pc;
      return oV >= pc * (1 + limExec);
    }
    const cV = closes[idx];
    const hV = highs[idx] > 0 ? highs[idx] : cV;
    const lV = lows[idx] > 0 ? lows[idx] : cV;
    return (
      cV >= pc * (1 + limExec) ||
      (Math.abs(hV - lV) <= 1e-6 * Math.max(cV, 1) && cV > pc * (1 + limBase * 0.95))
    );
  };

  const isLimDn = (idx) => {
    if (limExec === null || idx <= 0 || closes[idx - 1] <= 0) return false;
    const pc = closes[idx - 1];
    if (atOpen) {
      const oV = opens[idx] > 0 ? opens[idx] : pc;
      return oV <= pc * (1 - limExec);
    }
    const cV = closes[idx];
    const hV = highs[idx] > 0 ? highs[idx] : cV;
    const lV = lows[idx] > 0 ? lows[idx] : cV;
    return (
      cV <= pc * (1 - limExec) ||
      (Math.abs(hV - lV) <= 1e-6 * Math.max(cV, 1) && cV < pc * (1 - limBase * 0.95))
    );
  };

  let inPos = false;
  let entryI = -1;
  let entryPx = 0;
  let entryAtr = 0.025;
  let entryReg = "bull";
  let entryQc = false;
  let peakPx = 0;
  let pendingReason = null;
  let trimmed = false;
  let posFrac = 0.0;
  const rotTightenMult = Number(ADAPTIVE_EXIT_POLICY.rot_tighten_mult ?? 0.7);
  const rotTrimFrac = Number(ADAPTIVE_EXIT_POLICY.rot_trim_fraction ?? 0.5);
  if (Array.isArray(trimFlagsOut)) {
    trimFlagsOut.length = n;
    trimFlagsOut.fill(0);
  }
  if (Array.isArray(posFracOut)) {
    posFracOut.length = n;
    posFracOut.fill(0.0);
  }

  for (let i = startIdx; i < n; i += 1) {
    const cI = closes[i];
    if (cI <= 0) continue;
    const oI = opens[i] > 0 ? opens[i] : cI;
    const refPx = atOpen ? oI : cI;
    const fi = atOpen && i > 0 ? i - 1 : i;
    const curReg = !atOpen || i > 0 ? regCol[fi] : (isDividendStock ? "dividend" : "bull");
    const isHfB = buyFlags[i] === 1;
    const isB = isHfB;
    const isRotWeakEntry = Boolean(ADAPTIVE_EXIT_POLICY.rot_enabled && rotEntryBlockCol && rotEntryBlockCol[fi] === 1);
    const isRotWeak = Boolean(ADAPTIVE_EXIT_POLICY.rot_enabled && rotHoldWeakCol && rotHoldWeakCol[fi] === 1);
    const isS = !isHfB && sellFlags[i] === 1;
    const canSell = isAshare ? i > entryI : i > entryI || (i === entryI && atOpen);

    if (inPos && canSell) {
      if (atOpen && i > entryI && closes[i - 1] > peakPx) {
        peakPx = closes[i - 1];
      }
      const holdLen = i - entryI;
      const checkPx = atOpen ? (i > 0 && closes[i - 1] > 0 ? closes[i - 1] : oI) : cI;
      const checkMa20 = atOpen ? (i > 0 ? ma20C[i - 1] : oI) : ma20C[i];
      const curAtr = atOpen ? (i > 0 ? atr20C[i - 1] : 0.025) : atr20C[i];
      const effAtr = Math.max(entryAtr, curAtr, 0.008);

      let initD;
      let beTrig;
      let trTrig;
      let trD;
      let stagDays;
      if (entryReg === "dividend") {
        initD = Math.min(0.14, Math.max(0.065, 3.0 * entryAtr));
        beTrig = Math.min(0.12, 2.5 * entryAtr);
        trTrig = Math.min(0.16, 3.5 * entryAtr);
        trD = Math.min(0.17, Math.max(0.09, 3.4 * effAtr));
        stagDays = 0;
      } else if (entryReg === "bear") {
        initD = Math.min(0.11, Math.max(0.055, 2.4 * entryAtr));
        beTrig = Math.min(0.07, Math.max(0.035, 1.5 * entryAtr));
        trTrig = Math.min(0.115, Math.max(0.065, 2.2 * entryAtr));
        trD = Math.min(0.12, Math.max(0.06, 2.2 * effAtr));
        stagDays = 10;
      } else {
        initD = Math.min(0.14, Math.max(0.06, 2.8 * entryAtr));
        beTrig = Math.min(0.11, 2.2 * entryAtr);
        trTrig = Math.min(0.155, 3.2 * entryAtr);
        trD = Math.min(0.17, Math.max(0.085, 3.2 * effAtr));
        stagDays = 15;
      }

      if (isRotWeak) {
        initD *= rotTightenMult;
        trD *= rotTightenMult;
      }

      let stopPx = entryPx * (1 - initD);
      let stopTag = "stop_init_atr";

      const peakGain = entryPx > 0 ? peakPx / entryPx - 1 : 0;
      if (peakGain >= beTrig) {
        const bePx = entryPx * 1.008;
        if (bePx > stopPx) {
          stopPx = bePx;
          stopTag = "stop_breakeven_lock";
        }
      }
      if (peakGain >= trTrig) {
        const trPx = peakPx * (1 - trD);
        if (trPx > stopPx) {
          stopPx = trPx;
          stopTag = "stop_chandelier_trail";
        }
      }

      const qcReady = atOpen ? holdLen >= 2 : holdLen >= 1;
      if (entryQc && qcReady && checkPx < entryPx && entryPx > stopPx) {
        stopPx = entryPx;
        stopTag = "stop_crash_quick_cut";
      }

      let exitNow = false;
      let reason = "";
      if (pendingReason !== null) {
        if (!isLimDn(i)) {
          exitNow = true;
          reason = `${pendingReason}_deferred`;
        }
      } else if (checkPx <= stopPx) {
        if (isLimDn(i)) pendingReason = stopTag;
        else {
          exitNow = true;
          reason = stopTag;
        }
      } else if (stagDays > 0 && holdLen >= stagDays && checkPx <= entryPx && checkPx < checkMa20) {
        if (isLimDn(i)) pendingReason = "time_stagnation";
        else {
          exitNow = true;
          reason = "time_stagnation";
        }
      } else if (isS) {
        if (isLimDn(i)) pendingReason = "signal_sell";
        else {
          exitNow = true;
          reason = "signal_sell";
        }
      }

      if (exitNow) {
        exitFlags[i] = 1;
        exitReasons[i] = reason;
        inPos = false;
        entryQc = false;
        pendingReason = null;
        peakPx = 0;
        trimmed = false;
        posFrac = 0.0;
      } else {
        if (isRotWeak && !trimmed && !isLimDn(i)) {
          trimmed = true;
          posFrac = Math.max(0.0, 1.0 - rotTrimFrac);
          if (Array.isArray(trimFlagsOut)) trimFlagsOut[i] = 1;
        }
        if (!atOpen && cI > peakPx) {
          peakPx = cI;
        }
      }
    } else if (!inPos && isB) {
      if (!isLimUp(i)) {
        inPos = true;
        entryI = i;
        entryPx = refPx;
        entryAtr = atOpen ? (i > 0 ? atr20C[i - 1] : 0.025) : atr20C[i];
        entryReg = curReg;
        const czEntry = crashRiskZCol[i] !== null ? Number(crashRiskZCol[i]) : 0;
        entryQc = Boolean(!isDividendStock && czEntry >= 0.9);
        peakPx = atOpen ? oI : cI;
        pendingReason = null;
        if (isRotWeakEntry || isRotWeak) {
          trimmed = true;
          posFrac = Math.max(0.0, 1.0 - rotTrimFrac);
        } else {
          trimmed = false;
          posFrac = 1.0;
        }
      }
    }

    if (inPos) {
      const v20I =
        vol20AnnCol[i] !== null && Number(vol20AnnCol[i]) > 0 ? Number(vol20AnnCol[i]) : 0.25;
      const czI = crashRiskZCol[i] !== null ? Number(crashRiskZCol[i]) : null;
      let stopDW;
      if (entryReg === "dividend") stopDW = Math.min(0.14, Math.max(0.065, 3.0 * entryAtr));
      else if (entryReg === "bear") stopDW = Math.min(0.11, Math.max(0.055, 2.4 * entryAtr));
      else stopDW = Math.min(0.14, Math.max(0.06, 2.8 * entryAtr));
      const vtW = Math.min(1, Math.max(0.35, riskVolTarget / Math.max(v20I, 0.08)));
      const slotRbW = Math.min(1, 0.08 / stopDW);
      let wSlot = Math.min(vtW, slotRbW);
      if (entryReg === "bear") wSlot = Math.min(wSlot, 0.55);
      if (czI !== null && czI >= crashDampZ) wSlot = Math.min(wSlot, 0.25);
      dynWCol[i] = rnd(wSlot * posFrac, 3);

      let wPort = Math.min(maxCap, 0.016 / stopDW);
      if (entryReg === "bear") wPort *= 0.75;
      if (czI !== null && czI >= crashDampZ) wPort *= 0.65;
      portWCol[i] = rnd(wPort * posFrac, 4);
      if (Array.isArray(posFracOut)) posFracOut[i] = pyRound(posFrac, 2);
    }
  }

  return [exitFlags, exitReasons, dynWCol, portWCol];
}

function evalGlobalTailAlpha(tailBundle, x12, dateIso) {
  if (!tailBundle || !tailBundle.folds) return 0;
  const folds = tailBundle.folds;
  const liveAfter = String(tailBundle.live_after || "2026-12-21");
  const yr = dateIso.slice(0, 4);
  let fobj;
  if (dateIso > liveAfter && folds.live) fobj = folds.live;
  else if (folds[yr]) fobj = folds[yr];
  else if (yr < "2022" && folds["2022"]) fobj = folds["2022"];
  else fobj = folds["2026"] || folds.live || Object.values(folds)[0];
  if (!fobj) return 0;

  const mu = fobj.scaler_mean;
  const sd = fobj.scaler_std;
  const d = mu.length;
  const xc = new Array(d);
  for (let k = 0; k < d; k += 1) xc[k] = clipVal((x12[k] - mu[k]) / sd[k], -4, 4);
  const nets = fobj.nets || [];
  if (!nets.length) return 0;
  let accTotal = 0;
  for (let ni = 0; ni < nets.length; ni += 1) {
    const nt = nets[ni];
    const { W1, b1, W2, b2, W3, b3 } = nt;
    const h1Len = b1.length;
    const h1 = new Array(h1Len);
    for (let j = 0; j < h1Len; j += 1) {
      let acc = b1[j];
      for (let k = 0; k < d; k += 1) acc += xc[k] * W1[k][j];
      h1[j] = acc / (1 + Math.exp(-clipVal(acc, -20, 20)));
    }
    const h2Len = b2.length;
    const h2 = new Array(h2Len);
    for (let j = 0; j < h2Len; j += 1) {
      let acc = b2[j];
      for (let k = 0; k < h1Len; k += 1) acc += h1[k] * W2[k][j];
      h2[j] = acc / (1 + Math.exp(-clipVal(acc, -20, 20)));
    }
    let o0 = b3[0];
    let o1 = b3[1];
    let o2 = b3[2];
    for (let k = 0; k < h2Len; k += 1) {
      const hk = h2[k];
      const row = W3[k];
      o0 += hk * row[0];
      o1 += hk * row[1];
      o2 += hk * row[2];
    }
    const wp = 1 / (1 + Math.exp(-clipVal(o2, -12, 12)));
    accTotal += 0.4 * o0 + 0.5 * o1 + 0.03 * (wp - 0.5);
  }
  const raw = accTotal / nets.length;
  return clipVal((raw - Number(fobj.score_mu)) / Math.max(Number(fobj.score_sd), 1e-6), -4, 4);
}

function evalGlobalCrashRisk(crashBundle, x38, dateIso) {
  const mobj = crashBundle && crashBundle.stock_crash_model ? crashBundle.stock_crash_model : null;
  if (!mobj || !mobj.folds) return 0;
  const folds = mobj.folds;
  const yr = String(dateIso || "").slice(0, 4);
  let fobj;
  if (dateIso > "2026-12-21" && folds.live) fobj = folds.live;
  else if (folds[yr]) fobj = folds[yr];
  else if (yr < "2022" && folds["2022"]) fobj = folds["2022"];
  else fobj = folds["2026"] || folds.live || Object.values(folds)[0];

  const idxs = mobj.feature_indices;
  const mu = fobj.scaler_mean;
  const sd = fobj.scaler_std;
  const d = idxs.length;
  const xs = new Array(d);
  for (let k = 0; k < d; k += 1) xs[k] = (x38[idxs[k]] - mu[k]) / sd[k];

  const lw = fobj.lin_w;
  let linRaw = Number(fobj.lin_b);
  for (let k = 0; k < d; k += 1) linRaw += xs[k] * lw[k];
  const lz = (linRaw - Number(fobj.lin_mu)) / Number(fobj.lin_sd);

  const nets = fobj.nets || [];
  if (!nets.length) return lz;
  const ps = [];
  for (const nt of nets) {
    const { W1, b1, W2, b2, W3, b3 } = nt;
    const h1Len = b1.length;
    const h1 = new Array(h1Len);
    for (let j = 0; j < h1Len; j += 1) {
      let acc = b1[j];
      const row = W1[j];
      for (let k = 0; k < d; k += 1) acc += xs[k] * row[k];
      h1[j] = acc / (1 + Math.exp(-clipVal(acc, -20, 20)));
    }
    const h2Len = b2.length;
    const h2 = new Array(h2Len);
    for (let j = 0; j < h2Len; j += 1) {
      let acc = b2[j];
      const row = W2[j];
      for (let k = 0; k < h1Len; k += 1) acc += h1[k] * row[k];
      h2[j] = acc / (1 + Math.exp(-clipVal(acc, -20, 20)));
    }
    let accO = b3[0];
    const rowO = W3[0];
    for (let k = 0; k < h2Len; k += 1) accO += h2[k] * rowO[k];
    const p = 1 / (1 + Math.exp(-clipVal(accO, -15, 15)));
    ps.push((p - Number(nt.p_mu)) / Number(nt.p_sd));
  }
  return 0.45 * lz + 0.55 * meanArr(ps);
}

export function requiredSymbolsForStock(slug) {
  const cfg = STOCK_REGISTRY[slug];
  const extraPeers = (SECTOR_AND_PEER_SPECS[slug]?.peers || []).map((p) => p.symbol);
  const rotSyms = Object.keys(ROTATION_GROUPS)
    .filter((k) => Boolean(STOCK_REGISTRY[k]))
    .map((k) => STOCK_REGISTRY[k].symbol);
  const seen = new Set([
    ...cfg.local_symbols,
    ...cfg.macro_symbols,
    ...NATIONAL_TEAM_ETFS,
    ...US_CORE_MACRO_SYMBOLS,
    ...SECTOR_ARCHETYPE_EXTRA_SYMBOLS,
    ...extraPeers,
    ...rotSyms,
  ]);
  return [...seen];
}

/**
 * Only the symbols this individual stock owns for external API refresh (12–21 symbols),
 * strictly matching Python `stock_fetch_symbols(slug)`.
 * Never bundles unrelated rotation stocks from the other 24 desks (prevents hitting the
 * Cloudflare Workers Free 50-subrequest cap when refreshing a single stock).
 */
export function fetchSymbolsForStock(slug) {
  const cfg = STOCK_REGISTRY[slug];
  if (!cfg) return [];
  const extraPeers = (SECTOR_AND_PEER_SPECS[slug]?.peers || []).map((p) => p.symbol);
  return [...new Set([...cfg.local_symbols, ...cfg.macro_symbols, ...extraPeers])];
}

export function allRequiredStockSymbols() {
  const seen = new Set();
  for (const slug of Object.keys(STOCK_REGISTRY)) {
    for (const sym of requiredSymbolsForStock(slug)) seen.add(sym);
  }
  return [...seen];
}

function defaultRnd(value, digits) {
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

const _ORD_CACHE = new Map();
/** Exact match to Python `date.fromisoformat(iso).toordinal()` */
export function isoToOrdinal(iso) {
  const key = String(iso).slice(0, 10);
  let v = _ORD_CACHE.get(key);
  if (v !== undefined) return v;
  const y = Number(key.slice(0, 4));
  const m = Number(key.slice(5, 7));
  const d = Number(key.slice(8, 10));
  v = Math.floor(Date.UTC(y, m - 1, d) / 86400000) + 719163;
  _ORD_CACHE.set(key, v);
  return v;
}

function localTodayIso(tz) {
  const parts = new Intl.DateTimeFormat("en-CA", {
    timeZone: tz,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
  }).formatToParts(new Date());
  const get = (t) => parts.find((p) => p.type === t)?.value || "01";
  return `${get("year")}-${get("month")}-${get("day")}`;
}

function lowerBound(arr, target) {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function upperBound(arr, target) {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] <= target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function insortNum(sortedArr, val) {
  let lo = 0;
  let hi = sortedArr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sortedArr[mid] <= val) lo = mid + 1;
    else hi = mid;
  }
  sortedArr.splice(lo, 0, val);
}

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

function removeSortedNum(sortedArr, val) {
  let lo = 0;
  let hi = sortedArr.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (sortedArr[mid] < val) lo = mid + 1;
    else if (sortedArr[mid] > val) hi = mid - 1;
    else {
      sortedArr.splice(mid, 1);
      return;
    }
  }
}

function meanArr(vals) {
  const m = vals.length;
  if (!m) return NaN;
  let s = 0;
  for (let i = 0; i < m; i += 1) s += vals[i];
  return s / m;
}

function stdPop(vals) {
  const m = vals.length;
  if (!m) return 0;
  let s1 = 0;
  for (let i = 0; i < m; i += 1) s1 += vals[i];
  const mu = s1 / m;
  let s2 = 0;
  for (let i = 0; i < m; i += 1) {
    const d = vals[i] - mu;
    s2 += d * d;
  }
  return Math.sqrt(s2 / m);
}

function stdPopRange(arr, start, end) {
  const m = end - start;
  if (m <= 0) return 0;
  let s1 = 0;
  for (let i = start; i < end; i += 1) s1 += arr[i];
  const mu = s1 / m;
  let s2 = 0;
  for (let i = start; i < end; i += 1) {
    const d = arr[i] - mu;
    s2 += d * d;
  }
  return Math.sqrt(s2 / m);
}

function quantileSorted(sortedVals, q) {
  const m = sortedVals.length;
  if (m === 0) return NaN;
  if (q <= 0) return sortedVals[0];
  if (q >= 1) return sortedVals[m - 1];
  const pos = (m - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sortedVals[lo];
  const frac = pos - lo;
  return sortedVals[lo] * (1 - frac) + sortedVals[hi] * frac;
}

function medianArr(vals) {
  if (!vals.length) return NaN;
  const s = vals.slice().sort((a, b) => a - b);
  return quantileSorted(s, 0.5);
}

function expandingZList(arr, minPeriods = 40) {
  const n = arr.length;
  const out = new Array(n).fill(NaN);
  let cnt = 0;
  let s1 = 0;
  let s2 = 0;
  for (let i = 0; i < n; i += 1) {
    const v = arr[i];
    if (!Number.isFinite(v)) continue;
    cnt += 1;
    s1 += v;
    s2 += v * v;
    if (cnt >= minPeriods) {
      const mu = s1 / cnt;
      const vr = Math.max(0, s2 / cnt - mu * mu);
      const sd = Math.sqrt(vr);
      out[i] = sd < 1e-9 ? 0 : Math.max(-3.5, Math.min(3.5, (v - mu) / sd));
    }
  }
  return out;
}

function rollZList(arr, windowSize, minPeriods) {
  const n = arr.length;
  const out = new Array(n).fill(NaN);
  let cnt = 0;
  let s1 = 0;
  let s2 = 0;
  for (let i = 0; i < n; i += 1) {
    const v = arr[i];
    if (Number.isFinite(v)) {
      cnt += 1;
      s1 += v;
      s2 += v * v;
    }
    const oldIdx = i - windowSize;
    if (oldIdx >= 0) {
      const ov = arr[oldIdx];
      if (Number.isFinite(ov)) {
        cnt -= 1;
        s1 -= ov;
        s2 -= ov * ov;
      }
    }
    if (!Number.isFinite(v) || cnt < minPeriods) continue;
    const mu = s1 / cnt;
    const vr = Math.max(0, s2 / cnt - mu * mu);
    const sd = Math.sqrt(vr);
    out[i] = sd < 1e-9 ? 0 : Math.max(-3.2, Math.min(3.2, (v - mu) / sd));
  }
  return out;
}

function logRetList(arr, k) {
  const n = arr.length;
  const out = new Array(n).fill(NaN);
  for (let i = k; i < n; i += 1) {
    const a = arr[i];
    const b = arr[i - k];
    if (Number.isFinite(a) && Number.isFinite(b) && a > 0 && b > 0) {
      out[i] = Math.log(a / b);
    }
  }
  return out;
}

function diffKList(arr, k) {
  const n = arr.length;
  const out = new Array(n).fill(NaN);
  for (let i = k; i < n; i += 1) {
    if (Number.isFinite(arr[i]) && Number.isFinite(arr[i - k])) {
      out[i] = arr[i] - arr[i - k];
    }
  }
  return out;
}

function calcRsiWilder(closes, period) {
  const n = closes.length;
  const out = new Array(n).fill(NaN);
  let avgG = NaN;
  let avgL = NaN;
  const gBuf = [];
  const lBuf = [];
  for (let i = 1; i < n; i += 1) {
    const c0 = closes[i - 1];
    const c1 = closes[i];
    if (!(Number.isFinite(c0) && Number.isFinite(c1))) continue;
    const d = c1 - c0;
    const g = d > 0 ? d : 0;
    const l = d < 0 ? -d : 0;
    if (!Number.isFinite(avgG)) {
      gBuf.push(g);
      lBuf.push(l);
      if (gBuf.length === period) {
        avgG = gBuf.reduce((a, b) => a + b, 0) / period;
        avgL = lBuf.reduce((a, b) => a + b, 0) / period;
        out[i] = avgL < 1e-12 ? 100 : 100 - 100 / (1 + avgG / avgL);
      }
    } else {
      avgG = (avgG * (period - 1) + g) / period;
      avgL = (avgL * (period - 1) + l) / period;
      out[i] = avgL < 1e-12 ? 100 : 100 - 100 / (1 + avgG / avgL);
    }
  }
  return out;
}

function normSsecVol(vol) {
  if (vol === null || vol === undefined) return null;
  const v = Number(vol);
  if (!Number.isFinite(v) || v <= 0) return null;
  return v > 50_000_000 ? v / 10000 : v;
}

function seriesSnapshotAtCutoff(rows, cutoffIso, targetRetMap, rnd, isTarget = false) {
  const sRows = (rows || []).filter((r) => r.date <= cutoffIso && Number(r.close) > 0);
  if (!sRows.length) return [null, []];
  const m = sRows.length;
  const cArr = sRows.map((r) => Number(r.close));
  const vArr = sRows.map((r) => (Number(r.volume) > 0 ? Math.log(Number(r.volume)) : NaN));
  const cLast = cArr[m - 1];
  const dLast = sRows[m - 1].date;
  const r1 = m >= 2 ? rnd((cLast / cArr[m - 2] - 1) * 100, 2) : null;
  const r5 = m >= 6 ? rnd((cLast / cArr[m - 6] - 1) * 100, 2) : null;
  const r20 = m >= 21 ? rnd((cLast / cArr[m - 21] - 1) * 100, 2) : null;
  const r60 = m >= 61 ? rnd((cLast / cArr[m - 61] - 1) * 100, 2) : null;
  const rsiArr = calcRsiWilder(cArr, m < 40 ? 7 : 14);
  const rsiVal = Number.isFinite(rsiArr[m - 1]) ? rnd(rsiArr[m - 1], 1) : null;
  const vzArr = rollZList(vArr, m >= 25 ? 20 : 12, m >= 25 ? 8 : 5);
  const vzVal = Number.isFinite(vzArr[m - 1]) ? rnd(vzArr[m - 1], 2) : null;

  let corr60 = isTarget ? 1.0 : null;
  if (!isTarget && m >= 10 && targetRetMap && targetRetMap.size) {
    let xs = [];
    let ys = [];
    const startK = Math.max(1, m - 75);
    for (let k = startK; k < m; k += 1) {
      const dk = sRows[k].date;
      const tr = targetRetMap.get(dk);
      if (tr !== undefined && cArr[k - 1] > 0) {
        xs.push(tr);
        ys.push(Math.log(cArr[k] / cArr[k - 1]));
      }
    }
    if (xs.length > 60) {
      xs = xs.slice(xs.length - 60);
      ys = ys.slice(ys.length - 60);
    }
    if (xs.length >= 12) {
      const sx = stdPop(xs);
      const sy = stdPop(ys);
      if (sx > 1e-9 && sy > 1e-9) {
        const mx = meanArr(xs);
        const my = meanArr(ys);
        let covSum = 0;
        for (let idx = 0; idx < xs.length; idx += 1) {
          covSum += (xs[idx] - mx) * (ys[idx] - my);
        }
        const cov = covSum / xs.length;
        corr60 = rnd(Math.max(-1, Math.min(1, cov / (sx * sy))), 2);
      }
    }
  }

  return [
    {
      date: dLast,
      close: rnd(cLast, 2),
      ret_1d_pct: r1,
      ret_5d_pct: r5,
      ret_20d_pct: r20,
      ret_60d_pct: r60,
      rsi14: rsiVal,
      vol_z20: vzVal,
      corr_60d: corr60,
    },
    sRows,
  ];
}

function seriesUp15OnDate(sRows, sDates, sigDate) {
  if (!sRows.length) return null;
  const idx = lowerBound(sDates, sigDate);
  if (idx >= sRows.length) return null;
  const dOrd = isoToOrdinal(sigDate);
  if (Number(sRows[idx].ord) - dOrd > 5) return null;
  if (idx + HORIZON - 1 >= sRows.length) return null;
  const b0 = Number(sRows[idx].open) > 0 ? Number(sRows[idx].open) : Number(sRows[idx].close);
  if (b0 <= 0) return null;
  let maxC = Number(sRows[idx].close);
  for (let off = 1; off < HORIZON; off += 1) {
    const c = Number(sRows[idx + off].close);
    if (c > maxC) maxC = c;
  }
  return maxC > b0;
}

function fmtSignedPctJs(v) {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  const r = defaultRnd(v, 2);
  return `${v < 0 ? "-" : "+"}${Math.abs(r).toFixed(2)}%`;
}

function computeSectorAndPeerAnalysis({
  slug,
  cfg,
  rowsBySym,
  closedRows,
  dates,
  warmup,
  holdoutFrom,
  hfBuyFlags,
  hit15Col,
  rnd,
}) {
  const spec = SECTOR_AND_PEER_SPECS[slug] || {};
  const cutoffIso = closedRows[closedRows.length - 1].date;
  const tgtRetMap = new Map();
  for (let k = 1; k < closedRows.length; k += 1) {
    const c0 = Number(closedRows[k - 1].close);
    const c1 = Number(closedRows[k].close);
    if (c0 > 0 && c1 > 0) {
      tgtRetMap.set(closedRows[k].date, Math.log(c1 / c0));
    }
  }

  const [tgtSnap] = seriesSnapshotAtCutoff(closedRows, cutoffIso, tgtRetMap, rnd, true);
  const [secSnap, secRows] = seriesSnapshotAtCutoff(rowsBySym[cfg.bench_symbol] || [], cutoffIso, tgtRetMap, rnd, false);
  const [brdSnap] = seriesSnapshotAtCutoff(rowsBySym[cfg.broad_symbol] || [], cutoffIso, tgtRetMap, rnd, false);
  const [glbSnap] = seriesSnapshotAtCutoff(rowsBySym[cfg.us_lead_symbol] || [], cutoffIso, tgtRetMap, rnd, false);

  const tgtR5 = tgtSnap.ret_5d_pct;
  const tgtR20 = tgtSnap.ret_20d_pct;
  const secR5 = secSnap ? secSnap.ret_5d_pct : null;
  const secR20 = secSnap ? secSnap.ret_20d_pct : null;
  const brdR20 = brdSnap ? brdSnap.ret_20d_pct : null;

  const alphaSec5 = tgtR5 !== null && secR5 !== null ? rnd(tgtR5 - secR5, 2) : null;
  const alphaSec20 = tgtR20 !== null && secR20 !== null ? rnd(tgtR20 - secR20, 2) : null;
  const alphaBrd20 = tgtR20 !== null && brdR20 !== null ? rnd(tgtR20 - brdR20, 2) : null;
  const secVsBrd20 = secR20 !== null && brdR20 !== null ? rnd(secR20 - brdR20, 2) : null;

  let sectorRegime = "样本预热中";
  let regimeTone = "neutral";
  if (secR20 !== null && secR5 !== null) {
    if (secR20 >= 3.0 && secR5 >= 0.0) {
      sectorRegime = "板块主升景气";
      regimeTone = "bull";
    } else if (secR20 >= 0.0 && secR5 < 0.0) {
      sectorRegime = "上升趋势回踩";
      regimeTone = "neutral";
    } else if (secR20 < 0.0 && secR5 >= 0.5) {
      sectorRegime = "超跌企稳修复";
      regimeTone = "bull";
    } else if (secR20 <= -4.0) {
      sectorRegime = "板块缩量承压";
      regimeTone = "bear";
    } else {
      sectorRegime = "区间震荡轮动";
      regimeTone = "neutral";
    }
  }

  let relPos = "板块联动跟踪";
  if (alphaSec20 !== null && alphaSec5 !== null) {
    if (alphaSec20 >= 3.0 && alphaSec5 >= 0.0) relPos = "板块领涨龙头";
    else if (alphaSec20 >= 2.0 && alphaSec5 < -1.0) relPos = "强势股短线回档";
    else if (alphaSec20 <= -3.0 && alphaSec5 >= 0.8) relPos = "低位滞涨补涨";
    else if (alphaSec20 <= -3.0) relPos = "弱于板块待企稳";
    else relPos = "与板块同步联动";
  }

  const oosBuyIdxs = [];
  for (let i = warmup; i < dates.length; i += 1) {
    if (dates[i] >= holdoutFrom && hfBuyFlags[i] === 1 && hit15Col[i] !== null) {
      oosBuyIdxs.push(i);
    }
  }

  const secDates = secRows.map((r) => r.date);
  let comoveEval = 0;
  let secUpCnt = 0;
  let hitWhenSecUp = 0;
  let secDnCnt = 0;
  let hitWhenSecDn = 0;
  for (const i of oosBuyIdxs) {
    const su = seriesUp15OnDate(secRows, secDates, dates[i]);
    if (su === null) continue;
    comoveEval += 1;
    const sh = hit15Col[i] === 1 ? 1 : 0;
    if (su) {
      secUpCnt += 1;
      hitWhenSecUp += sh;
    } else {
      secDnCnt += 1;
      hitWhenSecDn += sh;
    }
  }

  const benchmarks = [
    { role: "本股", symbol: cfg.symbol, name: cfg.short_name, ...tgtSnap },
  ];
  if (secSnap) benchmarks.push({ role: "板块ETF", symbol: cfg.bench_symbol, name: cfg.bench_name, ...secSnap });
  if (brdSnap) benchmarks.push({ role: "宽基指数", symbol: cfg.broad_symbol, name: cfg.broad_name, ...brdSnap });
  if (glbSnap) benchmarks.push({ role: "海外映射", symbol: cfg.us_lead_symbol, name: cfg.us_lead_label, ...glbSnap });

  const corrSecTxt = secSnap && secSnap.corr_60d !== null ? `，60日板块相关系数 ${secSnap.corr_60d.toFixed(2)}` : "";
  const secTakeaway = `${cfg.bench_name} 当前处于「${sectorRegime}」，${cfg.short_name} 属「${relPos}」（近 5 日较板块超额 ${fmtSignedPctJs(alphaSec5)}，近 20 日超额 ${fmtSignedPctJs(alphaSec20)}${corrSecTxt}）。`;

  const sectorAnalysis = {
    as_of: cutoffIso,
    sector_name: spec.sector_name || cfg.bench_name,
    sub_industry: spec.sub_industry || "",
    chain_position: spec.chain_position || "",
    core_drivers: [...(spec.core_drivers || [])],
    bench_symbol: cfg.bench_symbol,
    bench_name: cfg.bench_name,
    broad_symbol: cfg.broad_symbol,
    broad_name: cfg.broad_name,
    global_symbol: cfg.us_lead_symbol,
    global_name: cfg.us_lead_label,
    sector_regime: sectorRegime,
    regime_tone: regimeTone,
    relative_position: relPos,
    alpha_vs_sector_5d_pct: alphaSec5,
    alpha_vs_sector_20d_pct: alphaSec20,
    alpha_vs_broad_20d_pct: alphaBrd20,
    sector_vs_broad_20d_pct: secVsBrd20,
    corr_with_sector_60d: secSnap ? secSnap.corr_60d : null,
    signal_comove: {
      buy_signals_evaluated: comoveEval,
      sector_up_1_5_rate: comoveEval ? rnd(secUpCnt / comoveEval, 4) : null,
      stock_hit_1_5_when_sector_up: secUpCnt ? rnd(hitWhenSecUp / secUpCnt, 4) : null,
      stock_hit_1_5_when_sector_down: secDnCnt ? rnd(hitWhenSecDn / secDnCnt, 4) : null,
    },
    benchmarks,
    takeaway: secTakeaway,
  };

  const peerItems = [];
  for (const pMeta of spec.peers || []) {
    const psym = pMeta.symbol;
    const [psnap, prows] = seriesSnapshotAtCutoff(rowsBySym[psym] || [], cutoffIso, tgtRetMap, rnd, false);
    if (!psnap) continue;
    const pr5 = psnap.ret_5d_pct;
    const pr20 = psnap.ret_20d_pct;
    const sp5 = pr5 !== null && tgtR5 !== null ? rnd(pr5 - tgtR5, 2) : null;
    const sp20 = pr20 !== null && tgtR20 !== null ? rnd(pr20 - tgtR20, 2) : null;
    const pdates = prows.map((r) => r.date);
    let pEval = 0;
    let pCoUp = 0;
    for (const i of oosBuyIdxs) {
      const pu = seriesUp15OnDate(prows, pdates, dates[i]);
      if (pu !== null) {
        pEval += 1;
        if (pu && hit15Col[i] === 1) pCoUp += 1;
      }
    }
    let pStatus = "同频同步震荡";
    if (sp5 !== null && sp5 >= 1.5) pStatus = "同业先行领涨";
    else if (sp5 !== null && sp5 <= -1.5) pStatus = "相对本股滞后";
    peerItems.push({
      symbol: psym,
      name: pMeta.name,
      relation: pMeta.relation,
      sub_tag: pMeta.sub_tag,
      path: pMeta.path ?? null,
      ...psnap,
      spread_5d_pct: sp5,
      spread_20d_pct: sp20,
      signal_co_hit_1_5_rate: pEval ? rnd(pCoUp / pEval, 4) : null,
      status: pStatus,
    });
  }

  const pR1s = peerItems.map((p) => p.ret_1d_pct).filter((x) => x !== null);
  const pR5s = peerItems.map((p) => p.ret_5d_pct).filter((x) => x !== null);
  const pR20s = peerItems.map((p) => p.ret_20d_pct).filter((x) => x !== null);
  const pCorrs = peerItems.map((p) => p.corr_60d).filter((x) => x !== null);

  const pAvg1 = pR1s.length ? rnd(meanArr(pR1s), 2) : null;
  const pAvg5 = pR5s.length ? rnd(meanArr(pR5s), 2) : null;
  const pAvg20 = pR20s.length ? rnd(meanArr(pR20s), 2) : null;
  const pAvgCorr = pCorrs.length ? rnd(meanArr(pCorrs), 2) : null;
  const leadLag5 = pAvg5 !== null && tgtR5 !== null ? rnd(pAvg5 - tgtR5, 2) : null;

  let rank5Txt = null;
  if (tgtR5 !== null && pR5s.length) {
    const higher5 = pR5s.filter((x) => x > tgtR5).length;
    rank5Txt = `${higher5 + 1}/${pR5s.length + 1}`;
  }
  let rank20Txt = null;
  if (tgtR20 !== null && pR20s.length) {
    const higher20 = pR20s.filter((x) => x > tgtR20).length;
    rank20Txt = `${higher20 + 1}/${pR20s.length + 1}`;
  }

  let peerNote;
  if (leadLag5 !== null) {
    if (leadLag5 >= 1.5) {
      peerNote = `相邻同业近 5 日均值 (${fmtSignedPctJs(pAvg5)}) 领先 ${cfg.short_name} ${fmtSignedPctJs(leadLag5)}，存在板块补涨收敛支撑。`;
    } else if (leadLag5 <= -1.5) {
      peerNote = `${cfg.short_name} 近 5 日跑赢相邻同业均值 ${rnd(-leadLag5, 2).toFixed(2)}%（板块强度排名 ${rank5Txt || "前列"}），短线不宜追高开跳空。`;
    } else {
      peerNote = `${cfg.short_name} 与 ${peerItems.length} 只相邻股票近 5 日走势基本同步（均值差 ${fmtSignedPctJs(leadLag5)}，排名 ${rank5Txt || "中位"}）。`;
    }
  } else {
    peerNote = `已纳入 ${peerItems.length} 只同板块上下游及直接竞争可比股票联动监控。`;
  }

  const peerAnalysis = {
    as_of: cutoffIso,
    peers: peerItems,
    summary: {
      peer_count: peerItems.length,
      peer_avg_1d_pct: pAvg1,
      peer_avg_5d_pct: pAvg5,
      peer_avg_20d_pct: pAvg20,
      lead_lag_5d_pct: leadLag5,
      avg_corr_60d: pAvgCorr,
      target_rank_5d: rank5Txt,
      target_rank_20d: rank20Txt,
      takeaway: peerNote,
    },
  };

  return [sectorAnalysis, peerAnalysis];
}

export function normalizeClosedRowsFromDb(rawRows) {
  const out = [];
  for (const r of rawRows || []) {
    if (Number(r.is_closed ?? 1) === 0) continue;
    const c = Number(r.close);
    if (!Number.isFinite(c) || c <= 0) continue;
    const o = r.open != null && Number.isFinite(Number(r.open)) && Number(r.open) > 0 ? Number(r.open) : c;
    const h = r.high != null && Number.isFinite(Number(r.high)) && Number(r.high) > 0 ? Number(r.high) : c;
    const l = r.low != null && Number.isFinite(Number(r.low)) && Number(r.low) > 0 ? Number(r.low) : c;
    const v = r.volume != null && Number.isFinite(Number(r.volume)) && Number(r.volume) >= 0 ? Number(r.volume) : 0;
    const dIso = String(r.date).slice(0, 10);
    out.push({
      date: dIso,
      ord: isoToOrdinal(dIso),
      open: o,
      high: h,
      low: l,
      close: c,
      volume: v,
    });
  }
  return out;
}

export function extractIntradayTailFromDb(rawRows, lastClosedIso, rnd = defaultRnd) {
  if (!rawRows || !rawRows.length) return null;
  const tail = rawRows[rawRows.length - 1];
  if (Number(tail.is_closed ?? 1) !== 0) return null;
  const dIso = String(tail.date).slice(0, 10);
  if (lastClosedIso && dIso <= lastClosedIso) return null;
  const c = Number(tail.close);
  if (!Number.isFinite(c) || c <= 0) return null;
  return {
    date: dIso,
    ord: isoToOrdinal(dIso),
    open: tail.open != null && Number(tail.open) > 0 ? rnd(tail.open, 2) : rnd(c, 2),
    high: tail.high != null && Number(tail.high) > 0 ? rnd(tail.high, 2) : rnd(c, 2),
    low: tail.low != null && Number(tail.low) > 0 ? rnd(tail.low, 2) : rnd(c, 2),
    close: rnd(c, 2),
    volume: tail.volume != null ? Math.trunc(Number(tail.volume)) : null,
    fetched_at: tail.fetched_at || null,
  };
}

function alignClosedRows(targetDates, targetOrds, rows, strictBefore = true, maxStalenessDays = MAX_STALENESS_DAYS) {
  const n = targetDates.length;
  const outC = new Array(n).fill(NaN);
  const outV = new Array(n).fill(NaN);
  const outD = new Array(n).fill(null);
  if (!rows || !rows.length) return [outC, outV, outD, null];
  const odates = rows.map((r) => r.date);
  const oords = rows.map((r) => r.ord);
  let lastGap = null;
  for (let i = 0; i < n; i += 1) {
    const td = targetDates[i];
    const idx = strictBefore ? lowerBound(odates, td) - 1 : upperBound(odates, td) - 1;
    if (idx >= 0) {
      const gap = targetOrds[i] - oords[idx];
      if (i === n - 1) lastGap = gap;
      if (gap <= maxStalenessDays) {
        outC[i] = rows[idx].close;
        outV[i] = rows[idx].volume;
        outD[i] = odates[idx];
      }
    }
  }
  return [outC, outV, outD, lastGap];
}

function buildUsMacroTable(rowsBySym) {
  const anchor = rowsBySym.SPY?.length ? rowsBySym.SPY : rowsBySym.QQQ?.length ? rowsBySym.QQQ : rowsBySym["^TNX"] || [];
  if (anchor.length < 60) return { dates: [], ords: [] };

  const uDates = anchor.map((r) => r.date);
  const uOrds = anchor.map((r) => r.ord);
  const m = uDates.length;

  const [tnxC] = alignClosedRows(uDates, uOrds, rowsBySym["^TNX"] || [], false);
  const [dxyC] = alignClosedRows(uDates, uOrds, rowsBySym["DX-Y.NYB"] || [], false);
  const [hygC] = alignClosedRows(uDates, uOrds, rowsBySym.HYG || [], false);
  const [tltC] = alignClosedRows(uDates, uOrds, rowsBySym.TLT || [], false);
  const [vixC] = alignClosedRows(uDates, uOrds, rowsBySym["^VIX"] || [], false);
  const [spyC, spyV] = alignClosedRows(uDates, uOrds, rowsBySym.SPY || [], false);
  const [qqqC, qqqV] = alignClosedRows(uDates, uOrds, rowsBySym.QQQ || [], false);

  const hygTlt = new Array(m).fill(NaN);
  for (let i = 0; i < m; i += 1) {
    if (Number.isFinite(hygC[i]) && Number.isFinite(tltC[i]) && tltC[i] > 0) hygTlt[i] = hygC[i] / tltC[i];
  }
  const vixOff = new Array(m).fill(NaN);
  const vixSorted = [];
  for (let i = 0; i < m; i += 1) {
    const vc = vixC[i];
    if (Number.isFinite(vc) && vc > 0) insortNum(vixSorted, vc);
    if (i >= 252) {
      const oldV = vixC[i - 252];
      if (Number.isFinite(oldV) && oldV > 0) removeSortedNum(vixSorted, oldV);
      if (vixSorted.length === 252 && Number.isFinite(vc) && vc > 0) {
        const med = quantileSorted(vixSorted, 0.5);
        if (med > 0) vixOff[i] = Math.log(vc / med);
      }
    }
  }

  const tnxD20 = diffKList(tnxC, 20);
  const tnxD5 = diffKList(tnxC, 5);
  const dxyR20 = logRetList(dxyC, 20);
  const htR20 = logRetList(hygTlt, 20);

  const minExp = m < 400 ? 60 : 120;
  const z1 = expandingZList(tnxD20, minExp).map((x) => (Number.isFinite(x) ? -x : NaN));
  const z2 = expandingZList(tnxD5, minExp).map((x) => (Number.isFinite(x) ? -x : NaN));
  const z3 = expandingZList(dxyR20, minExp).map((x) => (Number.isFinite(x) ? -x : NaN));
  const z4 = expandingZList(htR20, minExp);
  const z5 = expandingZList(vixOff, minExp);

  const comp = new Array(m).fill(NaN);
  let warmed = false;
  for (let i = 0; i < m; i += 1) {
    const fin = [z1[i], z2[i], z3[i], z4[i], z5[i]].filter(Number.isFinite);
    if (fin.length === 5) warmed = true;
    if (fin.length === 5 || (warmed && fin.length >= 4)) {
      comp[i] = meanArr(fin);
    }
  }

  const q90 = new Array(m).fill(NaN);
  const q50 = new Array(m).fill(NaN);
  const q10 = new Array(m).fill(NaN);
  const histSorted = [];
  const minQHist = Math.min(252, Math.max(30, Math.floor(m / 3)));
  for (let i = 0; i < m; i += 1) {
    if (Number.isFinite(comp[i])) {
      insortNum(histSorted, comp[i]);
      if (histSorted.length >= minQHist) {
        q90[i] = quantileSorted(histSorted, 0.9);
        q50[i] = quantileSorted(histSorted, 0.5);
        q10[i] = quantileSorted(histSorted, 0.1);
      }
    }
  }

  const qqqSpy = new Array(m).fill(NaN);
  for (let i = 0; i < m; i += 1) {
    if (Number.isFinite(qqqC[i]) && Number.isFinite(spyC[i]) && spyC[i] > 0) qqqSpy[i] = qqqC[i] / spyC[i];
  }
  const qqqSpyR20 = logRetList(qqqSpy, 20);

  const [shC, shV] = alignClosedRows(uDates, uOrds, rowsBySym.SH || [], false);
  const [sdsC, sdsV] = alignClosedRows(uDates, uOrds, rowsBySym.SDS || [], false);
  const [psqC, psqV] = alignClosedRows(uDates, uOrds, rowsBySym.PSQ || [], false);
  const [qidC, qidV] = alignClosedRows(uDates, uOrds, rowsBySym.QID || [], false);
  const shortLog = new Array(m).fill(NaN);
  for (let i = 0; i < m; i += 1) {
    const vals = [shC[i], shV[i], sdsC[i], sdsV[i], psqC[i], psqV[i], qidC[i], qidV[i], spyC[i], spyV[i], qqqC[i], qqqV[i]];
    if (vals.every((x) => Number.isFinite(x) && x > 0)) {
      const num = shC[i] * shV[i] + 2 * sdsC[i] * sdsV[i] + psqC[i] * psqV[i] + 2 * qidC[i] * qidV[i];
      const den = spyC[i] * spyV[i] + qqqC[i] * qqqV[i];
      if (num > 0 && den > 0) shortLog[i] = Math.log(num / den);
    }
  }
  const shortZ20 = rollZList(shortLog, 20, 20);

  return {
    dates: uDates,
    ords: uOrds,
    comp,
    q90,
    q50,
    q10,
    f3_dxy: z3,
    f4_hyg: z4,
    tnx_c: tnxC,
    tnx_d5: tnxD5,
    qqq_spy_r20: qqqSpyR20,
    short_z20: shortZ20,
  };
}

function buildHuijinTable(rowsBySym, rnd) {
  const ssecRows = rowsBySym["000001.SS"] || [];
  if (!ssecRows.length) return {};
  const ssecDenom = new Map();
  for (const r of ssecRows) {
    const nv = normSsecVol(r.volume);
    if (nv !== null && nv > 0 && r.close > 0) {
      ssecDenom.set(r.date, r.close * nv);
    }
  }
  if (!ssecDenom.size) return {};

  const perZ = {};
  const perYi = {};
  for (const sym of NATIONAL_TEAM_ETFS) {
    const erows = rowsBySym[sym] || [];
    const ptsD = [];
    const ptsV = [];
    const yiM = {};
    for (const r of erows) {
      if (r.close > 0 && r.volume > 0) {
        const dv = r.close * r.volume;
        yiM[r.date] = dv / 1e8;
        const den = ssecDenom.get(r.date);
        if (den && den > 0) {
          ptsD.push(r.date);
          ptsV.push(Math.log(dv / den));
        }
      }
    }
    perYi[sym] = yiM;
    if (ptsV.length >= 20) {
      const zArr = rollZList(ptsV, 20, 20);
      const zm = {};
      for (let k = 0; k < ptsD.length; k += 1) {
        if (Number.isFinite(zArr[k])) zm[ptsD[k]] = zArr[k];
      }
      perZ[sym] = zm;
    }
  }

  const out = {};
  const sortedDates = [...ssecDenom.keys()].sort();
  for (const dIso of sortedDates) {
    const zs = [];
    let totalYi = 0;
    for (const sym of NATIONAL_TEAM_ETFS) {
      if (perZ[sym] && perZ[sym][dIso] !== undefined) zs.push(perZ[sym][dIso]);
      if (perYi[sym] && perYi[sym][dIso] !== undefined) totalYi += perYi[sym][dIso];
    }
    if (!zs.length && totalYi <= 0) continue;
    const mz = zs.length ? meanArr(zs) : null;
    const trig = Boolean(zs.length >= 3 && mz !== null && mz >= HUIJIN_SHARE_Z20_THRESHOLD);
    out[dIso] = {
      date: dIso,
      active_count: zs.length,
      mean_z20: mz,
      total_rmb_yi: rnd(totalYi, 2),
      triggered: trig,
    };
  }
  return out;
}

function daysToNextEvent(sortedEventOrds, curOrd) {
  if (!sortedEventOrds.length) return 999;
  const pos = lowerBound(sortedEventOrds, curOrd);
  return pos < sortedEventOrds.length ? sortedEventOrds[pos] - curOrd : 999;
}

export function lockupActiveAt(curOrd, lockups) {
  let active = false;
  let nearest = null;
  let nearestDays = null;
  for (const lk of lockups || []) {
    const evOrd = isoToOrdinal(lk.date);
    const daysTo = evOrd - curOrd;
    const preD = Number(lk.pre ?? 12);
    const postD = Number(lk.post ?? 3);
    if (daysTo >= -postD && daysTo <= preD) active = true;
    if (daysTo >= -postD && (nearestDays === null || daysTo < nearestDays)) {
      nearestDays = daysTo;
      nearest = {
        date: lk.date,
        label: lk.label,
        days_to: daysTo,
        in_window: daysTo >= -postD && daysTo <= preD,
        is_lockup: true,
      };
    }
  }
  return [active, nearest];
}

function stockContexts(cfg, firstDay) {
  const isHk = cfg.market_type === "hk";
  const broadLbl = isHk
    ? "HK Tech panic-washout surge (3033.HK Washout Z ≥ +1.35)"
    : "National Team broad-ETF surge (Share Z20 ≥ +1.5)";
  const broadNote = isHk
    ? "昨日恒生科技 3033.HK 超跌放量洗盘 Z ≥ +1.35 时触发港股买点并豁免个股放量门槛"
    : "昨日四大宽基 ETF (510300/510050/510500/159919) 占大盘成交比均值 Z20 ≥ +1.5 触发护盘买点并屏蔽做空";
  return [
    {
      key: "composite",
      label: "Pre-open 5-factor trend & cross-asset composite (≥ 90th pct)",
      kind: "trigger",
      required: true,
      note: "严格开盘前 (< T) 跨资产 5 因子复合得分达到扩张历史前 10% 分位时触发买点",
      available_from: firstDay,
    },
    {
      key: "cal_cpi",
      label: "CPI window (0–3 days before, score ≥ median)",
      kind: "trigger",
      default: true,
      note: "距下一次美国 CPI 披露 0–3 天且盘前复合分 ≥ 历史中位数时增补买点",
      available_from: firstDay,
    },
    {
      key: "cal_nfp",
      label: "NFP window (3–7 days before, score ≥ median)",
      kind: "trigger",
      default: true,
      note: "距下一次非农就业 NFP 披露 3–7 天且盘前复合分 ≥ 历史中位数时增补买点",
      available_from: firstDay,
    },
    {
      key: "huijin_etf_buy",
      label: broadLbl,
      kind: "trigger",
      default: true,
      note: broadNote,
      available_from: firstDay,
    },
    {
      key: "ssec_vol_confirm",
      label: `${cfg.short_name} T-1 volume / peer confirmation (Vol Z20 ≥ +0.8, rescue/oversold exempt)`,
      kind: "buy_confirm",
      default: true,
      exempt_triggers: ["huijin_etf_buy"],
      exempt_by: ["ssec_oversold_exempt"],
      note: "T-1 放量或同业共振确认：盘前常规买点需昨日个股成交量 Z20 ≥ +0.8 或同业领涨确认（宽基护盘脉冲与 S5 ≤ -1.15 深跌坑自动豁免）",
      available_from: firstDay,
    },
    {
      key: "ssec_oversold_exempt",
      label: `${cfg.short_name} T-1 deep-oversold exemption (S5 ≤ -1.15 or RSI ≤ 38)`,
      kind: "buy_exempt",
      default: true,
      note: "深跌负势能地量豁免：昨日个股 5 日无量纲跌幅 S5 ≤ -1.15 或 RSI ≤ 38 时豁免放量门槛，保留缩量回调买点",
      available_from: firstDay,
    },
    {
      key: "tnx_surge_veto",
      label: "US 10Y Treasury pre-open guard (5d ≥ +15bp)",
      kind: "veto",
      required: true,
      note: "基本必选否决：开盘前 10Y 美债收益率 5 日急升 ≥ +15bp 时否决追多",
      available_from: firstDay,
    },
    {
      key: "stock_gap_veto",
      label: `${cfg.short_name} open gap (Gap Z > +1.25) & high-stretch guard`,
      kind: "veto",
      default: true,
      note: "开盘防追高与限售解禁门控：T 日开盘大幅高开 (Gap Z > +1.25)、T-1 高位无量虚涨 (S5 ≥ +1.25 且 Vol Z20 < +0.8) 或处于首发解禁保护窗时否决买入",
      available_from: firstDay,
    },
    {
      key: "short_vol_resonance",
      label: "Short-volume / T-1 overbought resonance (Short Z20 ≥ +1.0 or S5 ≥ +1.0)",
      kind: "sell_confirm",
      default: true,
      note: "卖出共振确认：盘前复合分 ≤ 10% 分位，且叠加隔夜反向 ETF 做空放量 (Z20 ≥ +1.0) 或昨日短线过热拉伸 (S5 ≥ +1.0) 时确认看跌信号",
      available_from: firstDay,
    },
  ];
}

function fmtSigned(x, digits) {
  const num = Number(x);
  const r = defaultRnd(num, digits);
  return `${num < 0 ? "-" : "+"}${Math.abs(r).toFixed(digits)}`;
}

export function computeStockSignalsFromDbMap(slug, bySymMap, opts = {}) {
  const rnd = opts.rnd || defaultRnd;
  const cfg = STOCK_REGISTRY[slug];
  if (!cfg) throw new Error(`Unsupported stock slug: ${slug}`);

  const rowsBySym = {};
  for (const sym of requiredSymbolsForStock(slug)) {
    const raw = bySymMap instanceof Map ? bySymMap.get(sym) || [] : bySymMap[sym] || [];
    rowsBySym[sym] = normalizeClosedRowsFromDb(raw);
  }
  const rawTarget = bySymMap instanceof Map ? bySymMap.get(cfg.symbol) || [] : bySymMap[cfg.symbol] || [];
  const closedTarget = rowsBySym[cfg.symbol] || [];
  const lastClosedIso = closedTarget.length ? closedTarget[closedTarget.length - 1].date : null;
  const intraday = opts.intradayPreview !== undefined ? opts.intradayPreview : extractIntradayTailFromDb(rawTarget, lastClosedIso, rnd);
  const fetchedAt = opts.fetchedAt !== undefined ? opts.fetchedAt : rawTarget.length ? rawTarget[rawTarget.length - 1].fetched_at || null : null;

  return computeStockSignalsFromRows(slug, rowsBySym, {
    rnd,
    calendar: opts.calendar || null,
    intradayPreview: intraday,
    fetchedAt,
    referenceDateIso: opts.referenceDateIso || opts.referenceDate || null,
    refreshMeta: opts.refreshMeta || null,
  });
}

export function computeStockSignalsFromRows(slug, rowsBySym, opts = {}) {
  const rnd = opts.rnd || defaultRnd;
  const cfg = STOCK_REGISTRY[slug];
  const targetSym = cfg.symbol;
  const isHk = cfg.market_type === "hk";
  const closedRows = rowsBySym[targetSym] || [];

  const minBarsNeeded = closedRows.length < 150 ? 22 : 32;
  if (closedRows.length < minBarsNeeded) {
    throw new Error(`${targetSym} 已收盘日线不足（当前 ${closedRows.length} 根，至少需要 ${minBarsNeeded} 根）`);
  }

  const sessionRows = closedRows.map((r) => ({ ...r, is_closed: 1 }));
  const intradayPreview = opts.intradayPreview ?? null;
  if (
    intradayPreview &&
    intradayPreview.date &&
    String(intradayPreview.date) > closedRows[closedRows.length - 1].date &&
    intradayPreview.open != null &&
    Number(intradayPreview.open) > 0
  ) {
    const ic = Number(intradayPreview.close || intradayPreview.open);
    const io = Number(intradayPreview.open);
    const ih = Number(intradayPreview.high || Math.max(io, ic));
    const il = Number(intradayPreview.low || Math.min(io, ic));
    const iv = Number(intradayPreview.volume || 0);
    const dIso = String(intradayPreview.date).slice(0, 10);
    sessionRows.push({
      date: dIso,
      ord: isoToOrdinal(dIso),
      open: io,
      high: ih,
      low: il,
      close: ic,
      volume: iv,
      is_closed: 0,
    });
  }

  const n = sessionRows.length;
  const dates = sessionRows.map((r) => r.date);
  const ords = sessionRows.map((r) => r.ord);
  const opens = sessionRows.map((r) => Number(r.open));
  const highs = sessionRows.map((r) => Number(r.high));
  const lows = sessionRows.map((r) => Number(r.low));
  const closes = sessionRows.map((r) => Number(r.close));
  const volumes = sessionRows.map((r) => rnd(Number(r.volume), 0));
  const isClosedCol = sessionRows.map((r) => Number(r.is_closed));

  const isShort = closedRows.length < 150;
  const isMedium = closedRows.length < 320;
  const zWin = isShort ? 30 : isMedium ? 60 : 120;
  const zMin = isShort ? 8 : isMedium ? 14 : 22;
  const rsiPeriod = isShort ? 7 : 14;
  const warmup = isShort ? 15 : isMedium ? 25 : 45;

  const cPrev = new Array(n).fill(NaN);
  const oPrev = new Array(n).fill(NaN);
  const hPrev = new Array(n).fill(NaN);
  const lPrev = new Array(n).fill(NaN);
  const vPrev = new Array(n).fill(NaN);
  for (let i = 1; i < n; i += 1) {
    cPrev[i] = closes[i - 1];
    oPrev[i] = opens[i - 1];
    hPrev[i] = highs[i - 1];
    lPrev[i] = lows[i - 1];
    vPrev[i] = Number(volumes[i - 1]);
  }

  const r1P = logRetList(cPrev, 1);
  const r5P = logRetList(cPrev, 5);
  const r20P = logRetList(cPrev, 20);
  const r60P = logRetList(cPrev, 60);

  const sig20 = new Array(n).fill(NaN);
  const atr20Pct = new Array(n).fill(NaN);
  for (let i = 7; i < n; i += 1) {
    const rw = [];
    for (let j = Math.max(2, i - 19); j <= i; j += 1) {
      if (Number.isFinite(r1P[j])) rw.push(r1P[j]);
    }
    if (rw.length >= 5) sig20[i] = Math.max(stdPop(rw), 0.005);
    const trW = [];
    for (let j = Math.max(2, i - 19); j <= i; j += 1) {
      if (Number.isFinite(hPrev[j]) && Number.isFinite(lPrev[j]) && Number.isFinite(cPrev[j - 1]) && cPrev[j - 1] > 0) {
        const tr = Math.max(
          hPrev[j] - lPrev[j],
          Math.abs(hPrev[j] - cPrev[j - 1]),
          Math.abs(lPrev[j] - cPrev[j - 1]),
        );
        trW.push(tr / cPrev[j - 1]);
      }
    }
    if (trW.length >= 5) atr20Pct[i] = meanArr(trW);
  }

  const s5P = new Array(n).fill(NaN);
  for (let i = 0; i < n; i += 1) {
    if (Number.isFinite(r5P[i]) && Number.isFinite(sig20[i]) && sig20[i] > 0) {
      s5P[i] = r5P[i] / (Math.sqrt(5) * sig20[i]);
    }
  }
  const rsiP = calcRsiWilder(cPrev, rsiPeriod);
  const logVp = vPrev.map((v) => (Number.isFinite(v) && v > 0 ? Math.log(v) : NaN));
  const volZ20 = rollZList(logVp, !isShort ? 20 : 12, !isShort ? 8 : 6);

  const clvWickRaw = new Array(n).fill(NaN);
  const vwap5ZArr = new Array(n).fill(0);
  for (let i = 1; i < n; i += 1) {
    if (Number.isFinite(hPrev[i]) && Number.isFinite(lPrev[i]) && Number.isFinite(cPrev[i]) && Number.isFinite(oPrev[i])) {
      const rng = Math.max(hPrev[i] - lPrev[i], 1e-6);
      const clv = ((cPrev[i] - lPrev[i]) - (hPrev[i] - cPrev[i])) / rng;
      const lwick = (Math.min(oPrev[i], cPrev[i]) - lPrev[i]) / rng;
      const uwick = (hPrev[i] - Math.max(oPrev[i], cPrev[i])) / rng;
      clvWickRaw[i] = 0.5 * clv + 0.5 * (lwick - uwick);
    }
    if (i >= 6 && Number.isFinite(sig20[i]) && sig20[i] > 0 && Number.isFinite(cPrev[i]) && cPrev[i] > 0) {
      let vNum = 0;
      let vDen = 0;
      for (let j = i - 4; j <= i; j += 1) {
        if (Number.isFinite(cPrev[j]) && Number.isFinite(hPrev[j]) && Number.isFinite(lPrev[j]) && Number.isFinite(vPrev[j]) && vPrev[j] > 0) {
          const tp = (hPrev[j] + lPrev[j] + 2 * cPrev[j]) / 4;
          vNum += tp * vPrev[j];
          vDen += vPrev[j];
        }
      }
      if (vDen > 0 && vNum > 0) {
        const vw5 = vNum / vDen;
        vwap5ZArr[i] = clipVal(Math.log(cPrev[i] / vw5) / (Math.sqrt(3) * sig20[i]), -3.5, 3.5);
      }
    }
  }

  const gapRet = new Array(n).fill(NaN);
  const gapZ = new Array(n).fill(0);
  for (let i = 1; i < n; i += 1) {
    if (opens[i] > 0 && Number.isFinite(cPrev[i]) && cPrev[i] > 0) {
      const gr = Math.log(opens[i] / cPrev[i]);
      gapRet[i] = opens[i] / cPrev[i] - 1;
      const sRef = Number.isFinite(sig20[i]) && sig20[i] > 0 ? sig20[i] : 0.02;
      gapZ[i] = Math.max(-6, Math.min(6, gr / sRef));
    }
  }

  const feedGaps = {};
  const [benchC, benchV, , benchGap] = alignClosedRows(dates, ords, rowsBySym[cfg.bench_symbol] || [], true);
  const [broadC, , , broadGap] = alignClosedRows(dates, ords, rowsBySym[cfg.broad_symbol] || [], true);
  const [usLeadC, , , usLeadGap] = alignClosedRows(dates, ords, rowsBySym[cfg.us_lead_symbol] || [], true);
  feedGaps[cfg.bench_symbol] = benchGap;
  feedGaps[cfg.broad_symbol] = broadGap;
  feedGaps[cfg.us_lead_symbol] = usLeadGap;

  const peerCloses = [];
  for (const psym of cfg.peers) {
    const [pc, , , pgap] = alignClosedRows(dates, ords, rowsBySym[psym] || [], true);
    peerCloses.push(pc);
    feedGaps[psym] = pgap;
  }

  const usTbl = buildUsMacroTable(rowsBySym);
  const uDates = usTbl.dates;
  const uOrds = usTbl.ords;
  const ntTbl = !isHk ? buildHuijinTable(rowsBySym, rnd) : {};
  const ntDates = Object.keys(ntTbl).sort();

  const cal = opts.calendar || {};
  const cpiOrds = (cal.cpi || []).map((d) => isoToOrdinal(String(d).slice(0, 10))).sort((a, b) => a - b);
  const nfpOrds = (cal.nfp || []).map((d) => isoToOrdinal(String(d).slice(0, 10))).sort((a, b) => a - b);

  const benchR5 = logRetList(benchC, 5);
  const benchR10 = logRetList(benchC, 10);
  const benchR20 = logRetList(benchC, 20);
  const broadR1 = logRetList(broadC, 1);
  const broadR5 = logRetList(broadC, 5);
  const broadR20 = logRetList(broadC, 20);
  const broadVol20 = new Array(n).fill(NaN);
  for (let i = 20; i < n; i += 1) {
    const bw = [];
    for (let j = i - 19; j <= i; j += 1) if (Number.isFinite(broadR1[j])) bw.push(broadR1[j]);
    if (bw.length >= 12) broadVol20[i] = stdPop(bw);
  }
  const broadVol20Z = rollZList(broadVol20, 60, 20);

  const usLeadR3 = logRetList(usLeadC, 3);
  const usLeadR20 = logRetList(usLeadC, 20);
  const usLeadZ = rollZList(usLeadR3, zWin, zMin);
  const benchVz = rollZList(benchV.map((v) => (Number.isFinite(v) && v > 0 ? Math.log(v) : NaN)), 20, 8);

  const [tltCAl] = alignClosedRows(dates, ords, rowsBySym["TLT"] || [], true);
  const [benchCIncl] = alignClosedRows(dates, ords, rowsBySym[cfg.bench_symbol] || [], false);
  const [broadCIncl] = alignClosedRows(dates, ords, rowsBySym[cfg.broad_symbol] || [], false);
  const [usoCAl] = alignClosedRows(dates, ords, rowsBySym["USO"] || [], true);
  const [cnyCAl] = alignClosedRows(dates, ords, rowsBySym["CNY=X"] || [], true);
  const [divCAl] = alignClosedRows(dates, ords, rowsBySym["510880.SS"] || [], true);
  const [semiCAl] = alignClosedRows(dates, ords, rowsBySym["512480.SS"] || [], true);
  const tltR20Al = logRetList(tltCAl, 20);
  const usoR20Al = logRetList(usoCAl, 20);
  const cnyR20Al = logRetList(cnyCAl, 20);
  const divR5Al = logRetList(divCAl, 5);
  const divR20Al = logRetList(divCAl, 20);
  const semiR5Al = logRetList(semiCAl, 5);
  const semiR20Al = logRetList(semiCAl, 20);
  const peerR5sAll = peerCloses.map((pc) => logRetList(pc, 5));
  const tnxD20Us = usTbl.tnx_c && usTbl.tnx_c.length ? diffKList(usTbl.tnx_c, 20) : [];
  const usTnxD20 = new Array(n).fill(NaN);

  const peerK = isShort ? 3 : 5;
  const selfRk = logRetList(cPrev, peerK);
  const peerRks = peerCloses.map((pc) => logRetList(pc, peerK));
  const peerLagRaw = new Array(n).fill(NaN);
  for (let i = 0; i < n; i += 1) {
    if (Number.isFinite(selfRk[i])) {
      const pvals = [];
      for (const pr of peerRks) {
        if (Number.isFinite(pr[i])) pvals.push(pr[i]);
      }
      if (pvals.length) peerLagRaw[i] = meanArr(pvals) - selfRk[i];
    }
  }

  const [hs300C, hs300V] = alignClosedRows(dates, ords, rowsBySym["510300.SS"] || [], true);
  const [cybC, cybV] = alignClosedRows(dates, ords, rowsBySym["159915.SZ"] || [], true);
  const broadEtfDv = new Array(n).fill(NaN);
  for (let i = 0; i < n; i += 1) {
    if (Number.isFinite(hs300C[i]) && Number.isFinite(hs300V[i]) && hs300C[i] > 0 && hs300V[i] > 0) {
      const extra = Number.isFinite(cybC[i]) && Number.isFinite(cybV[i]) && cybV[i] > 0 ? cybC[i] * cybV[i] : 0;
      broadEtfDv[i] = Math.log(hs300C[i] * hs300V[i] + extra);
    }
  }
  const broadEtfDvZ20 = rollZList(broadEtfDv, 20, 10);

  const rawF1 = new Array(n).fill(NaN);
  const rawF2 = new Array(n).fill(NaN);
  const rawF3 = peerLagRaw;
  const rawF4 = new Array(n).fill(NaN);
  const rawF5 = new Array(n).fill(NaN);

  const usRefDates = new Array(n).fill(null);
  const usCompAligned = new Array(n).fill(NaN);
  const usQ90Aligned = new Array(n).fill(NaN);
  const usQ10Aligned = new Array(n).fill(NaN);
  const usF3Dxy = new Array(n).fill(0);
  const usF4Hyg = new Array(n).fill(0);
  const usQs20 = new Array(n).fill(0);
  const usTnxC = new Array(n).fill(NaN);
  const usTnxD5 = new Array(n).fill(NaN);
  const usShortZ = new Array(n).fill(NaN);
  const usCompHit = new Array(n).fill(0);
  const usSellHit = new Array(n).fill(0);
  const calCpiCol = new Array(n).fill(0);
  const calNfpCol = new Array(n).fill(0);
  const tnxVetoCol = new Array(n).fill(0);
  const huijinZCol = new Array(n).fill(0);
  const huijinBuyCol = new Array(n).fill(0);

  for (let i = 0; i < n; i += 1) {
    const dIso = dates[i];
    const dOrd = ords[i];
    let hasUs = false;
    if (uDates.length) {
      const uidx = lowerBound(uDates, dIso) - 1;
      if (uidx >= 0 && dOrd - uOrds[uidx] <= MAX_STALENESS_DAYS) {
        usRefDates[i] = uDates[uidx];
        const uc = usTbl.comp[uidx];
        usTnxC[i] = usTbl.tnx_c[uidx];
        usTnxD5[i] = usTbl.tnx_d5[uidx];
        if (uidx < tnxD20Us.length) usTnxD20[i] = tnxD20Us[uidx];
        usShortZ[i] = usTbl.short_z20[uidx];
        if (Number.isFinite(usTnxD5[i]) && usTnxD5[i] >= TNX_SURGE_5D_BP) tnxVetoCol[i] = 1;
        if (Number.isFinite(uc)) {
          hasUs = true;
          usCompAligned[i] = uc;
          usQ90Aligned[i] = usTbl.q90[uidx];
          usQ10Aligned[i] = usTbl.q10[uidx];
          if (Number.isFinite(usTbl.f3_dxy[uidx])) usF3Dxy[i] = usTbl.f3_dxy[uidx];
          if (Number.isFinite(usTbl.f4_hyg[uidx])) usF4Hyg[i] = usTbl.f4_hyg[uidx];
          if (Number.isFinite(usTbl.qqq_spy_r20[uidx])) usQs20[i] = usTbl.qqq_spy_r20[uidx];
          if (Number.isFinite(usTbl.q90[uidx]) && uc >= usTbl.q90[uidx]) usCompHit[i] = 1;
          if (Number.isFinite(usTbl.q10[uidx]) && uc <= usTbl.q10[uidx]) usSellHit[i] = 1;
          if (Number.isFinite(usTbl.q50[uidx]) && uc >= usTbl.q50[uidx]) {
            if (daysToNextEvent(cpiOrds, dOrd) <= 3) calCpiCol[i] = 1;
            const nfpD = daysToNextEvent(nfpOrds, dOrd);
            if (nfpD >= 3 && nfpD <= 7) calNfpCol[i] = 1;
          }
        }
      }
    }

    if (hasUs) {
      const ul = Number.isFinite(usLeadZ[i]) ? usLeadZ[i] : 0;
      rawF1[i] = 0.72 * usCompAligned[i] + 0.28 * ul;
    } else if (Number.isFinite(usLeadZ[i])) {
      rawF1[i] = usLeadZ[i];
    } else if (isHk) {
      const [hkNdqC] = alignClosedRows([dIso], [dOrd], rowsBySym["3086.HK"] || [], true);
      if (Number.isFinite(hkNdqC[0]) && Number.isFinite(broadR5[i])) rawF1[i] = -broadR5[i];
    } else if (Number.isFinite(broadR5[i]) && Number.isFinite(benchR5[i])) {
      rawF1[i] = 0.5 * -broadR5[i] + 0.5 * benchR5[i];
    }

    if (isHk) {
      if (Number.isFinite(benchR10[i])) {
        const bv = Number.isFinite(benchVz[i]) ? benchVz[i] : 0;
        const wash = -benchR10[i] * 8 + 0.25 * Math.max(0, bv);
        rawF2[i] = wash;
        huijinZCol[i] = wash;
        if (wash >= 1.35) huijinBuyCol[i] = 1;
      }
    } else {
      const ntIdx = lowerBound(ntDates, dIso) - 1;
      let hz = NaN;
      if (ntIdx >= 0 && dOrd - isoToOrdinal(ntDates[ntIdx]) <= MAX_STALENESS_DAYS) {
        const rec = ntTbl[ntDates[ntIdx]];
        if (rec.mean_z20 != null) hz = Number(rec.mean_z20);
        if (rec.triggered) huijinBuyCol[i] = 1;
      } else if (Number.isFinite(broadEtfDvZ20[i])) {
        hz = broadEtfDvZ20[i];
        if (hz >= HUIJIN_SHARE_Z20_THRESHOLD) huijinBuyCol[i] = 1;
      }
      if (Number.isFinite(hz)) huijinZCol[i] = hz;
      if (Number.isFinite(broadR5[i])) {
        rawF2[i] = -broadR5[i] * 8 + 0.45 * (Number.isFinite(hz) ? hz : 0);
      } else if (Number.isFinite(hz)) {
        rawF2[i] = hz;
      }
    }

    const rMed = Number.isFinite(r60P[i]) ? r60P[i] : r20P[i];
    if (Number.isFinite(s5P[i]) || Number.isFinite(rsiP[i])) {
      const s5Term = Number.isFinite(s5P[i]) ? -0.45 * Math.max(-2.2, Math.min(2.2, s5P[i])) : 0;
      const rsiTerm = Number.isFinite(rsiP[i]) ? 0.35 * ((50 - rsiP[i]) / 15) : 0;
      const medTerm = Number.isFinite(rMed) ? -3.0 * Math.max(-0.22, Math.min(0.22, rMed)) : 0;
      rawF4[i] = s5Term + rsiTerm + medTerm;
    }

    const dayNum = Number(dIso.slice(8, 10));
    const tom = dayNum <= 4 || dayNum >= 27 ? 1 : 0;
    if (Number.isFinite(volZ20[i]) || Number.isFinite(clvWickRaw[i])) {
      const vzT = Number.isFinite(volZ20[i]) ? 0.35 * Math.max(-1.0, Math.min(2.2, volZ20[i])) : 0;
      const cwT = Number.isFinite(clvWickRaw[i]) ? 0.4 * clvWickRaw[i] : 0;
      rawF5[i] = vzT + cwT + 0.55 * tom;
    }
  }

  const zF1 = rollZList(rawF1, zWin, zMin);
  const zF2 = rollZList(rawF2, zWin, zMin);
  const zF3 = rollZList(rawF3, zWin, zMin);
  const zF4 = rollZList(rawF4, zWin, zMin);
  const zF5 = rollZList(rawF5, zWin, zMin);
  const zCols = [zF1, zF2, zF3, zF4, zF5];
  const priorWeights = UNIFIED_FACTOR_SPECS.map((s) => s.prior_weight);
  const factorKeys = UNIFIED_FACTOR_SPECS.map((s) => s.key);

  const baseClose = new Array(n).fill(null);
  const entryCol = new Array(n).fill(null);
  const entryAtCol = new Array(n).fill(null);
  const close3Col = new Array(n).fill(null);
  const close5Col = new Array(n).fill(null);
  const hit3Col = new Array(n).fill(null);
  const outcomeCol = new Array(n).fill(null);
  const hit13Col = new Array(n).fill(null);
  const hit35Col = new Array(n).fill(null);
  const hit15Col = new Array(n).fill(null);
  const sellHit13Col = new Array(n).fill(null);
  const sellHit35Col = new Array(n).fill(null);
  const sellHit15Col = new Array(n).fill(null);
  const targetCol = new Array(n).fill(null);
  const peakCol = new Array(n).fill(null);
  const peakAtCol = new Array(n).fill(null);
  const ret5OpenToC5 = new Array(n).fill(NaN);
  const peakTpHit = new Array(n).fill(0);

  for (let i = 0; i < n; i += 1) {
    if (opens[i] > 0) {
      entryCol[i] = rnd(opens[i], 2);
      entryAtCol[i] = dates[i];
      baseClose[i] = rnd(opens[i], 2);
    }
    let allClosed = true;
    if (i + HORIZON - 1 < n) {
      for (let k = i; k < i + HORIZON; k += 1) {
        if (isClosedCol[k] !== 1) {
          allClosed = false;
          break;
        }
      }
    } else {
      allClosed = false;
    }
    if (allClosed && opens[i] > 0) {
      const b0 = opens[i];
      const c1 = closes[i];
      const c2 = closes[i + 1];
      const c3 = closes[i + 2];
      const c4 = closes[i + 3];
      const c5 = closes[i + HORIZON - 1];
      let bestOff = 0;
      let maxH = highs[i];
      for (let off = 1; off < HORIZON; off += 1) {
        if (closes[i + off] > closes[i + bestOff]) bestOff = off;
        if (highs[i + off] > maxH) maxH = highs[i + off];
      }
      close3Col[i] = rnd(c3, 2);
      close5Col[i] = rnd(c5, 2);
      hit3Col[i] = c3 > b0 ? 1 : 0;
      outcomeCol[i] = c5 > b0 ? 1 : 0;
      hit13Col[i] = Math.max(c1, c2, c3) > b0 ? 1 : 0;
      hit35Col[i] = Math.max(c3, c4, c5) > b0 ? 1 : 0;
      hit15Col[i] = Math.max(c1, c2, c3, c4, c5) > b0 ? 1 : 0;
      sellHit13Col[i] = Math.min(c1, c2, c3) < b0 ? 1 : 0;
      sellHit35Col[i] = Math.min(c3, c4, c5) < b0 ? 1 : 0;
      sellHit15Col[i] = Math.min(c1, c2, c3, c4, c5) < b0 ? 1 : 0;
      targetCol[i] = dates[i + HORIZON - 1];
      peakCol[i] = rnd(closes[i + bestOff], 2);
      peakAtCol[i] = dates[i + bestOff];
      if (c5 > 0) ret5OpenToC5[i] = Math.log(c5 / b0);
      const sigRef = Number.isFinite(sig20[i]) && sig20[i] > 0 ? sig20[i] : 0.02;
      if (maxH >= b0 * (1 + Math.max(0.015, 1.1 * sigRef))) peakTpHit[i] = 1;
    }
  }

  const composite = new Array(n).fill(NaN);
  const activeCounts = new Array(n).fill(0);
  let effWeightsLast = priorWeights.slice();
  let warmedUp = false;
  const shrinkK = isShort ? 24 : 65;
  const minIcObs = isShort ? 12 : 30;

  for (let i = 0; i < n; i += 1) {
    const mask = [0, 1, 2, 3, 4].map((j) => Number.isFinite(zCols[j][i]));
    const cnt = mask.filter(Boolean).length;
    activeCounts[i] = cnt;
    if (cnt === 5) warmedUp = true;
    const benchOk = Number.isFinite(benchC[i]);
    if (!benchOk || !(cnt === 5 || (warmedUp && cnt >= MIN_ACTIVE_FACTORS))) continue;

    const hiK = i - HORIZON;
    const loK = Math.max(zMin, hiK - 450);
    const wRaw = [0, 0, 0, 0, 0];
    for (let j = 0; j < 5; j += 1) {
      if (!mask[j]) continue;
      const xs = [];
      const ys = [];
      if (hiK >= loK) {
        for (let k = loK; k <= hiK; k += 1) {
          if (Number.isFinite(zCols[j][k]) && Number.isFinite(ret5OpenToC5[k])) {
            xs.push(zCols[j][k]);
            ys.push(Math.max(-0.25, Math.min(0.25, ret5OpenToC5[k])));
          }
        }
      }
      const mObs = xs.length;
      let ic = 0;
      if (mObs >= minIcObs) {
        const sx = stdPop(xs);
        const sy = stdPop(ys);
        if (sx > 1e-9 && sy > 1e-9) {
          const mx = meanArr(xs);
          const my = meanArr(ys);
          let cov = 0;
          for (let idx = 0; idx < mObs; idx += 1) cov += (xs[idx] - mx) * (ys[idx] - my);
          ic = cov / mObs / (sx * sy);
        }
      }
      const emp = Math.max(0.03, Math.min(0.45, priorWeights[j] + 0.55 * ic));
      const lam = mObs / (mObs + shrinkK);
      wRaw[j] = (1 - lam) * priorWeights[j] + lam * emp;
    }
    let denom = 0;
    for (let j = 0; j < 5; j += 1) if (mask[j]) denom += Math.abs(wRaw[j]);
    if (denom > 1e-9) {
      const wNorm = [0, 1, 2, 3, 4].map((j) => (mask[j] ? wRaw[j] / denom : 0));
      let s = 0;
      for (let j = 0; j < 5; j += 1) if (mask[j]) s += zCols[j][i] * wNorm[j];
      composite[i] = s;
      if (i === n - 1) effWeightsLast = wNorm;
    }
  }

  const compTrigCol = new Array(n).fill(0);
  const sellCompCol = new Array(n).fill(0);
  const volConfirmCol = new Array(n).fill(0);
  const oversoldExemptCol = new Array(n).fill(0);
  const gapVetoCol = new Array(n).fill(0);
  const shortResCol = new Array(n).fill(0);
  const ruleBuyFlags = new Array(n).fill(0);
  const ruleSellFlags = new Array(n).fill(0);
  const thresholdCol = new Array(n).fill(null);
  const sellThresholdCol = new Array(n).fill(null);

  const priorScore = new Array(n).fill(NaN);
  const sellScoreArr = new Array(n).fill(NaN);
  const pUp5d = new Array(n).fill(null);
  const pTp5d = new Array(n).fill(null);
  const pSniperBuy = new Array(n).fill(null);
  const hfBuyFlags = new Array(n).fill(0);
  const hfSellFlags = new Array(n).fill(0);
  const lfBuyFlags = new Array(n).fill(0);
  const lfSellFlags = new Array(n).fill(0);
  const aiGateMaskCol = new Array(n).fill(0);
  const lockupFlags = new Array(n).fill(false);
  const archVetoCol = new Array(n).fill(0);
  const crashRiskZCol = new Array(n).fill(null);
  const crashVetoCol = new Array(n).fill(0);
  const vol20AnnCol = new Array(n).fill(null);
  const dynWeightCol = new Array(n).fill(0);
  let inPosRisk = false;

  // Strictly causal low-volume breakout veto (confirmed 5L/5R swing high + vol_ratio20 < 1.0)
  const lowVolBoBar = new Array(n).fill(0);
  let lastSh = NaN;
  for (let k = 10; k < n; k += 1) {
    const p = k - 5;
    const hp = highs[p] !== null && Number.isFinite(highs[p]) && highs[p] > 0 ? highs[p] : NaN;
    if (Number.isFinite(hp)) {
      let isUniqMax = true;
      for (let j = p - 5; j <= p + 5; j += 1) {
        if (j === p) continue;
        const hj = highs[j] !== null && Number.isFinite(highs[j]) && highs[j] > 0 ? highs[j] : NaN;
        if (!Number.isFinite(hj) || hj >= hp) {
          isUniqMax = false;
          break;
        }
      }
      if (isUniqMax) lastSh = hp;
    }
    if (
      Number.isFinite(lastSh) &&
      closes[k] > lastSh &&
      closes[k - 1] <= lastSh &&
      k >= 19 &&
      volumes[k] !== null &&
      volumes[k] > 0
    ) {
      let pvSum = 0;
      let pvCnt = 0;
      for (let j = k - 19; j <= k; j += 1) {
        if (volumes[j] !== null && volumes[j] > 0) {
          pvSum += Number(volumes[j]);
          pvCnt += 1;
        }
      }
      if (pvCnt >= 10) {
        const volAvg = pvSum / pvCnt;
        if (volAvg > 0 && Number(volumes[k]) / volAvg < 1.0) {
          lowVolBoBar[k] = 1;
        }
      }
    }
  }
  const lowVolBoPreCol = new Array(n).fill(0);
  for (let k = 1; k < n; k += 1) lowVolBoPreCol[k] = lowVolBoBar[k - 1];

  const ret1RawArr = new Array(n).fill(0);
  const trRawArr = new Array(n).fill(0);
  for (let k = 1; k < n; k += 1) {
    const pcK = closes[k - 1];
    if (pcK > 0 && closes[k] > 0) {
      ret1RawArr[k] = closes[k] / pcK - 1;
      const hk = highs[k] > 0 ? highs[k] : closes[k];
      const lk = lows[k] > 0 ? lows[k] : closes[k];
      trRawArr[k] = Math.max(hk - lk, Math.abs(hk - pcK), Math.abs(lk - pcK)) / pcK;
    }
  }

  const archBundle = SECTOR_ARCHETYPES_MODEL || null;
  const archName = archBundle && archBundle.stock_archetype ? archBundle.stock_archetype[slug] : null;
  const archObj = archBundle && archName && archBundle.archetypes ? archBundle.archetypes[archName] : null;
  const crashBundle = GLOBAL_CRASH_RISK_MODEL || null;
  const crashVetoZ = crashBundle && Number.isFinite(Number(crashBundle.veto_z)) ? Number(crashBundle.veto_z) : 1.0;
  const crashDampZ = crashBundle && Number.isFinite(Number(crashBundle.damp_z)) ? Number(crashBundle.damp_z) : 0.8;
  const riskVolTarget = crashBundle && Number.isFinite(Number(crashBundle.vol_target)) ? Number(crashBundle.vol_target) : 0.35;

  const tailBundle = GLOBAL_TAIL_ALPHA_V4_MODEL || null;
  const tailAlphaBuy = tailBundle && Number.isFinite(Number(tailBundle.alpha_buy)) ? Number(tailBundle.alpha_buy) : 0.0;
  const tailHfBuyFlags = new Array(n).fill(0);
  const tailHfSellFlags = new Array(n).fill(0);
  const tailLfBuyFlags = new Array(n).fill(0);
  const tailLfSellFlags = new Array(n).fill(0);
  const tailMicroZCol = new Array(n).fill(null);
  const tailLimUpCol = new Array(n).fill(0);
  const tailDynWeightCol = new Array(n).fill(0);
  let tailInPos = false;
  const tailHistSorted = [];

  const logRet1Arr = new Array(n).fill(0);
  const logvTailArr = volumes.map((v) => (v && v > 0 ? Math.log(Number(v) + 1) : NaN));
  const dlogvTailArr = new Array(n).fill(0);
  const limPctTarget = limitPctAshare(targetSym);
  for (let k = 1; k < n; k += 1) {
    if (closes[k - 1] > 0 && closes[k] > 0) {
      const r1K = closes[k] / closes[k - 1] - 1;
      logRet1Arr[k] = Math.log(closes[k] / closes[k - 1]);
      if (limPctTarget !== null) {
        const hk = highs[k] > 0 ? highs[k] : closes[k];
        const lk = lows[k] > 0 ? lows[k] : closes[k];
        const isOw = hk <= lk * 1.0005;
        if (r1K >= limPctTarget || (isOw && r1K > 0.04)) tailLimUpCol[k] = 1;
      }
    }
    if (Number.isFinite(logvTailArr[k]) && Number.isFinite(logvTailArr[k - 1])) {
      dlogvTailArr[k] = logvTailArr[k] - logvTailArr[k - 1];
    }
  }
  const amihudTailArr = new Array(n).fill(0);
  for (let k = 20; k < n; k += 1) {
    let vpSum = 0;
    let vpCnt = 0;
    for (let j = k - 20; j < k; j += 1) {
      if (volumes[j] && volumes[j] > 0) {
        vpSum += Number(volumes[j]);
        vpCnt += 1;
      }
    }
    const mvK = vpCnt > 0 ? vpSum / vpCnt : 0;
    const vratK = mvK > 0 && volumes[k] && volumes[k] > 0 ? Number(volumes[k]) / mvK : 1;
    amihudTailArr[k] = Math.abs(logRet1Arr[k]) / Math.max(vratK, 0.25);
  }

  const compHistSorted = [];
  const priorHistSorted = [];
  const sellHistSorted = [];
  let calPtr = warmup;
  let calCnt = 0;
  let calSumC = 0;
  let calSumC2 = 0;
  let calSumY = 0;
  let calSumCY = 0;
  let calSumH15 = 0;

  for (let i = 0; i < n; i += 1) {
    const [lkAct] = lockupActiveAt(ords[i], cfg.lockups);
    lockupFlags[i] = lkAct;

    const vz = Number.isFinite(volZ20[i]) ? volZ20[i] : NaN;
    const pLag = Number.isFinite(zF3[i]) ? zF3[i] : 0;
    if ((Number.isFinite(vz) && vz >= VOL_SURGE_Z20) || pLag >= 1.1) volConfirmCol[i] = 2;
    else if ((Number.isFinite(vz) && vz >= VOL_CONFIRM_Z20) || pLag >= 0.55) volConfirmCol[i] = 1;

    const s5v = Number.isFinite(s5P[i]) ? s5P[i] : NaN;
    const rsiv = Number.isFinite(rsiP[i]) ? rsiP[i] : NaN;
    if ((Number.isFinite(s5v) && s5v <= DEEP_OVERSOLD_S5) || (Number.isFinite(rsiv) && rsiv <= 30)) {
      oversoldExemptCol[i] = 2;
    } else if ((Number.isFinite(s5v) && s5v <= OVERSOLD_EXEMPT_S5) || (Number.isFinite(rsiv) && rsiv <= 38)) {
      oversoldExemptCol[i] = 1;
    }

    const stretchBad =
      Number.isFinite(s5v) &&
      s5v >= STRETCH_VETO_S5 &&
      (!Number.isFinite(vz) || vz < STRETCH_WEAK_VOL_Z20);
    if (gapZ[i] > GAP_VETO_Z || stretchBad || lkAct) gapVetoCol[i] = 1;

    const sz = usShortZ[i];
    if ((Number.isFinite(sz) && sz >= SHORT_SQUEEZE_Z20) || (Number.isFinite(s5v) && s5v >= 1.45)) {
      shortResCol[i] = 2;
    } else if (
      (Number.isFinite(sz) && sz >= SHORT_RESONANCE_Z20) ||
      (Number.isFinite(s5v) && s5v >= 1.0) ||
      (Number.isFinite(rsiv) && rsiv >= 68)
    ) {
      shortResCol[i] = 1;
    }

    const cVal = composite[i];
    const hasUsRow = Number.isFinite(usCompAligned[i]);
    if (Number.isFinite(cVal)) {
      insortNum(compHistSorted, cVal);
      if (i >= warmup && compHistSorted.length >= zMin) {
        const thB = hasUsRow && Number.isFinite(usQ90Aligned[i]) ? usQ90Aligned[i] : quantileSorted(compHistSorted, 0.88);
        const thM = quantileSorted(compHistSorted, 0.5);
        const thS = hasUsRow && Number.isFinite(usQ10Aligned[i]) ? usQ10Aligned[i] : quantileSorted(compHistSorted, 0.12);
        thresholdCol[i] = rnd(thB, 4);
        sellThresholdCol[i] = rnd(thS, 4);

        if (hasUsRow) {
          compTrigCol[i] = usCompHit[i];
          sellCompCol[i] = usSellHit[i];
        } else {
          if (cVal >= thB) compTrigCol[i] = 1;
          if (cVal <= thS) sellCompCol[i] = 1;
          if (cVal >= thM) {
            if (daysToNextEvent(cpiOrds, ords[i]) <= 3) calCpiCol[i] = 1;
            const nfpD = daysToNextEvent(nfpOrds, ords[i]);
            if (nfpD >= 3 && nfpD <= 7) calNfpCol[i] = 1;
          }
        }

        const baseTrig = Boolean(compTrigCol[i] || calCpiCol[i] || calNfpCol[i]);
        const confirmed = volConfirmCol[i] >= 1 || oversoldExemptCol[i] >= 1;
        const vetoed = Boolean(tnxVetoCol[i] || gapVetoCol[i] || lowVolBoPreCol[i]);
        const rb = opens[i] > 0 && ((baseTrig && confirmed) || Boolean(huijinBuyCol[i])) && !vetoed ? 1 : 0;
        const rs = opens[i] > 0 && !rb && Boolean(sellCompCol[i]) && shortResCol[i] >= 1 ? 1 : 0;
        ruleBuyFlags[i] = rb;
        ruleSellFlags[i] = rs;
      }
    }

    if (i >= zMin && Number.isFinite(cVal)) {
      // Strictly pre-open (< T closed bars, ZERO Open[T] / gap_z peeking) 32-D archetype feature vector
      const s20Ref = Number.isFinite(sig20[i]) && sig20[i] > 0 ? sig20[i] : 0.025;
      const fUsComp = hasUsRow ? clipVal(usCompAligned[i], -3.5, 3.5) : 0;
      const fTnxD5 = Number.isFinite(usTnxD5[i]) ? clipVal(-usTnxD5[i] / 0.15, -3.5, 3.5) : 0;
      const fTnxD20 = Number.isFinite(usTnxD20[i]) ? clipVal(-usTnxD20[i] / 0.3, -3.5, 3.5) : 0;
      const fDxy = clipVal(usF3Dxy[i], -3.5, 3.5);
      const fHyg = clipVal(usF4Hyg[i], -3.5, 3.5);
      const fTlt = Number.isFinite(tltR20Al[i]) ? clipVal(tltR20Al[i] / 0.04, -3.5, 3.5) : 0;
      const fUso = Number.isFinite(usoR20Al[i]) ? clipVal(usoR20Al[i] / 0.08, -3.5, 3.5) : 0;
      const fCny = Number.isFinite(cnyR20Al[i]) ? clipVal(cnyR20Al[i] / 0.015, -3.5, 3.5) : 0;
      const fQs20 = clipVal(usQs20[i] / 0.025, -3.5, 3.5);
      const fUl3 = Number.isFinite(usLeadR3[i]) ? clipVal(usLeadR3[i] / 0.035, -3.5, 3.5) : 0;
      const fUl20 = Number.isFinite(usLeadR20[i]) ? clipVal(usLeadR20[i] / 0.08, -3.5, 3.5) : 0;
      const fShort = Number.isFinite(usShortZ[i]) ? clipVal(usShortZ[i], -3.2, 3.2) : 0;
      const fBr5 = Number.isFinite(benchR5[i]) ? clipVal(benchR5[i] / 0.035, -3.5, 3.5) : 0;
      const fBr20 = Number.isFinite(benchR20[i]) ? clipVal(benchR20[i] / 0.075, -3.5, 3.5) : 0;
      const fDvs5 = !isHk && Number.isFinite(divR5Al[i]) && Number.isFinite(semiR5Al[i]) ? clipVal((divR5Al[i] - semiR5Al[i]) / 0.04, -3.5, 3.5) : 0;
      const fDvs20 = !isHk && Number.isFinite(divR20Al[i]) && Number.isFinite(semiR20Al[i]) ? clipVal((divR20Al[i] - semiR20Al[i]) / 0.08, -3.5, 3.5) : 0;
      const fBrd5 = Number.isFinite(broadR5[i]) ? clipVal(broadR5[i] / 0.025, -3.5, 3.5) : 0;
      const fBrd20 = Number.isFinite(broadR20[i]) ? clipVal(broadR20[i] / 0.05, -3.5, 3.5) : 0;
      const fBrdv = Number.isFinite(broadVol20Z[i]) ? clipVal(broadVol20Z[i], -3.2, 3.2) : 0;
      const fHj = Number.isFinite(huijinZCol[i]) ? clipVal(huijinZCol[i], -3.2, 3.2) : 0;

      const pvals5 = [];
      for (const pr of peerR5sAll) if (Number.isFinite(pr[i])) pvals5.push(pr[i]);
      const pM5 = pvals5.length ? meanArr(pvals5) : NaN;
      const fPr5 = Number.isFinite(pM5) ? clipVal(pM5 / 0.05, -3.5, 3.5) : 0;
      const fPlag = Number.isFinite(pM5) && Number.isFinite(r5P[i]) ? clipVal((pM5 - r5P[i]) / (Math.sqrt(5) * s20Ref), -3.5, 3.5) : 0;
      const fAsec20 = Number.isFinite(r20P[i]) && Number.isFinite(benchR20[i]) ? clipVal((r20P[i] - benchR20[i]) / (Math.sqrt(20) * s20Ref), -3.5, 3.5) : 0;
      const fSs5 = Number.isFinite(r5P[i]) ? clipVal(r5P[i] / (Math.sqrt(5) * s20Ref), -3.5, 3.5) : 0;
      const fSs20 = Number.isFinite(r20P[i]) ? clipVal(r20P[i] / (Math.sqrt(20) * s20Ref), -3.5, 3.5) : 0;
      const fSr60 = Number.isFinite(r60P[i]) ? clipVal(r60P[i] / (Math.sqrt(60) * s20Ref), -3.5, 3.5) : 0;
      const fRsic = Number.isFinite(rsiv) ? clipVal((50 - rsiv) / 15, -3.5, 3.5) : 0;
      const fVz = Number.isFinite(vz) ? clipVal(vz, -3.2, 3.2) : 0;
      const fCw = Number.isFinite(clvWickRaw[i]) ? clipVal(clvWickRaw[i], -2.0, 2.0) : 0;
      const fVw5 = vwap5ZArr[i];
      const dayNum = Number(dates[i].slice(8, 10));
      const fTom = dayNum <= 4 || dayNum >= 27 ? 1 : 0;
      const fDiv20 = !isHk && Number.isFinite(divR20Al[i]) ? clipVal(divR20Al[i] / 0.04, -3.5, 3.5) : 0;

      const x32 = [
        fUsComp, fTnxD5, fTnxD20, fDxy, fHyg, fTlt, fUso, fCny,
        fQs20, fUl3, fUl20, fShort, fBr5, fBr20, fDvs5, fDvs20,
        fBrd5, fBrd20, fBrdv, fHj, fPr5, fPlag, fAsec20,
        fSs5, fSs20, fSr60, fRsic, fVz, fCw, fVw5, fTom, fDiv20,
      ];

      let sc;
      let scSell;
      if (archObj) {
        [sc, scSell] = evalArchetypeScores(archObj, x32, dates[i]);
      } else {
        const uc = hasUsRow ? usCompAligned[i] : cVal;
        const rMed = Number.isFinite(r60P[i]) ? r60P[i] : Number.isFinite(r20P[i]) ? r20P[i] : 0;
        const s5Clean = Number.isFinite(s5v) ? s5v : 0;
        const vzClean = Number.isFinite(vz) ? vz : 0;
        sc =
          0.45 * uc -
          3.5 * Math.max(-0.2, Math.min(0.2, rMed)) -
          0.28 * Math.max(-1.5, Math.min(2.0, s5Clean - 0.4)) +
          0.5 * fTom +
          4.5 * Math.max(-0.04, Math.min(0.05, usQs20[i])) +
          0.3 * Math.max(-1.5, Math.min(2.0, usF4Hyg[i])) +
          0.22 * Math.max(-1.5, Math.min(2.0, usF3Dxy[i])) +
          0.38 * Math.max(0, Math.min(3.0, huijinZCol[i])) +
          0.22 * Math.max(-0.5, Math.min(2.2, vzClean)) +
          0.12 * Math.max(-1.5, Math.min(2.0, pLag));
        scSell = -sc;
      }

      let aVeto = false;
      if ((archName === "tech_high_beta" || archName === "hk_ai_tech") && fBr20 <= -1.87) aVeto = true;
      else if (archName === "dividend_bond_proxy" && (fDvs5 <= -1.25 || fBrd20 >= 1.8)) aVeto = true;
      archVetoCol[i] = aVeto ? 1 : 0;

      let cRiskZ = 0;
      let vol20AnnI = 0.25;
      if (i >= 20) {
        vol20AnnI = Math.max(0.08, stdPopRange(ret1RawArr, i - 20, i) * Math.sqrt(252));
        vol20AnnCol[i] = rnd(vol20AnnI, 4);
      }
      if (crashBundle && i >= 62 && closes[i - 1] > 0) {
        const cpR = closes[i - 1];
        let s20c = 0;
        for (let k = i - 20; k < i; k += 1) s20c += closes[k];
        const ma20R = s20c / 20;
        let s20c5 = 0;
        for (let k = i - 25; k < i - 5; k += 1) s20c5 += closes[k];
        const ma205R = s20c5 / 20;
        let s60c = 0;
        let hi60R = 0;
        for (let k = i - 60; k < i; k += 1) {
          s60c += closes[k];
          if (closes[k] > hi60R) hi60R = closes[k];
        }
        const ma60R = s60c / 60;
        const sig20R = Math.max(stdPopRange(ret1RawArr, i - 20, i), 0.008);
        const sig10R = stdPopRange(ret1RawArr, i - 10, i);
        const sig60R = Math.max(stdPopRange(ret1RawArr, i - 60, i), 0.006);
        let sAtr = 0;
        for (let k = i - 20; k < i; k += 1) sAtr += trRawArr[k];
        const atr20R = sAtr / 20;
        const fMa20D = clipVal(ma20R > 0 ? (cpR / ma20R - 1) / (Math.sqrt(20) * sig20R) : 0, -3.5, 3.5);
        const fMa60D = clipVal(ma60R > 0 ? (cpR / ma60R - 1) / (Math.sqrt(60) * sig20R) : 0, -3.5, 3.5);
        const fMa20S = clipVal(ma205R > 0 ? (ma20R / ma205R - 1) / (Math.sqrt(5) * sig20R) : 0, -3.5, 3.5);
        const fDd60R = clipVal(hi60R > 0 ? (cpR / hi60R - 1) / (Math.sqrt(20) * sig20R) : 0, -3.5, 0.5);
        const fVratR = clipVal((sig10R / sig60R - 1) / 0.5, -3.0, 3.5);
        const fAtr20R = clipVal((atr20R - 0.025) / 0.015, -2.5, 3.5);
        const x38 = [...x32, fMa20D, fMa60D, fMa20S, fDd60R, fVratR, fAtr20R];
        cRiskZ = evalGlobalCrashRisk(crashBundle, x38, dates[i]);
        crashRiskZCol[i] = rnd(cRiskZ, 3);
      }
      const crashVetoNow = Boolean(!isShort && !isHk && crashRiskZCol[i] !== null && cRiskZ >= crashVetoZ);
      crashVetoCol[i] = crashVetoNow ? 1 : 0;

      priorScore[i] = sc;
      sellScoreArr[i] = scSell;
      insortNum(priorHistSorted, sc);
      insortNum(sellHistSorted, scSell);

      let tailScI = sc;
      if (tailBundle && !isHk && i >= 25 && closes[i] > 0 && closes[i - 1] > 0) {
        const cI = closes[i];
        const oI = opens[i] > 0 ? opens[i] : cI;
        const hI = highs[i] > 0 ? highs[i] : cI;
        const lI = lows[i] > 0 ? lows[i] : cI;
        const sig20T = Math.max(stdPopRange(logRet1Arr, i - 20, i), 0.008);
        const tIntra = clipVal(Math.log(cI / oI) / sig20T, -3.5, 3.5);
        const rngT = Math.max(hI - lI, 1e-6 * cI);
        const tClv = clipVal(((cI - lI) - (hI - cI)) / rngT, -1, 1);
        const lwickT = Math.max(0, Math.min(oI, cI) - lI) / rngT;
        const uwickT = Math.max(0, hI - Math.max(oI, cI)) / rngT;
        const tWick = clipVal(lwickT - uwickT, -1, 1);
        let vwNum = 0;
        let vwDen = 0;
        for (let j = i - 4; j <= i; j += 1) {
          if (closes[j] > 0 && volumes[j] && volumes[j] > 0) {
            const hj = highs[j] > 0 ? highs[j] : closes[j];
            const lj = lows[j] > 0 ? lows[j] : closes[j];
            vwNum += ((hj + lj + 2 * closes[j]) / 4) * Number(volumes[j]);
            vwDen += Number(volumes[j]);
          }
        }
        const tVwap = vwDen > 0 && vwNum > 0 ? clipVal(Math.log(cI / (vwNum / vwDen)) / (Math.sqrt(3) * sig20T), -3.5, 3.5) : 0;
        let vp20S = 0, vp20C = 0, vi5S = 0, vi5C = 0, vi20S = 0, vi20C = 0;
        for (let j = i - 20; j < i; j += 1) {
          if (volumes[j] && volumes[j] > 0) { vp20S += Number(volumes[j]); vp20C += 1; }
        }
        for (let j = i - 4; j <= i; j += 1) {
          if (volumes[j] && volumes[j] > 0) { vi5S += Number(volumes[j]); vi5C += 1; }
        }
        for (let j = i - 19; j <= i; j += 1) {
          if (volumes[j] && volumes[j] > 0) { vi20S += Number(volumes[j]); vi20C += 1; }
        }
        const tVrat = vp20C > 0 && volumes[i] && volumes[i] > 0 ? clipVal(Math.log(Number(volumes[i]) / (vp20S / vp20C)) / 0.65, -3.5, 3.5) : 0;
        const tPmo = vi5C > 0 && vi20C > 0 ? clipVal(Math.log((vi5S / vi5C) / Math.max(vi20S / vi20C, 1e-6)) / 0.45, -3.5, 3.5) : 0;
        let lvAllFin = true;
        const c10T = [];
        const lv10T = [];
        const r10T = [];
        const dlv10T = [];
        for (let j = i - 9; j <= i; j += 1) {
          if (!Number.isFinite(logvTailArr[j])) lvAllFin = false;
          c10T.push(closes[j]);
          lv10T.push(logvTailArr[j]);
          r10T.push(logRet1Arr[j]);
          dlv10T.push(dlogvTailArr[j]);
        }
        const tPv10 = lvAllFin ? safeCorrTail(c10T, lv10T) : 0;
        const tRv10 = lvAllFin ? safeCorrTail(r10T, dlv10T) : 0;
        let amSum = 0;
        for (let j = i - 20; j < i; j += 1) amSum += amihudTailArr[j];
        const amM = amSum / 20;
        const amS = Math.max(stdPopRange(amihudTailArr, i - 20, i), 0.005);
        const tAmi = clipVal((amihudTailArr[i] - amM) / amS, -3.5, 3.5);
        let tTsv20 = 0;
        if (volumes[i] && volumes[i] > 0) {
          const v20T = [];
          for (let j = i - 19; j <= i; j += 1) v20T.push(Number(volumes[j] || 0));
          tTsv20 = tsRankScaledTail(v20T);
        }
        const bd1T = Number.isFinite(broadCIncl[i]) && Number.isFinite(broadCIncl[i - 1]) && broadCIncl[i] > 0 && broadCIncl[i - 1] > 0
          ? Math.log(broadCIncl[i] / broadCIncl[i - 1]) : NaN;
        const br1T = Number.isFinite(benchCIncl[i]) && Number.isFinite(benchCIncl[i - 1]) && benchCIncl[i] > 0 && benchCIncl[i - 1] > 0
          ? Math.log(benchCIncl[i] / benchCIncl[i - 1]) : NaN;
        const tBrd1 = Number.isFinite(bd1T) ? clipVal(bd1T / 0.015, -3.5, 3.5) : 0;
        const tAb1 = Number.isFinite(br1T) ? clipVal((logRet1Arr[i] - br1T) / sig20T, -3.5, 3.5) : 0;
        const x12T = [tIntra, tClv, tWick, tVwap, tVrat, tPmo, tPv10, tRv10, tAmi, tTsv20, tBrd1, tAb1];
        const tzI = evalGlobalTailAlpha(tailBundle, x12T, dates[i]);
        tailMicroZCol[i] = rnd(tzI, 3);
        const loP = Math.max(0, i - 250);
        const preWin = [];
        for (let j = loP; j <= i; j += 1) {
          if (Number.isFinite(priorScore[j])) preWin.push(priorScore[j]);
        }
        if (preWin.length >= 20) {
          const mbP = meanArr(preWin);
          const sbP = Math.max(stdPop(preWin), 1e-4);
          const preBzI = clipVal((sc - mbP) / sbP, -4, 4);
          tailScI = (1 - tailAlphaBuy) * preBzI + tailAlphaBuy * tzI;
        } else {
          tailScI = tzI;
        }
      }
      insortNum(tailHistSorted, tailScI);

      const hiK = i - HORIZON;
      while (calPtr <= hiK) {
        if (Number.isFinite(priorScore[calPtr]) && outcomeCol[calPtr] !== null && hit15Col[calPtr] !== null) {
          const pc = priorScore[calPtr];
          const py = Number(outcomeCol[calPtr]);
          calCnt += 1;
          calSumC += pc;
          calSumC2 += pc * pc;
          calSumY += py;
          calSumCY += pc * py;
          calSumH15 += Number(hit15Col[calPtr]);
        }
        calPtr += 1;
      }
      const pBase = calCnt ? (16 * 0.5 + calSumY) / (16 + calCnt) : 0.5;
      const h15Base = calCnt ? (16 * 0.75 + calSumH15) / (16 + calCnt) : 0.75;
      const b0 = Math.log(Math.max(0.05, Math.min(0.95, pBase)) / Math.max(0.05, 1 - pBase));
      let b1 = 0.42;
      if (calCnt >= minIcObs) {
        const mc = calSumC / calCnt;
        const my = calSumY / calCnt;
        const varC = Math.max(0, calSumC2 / calCnt - mc * mc);
        const covCy = calSumCY / calCnt - mc * my;
        const b1Emp = Math.max(0.08, Math.min(1.2, (covCy / Math.max(varC, 0.08)) / Math.max(pBase * (1 - pBase), 0.18)));
        b1 = (30 * 0.42 + calCnt * b1Emp) / (30 + calCnt);
      }

      const scCent = sc - (priorHistSorted.length ? quantileSorted(priorHistSorted, 0.5) : 0);
      let rawP5 = 1 / (1 + Math.exp(-Math.max(-6, Math.min(6, b0 + b1 * scCent))));
      if (activeCounts[i] < 5) rawP5 = 0.5 + (rawP5 - 0.5) * 0.88;
      const p5Clamped = Math.max(0.12, Math.min(0.88, rawP5));
      const ptpClamped = Math.max(p5Clamped, Math.min(0.94, h15Base + 0.65 * (p5Clamped - pBase)));
      pUp5d[i] = rnd(p5Clamped, 4);
      pTp5d[i] = rnd(ptpClamped, 4);
      pSniperBuy[i] = rnd(Math.max(0.08, Math.min(0.92, 0.5 + 1.15 * (p5Clamped - 0.5))), 4);

      if (i >= warmup && priorHistSorted.length >= zMin && opens[i] > 0) {
        let hfBq = archObj && Number.isFinite(Number(archObj.hf_buy_q)) ? Number(archObj.hf_buy_q) : 0.85;
        let lfBq = archObj && Number.isFinite(Number(archObj.lf_buy_q)) ? Number(archObj.lf_buy_q) : 0.94;
        let hfSq = archObj && Number.isFinite(Number(archObj.hf_sell_q)) ? Number(archObj.hf_sell_q) : 0.88;
        let lfSq = archObj && Number.isFinite(Number(archObj.lf_sell_q)) ? Number(archObj.lf_sell_q) : 0.95;
        if (isShort) {
          hfBq = Math.min(hfBq, 0.82);
          lfBq = Math.min(lfBq, 0.92);
          hfSq = Math.min(hfSq, 0.93);
          lfSq = Math.min(lfSq, 0.96);
        }
        const qHfBuy = quantileSorted(priorHistSorted, hfBq);
        const qLfBuy = quantileSorted(priorHistSorted, lfBq);
        const qHfSell = quantileSorted(sellHistSorted, hfSq);
        const qLfSell = quantileSorted(sellHistSorted, lfSq);
        const rawHfB = sc >= qHfBuy;
        const rawLfB = sc >= qLfBuy;
        const rawHfS = scSell >= qHfSell;
        const rawLfS = scSell >= qLfSell;
        const mlVetoNow = Boolean(tnxVetoCol[i] || lkAct || aVeto || crashVetoNow || lowVolBoPreCol[i]);
        if (!mlVetoNow && rawHfB) hfBuyFlags[i] = 1;
        if (!mlVetoNow && rawLfB) lfBuyFlags[i] = 1;
        if (!hfBuyFlags[i] && rawHfS) hfSellFlags[i] = 1;
        if (!lfBuyFlags[i] && rawLfS) lfSellFlags[i] = 1;

        let rawTailHfB = rawHfB;
        let rawTailLfB = rawLfB;
        if (tailBundle && !isHk) {
          const qHfBuyT = quantileSorted(tailHistSorted, hfBq);
          const qLfBuyT = quantileSorted(tailHistSorted, lfBq);
          rawTailHfB = tailScI >= qHfBuyT;
          rawTailLfB = tailScI >= qLfBuyT;
          const tailVetoNow = Boolean(mlVetoNow || tailLimUpCol[i] === 1 || lowVolBoBar[i] === 1);
          if (!tailVetoNow && rawTailHfB) tailHfBuyFlags[i] = 1;
          if (!tailVetoNow && rawTailLfB) tailLfBuyFlags[i] = 1;
          if (!tailHfBuyFlags[i] && rawHfS) tailHfSellFlags[i] = 1;
          if (!tailLfBuyFlags[i] && rawLfS) tailLfSellFlags[i] = 1;
        } else {
          tailHfBuyFlags[i] = hfBuyFlags[i];
          tailLfBuyFlags[i] = lfBuyFlags[i];
          tailHfSellFlags[i] = hfSellFlags[i];
          tailLfSellFlags[i] = lfSellFlags[i];
        }

        let gMask = 0;
        if (rawHfB) gMask |= 1;
        if (rawLfB) gMask |= 2;
        if (rawHfS) gMask |= 4;
        if (rawLfS) gMask |= 8;
        if (rawTailHfB) gMask |= 16;
        if (rawTailLfB) gMask |= 32;
        if (lowVolBoPreCol[i]) gMask |= 64;
        if (tailBundle && !isHk && lowVolBoBar[i] === 1) gMask |= 128;
        if (crashVetoNow) gMask |= 256;
        if (aVeto) gMask |= 512;
        if (tnxVetoCol[i]) gMask |= 1024;
        if (lkAct) gMask |= 2048;
        if (tailBundle && !isHk && tailLimUpCol[i] === 1) gMask |= 4096;
        aiGateMaskCol[i] = gMask;
      }
    }
  }

  const lastI = n - 1;
  const lastClosedOrd = closedRows[closedRows.length - 1].ord;
  let refOrd;
  if (opts.referenceDateIso) {
    refOrd = isoToOrdinal(opts.referenceDateIso);
  } else {
    const tz = isHk ? "Asia/Hong_Kong" : "Asia/Shanghai";
    const todayOrd = isoToOrdinal(localTodayIso(tz));
    refOrd = Math.max(lastClosedOrd, Math.min(todayOrd, lastClosedOrd + MAX_STALENESS_DAYS));
  }
  const targetStalenessDays = refOrd - lastClosedOrd;
  feedGaps[targetSym] = targetStalenessDays;

  const blindReasons = [];
  if (targetStalenessDays > MAX_STALENESS_DAYS) {
    blindReasons.push(`${targetSym} 日线停更 ${targetStalenessDays} 天 (> ${MAX_STALENESS_DAYS} 天上限)`);
  }
  if (activeCounts[lastI] < MIN_ACTIVE_FACTORS) {
    blindReasons.push(`有效盘前子因子不足 (${activeCounts[lastI]}/5 < ${MIN_ACTIVE_FACTORS})`);
  }
  if (benchGap === null || benchGap > MAX_STALENESS_DAYS || !Number.isFinite(benchC[lastI])) {
    blindReasons.push(`核心板块基准 ${cfg.bench_symbol} 缺失或超期`);
  }

  const blindLive = blindReasons.length > 0;
  if (blindLive) {
    ruleBuyFlags[lastI] = 0;
    ruleSellFlags[lastI] = 0;
    hfBuyFlags[lastI] = 0;
    hfSellFlags[lastI] = 0;
    lfBuyFlags[lastI] = 0;
    lfSellFlags[lastI] = 0;
    tailHfBuyFlags[lastI] = 0;
    tailHfSellFlags[lastI] = 0;
    tailLfBuyFlags[lastI] = 0;
    tailLfSellFlags[lastI] = 0;
    aiGateMaskCol[lastI] = 0;
    pUp5d[lastI] = null;
    pTp5d[lastI] = null;
    pSniperBuy[lastI] = null;
  }

  const maxCapCfg = Number(cfg.single_stock_max_weight);
  const isDivStock = String(archName || "").includes("dividend") || targetSym === "600900.SS" || targetSym === "601872.SS";
  const [regimeCodeCol] = computeStockRegimeCol(closes, isDivStock);
  const rotSeriesBox = {};
  const sectorRotation = computeSectorRotation(slug, rowsBySym, {
    cutoffIso: dates[lastI],
    targetRows: closedRows,
    alignDates: dates,
    seriesOut: rotSeriesBox,
  });
  const rotEntryBlockCol = rotSeriesBox.rot_entry_block || new Array(n).fill(0);
  const rotHoldWeakCol = rotSeriesBox.rot_hold_weak || new Array(n).fill(0);
  const hfTrimFlags = new Array(n).fill(0);
  const hfPosFracCol = new Array(n).fill(0);
  const tailTrimFlags = new Array(n).fill(0);
  const tailPosFracCol = new Array(n).fill(0);

  const [hfExitFlags, hfExitReasons, dynWeightOut, portWeightCol] = computeAdaptiveExitSeries({
    targetSym,
    opens,
    highs,
    lows,
    closes,
    trRawArr,
    buyFlags: hfBuyFlags,
    sellFlags: hfSellFlags,
    vol20AnnCol,
    crashRiskZCol,
    maxCap: maxCapCfg,
    riskVolTarget,
    crashDampZ,
    startIdx: warmup,
    atOpen: true,
    rnd,
    sniperBuyFlags: lfBuyFlags,
    isDividendStock: isDivStock,
    rotEntryBlockCol,
    rotHoldWeakCol,
    trimFlagsOut: hfTrimFlags,
    posFracOut: hfPosFracCol,
  });
  const [tailExitFlags, tailExitReasons, tailDynWeightOut, tailPortWeightCol] = computeAdaptiveExitSeries({
    targetSym,
    opens,
    highs,
    lows,
    closes,
    trRawArr,
    buyFlags: tailHfBuyFlags,
    sellFlags: tailHfSellFlags,
    vol20AnnCol,
    crashRiskZCol,
    maxCap: maxCapCfg,
    riskVolTarget,
    crashDampZ,
    startIdx: warmup,
    atOpen: false,
    rnd,
    sniperBuyFlags: tailLfBuyFlags,
    isDividendStock: isDivStock,
    rotEntryBlockCol,
    rotHoldWeakCol,
    trimFlagsOut: tailTrimFlags,
    posFracOut: tailPosFracCol,
  });
  for (let i = 0; i < n; i += 1) {
    dynWeightCol[i] = dynWeightOut[i];
    tailDynWeightCol[i] = tailDynWeightOut[i];
  }

  const degradedFactors = [];
  for (let j = 0; j < 5; j += 1) {
    if (!Number.isFinite(zCols[j][lastI])) degradedFactors.push(factorKeys[j]);
  }

  const holdoutFrom = cfg.holdout_from;

  function windowSummary(lowIso, flagsArr, sell = false) {
    const usable = [];
    for (let i = warmup; i < n; i += 1) {
      if (dates[i] >= lowIso && outcomeCol[i] !== null && baseClose[i] !== null && close5Col[i] !== null) {
        usable.push(i);
      }
    }
    const chosen = usable.filter((i) => flagsArr[i] === 1);
    const isHit5 = (idx) => (sell ? (Number(close5Col[idx]) < Number(baseClose[idx]) ? 1 : 0) : Number(outcomeCol[idx]));
    const isHit3 = (idx) => (sell ? (close3Col[idx] !== null && Number(close3Col[idx]) < Number(baseClose[idx]) ? 1 : 0) : Number(hit3Col[idx] === 1));

    const split = (sample) => {
      if (!sample.length) return { hit3: null, hit45: null, miss: null, hit35: null, hits: 0, misses: 0, fast_count: 0, late_count: 0 };
      const mS = sample.length;
      let fastCnt = 0;
      let lateCnt = 0;
      let any35Cnt = 0;
      for (const i of sample) {
        const h5 = isHit5(i);
        const h3 = isHit3(i);
        if (h5 === 1 && h3 === 1) fastCnt += 1;
        else if (h5 === 1 && h3 === 0) lateCnt += 1;
        if (h5 === 1 || h3 === 1) any35Cnt += 1;
      }
      const missCnt = mS - fastCnt - lateCnt;
      return {
        hit3: rnd(fastCnt / mS, 4),
        hit45: rnd(lateCnt / mS, 4),
        miss: rnd(missCnt / mS, 4),
        hit35: rnd(any35Cnt / mS, 4),
        fast_count: fastCnt,
        late_count: lateCnt,
        hits: fastCnt + lateCnt,
        misses: missCnt,
      };
    };

    const baseR = usable.length ? rnd(meanArr(usable.map(isHit5)), 4) : null;
    const hitR = chosen.length ? rnd(meanArr(chosen.map(isHit5)), 4) : null;
    const cs = split(chosen);
    const us = split(usable);
    const rets = chosen.map((i) =>
      (sell ? Number(baseClose[i]) / Number(close5Col[i]) - 1 : Number(close5Col[i]) / Number(baseClose[i]) - 1) * 100,
    );
    return {
      sessions: usable.length,
      signals: chosen.length,
      hits: cs.hits,
      misses: cs.misses,
      fast_count: cs.fast_count || 0,
      late_count: cs.late_count || 0,
      hit: hitR,
      miss: cs.miss,
      hit3: cs.hit3,
      hit45: cs.hit45,
      hit35: cs.hit35,
      base_rate: baseR,
      base3: us.hit3,
      base45: us.hit45,
      base35: us.hit35,
      lift: hitR !== null && baseR !== null ? rnd(hitR - baseR, 4) : null,
      mean_ret_5d_pct: rets.length ? rnd(meanArr(rets), 2) : null,
      median_ret_5d_pct: rets.length ? rnd(medianArr(rets), 2) : null,
    };
  }

  const benchRowMap = new Map((rowsBySym[cfg.bench_symbol] || []).map((r) => [r.date, r]));
  const benchUsable = [];
  for (let i = warmup; i <= n - HORIZON; i += 1) {
    const bT = benchRowMap.get(dates[i]);
    const bT4 = benchRowMap.get(dates[i + HORIZON - 1]);
    if (bT && bT4 && bT.open > 0 && bT4.close > 0) {
      benchUsable.push([i, bT4.close > bT.open ? 1 : 0]);
    }
  }

  function benchRefStats(flagsArr) {
    const allU = benchUsable;
    const heldU = benchUsable.filter(([i]) => dates[i] >= holdoutFrom);
    const allC = allU.filter(([i]) => flagsArr[i] === 1);
    const heldC = heldU.filter(([i]) => flagsArr[i] === 1);
    const bAll = allU.length ? rnd(meanArr(allU.map(([, h]) => h)), 4) : null;
    const hAll = allC.length ? rnd(meanArr(allC.map(([, h]) => h)), 4) : null;
    const bHld = heldU.length ? rnd(meanArr(heldU.map(([, h]) => h)), 4) : null;
    const hHld = heldC.length ? rnd(meanArr(heldC.map(([, h]) => h)), 4) : null;
    return {
      instrument: cfg.bench_symbol,
      name: cfg.bench_name,
      signals: allC.length,
      hit: hAll,
      base_rate: bAll,
      lift: hAll !== null && bAll !== null ? rnd(hAll - bAll, 4) : null,
      holdout_signals: heldC.length,
      holdout_hit: hHld,
      holdout_base_rate: bHld,
      holdout_lift: hHld !== null && bHld !== null ? rnd(hHld - bHld, 4) : null,
    };
  }

  const scoredPairs = [];
  for (let i = warmup; i < n; i += 1) {
    if (Number.isFinite(priorScore[i]) && outcomeCol[i] !== null) {
      scoredPairs.push([priorScore[i], Number(outcomeCol[i])]);
    }
  }
  const bands = [];
  if (scoredPairs.length >= 20) {
    const ordered = scoredPairs.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const bCnt = ordered.length < 100 ? 5 : 10;
    const szB = Math.floor(ordered.length / bCnt);
    for (let bIdx = 0; bIdx < bCnt; bIdx += 1) {
      const chunk = bIdx < bCnt - 1 ? ordered.slice(bIdx * szB, (bIdx + 1) * szB) : ordered.slice((bCnt - 1) * szB);
      bands.push({
        band: bIdx + 1,
        n: chunk.length,
        hit: rnd(meanArr(chunk.map(([, h]) => h)), 4),
      });
    }
  }

  const hfAll = windowSummary("1900-01-01", hfBuyFlags, false);
  const hfHold = windowSummary(holdoutFrom, hfBuyFlags, false);
  const hfSellAll = windowSummary("1900-01-01", hfSellFlags, true);
  const hfSellHold = windowSummary(holdoutFrom, hfSellFlags, true);
  const lfHold = windowSummary(holdoutFrom, lfBuyFlags, false);
  const ruleAll = windowSummary("1900-01-01", ruleBuyFlags, false);
  const ruleHold = windowSummary(holdoutFrom, ruleBuyFlags, false);
  const ruleSellAll = windowSummary("1900-01-01", ruleSellFlags, true);
  const ruleSellHold = windowSummary(holdoutFrom, ruleSellFlags, true);

  function tallyRangePairs(pairs, base13 = null, base35 = null, base15 = null) {
    const mP = pairs.length;
    if (!mP) {
      return {
        signals: 0,
        hits_1_3: 0,
        hits_3_5: 0,
        hits_1_5: 0,
        late_4_5: 0,
        misses: 0,
        rate_1_3: null,
        rate_3_5: null,
        rate_1_5: null,
        miss_rate: null,
        base_rate_1_3: base13,
        base_rate_3_5: base35,
        base_rate_1_5: base15,
        lift_1_3: null,
        lift_3_5: null,
        lift_1_5: null,
        n_eff: 0.0,
        t_stat_1_5: null,
        p_value_1_5: null,
        significant_1_5: false,
        mean_ret_5d_pct: null,
        mean_max_5d_pct: null,
      };
    }
    let c13 = 0;
    let c35 = 0;
    let c15 = 0;
    const rets5 = [];
    const max5s = [];
    for (const [idx, isS] of pairs) {
      if ((isS ? sellHit13Col[idx] : hit13Col[idx]) === 1) c13 += 1;
      if ((isS ? sellHit35Col[idx] : hit35Col[idx]) === 1) c35 += 1;
      if ((isS ? sellHit15Col[idx] : hit15Col[idx]) === 1) c15 += 1;
      const b0 = opens[idx];
      if (b0 > 0 && idx + HORIZON - 1 < n) {
        const c5 = closes[idx + HORIZON - 1];
        let wMax = closes[idx];
        let wMin = closes[idx];
        for (let off = 1; off < HORIZON; off += 1) {
          if (closes[idx + off] > wMax) wMax = closes[idx + off];
          if (closes[idx + off] < wMin) wMin = closes[idx + off];
        }
        if (isS) {
          rets5.push(c5 > 0 ? (b0 / c5 - 1) * 100 : 0);
          max5s.push(wMin > 0 ? (b0 / wMin - 1) * 100 : 0);
        } else {
          rets5.push((c5 / b0 - 1) * 100);
          max5s.push((wMax / b0 - 1) * 100);
        }
      }
    }
    const missC = mP - c15;
    const r13 = c13 / mP;
    const r35 = c35 / mP;
    const r15 = c15 / mP;
    const l13 = base13 !== null ? rnd(r13 - base13, 4) : null;
    const l35 = base35 !== null ? rnd(r35 - base35, 4) : null;
    const l15 = base15 !== null ? rnd(r15 - base15, 4) : null;
    const nEff = Math.max(1.0, mP / HORIZON);
    let t15 = null;
    let p15 = null;
    let sig15 = false;
    if (base15 !== null) {
      const se = Math.sqrt(Math.max(base15 * (1 - base15), 1e-4) / nEff);
      const tRaw = se > 1e-9 ? (r15 - base15) / se : 0;
      t15 = rnd(tRaw, 2);
      p15 = rnd(1 - normCdfApprox(tRaw), 4);
      sig15 = nEff >= 6.0 && tRaw >= 1.28;
    }
    return {
      signals: mP,
      hits_1_3: c13,
      hits_3_5: c35,
      hits_1_5: c15,
      late_4_5: c15 - c13,
      misses: missC,
      rate_1_3: rnd(r13, 4),
      rate_3_5: rnd(r35, 4),
      rate_1_5: rnd(r15, 4),
      miss_rate: rnd(missC / mP, 4),
      base_rate_1_3: base13,
      base_rate_3_5: base35,
      base_rate_1_5: base15,
      lift_1_3: l13,
      lift_3_5: l35,
      lift_1_5: l15,
      n_eff: rnd(nEff, 1),
      t_stat_1_5: t15,
      p_value_1_5: p15,
      significant_1_5: sig15,
      mean_ret_5d_pct: rets5.length ? rnd(meanArr(rets5), 2) : null,
      mean_max_5d_pct: max5s.length ? rnd(meanArr(max5s), 2) : null,
    };
  }

  function rangeModeSummary(lowIso, buyArr, sellArr) {
    const usableR = [];
    for (let i = warmup; i < n; i += 1) {
      if (dates[i] >= lowIso && hit15Col[i] !== null) usableR.push(i);
    }
    const bPairs = usableR.filter((i) => buyArr[i] === 1).map((i) => [i, false]);
    const sPairs = usableR.filter((i) => sellArr[i] === 1).map((i) => [i, true]);
    const mU = usableR.length;
    const bb13 = mU ? rnd(usableR.filter((i) => hit13Col[i] === 1).length / mU, 4) : null;
    const bb35 = mU ? rnd(usableR.filter((i) => hit35Col[i] === 1).length / mU, 4) : null;
    const bb15 = mU ? rnd(usableR.filter((i) => hit15Col[i] === 1).length / mU, 4) : null;
    const sb13 = mU ? rnd(usableR.filter((i) => sellHit13Col[i] === 1).length / mU, 4) : null;
    const sb35 = mU ? rnd(usableR.filter((i) => sellHit35Col[i] === 1).length / mU, 4) : null;
    const sb15 = mU ? rnd(usableR.filter((i) => sellHit15Col[i] === 1).length / mU, 4) : null;
    const totN = bPairs.length + sPairs.length;
    let tb13 = bb13;
    let tb35 = bb35;
    let tb15 = bb15;
    if (totN > 0 && bb15 !== null && sb15 !== null && bb13 !== null && sb13 !== null && bb35 !== null && sb35 !== null) {
      const wb = bPairs.length / totN;
      const ws = sPairs.length / totN;
      tb13 = rnd(wb * bb13 + ws * sb13, 4);
      tb35 = rnd(wb * bb35 + ws * sb35, 4);
      tb15 = rnd(wb * bb15 + ws * sb15, 4);
    }
    return {
      sessions: mU,
      baseline_buy: { rate_1_3: bb13, rate_3_5: bb35, rate_1_5: bb15 },
      baseline_sell: { rate_1_3: sb13, rate_3_5: sb35, rate_1_5: sb15 },
      total: tallyRangePairs([...bPairs, ...sPairs], tb13, tb35, tb15),
      buy: tallyRangePairs(bPairs, bb13, bb35, bb15),
      sell: tallyRangePairs(sPairs, sb13, sb35, sb15),
    };
  }

  const rangeSummary = {
    holdout_from: holdoutFrom,
    holdout: {
      high: rangeModeSummary(holdoutFrom, hfBuyFlags, hfSellFlags),
      low: rangeModeSummary(holdoutFrom, lfBuyFlags, lfSellFlags),
      rules: rangeModeSummary(holdoutFrom, ruleBuyFlags, ruleSellFlags),
    },
    all: {
      high: rangeModeSummary("1900-01-01", hfBuyFlags, hfSellFlags),
      low: rangeModeSummary("1900-01-01", lfBuyFlags, lfSellFlags),
      rules: rangeModeSummary("1900-01-01", ruleBuyFlags, ruleSellFlags),
    },
  };

  const [sectorAnalysis, peerAnalysis] = computeSectorAndPeerAnalysis({
    slug,
    cfg,
    rowsBySym,
    closedRows,
    dates,
    warmup,
    holdoutFrom,
    hfBuyFlags,
    hit15Col,
    rnd,
  });


  const sigLast = Number.isFinite(sig20[lastI]) && sig20[lastI] > 0 ? sig20[lastI] : 0.022;
  const annVol = sigLast * Math.sqrt(252);
  const tgtVol = cfg.target_portfolio_vol;
  const maxCap = cfg.single_stock_max_weight;
  const volCap = Math.min(maxCap, tgtVol / Math.max(annVol, 0.14));
  const p5Live = pUp5d[lastI] !== null ? Number(pUp5d[lastI]) : 0.5;
  const qKelly = 0.25 * Math.max(0, p5Live - (1 - p5Live) / 1.15);
  const atrLast = Number.isFinite(atr20Pct[lastI]) && atr20Pct[lastI] > 0 ? atr20Pct[lastI] : sigLast * 1.25;
  const liveReg = regimeCodeCol[lastI];
  let stopDistLast;
  let breakevenTriggerPct;
  let chandelierTrailPct;
  let stagDaysLast;
  let regimeLabel;
  let regimePlaybook;
  if (liveReg === "dividend") {
    stopDistLast = Math.min(0.14, Math.max(0.065, 3.0 * atrLast));
    breakevenTriggerPct = rnd(Math.min(12.0, 2.5 * atrLast * 100), 1);
    chandelierTrailPct = rnd(Math.min(17.0, Math.max(9.0, 3.4 * atrLast * 100)), 1);
    stagDaysLast = 0;
    regimeLabel = "红利慢牛期";
    regimePlaybook = "慢牛波段持有（去15d横盘洗盘）";
  } else if (liveReg === "bear") {
    stopDistLast = Math.min(0.11, Math.max(0.055, 2.4 * atrLast));
    breakevenTriggerPct = rnd(Math.min(7.0, Math.max(3.5, 1.5 * atrLast * 100)), 1);
    chandelierTrailPct = rnd(Math.min(12.0, Math.max(6.0, 2.2 * atrLast * 100)), 1);
    stagDaysLast = 10;
    regimeLabel = "空头防守期";
    regimePlaybook = "紧止损 · 反弹快锁止盈";
  } else if (liveReg === "bull") {
    stopDistLast = Math.min(0.14, Math.max(0.06, 2.8 * atrLast));
    breakevenTriggerPct = rnd(Math.min(11.0, 2.2 * atrLast * 100), 1);
    chandelierTrailPct = rnd(Math.min(17.0, Math.max(8.5, 3.2 * atrLast * 100)), 1);
    stagDaysLast = 15;
    regimeLabel = "多头主升期";
    regimePlaybook = "高频宽吊灯吃趋势";
  } else {
    stopDistLast = Math.min(0.14, Math.max(0.06, 2.8 * atrLast));
    breakevenTriggerPct = rnd(Math.min(11.0, 2.2 * atrLast * 100), 1);
    chandelierTrailPct = rnd(Math.min(17.0, Math.max(8.5, 3.2 * atrLast * 100)), 1);
    stagDaysLast = 15;
    regimeLabel = "震荡轮动期";
    regimePlaybook = "封顶快锁 · 防冲高回吐";
  }
  const stopLossPct = rnd(stopDistLast * 100, 1);
  const riskBudgetCap = Math.min(maxCap, 0.016 / stopDistLast);
  const czLast = crashRiskZCol[lastI] !== null ? Number(crashRiskZCol[lastI]) : null;
  let activeCap = blindLive ? 0 : Math.min(volCap, riskBudgetCap);
  if (!blindLive && liveReg === "bear") activeCap *= 0.75;
  if (!blindLive && czLast !== null && czLast >= crashDampZ) activeCap *= 0.65;
  if (degradedFactors.length && activeCap > 0) activeCap = Math.min(activeCap, 0.08);
  const liveBuyActive =
    liveReg === "bear"
      ? (lfBuyFlags[lastI] === 1 || tailLfBuyFlags[lastI] === 1)
      : (hfBuyFlags[lastI] === 1 || tailHfBuyFlags[lastI] === 1);
  const recPos = !blindLive && liveBuyActive ? activeCap : 0;

  const [, nextLk] = lockupActiveAt(ords[lastI], cfg.lockups);

  const factorBreakdown = UNIFIED_FACTOR_SPECS.map((spec, j) => {
    const zv = zCols[j][lastI];
    const ok = Number.isFinite(zv);
    const ew = ok ? effWeightsLast[j] : 0;
    return {
      key: spec.key,
      label: spec.label,
      weight: rnd(Math.abs(ew), 3),
      signed_weight: rnd(ew, 3),
      prior_weight: spec.prior_weight,
      z: ok ? rnd(zv, 3) : null,
      contribution: ok ? rnd(zv * ew, 3) : null,
      active: ok,
      desc: spec.desc,
    };
  });

  const dayDetails = {};
  for (let i = warmup; i < n; i += 1) {
    if (
      hfBuyFlags[i] ||
      hfSellFlags[i] ||
      lfBuyFlags[i] ||
      lfSellFlags[i] ||
      ruleBuyFlags[i] ||
      ruleSellFlags[i] ||
      i === lastI
    ) {
      const items = [];
      if (pUp5d[i] !== null) {
        const p5v = Number(pUp5d[i]);
        const ptpv = Number(pTp5d[i] ?? p5v);
        items.push({
          symbol: "AI·5D",
          label: "盘前 5d 看涨概率 (Platt 因果校准)",
          date: dates[i],
          close: rnd(p5v * 100, 1),
          display: `${rnd(p5v * 100, 1).toFixed(1)}%`,
          metric: `5d止盈 ${rnd(ptpv * 100, 1).toFixed(1)}%`,
          tone: p5v >= 0.54 ? "bull" : p5v <= 0.46 ? "bear" : "neutral",
          note: "仅使用 k <= T-5 已完结样本校准，零未来函数",
        });
      }
      if (Number.isFinite(usCompAligned[i])) {
        const d5Bp = Number.isFinite(usTnxD5[i]) ? rnd(usTnxD5[i] * 100, 0) : null;
        items.push({
          symbol: "US·5F",
          label: `隔夜美股跨资产复合 (${usRefDates[i] || "<T"})`,
          date: usRefDates[i] || dates[i],
          close: rnd(usCompAligned[i], 3),
          display: fmtSigned(usCompAligned[i], 2),
          metric: d5Bp !== null ? `10Y 5d ${d5Bp >= 0 ? "+" : ""}${d5Bp}bp` : "已收盘 <T",
          tone: tnxVetoCol[i] ? "bear" : usCompAligned[i] > 0.3 ? "bull" : "neutral",
          note: "严格早于 T 日开盘的已收盘美股 5 因子风险偏好",
        });
      }
      items.push({
        symbol: "BROAD",
        label: isHk ? "昨日港科洗盘脉冲 (T-1)" : "昨日四大宽基护盘 Z20 (T-1)",
        date: i > 0 ? dates[i - 1] : dates[i],
        close: rnd(huijinZCol[i], 2),
        display: `Z ${fmtSigned(huijinZCol[i], 2)}`,
        metric: huijinBuyCol[i] ? "触发买点" : "常规区间",
        tone: huijinBuyCol[i] ? "bull" : "neutral",
        note: "昨日已收盘宽基资金流与洗盘强度",
      });
      if (Number.isFinite(zF3[i])) {
        items.push({
          symbol: "PEERS",
          label: `同业领涨收敛 (${cfg.peer_labels.slice(0, 16)})`,
          date: i > 0 ? dates[i - 1] : dates[i],
          close: rnd(zF3[i], 2),
          display: `Z ${fmtSigned(zF3[i], 2)}`,
          metric: zF3[i] >= 0.55 ? "同业先行领涨" : zF3[i] <= -0.55 ? "个股短期抢跑" : "同步震荡",
          tone: zF3[i] >= 0.45 ? "bull" : zF3[i] <= -0.65 ? "bear" : "neutral",
          note: cfg.peer_labels,
        });
      }
      if (Number.isFinite(s5P[i]) || Number.isFinite(rsiP[i])) {
        const s5Txt = Number.isFinite(s5P[i]) ? `S5 ${fmtSigned(s5P[i], 2)}` : "—";
        const rsiTxt = Number.isFinite(rsiP[i]) ? `RSI ${rnd(rsiP[i], 1).toFixed(1)}` : "—";
        const vzTxt = Number.isFinite(volZ20[i]) ? ` · VolZ ${fmtSigned(volZ20[i], 2)}` : "";
        items.push({
          symbol: `${cfg.code}·T-1`,
          label: "昨日个股势能与量能 (T-1)",
          date: i > 0 ? dates[i - 1] : dates[i],
          close: Number.isFinite(s5P[i]) ? rnd(s5P[i], 2) : 0,
          display: s5Txt,
          metric: rsiTxt + vzTxt,
          tone: oversoldExemptCol[i] >= 1 ? "bull" : Number.isFinite(s5P[i]) && s5P[i] >= 1.2 ? "bear" : "neutral",
          note: "仅使用 T-1 已收盘 K 线，零当日收盘偷看",
        });
      }
      if (Number.isFinite(gapRet[i])) {
        const gp = gapRet[i] * 100;
        items.push({
          symbol: "OPEN·T",
          label: "T 日集合竞价开盘跳空 (Open[T])",
          date: dates[i],
          close: rnd(opens[i], 2),
          display: rnd(opens[i], 2).toFixed(2),
          metric: `${fmtSigned(gp, 2)}% (GapZ ${fmtSigned(gapZ[i], 2)})`,
          tone: gapVetoCol[i] ? "bear" : "neutral",
          note: "入场成交价与 3d/5d 胜负判定唯一基准价",
        });
      }
      dayDetails[dates[i]] = items;
    }
  }

  const firstDay = dates.length ? dates[0] : null;
  const contexts = stockContexts(cfg, firstDay);
  const scoreCol = new Array(n).fill(null);
  for (let i = 0; i < n; i += 1) {
    if (Number.isFinite(composite[i])) {
      scoreCol[i] = rnd(Number.isFinite(usCompAligned[i]) ? usCompAligned[i] : composite[i], 4);
    }
  }

  const stagTxtLast = stagDaysLast === 0 ? "无横盘强退" : `${stagDaysLast}d滞涨退`;
  const rwSummary = {
    target_portfolio_vol_pct: rnd(tgtVol * 100, 1),
    single_stock_hard_cap_pct: rnd(maxCap * 100, 1),
    vol_budget_cap_pct: rnd(volCap * 100, 1),
    risk_budget_cap_pct: rnd(riskBudgetCap * 100, 1),
    quarter_kelly_pct: rnd(qKelly * 100, 1),
    active_cap_if_triggered_pct: rnd(activeCap * 100, 1),
    recommended_max_position_pct: rnd(recPos * 100, 1),
    stop_loss_pct: stopLossPct,
    breakeven_trigger_pct: breakevenTriggerPct,
    chandelier_trail_pct: chandelierTrailPct,
    stagnation_exit_days: stagDaysLast,
    regime_code: liveReg,
    regime_label: regimeLabel,
    regime_playbook: regimePlaybook,
    risk_budget_pct: 1.6,
    sector_cap_pct: 45.0,
    drift_tripped: false,
    summary_cn: `【${regimeLabel}】风控仓位上限 ≤${rnd(activeCap * 100, 0)}%（止损 -${rnd(stopLossPct, 1).toFixed(1)}% · 吊灯止盈 -${rnd(chandelierTrailPct, 1).toFixed(1)}% · ${stagTxtLast}${sectorRotation.rs_rank !== null && sectorRotation.rs_total >= 2 ? ` · 轮动 RS ${sectorRotation.rs_rank}/${sectorRotation.rs_total} ${sectorRotation.risk_status}` : ""}）`,
  };

  const hfSigNow = hfBuyFlags[lastI] ? "BUY" : hfSellFlags[lastI] ? "SELL" : "HOLD";
  const lfSigNow = lfBuyFlags[lastI] ? "BUY" : lfSellFlags[lastI] ? "SELL" : "HOLD";

  return {
    ok: true,
    slug,
    market_type: cfg.market_type,
    instrument: targetSym,
    symbol: targetSym,
    code: cfg.code,
    exchange: cfg.exchange,
    short_name: cfg.short_name,
    name: cfg.name,
    full_name: cfg.full_name,
    currency: cfg.currency,
    timezone: cfg.timezone,
    ipo_date: cfg.ipo_date ?? null,
    ipo_offer_price: cfg.ipo_offer_price ?? null,
    question: {
      horizon: HORIZON,
      text: `Pre-open cross-asset + broad ETF flow + T-1 trend/pullback → is ${cfg.name} close ${HORIZON} sessions from open above today's open (Open[T] → d3 Close[T+2] / d5 Close[T+4])?`,
      factors: [
        `Factor 1 — Overnight US 5-factor cross-asset risk appetite + ${cfg.us_lead_label} (< T closed)`,
        `Factor 2 — ${isHk ? "HK Tech 3033.HK washout & turnover Z20" : "National Team 4 broad-ETF share-of-turnover Z20 + SSEC washout"} (T-1 closed)`,
        `Factor 3 — Sector & peer 5-day lead-lag convergence (${cfg.peer_labels}, T-1 closed)`,
        "Factor 4 — Stock T-1 medium-term mean reversion + S5 & RSI oversold elasticity (T-1 closed)",
        "Factor 5 — Stock T-1 volume Z20, lower-wick/CLV absorption & Turn-of-Month liquidity window",
        "Guards — Veto BUY on US 10Y 5d ≥ +15bp, open gap GapZ > +1.25, T-1 high-stretch weak-vol, or IPO lockup window",
      ],
      rule: "100% pre-open (`< T` closed bars only) + day-T opening price `Open[T]` entry basis: settle 1–3d hit at `Close[T+2] > Open[T]` (green/red), 4–5d hit at `Close[T+4] > Open[T]` (amber/violet), and 5d miss/wrong guess at `Close[T+4] <= Open[T]` (grey).",
    },
    fetched_at: opts.fetchedAt ?? null,
    refresh: opts.refreshMeta || { fetched: false, updated: {}, errors: {} },
    intraday_preview: intradayPreview,
    first_session: firstDay,
    last_session: dates.length ? dates[dates.length - 1] : null,
    time: dates,
    open: opens.map((x) => rnd(x, 2)),
    high: highs.map((x) => rnd(x, 2)),
    low: lows.map((x) => rnd(x, 2)),
    close: closes.map((x) => rnd(x, 2)),
    volume: volumes,
    is_closed: isClosedCol,
    entry: entryCol,
    entry_at: entryAtCol,
    base_close: baseClose,
    close3: close3Col,
    close5: close5Col,
    hit3: hit3Col,
    outcome: outcomeCol,
    hit_1_3: hit13Col,
    hit_3_5: hit35Col,
    hit_1_5: hit15Col,
    sell_hit_1_3: sellHit13Col,
    sell_hit_3_5: sellHit35Col,
    sell_hit_1_5: sellHit15Col,
    target: targetCol,
    peak: peakCol,
    peak_at: peakAtCol,
    score: scoreCol,
    threshold: thresholdCol,
    sell_threshold: sellThresholdCol,
    flag: ruleBuyFlags,
    sell_flag: ruleSellFlags,
    us_date: usRefDates,
    components: {
      composite: compTrigCol,
      cal_cpi: calCpiCol,
      cal_nfp: calNfpCol,
      huijin_etf_buy: huijinBuyCol,
      ssec_vol_confirm: volConfirmCol,
      ssec_oversold_exempt: oversoldExemptCol,
      tnx_surge_veto: tnxVetoCol,
      stock_gap_veto: gapVetoCol,
      short_vol_resonance: shortResCol,
      sell_composite: sellCompCol,
    },
    contexts,
    summary: {
      all: hfAll,
      holdout: hfHold,
      rule_all: ruleAll,
      rule_holdout: ruleHold,
      holdout_from: holdoutFrom,
    },
    summary_sell: {
      all: hfSellAll,
      holdout: hfSellHold,
      rule_all: ruleSellAll,
      rule_holdout: ruleSellHold,
      holdout_from: holdoutFrom,
    },
    range_summary: rangeSummary,
    archetype_model: archObj
      ? {
          version: archBundle ? archBundle.version : "fallback",
          trained_on: archBundle ? archBundle.trained_on : null,
          trained_at: archBundle ? archBundle.trained_at : null,
          archetype: archName,
          label: archObj.label,
          short_label: archObj.short_label,
          selected_family: archObj.selected_family,
          alpha_linear: archObj.alpha_linear,
          lcb_lambda: archObj.lcb_lambda,
          oos_summary: archObj.oos_summary || null,
          top_factors: archObj.top_factors || null,
        }
      : null,
    sector_analysis: sectorAnalysis,
    peer_analysis: peerAnalysis,
    sector_rotation: sectorRotation,
    bands,
    reference: benchRefStats(hfBuyFlags),
    reference_rule: benchRefStats(ruleBuyFlags),
    champion: {
      model_version: archBundle ? archBundle.version : "stock-preopen-v6.2",
      architecture: archObj
        ? `GPU Pooled Sector Archetype [${archObj.short_label} · ${archObj.selected_family}] (Strictly <T Pre-Open, Zero Open[T] Peeking)`
        : "Unified Pre-Open (<T) Cross-Asset + Broad-ETF + T-1 Pullback/Microstructure Stationary Ensemble",
      p_up_5d: pUp5d,
      p_tp_5d: pTp5d,
      p_sniper_buy: pSniperBuy,
      buy_flag: hfBuyFlags,
      sell_flag: hfSellFlags,
      exit_flag: hfExitFlags,
      exit_reason: hfExitReasons,
      trim_flag: hfTrimFlags,
      pos_frac: hfPosFracCol,
      tail_trim_flag: tailTrimFlags,
      tail_pos_frac: tailPosFracCol,
      rot_entry_block: rotEntryBlockCol,
      rot_hold_weak: rotHoldWeakCol,
      portfolio_weight: portWeightCol,
      sniper_buy_flag: lfBuyFlags,
      sniper_sell_flag: lfSellFlags,
      ai_gate_mask: aiGateMaskCol,
      tail_model_version: tailBundle && !isHk ? tailBundle.model_version : null,
      tail_buy_flag: tailHfBuyFlags,
      tail_sell_flag: tailHfSellFlags,
      tail_exit_flag: tailExitFlags,
      tail_exit_reason: tailExitReasons,
      tail_portfolio_weight: tailPortWeightCol,
      tail_sniper_buy_flag: tailLfBuyFlags,
      tail_sniper_sell_flag: tailLfSellFlags,
      tail_micro_z: tailMicroZCol,
      tail_limit_up_skip: tailLimUpCol,
      tail_dyn_weight: tailDynWeightCol,
      regime_code: regimeCodeCol,
      exit_policy: { ...ADAPTIVE_EXIT_POLICY },
      tail_latest: {
        signal: tailHfBuyFlags[lastI] ? "BUY" : tailHfSellFlags[lastI] ? "SELL" : "HOLD",
        sniper_signal: tailLfBuyFlags[lastI] ? "BUY" : tailLfSellFlags[lastI] ? "SELL" : "HOLD",
        exit_flag: tailExitFlags[lastI],
        exit_reason: tailExitReasons[lastI],
        tail_micro_z: tailMicroZCol[lastI],
        limit_up_skip: tailLimUpCol[lastI],
        dyn_weight: tailDynWeightCol[lastI],
        portfolio_weight: tailPortWeightCol[lastI],
        model_version: tailBundle && !isHk ? tailBundle.model_version : null,
      },
      crash_risk_z: crashRiskZCol,
      crash_veto_flag: crashVetoCol,
      vol20_ann: vol20AnnCol,
      dyn_weight: dynWeightCol,
      oos_metrics: {
        holdout_from: holdoutFrom,
        hf_buy_signals: hfHold.signals,
        hf_buy_hits: hfHold.hits,
        hf_buy_misses: hfHold.misses,
        hf_buy_hit5: hfHold.hit,
        hf_buy_miss5: hfHold.miss,
        hf_buy_hit35: hfHold.hit35,
        lf_buy_signals: lfHold.signals,
        lf_buy_hit5: lfHold.hit,
        sniper_buy_tp_hit: lfHold.hit35,
      },
      latest: {
        date: dates[lastI],
        blind: blindLive,
        blind_reasons: blindReasons,
        signal: hfSigNow,
        high_freq_signal: hfSigNow,
        low_freq_signal: lfSigNow,
        p_up_5d: pUp5d[lastI],
        p_tp_5d: pTp5d[lastI],
        p_sniper_buy: pSniperBuy[lastI],
        risk_wall: rwSummary,
      },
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
      tnx_surge_veto: Boolean(tnxVetoCol[lastI]),
      open_gap_or_stretch_veto: Boolean(gapVetoCol[lastI]),
      low_vol_breakout_veto: Boolean(lowVolBoPreCol[lastI]),
      low_vol_breakout_tail_veto: Boolean(lowVolBoBar[lastI]),
      lockup_veto: Boolean(lockupFlags[lastI]),
      next_lockup: nextLk,
    },
    risk_wall: rwSummary,
    factors: factorBreakdown,
    day_details: dayDetails,
    latest: {
      date: dates[lastI],
      open: rnd(opens[lastI], 2),
      high: rnd(highs[lastI], 2),
      low: rnd(lows[lastI], 2),
      close: rnd(closes[lastI], 2),
      volume: volumes[lastI],
      us_date: usRefDates[lastI],
      score: scoreCol[lastI],
      composite: scoreCol[lastI],
      threshold: thresholdCol[lastI],
      sell_threshold: sellThresholdCol[lastI],
      prob_up_5d: pUp5d[lastI],
      p_tp_5d: pTp5d[lastI],
      flag: ruleBuyFlags[lastI],
      sell_flag: ruleSellFlags[lastI],
      buy_flag: hfBuyFlags[lastI],
      hf_sell_flag: hfSellFlags[lastI],
      lf_buy_flag: lfBuyFlags[lastI],
      lf_sell_flag: lfSellFlags[lastI],
      ann_vol_pct: rnd(annVol * 100, 1),
      rsi14: Number.isFinite(rsiP[lastI]) ? rnd(rsiP[lastI], 1) : null,
      vol_z20: Number.isFinite(volZ20[lastI]) ? rnd(volZ20[lastI], 2) : null,
      is_closed: Boolean(isClosedCol[lastI]),
    },
  };
}
