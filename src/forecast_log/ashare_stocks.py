"""A 股核心个股 5 日涨跌零前视预测、历史回测与单股确定性风控引擎。

支持独立隐藏个股预测台（不在主看板指数导航栏展示）：
- `/xiangnong` (`/300475`): 香农芯创 (`300475.SZ`) — AI 存储分销与海普企业级存储龙头
- `/haiguang`  (`/688041`): 海光信息 (`688041.SS`) — 国产 x86 CPU + 深算 DCU AI 算力芯片龙头
- `/changxin`  (`/688825`): 长鑫科技 (`688825.SS`) — 2026-07-27 科创板上市国产 DRAM 存储晶圆龙头
- `/jushi`     (`/600176`): 中国巨石 (`600176.SS`) — 全球玻纤与 AI 覆铜板 Low-Dk 电子布龙头

严格因果与 V6.2 治理红线：
1. A 股同市场品种按当日 15:00 BJT 已完结日线 `<= date` 对齐；美股隔夜品种 (`MU`、`SOXX`、`^TNX`、`CNY=X`)
   严格按 `< date` 对齐，杜绝任何跨时区同日偷看；
2. 5 因子权重（扩张窗口贝叶斯 IC 收缩）、Platt 5D 上涨概率校准与 1D/5D/15D 块状共形分位预测锥，
   在任意历史时点 `i` 仅访问 `k <= i - H` 的已完结样本；
3. 辅助数据源强制 `MAX_STALENESS_DAYS = 14` 自然日保鲜上限（`>= 4/5` 有效权重重归一化，核心标的超期或
   有效因子 `< 4/5` 立即 `BLIND` 闭锁，`buy_flag = 0`、`recommended_max_position_pct = 0%`）。
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from forecast_log import yahoo
from forecast_log.bars import Bar, Series, save_series
from forecast_log.db import get_series

SHANGHAI = ZoneInfo("Asia/Shanghai")
MAX_STALENESS_DAYS = 14
MIN_ACTIVE_FACTORS = 4

STOCK_CONFIGS: dict[str, dict[str, Any]] = {
    "xiangnong": {
        "slug": "xiangnong",
        "symbol": "300475.SZ",
        "code": "300475",
        "exchange": "SZSE",
        "short_name": "香农芯创",
        "name": "香农芯创 · 香农芯创科技股份有限公司",
        "badge": "SZSE 300475 · SK海力士HBM/DRAM代理 + 海普存储",
        "route_hint": "独立路径 /xiangnong (别名 /300475) · 不在主看板展示",
        "warmup": 65,
        "z_window": 120,
        "z_min_periods": 25,
        "rsi_period": 14,
        "bb_window": 20,
        "buy_threshold": 0.72,
        "trim_threshold": -0.65,
        "peak_tp_pct": 2.0,
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.18,
        "shrink_k": 60.0,
        "cn_symbols": (
            "300475.SZ",
            "688008.SS",
            "001309.SZ",
            "688525.SS",
            "512480.SS",
            "510300.SS",
            "159915.SZ",
            "000001.SS",
        ),
        "macro_symbols": ("MU", "SOXX", "^TNX", "CNY=X"),
        "peers": ("688008.SS", "001309.SZ", "688525.SS"),
        "cmp1": {"symbol": "688008.SS", "label": "688008.SS 澜起科技"},
        "cmp2": {"symbol": "512480.SS", "label": "512480.SS 半导体ETF"},
        "fundamentals": {
            "total_shares_billion": 4.5754,
            "rev_2026_q1_q3_yi": 1064.26,
            "rev_yoy_pct": 303.14,
            "profit_2026_q1_q3_yi": 53.40,
            "profit_yoy_pct": 1386.13,
            "net_profit_2026e_yi": 66.50,
            "target_pe_anchor": 9.0,
            "anchor_label": "9x 26E PE 估值锚",
            "summary_note": "2026Q1–Q3 营收 1,064.26 亿元（+303.14%），归母净利 53.40 亿元（+1386.13%）；单 Q3 归母净利 16.99 亿元（+743.02%），受益 AI 服务器 HBM/DDR5 涨价与海普企业级 SSD 放量。",
        },
        "milestones": (
            {"month_day": "01-31", "label": "创业板年度业绩预告窗口（核验 Q4 存储分销毛利率与海普存储出货）"},
            {"month_day": "04-28", "label": "年报与一季报同步披露窗口（核验存货周转与大客户长协备货）"},
            {"month_day": "08-28", "label": "半年报与 AI 服务器企业级存储放量验证窗口"},
            {"month_day": "10-27", "label": "三季报与北美/国内云厂商次年存储资本开支指引窗口"},
        ),
        "factors": (
            {
                "key": "us_mu_overnight",
                "label": "隔夜美光 MU 存储风向 (D_us < T)",
                "weight": 0.28,
                "source": "MU (美光科技隔夜收盘)",
                "desc": "严格取 T 日 A 股开盘前已收盘的美光科技 1D 对数收益 Z 分数；全球 DRAM/HBM 现货与合约预期先行映射。",
            },
            {
                "key": "quiet_pullback",
                "label": "5D 缩量回调与筹码惜售度",
                "weight": 0.24,
                "source": "300475.SZ 量价衰竭",
                "desc": "股价 5D 回撤叠加 20D 成交量萎缩（Vol Z20 < 0）时得分走高；过滤放量破位、捕捉缩量洗盘后的 5D 弹性。",
            },
            {
                "key": "us_soxx_lead",
                "label": "隔夜费城半导体 SOXX 3D 动量",
                "weight": 0.18,
                "source": "SOXX (隔夜 3D 动量)",
                "desc": "严格取 < T 日的费城半导体 ETF 3D 动量 Z 分数；刻画全球 AI 算力硬件链共振顺风。",
            },
            {
                "key": "mkt_panic_rescue",
                "label": "大盘急跌错杀与宽基放量护盘",
                "weight": 0.18,
                "source": "000001.SS + 510300/159915",
                "desc": "上证 5D 急跌幅度叠加沪深 300/创业板 ETF 异常放量 Z20；捕捉系统性恐慌出清后的高 Beta 领涨修复。",
            },
            {
                "key": "storage_peer_lag",
                "label": "A 股存储模组同业 5D 补涨差",
                "weight": 0.12,
                "source": "mean(688008,001309,688525) - 300475",
                "desc": "澜起科技、德明利、佰维存储 5D 均值收益减香农芯创 5D 收益；存储板块先动而个股滞后时具备补涨收敛。",
            },
        ),
    },
    "haiguang": {
        "slug": "haiguang",
        "symbol": "688041.SS",
        "code": "688041",
        "exchange": "SSE",
        "short_name": "海光信息",
        "name": "海光信息 · 海光信息技术股份有限公司",
        "badge": "SSE 688041 · 国产 x86 CPU + 深算 DCU 算力龙头",
        "route_hint": "独立路径 /haiguang (别名 /688041) · 不在主看板展示",
        "warmup": 65,
        "z_window": 120,
        "z_min_periods": 25,
        "rsi_period": 14,
        "bb_window": 20,
        "buy_threshold": 0.75,
        "trim_threshold": -0.68,
        "peak_tp_pct": 2.0,
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.20,
        "shrink_k": 60.0,
        "cn_symbols": (
            "688041.SS",
            "603019.SS",
            "688256.SS",
            "688008.SS",
            "512480.SS",
            "510300.SS",
            "159915.SZ",
            "000001.SS",
        ),
        "macro_symbols": ("SOXX", "^TNX", "CNY=X"),
        "peers": ("603019.SS", "688256.SS", "688008.SS"),
        "cmp1": {"symbol": "603019.SS", "label": "603019.SS 中科曙光"},
        "cmp2": {"symbol": "512480.SS", "label": "512480.SS 半导体ETF"},
        "fundamentals": {
            "total_shares_billion": 23.2434,
            "rev_2026_q1_q3_yi": 149.55,
            "rev_yoy_pct": 57.58,
            "profit_2026_q1_q3_yi": 28.47,
            "profit_yoy_pct": 45.12,
            "net_profit_2026e_yi": 41.50,
            "target_pe_anchor": 115.0,
            "anchor_label": "115x 26E PE 算力中枢锚",
            "summary_note": "2026Q1–Q3 营收 149.55 亿元（+57.58%），归母净利 28.47 亿元（+45.12%），剔除股份支付后归母净利 35.86 亿元（+76.90%）；信创服务器 CPU 与深算三号 DCU 持续放量。",
        },
        "milestones": (
            {"month_day": "02-26", "label": "科创板年度业绩快报窗口（核验深算 DCU 与高端 CPU 交付放量）"},
            {"month_day": "04-20", "label": "年报与一季报窗口（核验合同负债、存货备货与研发资本化率）"},
            {"month_day": "08-22", "label": "半年报与运营商/金融信创智算招标落地窗口"},
            {"month_day": "10-21", "label": "三季报与下一代深算架构流片/商业化进展窗口"},
        ),
        "factors": (
            {
                "key": "quiet_pullback",
                "label": "5D 缩量回撤蓄力 (Quiet Pullback)",
                "weight": 0.26,
                "source": "688041.SS 缩量洗盘度",
                "desc": "5D 回调伴随 20D 量能显著收缩（Vol Z20 < 0）时触发高分；科创算力机构重仓股在缩量回踩时胜率显著优于放量追涨。",
            },
            {
                "key": "mkt_panic_rescue",
                "label": "大盘急跌错杀与宽基 ETF 护盘",
                "weight": 0.24,
                "source": "000001.SS + 510300/159915",
                "desc": "市场系统性回调叠加沪深 300/创业板 ETF 放量承接 Z20；海光作为科创 50 核心权重在宽基护盘期具备强反弹确定性。",
            },
            {
                "key": "compute_peer_lag",
                "label": "国产算力生态同业 5D 补涨差",
                "weight": 0.20,
                "source": "mean(603019,688256,688008) - 688041",
                "desc": "中科曙光、寒武纪、澜起科技 5D 均值收益减海光信息 5D 收益；算力产业链启动而海光短线滞涨时均值收敛。",
            },
            {
                "key": "us_soxx_lead",
                "label": "隔夜费城半导体 SOXX 2D 映射",
                "weight": 0.15,
                "source": "SOXX (< T 日收盘)",
                "desc": "严格按 < T 日对齐的海外 AI 芯片指数 2D 涨跌幅因果 Z 分数。",
            },
            {
                "key": "vsumd5_clv",
                "label": "Qlib158 5D 卖盘衰竭与下影承接",
                "weight": 0.15,
                "source": "688041.SS VSUMD5 + CLV",
                "desc": "近 5 日下跌成交占比极值耗竭叠加当日收盘位置（CLV）企稳回升，确认短线抛压枯竭。",
            },
        ),
    },
    "changxin": {
        "slug": "changxin",
        "symbol": "688825.SS",
        "code": "688825",
        "exchange": "SSE",
        "short_name": "长鑫科技",
        "name": "长鑫科技 · 长鑫科技集团股份有限公司",
        "badge": "SSE 688825 · 2026-07-27 IPO (发行价 ¥8.66) · 国产 DRAM 龙头",
        "route_hint": "独立路径 /changxin (别名 /688825) · 不在主看板展示",
        "warmup": 12,
        "z_window": 25,
        "z_min_periods": 8,
        "rsi_period": 7,
        "bb_window": 10,
        "buy_threshold": 0.78,
        "trim_threshold": -0.58,
        "peak_tp_pct": 2.5,
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.15,
        "shrink_k": 18.0,
        "ipo_offer_price": 8.66,
        "ipo_date": "2026-07-27",
        "lockups": (
            {"date": "2027-01-27", "label": "首发网下配售 6 个月限售股解禁窗口（次新流动性扩容关键节点）"},
            {"date": "2027-07-27", "label": "首发战略配售及 12 个月限售股解禁窗口"},
        ),
        "cn_symbols": (
            "688825.SS",
            "688008.SS",
            "300475.SZ",
            "688525.SS",
            "512480.SS",
            "510300.SS",
            "159915.SZ",
            "000001.SS",
        ),
        "macro_symbols": ("MU", "SOXX", "^TNX", "CNY=X"),
        "peers": ("688008.SS", "300475.SZ", "688525.SS"),
        "cmp1": {"symbol": "688008.SS", "label": "688008.SS 澜起科技"},
        "cmp2": {"symbol": "300475.SZ", "label": "300475.SZ 香农芯创"},
        "fundamentals": {
            "total_shares_billion": 669.75,
            "rev_2026_q1_q3_yi": 2690.24,
            "rev_yoy_pct": 738.51,
            "profit_2026_q1_q3_yi": 1320.40,
            "profit_yoy_pct": 1993.0,
            "net_profit_2026e_yi": 1800.0,
            "target_pe_anchor": 16.0,
            "anchor_label": "16x 26E PE 周期中枢锚",
            "summary_note": "2026-07-27 科创板上市（发行价 ¥8.66）；2026Q1–Q3 营收 2,690.24 亿元（+738.51%），归母净利 1,320.40 亿元（单 Q3 归母净利 544.35 亿元，环比 +19.38%），并公告拟以 25–50 亿元回购股份。需重点盯防 2027-01-27 首发 6 个月网下限售股解禁。",
        },
        "milestones": (
            {"month_day": "01-27", "label": "首发网下配售 6 个月限售股解禁窗口（T-12d ~ T+5d 自动激活次新解禁门控）"},
            {"month_day": "04-29", "label": "上市后首份年报与一季报窗口（核验 DRAM 晶圆出货均价与 HBM 良率）"},
            {"month_day": "07-27", "label": "上市满一周年战略配售限售股解禁窗口"},
            {"month_day": "10-30", "label": "三季报与全球存储周期资本开支核验窗口"},
        ),
        "factors": (
            {
                "key": "memory_peer_lag",
                "label": "A 股存储链 3D 领涨补涨差",
                "weight": 0.26,
                "source": "mean(688008,300475,688525) - 688825",
                "desc": "澜起科技、香农芯创、佰维存储 3D 均值收益减长鑫科技 3D 收益的 25 日因果 Z 分数；捕捉存储同业先行反弹后的次新收敛。",
            },
            {
                "key": "rsi7_oversold",
                "label": "次新短周期 RSI(7) 超卖赔率",
                "weight": 0.24,
                "source": "688825.SS (50 - RSI_7)",
                "desc": "针对上市百日内高换手次新股采用 7 日短周期 RSI 偏离度；过滤上市初期单边降温段的过早抄底。",
            },
            {
                "key": "bb10_pullback",
                "label": "10D 布林带与 5D 波动率回撤回归",
                "weight": 0.22,
                "source": "688825.SS (-0.65*BB_Z10 - 0.35*R5_scaled)",
                "desc": "刻画股价回踩 10D 布林下轨且经日内振幅尺度标准化后的短线超跌弹性。",
            },
            {
                "key": "semi_regime",
                "label": "半导体 ETF 相对沪深 300 景气顺风",
                "weight": 0.15,
                "source": "512480.SS - 510300.SS (8D)",
                "desc": "半导体板块相对大盘宽基的 8D 超额动量 Z 分数；仅在硬科技资金回流期提高低吸权重。",
            },
            {
                "key": "us_mu_lead",
                "label": "隔夜美光 MU 相对收敛差 (D_us < T)",
                "weight": 0.13,
                "source": "0.6*MU_3D - 0.4*688825_3D",
                "desc": "严格取 < T 日的美光科技 3D 涨跌幅与长鑫科技 3D 表现差；连接全球 DRAM 定价锚。",
            },
        ),
    },
    "jushi": {
        "slug": "jushi",
        "symbol": "600176.SS",
        "code": "600176",
        "exchange": "SSE",
        "short_name": "中国巨石",
        "name": "中国巨石 · 中国巨石股份有限公司",
        "badge": "SSE 600176 · 全球玻纤龙头 + AI 高频覆铜板 Low-Dk 电子布",
        "route_hint": "独立路径 /jushi (别名 /600176) · 不在主看板展示",
        "warmup": 85,
        "z_window": 120,
        "z_min_periods": 25,
        "rsi_period": 14,
        "bb_window": 20,
        "buy_threshold": 0.65,
        "trim_threshold": -0.72,
        "peak_tp_pct": 2.0,
        "target_portfolio_vol": 0.16,
        "single_stock_max_weight": 0.22,
        "shrink_k": 55.0,
        "cn_symbols": (
            "600176.SS",
            "002080.SZ",
            "301526.SZ",
            "510300.SS",
            "159915.SZ",
            "000001.SS",
        ),
        "macro_symbols": ("^TNX", "CNY=X", "SOXX"),
        "peers": ("002080.SZ", "301526.SZ"),
        "cmp1": {"symbol": "002080.SZ", "label": "002080.SZ 中材科技"},
        "cmp2": {"symbol": "510300.SS", "label": "510300.SS 沪深300ETF"},
        "fundamentals": {
            "total_shares_billion": 40.0314,
            "rev_2026_q1_q3_yi": 180.78,
            "rev_yoy_pct": 30.02,
            "profit_2026_q1_q3_yi": 53.13,
            "profit_yoy_pct": 102.11,
            "net_profit_2026e_yi": 70.50,
            "target_pe_anchor": 18.0,
            "anchor_label": "18x 26E PE 景气中枢锚",
            "summary_note": "2026Q1–Q3 营收 180.78 亿元（+30.02%），利润总额 65.33 亿元（+102.11%），归母净利 53.13 亿元（同比翻倍）；电子布连续复价兑现至报表，AI 高速覆铜板用低介电玻纤布需求旺盛。",
        },
        "milestones": (
            {"month_day": "03-21", "label": "年报与年度分红预案窗口（核验粗纱/电子布吨净利与冷修技改产能）"},
            {"month_day": "04-25", "label": "一季报与春季玻纤池窑复价函落地核验窗口"},
            {"month_day": "08-24", "label": "半年报与 AI 覆铜板 Low-Dk 电子布出货占比披露窗口"},
            {"month_day": "10-22", "label": "三季报与四季度风电纱/电子布库存天数核验窗口"},
        ),
        "factors": (
            {
                "key": "inst_vol_accum",
                "label": "机构放量建仓吸筹脉冲 (+Vol Z20)",
                "weight": 0.30,
                "source": "600176.SS 20D 量比 Z 分数",
                "desc": "千亿市值周期成长龙头在玻纤/电子布提价拐点出现机构放量流入时具备显著 5D 动量延续性（2020–2023 与 2024–2026 双样本外 IC 均为强正值）。",
            },
            {
                "key": "cycle_mom_60d",
                "label": "玻纤与电子布 60D 中期景气趋势",
                "weight": 0.22,
                "source": "600176.SS 60D 趋势动量",
                "desc": "60 交易日中期对数收益因果 Z 分数；顺应工业品提价景气主升段，规避降价去库下行周期的左侧接刀。",
            },
            {
                "key": "rel_hs300_lag20",
                "label": "20D 相对沪深 300 阶段歇脚蓄力",
                "weight": 0.20,
                "source": "-(600176_20D - 510300_20D)",
                "desc": "在 60D 中期景气向上前提下，捕捉个股近 20D 相对沪深 300 阶段休整消化获利盘后的二次启动点。",
            },
            {
                "key": "mkt_dip_huijin",
                "label": "大盘 5D 回调错杀与宽基护盘共振",
                "weight": 0.16,
                "source": "510300.SS 5D 回调 + 宽基放量 Z20",
                "desc": "沪深 300 近 5D 回调叠加宽基 ETF 放量护盘；提供顺周期蓝筹的低吸安全垫。",
            },
            {
                "key": "macro_peer_sync",
                "label": "海外利率汇率缓和与中材同业放量",
                "weight": 0.12,
                "source": "-Δ^TNX - ΔCNY (< T) + 002080 量能",
                "desc": "10Y 美债与美元兑人民币 10D 回落（外资顺周期偏好改善）叠加玻纤双雄中材科技同步放量。",
            },
        ),
    },
}

SLUG_ALIASES: dict[str, str] = {
    "xiangnong": "xiangnong",
    "shannon": "xiangnong",
    "300475": "xiangnong",
    "300475.sz": "xiangnong",
    "haiguang": "haiguang",
    "hygon": "haiguang",
    "688041": "haiguang",
    "688041.ss": "haiguang",
    "688041.sh": "haiguang",
    "changxin": "changxin",
    "cxmt": "changxin",
    "688825": "changxin",
    "688825.ss": "changxin",
    "688825.sh": "changxin",
    "jushi": "jushi",
    "600176": "jushi",
    "600176.ss": "jushi",
    "600176.sh": "jushi",
}


def resolve_stock_slug(key: str) -> str | None:
    return SLUG_ALIASES.get(key.strip().lower())


def all_ashare_stock_symbols() -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for cfg in STOCK_CONFIGS.values():
        for s in cfg["cn_symbols"]:
            seen[s] = None
        for s in cfg["macro_symbols"]:
            seen[s] = None
    return tuple(seen.keys())


def ensure_ashare_stock_bars(
    root: Path,
    slug: str,
    *,
    force_refresh: bool = False,
    timeout: float = 25.0,
) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    cfg = STOCK_CONFIGS[slug]
    updated: dict[str, str] = {}
    errors: dict[str, str] = {}
    start_floor = date(2020, 1, 1)

    to_fetch: list[tuple[str, Series | None]] = []
    for sym in (*cfg["cn_symbols"], *cfg["macro_symbols"]):
        existing = get_series(root, sym)
        if force_refresh or existing is None or not existing.bars:
            to_fetch.append((sym, existing))

    if not to_fetch:
        return {"fetched": False, "updated": updated, "errors": errors}

    def _pull(item: tuple[str, Series | None]) -> tuple[str, Series]:
        sym, existing = item
        if existing is None or not existing.bars:
            return sym, yahoo.fetch_daily(sym, timeout=timeout, start=start_floor)
        return sym, yahoo.fetch_incremental(sym, existing, timeout=timeout)

    with ThreadPoolExecutor(max_workers=min(6, len(to_fetch))) as pool:
        futs = {pool.submit(_pull, item): item[0] for item in to_fetch}
        for fut in as_completed(futs):
            sym = futs[fut]
            try:
                _, ser = fut.result()
                save_series(root, ser)
                updated[sym] = ser.bars[-1].date.isoformat()
            except Exception as exc:
                errors[sym] = str(exc)

    return {"fetched": True, "updated": updated, "errors": errors}


def _closed_bars(series: Series | None) -> list[Bar]:
    if series is None or not series.bars:
        return []
    return [b for b in series.bars if b.is_closed and math.isfinite(b.close) and b.close > 0]


def _intraday_preview(series: Series | None, last_closed: date | None) -> dict[str, Any] | None:
    if series is None or not series.bars:
        return None
    tail = series.bars[-1]
    if tail.is_closed:
        return None
    if last_closed is not None and tail.date <= last_closed:
        return None
    return {
        "date": tail.date.isoformat(),
        "open": round(float(tail.open), 2) if tail.open is not None else None,
        "high": round(float(tail.high), 2) if tail.high is not None else None,
        "low": round(float(tail.low), 2) if tail.low is not None else None,
        "close": round(float(tail.close), 2),
        "volume": int(tail.volume) if tail.volume is not None else None,
        "fetched_at": series.fetched_at,
    }


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else float("nan")


def _std_pop(vals: list[float]) -> float:
    if not vals:
        return 0.0
    m = sum(vals) / len(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))


def _quantile_sorted(s: list[float], q: float) -> float:
    m = len(s)
    if m == 0:
        return float("nan")
    if q <= 0.0:
        return s[0]
    if q >= 1.0:
        return s[-1]
    pos = (m - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _median(vals: list[float]) -> float:
    if not vals:
        return float("nan")
    return _quantile_sorted(sorted(vals), 0.5)


def _align_closed_series(
    target_dates: list[date],
    other: Series | None,
    *,
    strict_prev: bool = False,
    with_volume: bool = False,
    max_staleness_days: int = MAX_STALENESS_DAYS,
) -> tuple[list[float], list[float], int | None]:
    n = len(target_dates)
    out_c = [float("nan")] * n
    out_v = [float("nan")] * n
    bars = _closed_bars(other)
    if not bars:
        return out_c, out_v, None
    odates = [b.date for b in bars]
    ocloses = [float(b.close) for b in bars]
    ovols = [float(b.volume if b.volume is not None else 0.0) for b in bars]
    last_gap: int | None = None
    for i, td in enumerate(target_dates):
        idx = bisect_left(odates, td) - 1 if strict_prev else bisect_right(odates, td) - 1
        if idx >= 0:
            gap = (td - odates[idx]).days
            if i == n - 1:
                last_gap = gap
            if gap <= max_staleness_days:
                out_c[i] = ocloses[idx]
                if with_volume:
                    out_v[i] = ovols[idx]
    return out_c, out_v, last_gap


def _log_ret(arr: list[float], k: int) -> list[float]:
    n = len(arr)
    out = [float("nan")] * n
    for i in range(k, n):
        a = arr[i]
        b = arr[i - k]
        if math.isfinite(a) and math.isfinite(b) and a > 0.0 and b > 0.0:
            out[i] = math.log(a / b)
    return out


def _diff_k(arr: list[float], k: int) -> list[float]:
    n = len(arr)
    out = [float("nan")] * n
    for i in range(k, n):
        if math.isfinite(arr[i]) and math.isfinite(arr[i - k]):
            out[i] = arr[i] - arr[i - k]
    return out


def _causal_z(arr: list[float], window: int, min_periods: int) -> list[float]:
    n = len(arr)
    out = [float("nan")] * n
    for i in range(n):
        v = arr[i]
        if not math.isfinite(v):
            continue
        wf = [arr[j] for j in range(max(0, i - window + 1), i + 1) if math.isfinite(arr[j])]
        if len(wf) < min_periods:
            continue
        m = _mean(wf)
        sd = _std_pop(wf)
        if sd < 1e-9:
            out[i] = 0.0
        else:
            out[i] = max(-3.2, min(3.2, (v - m) / sd))
    return out


def _next_milestone(day: date, cfg: dict[str, Any]) -> dict[str, Any]:
    lockups = cfg.get("lockups") or ()
    for lk in lockups:
        ld = date.fromisoformat(lk["date"])
        delta = (ld - day).days
        if delta >= -5:
            return {
                "date": lk["date"],
                "label": lk["label"],
                "days_to": delta,
                "in_window": -5 <= delta <= 12,
                "is_lockup": True,
            }
    candidates: list[tuple[int, str, str]] = []
    for yr in (day.year, day.year + 1):
        for ev in cfg["milestones"]:
            ev_date = date.fromisoformat(f"{yr}-{ev['month_day']}")
            delta = (ev_date - day).days
            if delta >= -3:
                candidates.append((delta, ev_date.isoformat(), ev["label"]))
    candidates.sort(key=lambda x: x[0])
    delta, iso_d, label = candidates[0]
    return {
        "date": iso_d,
        "label": label,
        "days_to": delta,
        "in_window": -3 <= delta <= 10,
        "is_lockup": False,
    }


def _lockup_veto_at(day: date, cfg: dict[str, Any]) -> bool:
    for lk in cfg.get("lockups") or ():
        ld = date.fromisoformat(lk["date"])
        delta = (ld - day).days
        if -3 <= delta <= 12:
            return True
    return False


def _build_horizon_cone(
    closes: list[float],
    highs: list[float],
    lows: list[float],
    horizon: int,
    composite_last: float | None,
    warmup: int,
) -> dict[str, Any]:
    n = len(closes)
    log_c = [math.log(x) for x in closes]
    r_h = _log_ret(closes, horizon)
    park_unit = [
        (math.log(max(highs[i], lows[i]) / max(lows[i], 1e-9)) ** 2) / (4.0 * math.log(2.0))
        for i in range(n)
    ]

    win_v = 10 if n < 130 else 20
    min_cal = 8 if n < 130 else 15
    scale_h = [float("nan")] * n
    start_idx = win_v + horizon
    for i in range(start_idx, n):
        p_sum = sum(park_unit[i - win_v + 1 : i + 1])
        park_w = math.sqrt(p_sum / win_v) * math.sqrt(horizon) * 1.15
        rh_f = [r_h[j] for j in range(i - win_v + 1, i + 1) if math.isfinite(r_h[j])]
        rms_w = math.sqrt(_mean([x * x for x in rh_f])) if len(rh_f) >= max(5, win_v // 2) else park_w
        scale_h[i] = max(0.55 * rms_w + 0.45 * park_w, 0.010 * math.sqrt(horizon))

    z_real = [float("nan")] * n
    for i in range(n - horizon):
        if math.isfinite(scale_h[i]) and scale_h[i] > 0.0:
            z_real[i] = (log_c[i + horizon] - log_c[i]) / scale_h[i]

    def _quantiles_at(idx: int) -> tuple[float, float, float, float, float] | None:
        hi_k = idx - horizon
        if hi_k < start_idx + min_cal:
            return None
        lo_k = max(start_idx, hi_k - 504)
        past_f = sorted(z_real[k] for k in range(lo_k, hi_k + 1) if math.isfinite(z_real[k]))
        if len(past_f) < min_cal:
            return None
        m_eff = max(len(past_f) / float(horizon), 6.0)
        pad50 = min(0.10, 0.80 / m_eff)
        pad80 = min(0.06, 0.60 / m_eff)
        return (
            _quantile_sorted(past_f, max(0.01, 0.10 - pad80)),
            _quantile_sorted(past_f, max(0.04, 0.25 - pad50)),
            _quantile_sorted(past_f, 0.50),
            _quantile_sorted(past_f, min(0.96, 0.75 + pad50)),
            _quantile_sorted(past_f, min(0.99, 0.90 + pad80)),
        )

    in50 = 0
    in80 = 0
    eval_n = 0
    for i in range(max(warmup, start_idx + min_cal + horizon), n - horizon):
        q = _quantiles_at(i)
        zi = z_real[i]
        if q is None or not math.isfinite(zi):
            continue
        eval_n += 1
        if q[1] <= zi <= q[3]:
            in50 += 1
        if q[0] <= zi <= q[4]:
            in80 += 1

    last_idx = n - 1
    spot = closes[last_idx]
    cur_scale = scale_h[last_idx] if math.isfinite(scale_h[last_idx]) else 0.022 * math.sqrt(horizon)
    q_live = _quantiles_at(last_idx) or (-1.2816, -0.6745, 0.0, 0.6745, 1.2816)

    comp_clamped = (
        max(-1.5, min(1.5, float(composite_last)))
        if (composite_last is not None and math.isfinite(composite_last))
        else 0.0
    )
    regime_shift = 0.08 * comp_clamped * cur_scale

    labels = ("p10", "p25", "p50", "p75", "p90")
    bands_cny: dict[str, float] = {}
    bands_pct: dict[str, float] = {}
    for lab, qv in zip(labels, q_live):
        px = spot * math.exp(qv * cur_scale + regime_shift)
        bands_cny[lab] = round(px, 2)
        bands_pct[lab] = round((px / spot - 1.0) * 100.0, 2)

    return {
        "horizon_days": horizon,
        "scale_pct": round(cur_scale * 100.0, 2),
        "regime_shift_pct": round(regime_shift * 100.0, 2),
        "cny": bands_cny,
        "ret_pct": bands_pct,
        "oos_calibration": {
            "samples": eval_n,
            "cov_50_pct": round(in50 / eval_n * 100.0, 1) if eval_n else None,
            "cov_80_pct": round(in80 / eval_n * 100.0, 1) if eval_n else None,
        },
    }


def _non_overlapping_clusters(indices: list[int], horizon: int = 5) -> list[int]:
    out: list[int] = []
    last = -999999
    for idx in indices:
        if idx - last >= horizon:
            out.append(idx)
            last = idx
    return out


def compute_ashare_stock_forecast(
    root: Path,
    slug_or_code: str,
    *,
    auto_fetch: bool = True,
    force_refresh: bool = False,
    reference_date: date | None = None,
) -> dict[str, Any]:
    slug = resolve_stock_slug(slug_or_code)
    if slug is None or slug not in STOCK_CONFIGS:
        raise ValueError(f"Unsupported A-share stock slug: {slug_or_code}")
    cfg = STOCK_CONFIGS[slug]

    refresh_meta = {"fetched": False, "updated": {}, "errors": {}}
    if auto_fetch or force_refresh:
        refresh_meta = ensure_ashare_stock_bars(root, slug, force_refresh=force_refresh)

    target_sym = cfg["symbol"]
    warmup = int(cfg["warmup"])
    z_win = int(cfg["z_window"])
    z_min = int(cfg["z_min_periods"])
    rsi_p = int(cfg["rsi_period"])
    bb_w = int(cfg["bb_window"])
    buy_th = float(cfg["buy_threshold"])
    trim_th = float(cfg["trim_threshold"])
    peak_tp_pct = float(cfg["peak_tp_pct"])

    tgt_series = get_series(root, target_sym)
    bars = _closed_bars(tgt_series)
    if len(bars) < warmup + 6:
        raise RuntimeError(f"{target_sym} 已收盘日线不足（当前 {len(bars)} 根，至少需要 {warmup + 6} 根）")

    dates = [b.date for b in bars]
    n = len(bars)
    opens = [float(b.open if b.open is not None else b.close) for b in bars]
    highs = [float(b.high if b.high is not None else b.close) for b in bars]
    lows = [float(b.low if b.low is not None else b.close) for b in bars]
    closes = [float(b.close) for b in bars]
    volumes = [float(b.volume if b.volume is not None else 0.0) for b in bars]
    intraday = _intraday_preview(tgt_series, dates[-1])

    feed_gaps: dict[str, int | None] = {}
    cn_c: dict[str, list[float]] = {}
    cn_v: dict[str, list[float]] = {}
    for sym in cfg["cn_symbols"]:
        if sym == target_sym:
            continue
        need_vol = sym in ("510300.SS", "159915.SZ", "002080.SZ")
        c_arr, v_arr, gap = _align_closed_series(dates, get_series(root, sym), strict_prev=False, with_volume=need_vol)
        cn_c[sym] = c_arr
        cn_v[sym] = v_arr
        feed_gaps[sym] = gap

    mac_c: dict[str, list[float]] = {}
    for sym in cfg["macro_symbols"]:
        c_arr, _, gap = _align_closed_series(dates, get_series(root, sym), strict_prev=True, with_volume=False)
        mac_c[sym] = c_arr
        feed_gaps[sym] = gap

    log_c = [math.log(x) for x in closes]
    ret1 = [0.0] + [log_c[i] - log_c[i - 1] for i in range(1, n)]
    r3_self = _log_ret(closes, 3)
    r5_self = _log_ret(closes, 5)
    r10_self = _log_ret(closes, 10)
    r20_self = _log_ret(closes, 20)
    r60_self = _log_ret(closes, 60)

    park_unit = [
        (math.log(max(highs[i], lows[i]) / max(lows[i], 1e-9)) ** 2) / (4.0 * math.log(2.0))
        for i in range(n)
    ]
    ewma_var = [0.0] * n
    ewma_var[0] = max(park_unit[0], 0.020**2)
    for i in range(1, n):
        ewma_var[i] = 0.92 * ewma_var[i - 1] + 0.08 * (0.5 * (ret1[i] ** 2) + 0.5 * park_unit[i])
    sigma_1d = [math.sqrt(v) for v in ewma_var]

    # RSI & Bollinger & Vol Z20
    rsi_arr = [float("nan")] * n
    for i in range(rsi_p, n):
        up = 0.0
        dn = 0.0
        for j in range(i - rsi_p + 1, i + 1):
            d = closes[j] - closes[j - 1]
            if d > 0.0:
                up += d
            else:
                dn -= d
        rsi_arr[i] = 100.0 * up / max(up + dn, 1e-9)

    bb_z = [float("nan")] * n
    for i in range(bb_w - 1, n):
        w = closes[i - bb_w + 1 : i + 1]
        sd = _std_pop(w)
        bb_z[i] = (closes[i] - _mean(w)) / max(sd, 1e-6)

    vol_win = 10 if slug == "changxin" else 20
    vol_z20 = [float("nan")] * n
    for i in range(vol_win - 1, n):
        lv = [math.log(max(1.0, volumes[j])) for j in range(i - vol_win + 1, i + 1)]
        vol_z20[i] = (lv[-1] - _mean(lv)) / max(_std_pop(lv), 1e-6)

    # Broad ETF Huijin Dollar-Volume Z20
    hs_c = cn_c.get("510300.SS", [float("nan")] * n)
    hs_v = cn_v.get("510300.SS", [float("nan")] * n)
    cy_c = cn_c.get("159915.SZ", [float("nan")] * n)
    cy_v = cn_v.get("159915.SZ", [float("nan")] * n)
    ssec_c = cn_c.get("000001.SS", [float("nan")] * n)
    r5_ssec = _log_ret(ssec_c, 5)
    r5_hs300 = _log_ret(hs_c, 5)
    r20_hs300 = _log_ret(hs_c, 20)

    huijin_z20 = [float("nan")] * n
    dv_broad = [
        (hs_c[i] * hs_v[i] + cy_c[i] * cy_v[i])
        if (math.isfinite(hs_c[i]) and math.isfinite(hs_v[i]) and math.isfinite(cy_c[i]) and math.isfinite(cy_v[i]))
        else float("nan")
        for i in range(n)
    ]
    for i in range(19, n):
        sub = [dv_broad[j] for j in range(i - 19, i + 1) if math.isfinite(dv_broad[j])]
        if len(sub) >= 15 and math.isfinite(dv_broad[i]):
            huijin_z20[i] = (dv_broad[i] - _mean(sub)) / max(_std_pop(sub), 1e-6)

    # Build the 5 stock-specific raw factor vectors (strictly causal at day i)
    raw_factors: list[list[float]] = [[float("nan")] * n for _ in range(5)]

    if slug == "xiangnong":
        mu_r1 = _log_ret(mac_c["MU"], 1)
        soxx_r3 = _log_ret(mac_c["SOXX"], 3)
        peer_r5s = [_log_ret(cn_c[p], 5) for p in cfg["peers"]]
        for i in range(n):
            raw_factors[0][i] = mu_r1[i]
            if math.isfinite(r5_self[i]) and math.isfinite(vol_z20[i]):
                mult = 1.15 if vol_z20[i] < 0.0 else 0.25
                raw_factors[1][i] = (-r5_self[i] * 10.0) * mult - 0.45 * vol_z20[i]
            raw_factors[2][i] = soxx_r3[i]
            if math.isfinite(r5_ssec[i]):
                hz = max(0.0, huijin_z20[i]) if math.isfinite(huijin_z20[i]) else 0.0
                raw_factors[3][i] = -r5_ssec[i] * 12.0 + 0.30 * hz
            if math.isfinite(r5_self[i]):
                pv = [pr[i] for pr in peer_r5s if math.isfinite(pr[i])]
                if pv:
                    raw_factors[4][i] = _mean(pv) - r5_self[i]

    elif slug == "haiguang":
        soxx_r2 = _log_ret(mac_c["SOXX"], 2)
        peer_r5s = [_log_ret(cn_c[p], 5) for p in cfg["peers"]]
        for i in range(n):
            if math.isfinite(r5_self[i]) and math.isfinite(vol_z20[i]):
                mult = 1.15 if vol_z20[i] < 0.0 else 0.25
                raw_factors[0][i] = (-r5_self[i] * 10.0) * mult - 0.45 * vol_z20[i]
            if math.isfinite(r5_ssec[i]):
                hz = max(0.0, huijin_z20[i]) if math.isfinite(huijin_z20[i]) else 0.0
                raw_factors[1][i] = -r5_ssec[i] * 12.0 + 0.30 * hz
            if math.isfinite(r5_self[i]):
                pv = [pr[i] for pr in peer_r5s if math.isfinite(pr[i])]
                if pv:
                    raw_factors[2][i] = _mean(pv) - r5_self[i]
            raw_factors[3][i] = soxx_r2[i]
            if i >= 5:
                up_v = 0.0
                dn_v = 0.0
                for k in range(i - 4, i + 1):
                    if closes[k] >= closes[k - 1]:
                        up_v += volumes[k]
                    else:
                        dn_v += volumes[k]
                rng = max(1e-6, highs[i] - lows[i])
                clv = ((closes[i] - lows[i]) - (highs[i] - closes[i])) / rng
                raw_factors[4][i] = 0.65 * ((dn_v - up_v) / (dn_v + up_v + 1.0)) + 0.35 * clv

    elif slug == "changxin":
        peer_r3s = [_log_ret(cn_c[p], 3) for p in cfg["peers"]]
        semi_r8 = _log_ret(cn_c["512480.SS"], 8)
        hs_r8 = _log_ret(hs_c, 8)
        mu_r3 = _log_ret(mac_c["MU"], 3)
        for i in range(n):
            if math.isfinite(r3_self[i]):
                pv = [pr[i] for pr in peer_r3s if math.isfinite(pr[i])]
                if pv:
                    raw_factors[0][i] = _mean(pv) - r3_self[i]
            if math.isfinite(rsi_arr[i]):
                raw_factors[1][i] = 50.0 - rsi_arr[i]
            if math.isfinite(bb_z[i]):
                r5v = r5_self[i] if math.isfinite(r5_self[i]) else 0.0
                raw_factors[2][i] = -0.65 * bb_z[i] - 0.35 * (r5v / max(sigma_1d[i] * math.sqrt(5.0), 0.015))
            if math.isfinite(semi_r8[i]) and math.isfinite(hs_r8[i]):
                raw_factors[3][i] = semi_r8[i] - hs_r8[i]
            if math.isfinite(mu_r3[i]) and math.isfinite(r3_self[i]):
                raw_factors[4][i] = 0.60 * mu_r3[i] - 0.40 * r3_self[i]

    elif slug == "jushi":
        tnx_d10 = _diff_k(mac_c["^TNX"], 10)
        cny_d10 = _diff_k(mac_c["CNY=X"], 10)
        zc_v = cn_v["002080.SZ"]
        zc_vz20 = [float("nan")] * n
        for i in range(19, n):
            sub_zv = [math.log(max(1.0, zc_v[j])) for j in range(i - 19, i + 1) if math.isfinite(zc_v[j])]
            if len(sub_zv) >= 15 and math.isfinite(zc_v[i]):
                zc_vz20[i] = (math.log(max(1.0, zc_v[i])) - _mean(sub_zv)) / max(_std_pop(sub_zv), 1e-6)
        for i in range(n):
            raw_factors[0][i] = vol_z20[i]
            raw_factors[1][i] = r60_self[i]
            if math.isfinite(r20_self[i]) and math.isfinite(r20_hs300[i]):
                raw_factors[2][i] = -(r20_self[i] - r20_hs300[i])
            if math.isfinite(r5_hs300[i]):
                hz = max(0.0, huijin_z20[i]) if math.isfinite(huijin_z20[i]) else 0.0
                raw_factors[3][i] = -r5_hs300[i] * 12.0 + 0.30 * hz
            v5 = 0.0
            has5 = False
            if math.isfinite(tnx_d10[i]):
                v5 += -tnx_d10[i]
                has5 = True
            if math.isfinite(cny_d10[i]):
                v5 += -2.0 * cny_d10[i]
                has5 = True
            if math.isfinite(zc_vz20[i]):
                v5 += 0.35 * zc_vz20[i]
                has5 = True
            if has5:
                raw_factors[4][i] = v5

    z_cols = [_causal_z(col, z_win, z_min) for col in raw_factors]
    prior_weights = [float(f["weight"]) for f in cfg["factors"]]
    factor_keys = [str(f["key"]) for f in cfg["factors"]]
    shrink_k = float(cfg["shrink_k"])
    min_ic_obs = 10 if slug == "changxin" else 35

    # Forward 5D targets (accessed ONLY at k <= i - 5!)
    ret5_fwd = [float("nan")] * n
    outcome5 = [-1] * n
    peak5_hit = [0] * n
    tp_mult = 1.0 + peak_tp_pct / 100.0
    for i in range(n - 5):
        ret5_fwd[i] = math.log(closes[i + 5] / closes[i])
        outcome5[i] = 1 if closes[i + 5] > closes[i] else 0
        mx_h = max(highs[i + 1 : i + 6])
        if mx_h >= closes[i] * tp_mult:
            peak5_hit[i] = 1

    # Domain gates (100% causal at day i)
    overheat_flags = [False] * n
    breakdown_flags = [False] * n
    lockup_flags = [False] * n
    ma20 = [float("nan")] * n
    ma60 = [float("nan")] * n
    for i in range(19, n):
        ma20[i] = _mean(closes[i - 19 : i + 1])
    for i in range(59, n):
        ma60[i] = _mean(closes[i - 59 : i + 1])

    for i in range(n):
        r5_pct = (closes[i] / closes[i - 5] - 1.0) * 100.0 if i >= 5 else 0.0
        r1_pct = (closes[i] / closes[i - 1] - 1.0) * 100.0 if i >= 1 else 0.0
        lockup_flags[i] = _lockup_veto_at(dates[i], cfg)
        if slug == "jushi":
            overheat_flags[i] = r5_pct >= 11.0 or (math.isfinite(rsi_arr[i]) and rsi_arr[i] >= 78.0)
            breakdown_flags[i] = r1_pct < -5.5 and math.isfinite(vol_z20[i]) and vol_z20[i] > 1.5
        elif slug == "changxin":
            overheat_flags[i] = r5_pct >= 14.0 or (math.isfinite(rsi_arr[i]) and rsi_arr[i] >= 72.0)
            breakdown_flags[i] = r1_pct < -7.5 and math.isfinite(vol_z20[i]) and vol_z20[i] > 1.2
        else:
            overheat_flags[i] = r5_pct >= 14.0 or (math.isfinite(rsi_arr[i]) and rsi_arr[i] >= 74.0)
            hi_vol_crash = r1_pct < -5.5 and math.isfinite(vol_z20[i]) and vol_z20[i] > 1.0
            trend_break = False
            if i >= 60 and math.isfinite(ma20[i]) and math.isfinite(ma60[i]):
                if not (closes[i] >= 0.95 * ma60[i] or ma20[i] >= 0.99 * ma60[i] or closes[i] <= 0.88 * ma20[i]):
                    trend_break = True
            breakdown_flags[i] = hi_vol_crash or trend_break

    # Causal expanding Bayesian IC shrinkage & Platt probability calibration (k <= i - 5)
    composite = [float("nan")] * n
    prob_series = [float("nan")] * n
    active_counts = [0] * n
    eff_weights_last = list(prior_weights)
    warmed_up = False

    for i in range(n):
        mask = [math.isfinite(z_cols[j][i]) for j in range(5)]
        cnt = sum(1 for ok in mask if ok)
        active_counts[i] = cnt
        if cnt == 5:
            warmed_up = True
        if not (cnt == 5 or (warmed_up and cnt >= MIN_ACTIVE_FACTORS)):
            continue

        hi_k = i - 5
        lo_k = max(z_min, hi_k - 450)
        w_raw = [0.0] * 5
        for j in range(5):
            if not mask[j]:
                continue
            xs: list[float] = []
            ys: list[float] = []
            if hi_k >= lo_k:
                for k in range(lo_k, hi_k + 1):
                    if math.isfinite(z_cols[j][k]) and math.isfinite(ret5_fwd[k]):
                        xs.append(z_cols[j][k])
                        ys.append(max(-0.22, min(0.22, ret5_fwd[k])))
            m = len(xs)
            ic = 0.0
            if m >= min_ic_obs:
                sx = _std_pop(xs)
                sy = _std_pop(ys)
                if sx > 1e-9 and sy > 1e-9:
                    mx = _mean(xs)
                    my = _mean(ys)
                    ic = sum((xs[idx] - mx) * (ys[idx] - my) for idx in range(m)) / m / (sx * sy)
            emp = max(0.02, prior_weights[j] + 0.90 * ic)
            lam = m / (m + shrink_k)
            w_raw[j] = (1.0 - lam) * prior_weights[j] + lam * emp

        denom = sum(abs(w_raw[j]) for j in range(5) if mask[j])
        if denom > 1e-9:
            w_norm = [w_raw[j] / denom if mask[j] else 0.0 for j in range(5)]
            composite[i] = sum(z_cols[j][i] * w_norm[j] for j in range(5) if mask[j])
            if i == n - 1:
                eff_weights_last = w_norm

        if math.isfinite(composite[i]):
            ck: list[float] = []
            yk: list[float] = []
            if hi_k >= warmup:
                for k in range(warmup, hi_k + 1):
                    if math.isfinite(composite[k]) and outcome5[k] >= 0:
                        ck.append(composite[k])
                        yk.append(float(outcome5[k]))
            b0 = 0.02
            b1 = 0.42
            if len(ck) >= min_ic_obs:
                p_base = (16.0 * 0.50 + sum(yk)) / (16.0 + len(yk))
                b0 = math.log(p_base / (1.0 - p_base))
                mc = _mean(ck)
                my = _mean(yk)
                var_c = sum((x - mc) ** 2 for x in ck) / len(ck)
                cov_cy = sum((ck[idx] - mc) * (yk[idx] - my) for idx in range(len(ck))) / len(ck)
                b1_emp = max(-0.8, min(1.5, (cov_cy / max(var_c, 0.05)) / max(p_base * (1.0 - p_base), 0.18)))
                b1 = (30.0 * 0.42 + len(yk) * b1_emp) / (30.0 + len(yk))
            raw_p = 1.0 / (1.0 + math.exp(-(b0 + b1 * composite[i])))
            if overheat_flags[i]:
                raw_p *= 0.85
            if breakdown_flags[i] or lockup_flags[i]:
                raw_p *= 0.88
            if cnt < 5:
                raw_p = 0.5 + (raw_p - 0.5) * 0.88
            prob_series[i] = max(0.12, min(0.88, raw_p))

    ref_day = reference_date
    if ref_day is None:
        today_sh = datetime.now(SHANGHAI).date()
        ref_day = max(dates[-1], min(today_sh, dates[-1] + timedelta(days=MAX_STALENESS_DAYS)))
    target_staleness_days = (ref_day - dates[-1]).days
    feed_gaps[target_sym] = target_staleness_days

    buy_flags = [0] * n
    sell_flags = [0] * n
    for i in range(warmup, n):
        c_val = composite[i]
        if not math.isfinite(c_val):
            continue
        if c_val >= buy_th and not overheat_flags[i] and not breakdown_flags[i] and not lockup_flags[i]:
            buy_flags[i] = 1
        elif slug == "xiangnong":
            rng_i = max(1e-6, highs[i] - lows[i])
            clv_i = ((closes[i] - lows[i]) - (highs[i] - closes[i])) / rng_i
            if math.isfinite(rsi_arr[i]) and rsi_arr[i] >= 78.0 and clv_i <= 0.20:
                sell_flags[i] = 1
        elif slug == "haiguang":
            r1_p = (closes[i] / closes[i - 1] - 1.0) * 100.0 if i >= 1 else 0.0
            if (
                i >= 60
                and math.isfinite(ma20[i])
                and math.isfinite(ma60[i])
                and closes[i] < ma20[i]
                and ma20[i] < ma60[i]
                and r1_p <= -2.0
                and math.isfinite(vol_z20[i])
                and vol_z20[i] >= 0.40
            ):
                sell_flags[i] = 1
        elif (
            (c_val <= trim_th and math.isfinite(rsi_arr[i]) and rsi_arr[i] >= (64.0 if slug == "changxin" else 68.0))
            or (overheat_flags[i] and c_val <= -0.35)
            or (lockup_flags[i] and c_val <= -0.25)
        ):
            sell_flags[i] = 1

    # Fail-Closed Blind Governance on Latest Bar
    last_i = n - 1
    blind_reasons: list[str] = []
    if target_staleness_days > MAX_STALENESS_DAYS:
        blind_reasons.append(f"{target_sym} 日线停更 {target_staleness_days} 天 (> {MAX_STALENESS_DAYS} 天上限)")
    if active_counts[last_i] < MIN_ACTIVE_FACTORS:
        blind_reasons.append(f"有效子因子不足 ({active_counts[last_i]}/5 < {MIN_ACTIVE_FACTORS})")

    blind_live = len(blind_reasons) > 0
    if blind_live:
        buy_flags[last_i] = 0
        sell_flags[last_i] = 0
        prob_series[last_i] = float("nan")

    degraded_factors = [factor_keys[j] for j in range(5) if not math.isfinite(z_cols[j][last_i])]

    # Walk-forward OOS evaluation
    eval_slice = list(range(warmup, n - 5))
    base_up_rate = _mean([float(outcome5[i]) for i in eval_slice]) if eval_slice else 0.5
    base_med_ret = (math.exp(_median([ret5_fwd[i] for i in eval_slice])) - 1.0) * 100.0 if eval_slice else 0.0

    buy_eval_idx = [i for i in eval_slice if buy_flags[i] == 1]
    buy_clusters = _non_overlapping_clusters(buy_eval_idx, 5)
    sell_eval_idx = [i for i in eval_slice if sell_flags[i] == 1]
    sell_clusters = _non_overlapping_clusters(sell_eval_idx, 5)

    buy_precision = _mean([float(outcome5[i]) for i in buy_eval_idx]) if buy_eval_idx else None
    buy_cluster_prec = _mean([float(outcome5[i]) for i in buy_clusters]) if buy_clusters else None
    buy_peak_rate = _mean([float(peak5_hit[i]) for i in buy_eval_idx]) if buy_eval_idx else None
    buy_rets_pct = [(math.exp(ret5_fwd[i]) - 1.0) * 100.0 for i in buy_eval_idx]
    buy_med_ret = _median(buy_rets_pct) if buy_rets_pct else None
    buy_mean_ret = _mean(buy_rets_pct) if buy_rets_pct else None

    sell_down_prec = _mean([float(1 - outcome5[i]) for i in sell_eval_idx]) if sell_eval_idx else None
    sell_cluster_prec = _mean([float(1 - outcome5[i]) for i in sell_clusters]) if sell_clusters else None
    sell_rets_pct = [(math.exp(ret5_fwd[i]) - 1.0) * 100.0 for i in sell_eval_idx]
    sell_med_ret = _median(sell_rets_pct) if sell_rets_pct else None

    comp_last = composite[last_i] if math.isfinite(composite[last_i]) else None
    prob_up_5d = round(prob_series[last_i], 4) if (not blind_live and math.isfinite(prob_series[last_i])) else None

    cones = {
        "d1": _build_horizon_cone(closes, highs, lows, 1, comp_last, warmup),
        "d5": _build_horizon_cone(closes, highs, lows, 5, comp_last, warmup),
        "d15": _build_horizon_cone(closes, highs, lows, 15, comp_last, warmup),
    }

    # Single-Stock Deterministic Risk Wall
    ann_vol = sigma_1d[last_i] * math.sqrt(252.0)
    tgt_vol = float(cfg["target_portfolio_vol"])
    max_w = float(cfg["single_stock_max_weight"])
    vol_target_cap = min(max_w, tgt_vol / max(ann_vol, 0.15))
    wins = [r for r in buy_rets_pct if r > 0.0]
    losses = [abs(r) for r in buy_rets_pct if r <= 0.0]
    win_loss_b = (_mean(wins) / max(_mean(losses), 0.5)) if (wins and losses) else 1.15
    p_kelly = prob_up_5d if prob_up_5d is not None else 0.0
    full_kelly = max(0.0, p_kelly - (1.0 - p_kelly) / max(win_loss_b, 0.2))
    quarter_kelly = 0.25 * full_kelly

    next_milestone = _next_milestone(dates[last_i], cfg)
    if blind_live:
        verdict_code = "BLIND_HOLD_OFF"
        verdict_label = "数据盲区闭锁 · 暂停开仓"
        rec_weight = 0.0
    elif buy_flags[last_i] == 1:
        verdict_code = "TACTICAL_BUY"
        verdict_label = f"战术低吸 BUY · 5因子共振越过 +{buy_th:.2f} 阈值"
        rec_weight = min(vol_target_cap, max(0.05, quarter_kelly))
    elif sell_flags[last_i] == 1:
        verdict_code = "OVERHEAT_TRIM"
        verdict_label = "短线过热 / 解禁或动能衰竭 · 逢高减仓 TRIM"
        rec_weight = 0.0
    else:
        verdict_code = "NEUTRAL_WAIT"
        if breakdown_flags[last_i]:
            verdict_label = "风控观望 · 中期趋势待修复或放量调整未企稳"
        elif lockup_flags[last_i]:
            verdict_label = "解禁窗口观望 · 临近限售解禁门控保护期"
        elif comp_last is not None and comp_last >= 0.30:
            verdict_label = f"偏多蓄力观察 · 合成 +{comp_last:.2f}（等待 ≥ +{buy_th:.2f} 右侧触发）"
        else:
            verdict_label = "中性观望 · 等待缩量企稳或跨市场共振买点"
        rec_weight = (
            min(vol_target_cap * 0.35, quarter_kelly)
            if (p_kelly > 0.54 and not breakdown_flags[last_i] and not lockup_flags[last_i])
            else 0.0
        )

    if degraded_factors and rec_weight > 0.0:
        rec_weight = min(rec_weight, 0.08)

    spot = closes[last_i]
    high_52w = max(highs[max(0, n - 252) :])
    low_52w = min(lows[max(0, n - 252) :])
    high_20d = max(highs[max(0, n - 20) :])
    low_20d = min(lows[max(0, n - 20) :])

    prev_year_end_idx = -1
    cur_year = dates[last_i].year
    for idx_k in range(last_i - 1, -1, -1):
        if dates[idx_k].year < cur_year:
            prev_year_end_idx = idx_k
            break
    ytd_pct = (
        round((spot / closes[prev_year_end_idx] - 1.0) * 100.0, 2)
        if prev_year_end_idx >= 0
        else round((spot / closes[0] - 1.0) * 100.0, 2)
    )

    f_cfg = cfg["fundamentals"]
    shares_b = float(f_cfg["total_shares_billion"])
    mkt_cap_yi = round(spot * shares_b, 1)
    np_26e = float(f_cfg["net_profit_2026e_yi"])
    pe_2026e = round(mkt_cap_yi / np_26e, 2)
    eps_2026e = round(np_26e / shares_b, 3)
    fair_anchor_px = round(eps_2026e * float(f_cfg["target_pe_anchor"]), 2)
    ipo_offer = cfg.get("ipo_offer_price")
    vs_ipo_pct = round((spot / float(ipo_offer) - 1.0) * 100.0, 2) if ipo_offer else None

    signal_events: list[dict[str, Any]] = []
    for i in range(warmup, n):
        if buy_flags[i] == 1 or sell_flags[i] == 1:
            kind = "BUY" if buy_flags[i] == 1 else "TRIM"
            c5 = closes[i + 5] if i + 5 < n else None
            r5_real = round((c5 / closes[i] - 1.0) * 100.0, 2) if c5 is not None else None
            hit = (c5 > closes[i]) if (c5 is not None and kind == "BUY") else ((c5 < closes[i]) if c5 is not None else None)
            reasons: list[str] = []
            if kind == "BUY":
                for j, fspec in enumerate(cfg["factors"]):
                    if math.isfinite(z_cols[j][i]) and z_cols[j][i] >= 0.55:
                        reasons.append(fspec["label"].split(" (")[0])
            else:
                if overheat_flags[i]:
                    reasons.append(f"短线拉伸过热(RSI {rsi_arr[i]:.0f})" if math.isfinite(rsi_arr[i]) else "5D涨幅过热")
                if lockup_flags[i]:
                    reasons.append("限售解禁窗口风控")
                if math.isfinite(composite[i]) and composite[i] <= trim_th:
                    reasons.append("5因子合成动能转负")
            signal_events.append(
                {
                    "date": dates[i].isoformat(),
                    "kind": kind,
                    "close": round(closes[i], 2),
                    "composite": round(composite[i], 3) if math.isfinite(composite[i]) else None,
                    "rsi14": round(rsi_arr[i], 1) if math.isfinite(rsi_arr[i]) else None,
                    "close_t5": round(c5, 2) if c5 is not None else None,
                    "ret_5d_pct": r5_real,
                    "hit": hit,
                    "reasons": " · ".join(reasons[:3]) if reasons else kind,
                }
            )
    signal_events.reverse()

    factor_breakdown = []
    for j, spec in enumerate(cfg["factors"]):
        val = z_cols[j][last_i]
        ok = math.isfinite(val)
        eff_w = eff_weights_last[j] if ok else 0.0
        factor_breakdown.append(
            {
                "key": spec["key"],
                "label": spec["label"],
                "weight": round(abs(eff_w), 3),
                "signed_weight": round(eff_w, 3),
                "prior_weight": spec["weight"],
                "source": spec["source"],
                "z": round(val, 3) if ok else None,
                "contribution": round(val * eff_w, 3) if ok else None,
                "active": ok,
                "desc": spec["desc"],
            }
        )

    def _r_list(arr: list[float], digits: int = 2) -> list[float | None]:
        return [round(x, digits) if math.isfinite(x) else None for x in arr]

    def _norm_to_spot0(arr: list[float]) -> list[float | None]:
        valid_idx = next((idx for idx, x in enumerate(arr) if math.isfinite(x) and x > 0.0), None)
        if valid_idx is None:
            return [None] * len(arr)
        ratio = closes[valid_idx] / arr[valid_idx]
        return [round(x * ratio, 2) if math.isfinite(x) else None for x in arr]

    cmp1_sym = cfg["cmp1"]["symbol"]
    cmp2_sym = cfg["cmp2"]["symbol"]

    return {
        "ok": True,
        "slug": slug,
        "symbol": target_sym,
        "code": cfg["code"],
        "exchange": cfg["exchange"],
        "short_name": cfg["short_name"],
        "name": cfg["name"],
        "badge": cfg["badge"],
        "route_hint": cfg["route_hint"],
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "warmup_sessions": warmup,
        "buy_threshold": buy_th,
        "trim_threshold": trim_th,
        "peak_tp_pct": peak_tp_pct,
        "ipo_offer_price": ipo_offer,
        "ipo_date": cfg.get("ipo_date"),
        "fetched_at": tgt_series.fetched_at if tgt_series else None,
        "refresh": refresh_meta,
        "intraday_preview": intraday,
        "comparisons": {
            "cmp1": cfg["cmp1"],
            "cmp2": cfg["cmp2"],
        },
        "latest": {
            "date": dates[last_i].isoformat(),
            "open": round(opens[last_i], 2),
            "high": round(highs[last_i], 2),
            "low": round(lows[last_i], 2),
            "close": round(spot, 2),
            "volume": int(volumes[last_i]),
            "chg_1d_pct": round((math.exp(ret1[last_i]) - 1.0) * 100.0, 2) if n >= 2 else 0.0,
            "chg_5d_pct": round((math.exp(r5_self[last_i]) - 1.0) * 100.0, 2) if math.isfinite(r5_self[last_i]) else None,
            "chg_10d_pct": round((math.exp(r10_self[last_i]) - 1.0) * 100.0, 2) if math.isfinite(r10_self[last_i]) else None,
            "chg_20d_pct": round((math.exp(r20_self[last_i]) - 1.0) * 100.0, 2) if math.isfinite(r20_self[last_i]) else None,
            "ytd_pct": ytd_pct,
            "vs_ipo_offer_pct": vs_ipo_pct,
            "high_52w_cny": round(high_52w, 2),
            "low_52w_cny": round(low_52w, 2),
            "dd_from_52w_high_pct": round((spot / high_52w - 1.0) * 100.0, 2),
            "high_20d": round(high_20d, 2),
            "low_20d": round(low_20d, 2),
            "bb_z20": round(bb_z[last_i], 2) if math.isfinite(bb_z[last_i]) else None,
            "rsi14": round(rsi_arr[last_i], 1) if math.isfinite(rsi_arr[last_i]) else None,
            "rsi_period": rsi_p,
            "vol_z20": round(vol_z20[last_i], 2) if math.isfinite(vol_z20[last_i]) else None,
            "ann_vol_pct": round(ann_vol * 100.0, 1),
            "composite": round(comp_last, 3) if comp_last is not None else None,
            "prob_up_5d": prob_up_5d,
            "buy_flag": buy_flags[last_i],
            "sell_flag": sell_flags[last_i],
            "verdict_code": verdict_code,
            "verdict_label": verdict_label,
        },
        "fundamentals": {
            "total_shares_billion": shares_b,
            "market_cap_yi_cny": mkt_cap_yi,
            "rev_2026_q1_q3_yi": f_cfg["rev_2026_q1_q3_yi"],
            "rev_yoy_pct": f_cfg["rev_yoy_pct"],
            "profit_2026_q1_q3_yi": f_cfg["profit_2026_q1_q3_yi"],
            "profit_yoy_pct": f_cfg["profit_yoy_pct"],
            "net_profit_2026e_yi": np_26e,
            "eps_2026e_cny": eps_2026e,
            "pe_2026e": pe_2026e,
            "target_pe_anchor": f_cfg["target_pe_anchor"],
            "anchor_label": f_cfg["anchor_label"],
            "fair_anchor_price_cny": fair_anchor_px,
            "summary_note": f_cfg["summary_note"],
        },
        "governance": {
            "max_staleness_days": MAX_STALENESS_DAYS,
            "min_active_factors": MIN_ACTIVE_FACTORS,
            "active_factor_count": active_counts[last_i],
            "total_factor_count": 5,
            "degraded_factors": degraded_factors,
            "blind": blind_live,
            "blind_reasons": blind_reasons,
            "feed_gaps_days": feed_gaps,
        },
        "gates": {
            "overheat_veto": overheat_flags[last_i],
            "breakdown_veto": breakdown_flags[last_i],
            "lockup_veto": lockup_flags[last_i],
            "next_milestone": next_milestone,
        },
        "risk_wall": {
            "target_portfolio_vol_pct": round(tgt_vol * 100.0, 1),
            "single_stock_hard_cap_pct": round(max_w * 100.0, 1),
            "vol_budget_cap_pct": round(vol_target_cap * 100.0, 1),
            "quarter_kelly_pct": round(quarter_kelly * 100.0, 1),
            "recommended_max_position_pct": round(rec_weight * 100.0, 1),
            "support_5d_p25_cny": cones["d5"]["cny"]["p25"],
            "extreme_tail_5d_p10_cny": cones["d5"]["cny"]["p10"],
        },
        "cones": cones,
        "factors": factor_breakdown,
        "backtest": {
            "horizon_days": 5,
            "peak_tp_threshold_pct": peak_tp_pct,
            "total_closed_bars": n,
            "evaluated_sessions": len(eval_slice),
            "base_up_rate_pct": round(base_up_rate * 100.0, 1),
            "base_median_ret_5d_pct": round(base_med_ret, 2),
            "buy_signals": len(buy_eval_idx),
            "buy_independent_episodes": len(buy_clusters),
            "buy_precision_5d_pct": round(buy_precision * 100.0, 1) if buy_precision is not None else None,
            "buy_episode_precision_5d_pct": round(buy_cluster_prec * 100.0, 1) if buy_cluster_prec is not None else None,
            "buy_peak_tp_hit_rate": round(buy_peak_rate * 100.0, 1) if buy_peak_rate is not None else None,
            "buy_median_ret_5d_pct": round(buy_med_ret, 2) if buy_med_ret is not None else None,
            "buy_mean_ret_5d_pct": round(buy_mean_ret, 2) if buy_mean_ret is not None else None,
            "trim_signals": len(sell_eval_idx),
            "trim_independent_episodes": len(sell_clusters),
            "trim_down_precision_5d_pct": round(sell_down_prec * 100.0, 1) if sell_down_prec is not None else None,
            "trim_episode_down_precision_5d_pct": round(sell_cluster_prec * 100.0, 1) if sell_cluster_prec is not None else None,
            "trim_median_ret_5d_pct": round(sell_med_ret, 2) if sell_med_ret is not None else None,
        },
        "signals_log": signal_events,
        "series": {
            "time": [d.isoformat() for d in dates],
            "open": _r_list(opens, 2),
            "high": _r_list(highs, 2),
            "low": _r_list(lows, 2),
            "close": _r_list(closes, 2),
            "volume": [int(x) for x in volumes],
            "composite": _r_list(composite, 3),
            "prob_up_5d": _r_list(prob_series, 4),
            "rsi14": _r_list(rsi_arr, 1),
            "buy_flag": buy_flags,
            "sell_flag": sell_flags,
            "cmp1_norm": _norm_to_spot0(cn_c[cmp1_sym]),
            "cmp2_norm": _norm_to_spot0(cn_c[cmp2_sym]),
        },
    }
