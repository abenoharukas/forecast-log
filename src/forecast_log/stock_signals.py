"""统一盘前（`< T`）跨资产 + 宽基资金流 + 个股 T-1 量价 5 日涨跌预测与历史回测引擎。

适用全部 17 只独立隐藏个股看板（与 `/qqq`、`/a-shares` 共享同一套盘前开盘入场与 8 色命中/猜错评估体系）：
- `/minimax`    (`0100.HK`)   : MiniMax Group Inc.（港股 AI 大模型）
- `/changjiang` (`600900.SS`) : 长江电力（A 股水电红利龙头）
- `/xiangnong`  (`300475.SZ`) : 香农芯创（A 股 AI 存储分销与企业级存储）
- `/haiguang`   (`688041.SS`) : 海光信息（A 股国产 CPU + DCU 算力芯片）
- `/changxin`   (`688825.SS`) : 长鑫科技（A 股科创板国产 DRAM 存储晶圆）
- `/jushi`      (`600176.SS`) : 中国巨石（A 股全球玻纤与 AI Low-Dk 电子布）
- `/shuguang`   (`603019.SS`) : 中科曙光（A 股智算液冷服务器与国产算力整机）
- `/hudian`     (`002463.SZ`) : 沪电股份（A 股 AI 服务器与 800G 交换机高速 PCB）
- `/tongfu`     (`002156.SZ`) : 通富微电（A 股 AMD 核心与国内算力 Chiplet 先进封测）
- `/baiwei`     (`688525.SS`) : 佰维存储（A 股端侧/企业级存储模组与晶圆级先进封测）
- `/zhaoshang`  (`601872.SS`) : 招商轮船（A 股 VLCC 油运与干散货航运央企红利）
- `/zhaoyi`     (`603986.SS`) : 兆易创新（A 股 NOR Flash / 利基 DRAM 与 MCU 设计龙头）
- `/dongshan`   (`002384.SZ`) : 东山精密（A 股果链 FPC 软板、新能源结构件与算力硬板）
- `/shenghong`  (`300476.SZ`) : 胜宏科技（A 股 AI 加速卡高阶 HDI 与高多层 PCB）
- `/jiuan`      (`002432.SZ`) : 九安医疗（A 股 iHealth 家用医疗器械出海与高现金管理）
- `/jingce`     (`300567.SZ`) : 精测电子（A 股半导体前道量检测与存储测试设备）
- `/changdian`  (`600584.SS`) : 长电科技（A 股全球 OSAT 半导体先进封测龙头）

核心铁律（100% 对齐 `/qqq` 与 `/a-shares`）：
1. **严格开盘前口径（Strictly `< T` Closed Bars + `Open[T]` 入场）**：
   - 在交易日 `T` 开盘（09:30 HKT/BJT）决策时，无论是美股跨资产（`^TNX`、`DX-Y.NYB`、`HYG`、`TLT`、`^VIX`、`QQQ`、`SOXX`、`MU`）、
     本土宽基/板块对标，还是目标个股自身量价特征，**一律只读取严格早于 `T`（`bar.date < T` 且 `is_closed = 1`）的已收盘日线**。
   - `T` 日当日仅在集合竞价开盘瞬间读取 `Open[T]` 作为真实成交入场基准（`entry = base_close = Open[T]`）及高开防追高闸门（`open_gap_veto`）；
     `T` 日的 `High[T]`、`Low[T]`、`Close[T]`、`Volume[T]` 及任何 `>= T` 的未来/同日收盘数据绝不参与 `T` 日信号生成。
2. **统一范围命中评估（`第 1~3 天`、`第 3~5 天`、`第 1~5 天`）与透明猜错审计（Zero Overfitting）**：
   - 入场基准 `base_close = Open[T]`，观察窗口 `T .. T+4` 共 5 个交易日收盘（`第 1 天 .. 第 5 天`）：
     - `1~3天` 范围命中：`max(Close[T..T+2]) > Open[T]`（看跌为 `min(Close[T..T+2]) < Open[T]`）；
     - `3~5天` 范围命中：`max(Close[T+2..T+4]) > Open[T]`（看跌为 `min(Close[T+2..T+4]) < Open[T]`）；
     - `1~5天` 范围命中：`max(Close[T..T+4]) > Open[T]`（看跌为 `min(Close[T..T+4]) < Open[T]`）；
     - K 线箭头严格按范围结果渲染 8 色：
       看涨 `BUY`：`▲ green`（1~3天命中）、`▲ amber`（4~5天补中）、`▲ grey`（1~5天未中/猜错）、`▲ blue`（最后 `<5` 根待结算）；
       看跌 `SELL`：`▼ red`（1~3天命中）、`▼ violet`（4~5天补中）、`▼ grey`（1~5天未中/猜错）、`▼ pink`（待结算）。
3. **所在板块景气分析 + 同板块相邻/相近股票联动分析（`sector_analysis` & `peer_analysis`）**：
   - 直接基于 SQLite `bars` 实盘日线（严格 `<= 截止日`，零未来函数）计算目标个股相对板块 ETF、宽基指数及海外锚的 1d/5d/20d/60d 超额收益、量能 Z20、RSI14、60 日相关系数及历史买点同向联动率；
   - 计算同板块全部相邻/可比个股的近期涨跌、5 日领涨/补涨差（`peer_5d - stock_5d`）、相关性与同向胜率。
4. **V6.2 14 自然日陈旧上限与 Fail-Closed 盲区治理**：
   - 全部跨资产、宽基、同业序列强制 `MAX_STALENESS_DAYS = 14` 自然日保鲜上限；
   - 预热完成后若单个辅助因子超期缺失（有效因子 `>= 4/5`），按剩余有效权重重归一化并标注 `degraded_factors`；
   - 若目标个股停更 `> 14` 天或有效因子 `< 4/5`，立即触发 `BLIND` 闭锁（`buy_flag = 0`、`sell_flag = 0`、仓位上限 `0%`）。
"""

from __future__ import annotations

import json
import math
import threading
import time
from bisect import bisect_left, bisect_right, insort
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from forecast_log import yahoo
from forecast_log.bars import Series, save_series
from forecast_log.db import get_series

HORIZON = 5
HOLDOUT_DEFAULT = "2020-01-01"
MAX_STALENESS_DAYS = 14
MIN_ACTIVE_FACTORS = 4
TNX_SURGE_5D_BP = 0.15
SHORT_RESONANCE_Z20 = 1.0
SHORT_SQUEEZE_Z20 = 1.5
HUIJIN_SHARE_Z20_THRESHOLD = 1.5
VOL_CONFIRM_Z20 = 0.80
VOL_SURGE_Z20 = 1.35
OVERSOLD_EXEMPT_S5 = -1.15
DEEP_OVERSOLD_S5 = -1.65
GAP_VETO_Z = 1.25
STRETCH_VETO_S5 = 1.25
STRETCH_WEAK_VOL_Z20 = 0.80

SHANGHAI = ZoneInfo("Asia/Shanghai")
HONG_KONG = ZoneInfo("Asia/Hong_Kong")

NATIONAL_TEAM_ETFS: tuple[str, ...] = ("510300.SS", "510050.SS", "510500.SS", "159919.SZ")
US_CORE_MACRO_SYMBOLS: tuple[str, ...] = (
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
)

STOCK_REGISTRY: dict[str, dict[str, Any]] = {
    "minimax": {
        "slug": "minimax",
        "symbol": "0100.HK",
        "code": "00100",
        "exchange": "HKEX",
        "market_type": "hk",
        "currency": "HKD",
        "timezone": "Asia/Hong_Kong",
        "short_name": "MiniMax",
        "name": "MiniMax (0100.HK)",
        "full_name": "MINIMAX-W · MiniMax Group Inc.（稀宇科技）",
        "holdout_from": "2026-01-09",
        "bench_symbol": "3033.HK",
        "bench_name": "恒生科技ETF (3033.HK)",
        "broad_symbol": "^HSI",
        "broad_name": "恒生指数 (^HSI)",
        "peers": ("2513.HK", "3086.HK"),
        "peer_labels": "2513.HK 智谱 / 3086.HK 纳指ETF",
        "us_lead_symbol": "QQQ",
        "us_lead_label": "纳指100 QQQ",
        "local_symbols": ("0100.HK", "2513.HK", "3033.HK", "^HSI", "3086.HK"),
        "macro_symbols": ("QQQ", "^VXN", "^TNX", "SPY", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.20,
        "ipo_date": "2026-01-09",
        "ipo_offer_price": 165.0,
        "lockups": (
            {"date": "2026-07-09", "label": "上市满 6 个月基石/Pre-IPO 解禁窗口", "pre": 12, "post": 3},
            {"date": "2027-01-09", "label": "上市满 12 个月禁售期满窗口", "pre": 12, "post": 3},
        ),
    },
    "changjiang": {
        "slug": "changjiang",
        "symbol": "600900.SS",
        "code": "600900",
        "exchange": "SSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "长江电力",
        "name": "长江电力 (600900.SS)",
        "full_name": "长江电力 · 中国长江电力股份有限公司",
        "holdout_from": "2022-01-01",
        "bench_symbol": "510880.SS",
        "bench_name": "红利ETF (510880.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("600025.SS", "600886.SS"),
        "peer_labels": "600025.SS 华能水电 / 600886.SS 国投电力",
        "us_lead_symbol": "TLT",
        "us_lead_label": "20Y+美债 TLT",
        "local_symbols": ("600900.SS", "600025.SS", "600886.SS", "510880.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("^TNX", "CNY=X", "TLT", "SPY", "QQQ", "DX-Y.NYB", "HYG", "^VIX"),
        "target_portfolio_vol": 0.15,
        "single_stock_max_weight": 0.25,
        "lockups": (),
    },
    "xiangnong": {
        "slug": "xiangnong",
        "symbol": "300475.SZ",
        "code": "300475",
        "exchange": "SZSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "香农芯创",
        "name": "香农芯创 (300475.SZ)",
        "full_name": "香农芯创 · 香农芯创科技股份有限公司",
        "holdout_from": "2022-01-01",
        "bench_symbol": "512480.SS",
        "bench_name": "半导体ETF (512480.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("688008.SS", "001309.SZ", "688525.SS"),
        "peer_labels": "688008 澜起 / 001309 德明利 / 688525 佰维",
        "us_lead_symbol": "MU",
        "us_lead_label": "美光科技 MU",
        "local_symbols": ("300475.SZ", "688008.SS", "001309.SZ", "688525.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("MU", "SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.18,
        "lockups": (),
    },
    "haiguang": {
        "slug": "haiguang",
        "symbol": "688041.SS",
        "code": "688041",
        "exchange": "SSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "海光信息",
        "name": "海光信息 (688041.SS)",
        "full_name": "海光信息 · 海光信息技术股份有限公司",
        "holdout_from": "2023-01-01",
        "bench_symbol": "512480.SS",
        "bench_name": "半导体ETF (512480.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("603019.SS", "688256.SS", "688008.SS"),
        "peer_labels": "603019 中科曙光 / 688256 寒武纪 / 688008 澜起",
        "us_lead_symbol": "SOXX",
        "us_lead_label": "费城半导体 SOXX",
        "local_symbols": ("688041.SS", "603019.SS", "688256.SS", "688008.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.20,
        "lockups": (),
    },
    "changxin": {
        "slug": "changxin",
        "symbol": "688825.SS",
        "code": "688825",
        "exchange": "SSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "长鑫科技",
        "name": "长鑫科技 (688825.SS)",
        "full_name": "长鑫科技 · 长鑫科技集团股份有限公司",
        "holdout_from": "2026-07-27",
        "bench_symbol": "512480.SS",
        "bench_name": "半导体ETF (512480.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("688008.SS", "300475.SZ", "688525.SS"),
        "peer_labels": "688008 澜起 / 300475 香农 / 688525 佰维",
        "us_lead_symbol": "MU",
        "us_lead_label": "美光科技 MU",
        "local_symbols": ("688825.SS", "688008.SS", "300475.SZ", "688525.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("MU", "SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.15,
        "ipo_date": "2026-07-27",
        "ipo_offer_price": 8.66,
        "lockups": (
            {"date": "2027-01-27", "label": "首发网下配售 6 个月限售股解禁窗口", "pre": 12, "post": 3},
            {"date": "2027-07-27", "label": "首发战略配售 12 个月解禁窗口", "pre": 12, "post": 3},
        ),
    },
    "jushi": {
        "slug": "jushi",
        "symbol": "600176.SS",
        "code": "600176",
        "exchange": "SSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "中国巨石",
        "name": "中国巨石 (600176.SS)",
        "full_name": "中国巨石 · 中国巨石股份有限公司",
        "holdout_from": "2022-01-01",
        "bench_symbol": "510300.SS",
        "bench_name": "沪深300ETF (510300.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("002080.SZ", "301526.SZ"),
        "peer_labels": "002080.SZ 中材科技 / 301526.SZ 国际复材",
        "us_lead_symbol": "SOXX",
        "us_lead_label": "费城半导体 SOXX",
        "local_symbols": ("600176.SS", "002080.SZ", "301526.SZ", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("^TNX", "CNY=X", "SOXX", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.16,
        "single_stock_max_weight": 0.22,
        "lockups": (),
    },
    "shuguang": {
        "slug": "shuguang",
        "symbol": "603019.SS",
        "code": "603019",
        "exchange": "SSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "中科曙光",
        "name": "中科曙光 (603019.SS)",
        "full_name": "中科曙光 · 曙光信息产业股份有限公司",
        "holdout_from": "2022-01-01",
        "bench_symbol": "512480.SS",
        "bench_name": "半导体ETF (512480.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("688041.SS", "000977.SZ", "000938.SZ"),
        "peer_labels": "688041 海光 / 000977 浪潮 / 000938 紫光",
        "us_lead_symbol": "SOXX",
        "us_lead_label": "费城半导体 SOXX",
        "local_symbols": ("603019.SS", "688041.SS", "000977.SZ", "000938.SZ", "688256.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.20,
        "lockups": (),
    },
    "hudian": {
        "slug": "hudian",
        "symbol": "002463.SZ",
        "code": "002463",
        "exchange": "SZSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "沪电股份",
        "name": "沪电股份 (002463.SZ)",
        "full_name": "沪电股份 · 沪士电子股份有限公司",
        "holdout_from": "2022-01-01",
        "bench_symbol": "515880.SS",
        "bench_name": "通信ETF (515880.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("300476.SZ", "002916.SZ", "600183.SS"),
        "peer_labels": "300476 胜宏 / 002916 深南 / 600183 生益",
        "us_lead_symbol": "SOXX",
        "us_lead_label": "费城半导体 SOXX",
        "local_symbols": ("002463.SZ", "300476.SZ", "002916.SZ", "600183.SS", "002384.SZ", "600176.SS", "515880.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.20,
        "lockups": (),
    },
    "tongfu": {
        "slug": "tongfu",
        "symbol": "002156.SZ",
        "code": "002156",
        "exchange": "SZSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "通富微电",
        "name": "通富微电 (002156.SZ)",
        "full_name": "通富微电 · 通富微电子股份有限公司",
        "holdout_from": "2022-01-01",
        "bench_symbol": "512480.SS",
        "bench_name": "半导体ETF (512480.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("600584.SS", "002185.SZ", "688525.SS"),
        "peer_labels": "600584 长电 / 002185 华天 / 688525 佰维",
        "us_lead_symbol": "SOXX",
        "us_lead_label": "费城半导体 SOXX",
        "local_symbols": ("002156.SZ", "600584.SS", "002185.SZ", "688525.SS", "688041.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.20,
        "lockups": (),
    },
    "baiwei": {
        "slug": "baiwei",
        "symbol": "688525.SS",
        "code": "688525",
        "exchange": "SSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "佰维存储",
        "name": "佰维存储 (688525.SS)",
        "full_name": "佰维存储 · 深圳佰维存储科技股份有限公司",
        "holdout_from": "2023-01-01",
        "bench_symbol": "512480.SS",
        "bench_name": "半导体ETF (512480.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("300475.SZ", "603986.SS", "001309.SZ"),
        "peer_labels": "300475 香农 / 603986 兆易 / 001309 德明利",
        "us_lead_symbol": "MU",
        "us_lead_label": "美光科技 MU",
        "local_symbols": ("688525.SS", "300475.SZ", "603986.SS", "001309.SZ", "688825.SS", "002156.SZ", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("MU", "SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.18,
        "lockups": (),
    },
    "zhaoshang": {
        "slug": "zhaoshang",
        "symbol": "601872.SS",
        "code": "601872",
        "exchange": "SSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "招商轮船",
        "name": "招商轮船 (601872.SS)",
        "full_name": "招商轮船 · 招商局能源运输股份有限公司",
        "holdout_from": "2022-01-01",
        "bench_symbol": "510880.SS",
        "bench_name": "红利ETF (510880.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("600026.SS", "601975.SS", "601919.SS"),
        "peer_labels": "600026 中远海能 / 601975 招商南油 / 601919 中远海控",
        "us_lead_symbol": "USO",
        "us_lead_label": "原油 WTI · USO",
        "local_symbols": ("601872.SS", "600026.SS", "601975.SS", "601919.SS", "600900.SS", "510880.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("USO", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.17,
        "single_stock_max_weight": 0.22,
        "lockups": (),
    },
    "zhaoyi": {
        "slug": "zhaoyi",
        "symbol": "603986.SS",
        "code": "603986",
        "exchange": "SSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "兆易创新",
        "name": "兆易创新 (603986.SS)",
        "full_name": "兆易创新 · 兆易创新科技集团股份有限公司",
        "holdout_from": "2022-01-01",
        "bench_symbol": "512480.SS",
        "bench_name": "半导体ETF (512480.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("300223.SZ", "688008.SS", "688525.SS"),
        "peer_labels": "300223 北京君正 / 688008 澜起 / 688525 佰维",
        "us_lead_symbol": "MU",
        "us_lead_label": "美光科技 MU",
        "local_symbols": ("603986.SS", "300223.SZ", "688008.SS", "688525.SS", "300475.SZ", "688825.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("MU", "SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.20,
        "lockups": (),
    },
    "dongshan": {
        "slug": "dongshan",
        "symbol": "002384.SZ",
        "code": "002384",
        "exchange": "SZSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "东山精密",
        "name": "东山精密 (002384.SZ)",
        "full_name": "东山精密 · 苏州东山精密制造股份有限公司",
        "holdout_from": "2022-01-01",
        "bench_symbol": "515880.SS",
        "bench_name": "通信ETF (515880.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("002938.SZ", "002475.SZ", "002241.SZ", "300433.SZ"),
        "peer_labels": "002938 鹏鼎 / 002475 立讯 / 002241 歌尔 / 300433 蓝思",
        "us_lead_symbol": "AAPL",
        "us_lead_label": "苹果 AAPL",
        "local_symbols": ("002384.SZ", "002938.SZ", "002475.SZ", "002241.SZ", "300433.SZ", "002600.SZ", "002463.SZ", "300476.SZ", "515880.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("AAPL", "QQQ", "SOXX", "^TNX", "CNY=X", "SPY", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.20,
        "lockups": (),
    },
    "lixun": {
        "slug": "lixun",
        "symbol": "002475.SZ",
        "code": "002475",
        "exchange": "SZSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "立讯精密",
        "name": "立讯精密 (002475.SZ)",
        "full_name": "立讯精密 · 立讯精密工业股份有限公司",
        "holdout_from": "2022-01-01",
        "bench_symbol": "515880.SS",
        "bench_name": "通信ETF (515880.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("002938.SZ", "002384.SZ", "002241.SZ", "300433.SZ"),
        "peer_labels": "002938 鹏鼎 / 002384 东山 / 002241 歌尔 / 300433 蓝思",
        "us_lead_symbol": "AAPL",
        "us_lead_label": "苹果 AAPL",
        "local_symbols": ("002475.SZ", "002938.SZ", "002384.SZ", "002241.SZ", "300433.SZ", "002600.SZ", "515880.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("AAPL", "QQQ", "SOXX", "^TNX", "CNY=X", "SPY", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.20,
        "lockups": (),
    },
    "pengding": {
        "slug": "pengding",
        "symbol": "002938.SZ",
        "code": "002938",
        "exchange": "SZSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "鹏鼎控股",
        "name": "鹏鼎控股 (002938.SZ)",
        "full_name": "鹏鼎控股 · 鹏鼎控股(深圳)股份有限公司",
        "holdout_from": "2022-01-01",
        "bench_symbol": "515880.SS",
        "bench_name": "通信ETF (515880.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("002384.SZ", "002475.SZ", "002241.SZ", "300433.SZ"),
        "peer_labels": "002384 东山 / 002475 立讯 / 002241 歌尔 / 300433 蓝思",
        "us_lead_symbol": "AAPL",
        "us_lead_label": "苹果 AAPL",
        "local_symbols": ("002938.SZ", "002384.SZ", "002475.SZ", "002241.SZ", "300433.SZ", "002600.SZ", "002463.SZ", "300476.SZ", "515880.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("AAPL", "QQQ", "SOXX", "^TNX", "CNY=X", "SPY", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.20,
        "lockups": (),
    },
    "shenghong": {
        "slug": "shenghong",
        "symbol": "300476.SZ",
        "code": "300476",
        "exchange": "SZSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "胜宏科技",
        "name": "胜宏科技 (300476.SZ)",
        "full_name": "胜宏科技 · 胜宏科技(惠州)股份有限公司",
        "holdout_from": "2022-01-01",
        "bench_symbol": "515880.SS",
        "bench_name": "通信ETF (515880.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("002463.SZ", "002916.SZ", "603228.SS"),
        "peer_labels": "002463 沪电 / 002916 深南 / 603228 景旺",
        "us_lead_symbol": "SOXX",
        "us_lead_label": "费城半导体 SOXX",
        "local_symbols": ("300476.SZ", "002463.SZ", "002916.SZ", "603228.SS", "002384.SZ", "600183.SS", "515880.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.18,
        "lockups": (),
    },
    "jiuan": {
        "slug": "jiuan",
        "symbol": "002432.SZ",
        "code": "002432",
        "exchange": "SZSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "九安医疗",
        "name": "九安医疗 (002432.SZ)",
        "full_name": "九安医疗 · 天津九安医疗电子股份有限公司",
        "holdout_from": "2022-01-01",
        "bench_symbol": "512170.SS",
        "bench_name": "医疗ETF (512170.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("002223.SZ", "300760.SZ"),
        "peer_labels": "002223 鱼跃医疗 / 300760 迈瑞医疗",
        "us_lead_symbol": "TLT",
        "us_lead_label": "20Y+美债 TLT",
        "local_symbols": ("002432.SZ", "002223.SZ", "300760.SZ", "512170.SS", "510880.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("TLT", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "^VIX"),
        "target_portfolio_vol": 0.17,
        "single_stock_max_weight": 0.20,
        "lockups": (),
    },
    "jingce": {
        "slug": "jingce",
        "symbol": "300567.SZ",
        "code": "300567",
        "exchange": "SZSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "精测电子",
        "name": "精测电子 (300567.SZ)",
        "full_name": "精测电子 · 武汉精测电子集团股份有限公司",
        "holdout_from": "2022-01-01",
        "bench_symbol": "512480.SS",
        "bench_name": "半导体ETF (512480.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("688361.SS", "300604.SZ", "002371.SZ"),
        "peer_labels": "688361 中科飞测 / 300604 长川 / 002371 北方华创",
        "us_lead_symbol": "SOXX",
        "us_lead_label": "费城半导体 SOXX",
        "local_symbols": ("300567.SZ", "688361.SS", "300604.SZ", "002371.SZ", "688825.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.18,
        "lockups": (),
    },
    "changdian": {
        "slug": "changdian",
        "symbol": "600584.SS",
        "code": "600584",
        "exchange": "SSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "长电科技",
        "name": "长电科技 (600584.SS)",
        "full_name": "长电科技 · 江苏长电科技股份有限公司",
        "holdout_from": "2022-01-01",
        "bench_symbol": "512480.SS",
        "bench_name": "半导体ETF (512480.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("002156.SZ", "002185.SZ", "688525.SS"),
        "peer_labels": "002156 通富 / 002185 华天 / 688525 佰维",
        "us_lead_symbol": "SOXX",
        "us_lead_label": "费城半导体 SOXX",
        "local_symbols": ("600584.SS", "002156.SZ", "002185.SZ", "688525.SS", "603986.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.20,
        "lockups": (),
    },
    "saiwei": {
        "slug": "saiwei",
        "symbol": "300456.SZ",
        "code": "300456",
        "exchange": "SZSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "赛微电子",
        "name": "赛微电子 (300456.SZ)",
        "full_name": "赛微电子 · 北京赛微电子股份有限公司",
        "holdout_from": "2022-01-01",
        "bench_symbol": "512480.SS",
        "bench_name": "半导体ETF (512480.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("688981.SS", "688396.SS", "002156.SZ", "600584.SS"),
        "peer_labels": "688981 中芯 / 688396 华润微 / 002156 通富 / 600584 长电",
        "us_lead_symbol": "SOXX",
        "us_lead_label": "费城半导体 SOXX",
        "local_symbols": ("300456.SZ", "688981.SS", "688396.SS", "002156.SZ", "600584.SS", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.18,
        "lockups": (),
    },
    "changshan": {
        "slug": "changshan",
        "symbol": "000158.SZ",
        "code": "000158",
        "exchange": "SZSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "常山北明",
        "name": "常山北明 (000158.SZ)",
        "full_name": "常山北明 · 石家庄常山北明科技股份有限公司",
        "holdout_from": "2022-01-01",
        "bench_symbol": "512720.SS",
        "bench_name": "计算机ETF (512720.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("300339.SZ", "002261.SZ", "301236.SZ", "600536.SS"),
        "peer_labels": "300339 润和 / 002261 拓维 / 301236 软通 / 600536 中国软件",
        "us_lead_symbol": "IGV",
        "us_lead_label": "北美软件ETF IGV",
        "local_symbols": ("000158.SZ", "300339.SZ", "002261.SZ", "301236.SZ", "600536.SS", "300017.SZ", "512720.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("IGV", "QQQ", "^TNX", "CNY=X", "SPY", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.16,
        "lockups": (),
    },
    "wangsu": {
        "slug": "wangsu",
        "symbol": "300017.SZ",
        "code": "300017",
        "exchange": "SZSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "网宿科技",
        "name": "网宿科技 (300017.SZ)",
        "full_name": "网宿科技 · 网宿科技股份有限公司",
        "holdout_from": "2022-01-01",
        "bench_symbol": "512720.SS",
        "bench_name": "计算机ETF (512720.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("300383.SZ", "300738.SZ", "300442.SZ", "000158.SZ"),
        "peer_labels": "300383 光环 / 300738 奥飞 / 300442 润泽 / 000158 常山",
        "us_lead_symbol": "IGV",
        "us_lead_label": "北美软件ETF IGV",
        "local_symbols": ("300017.SZ", "300383.SZ", "300738.SZ", "300442.SZ", "000158.SZ", "512720.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("IGV", "QQQ", "^TNX", "CNY=X", "SPY", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.18,
        "lockups": (),
    },
    "sanhua": {
        "slug": "sanhua",
        "symbol": "002050.SZ",
        "code": "002050",
        "exchange": "SZSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "三花智控",
        "name": "三花智控 (002050.SZ)",
        "full_name": "三花智控 · 浙江三花智能控制股份有限公司",
        "holdout_from": "2022-01-01",
        "bench_symbol": "515700.SS",
        "bench_name": "新能车ETF (515700.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("601689.SS", "002126.SZ", "300124.SZ", "603728.SS"),
        "peer_labels": "601689 拓普 / 002126 银轮 / 300124 汇川 / 603728 鸣志",
        "us_lead_symbol": "TSLA",
        "us_lead_label": "特斯拉 TSLA",
        "local_symbols": ("002050.SZ", "601689.SS", "002126.SZ", "300124.SZ", "603728.SS", "688017.SS", "515700.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("TSLA", "QQQ", "^TNX", "CNY=X", "SPY", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.18,
        "single_stock_max_weight": 0.20,
        "lockups": (),
    },
    "guojifucai": {
        "slug": "guojifucai",
        "symbol": "301526.SZ",
        "code": "301526",
        "exchange": "SZSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "国际复材",
        "name": "国际复材 (301526.SZ)",
        "full_name": "国际复材 · 重庆国际复合材料股份有限公司",
        "holdout_from": "2024-01-01",
        "bench_symbol": "510300.SS",
        "bench_name": "沪深300ETF (510300.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("600176.SS", "002080.SZ", "600183.SS"),
        "peer_labels": "600176 巨石 / 002080 中材 / 600183 生益",
        "us_lead_symbol": "SOXX",
        "us_lead_label": "费城半导体 SOXX",
        "local_symbols": ("301526.SZ", "600176.SS", "002080.SZ", "600183.SS", "002463.SZ", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.17,
        "single_stock_max_weight": 0.18,
        "lockups": (),
    },
    "fenghua": {
        "slug": "fenghua",
        "symbol": "000636.SZ",
        "code": "000636",
        "exchange": "SZSE",
        "market_type": "cn",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "short_name": "风华高科",
        "name": "风华高科 (000636.SZ)",
        "full_name": "风华高科 · 广东风华高新科技股份有限公司",
        "holdout_from": "2022-01-01",
        "bench_symbol": "512480.SS",
        "bench_name": "半导体ETF (512480.SS)",
        "broad_symbol": "000001.SS",
        "broad_name": "上证综指 (000001.SS)",
        "peers": ("300408.SZ", "002138.SZ", "600563.SS", "002859.SZ"),
        "peer_labels": "300408 三环 / 002138 顺络 / 600563 法拉 / 002859 洁美",
        "us_lead_symbol": "SOXX",
        "us_lead_label": "费城半导体 SOXX",
        "local_symbols": ("000636.SZ", "300408.SZ", "002138.SZ", "600563.SS", "002859.SZ", "512480.SS", "510300.SS", "159915.SZ", "000001.SS"),
        "macro_symbols": ("SOXX", "^TNX", "CNY=X", "SPY", "QQQ", "DX-Y.NYB", "HYG", "TLT", "^VIX"),
        "target_portfolio_vol": 0.17,
        "single_stock_max_weight": 0.18,
        "lockups": (),
    },
}

ALL_STOCK_ALIASES: dict[str, str] = {
    "minimax": "minimax",
    "0100.hk": "minimax",
    "00100": "minimax",
    "0100": "minimax",
    "changjiang": "changjiang",
    "600900": "changjiang",
    "600900.ss": "changjiang",
    "600900.sh": "changjiang",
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
    "shuguang": "shuguang",
    "sugon": "shuguang",
    "603019": "shuguang",
    "603019.ss": "shuguang",
    "603019.sh": "shuguang",
    "hudian": "hudian",
    "wus": "hudian",
    "002463": "hudian",
    "002463.sz": "hudian",
    "tongfu": "tongfu",
    "tfme": "tongfu",
    "002156": "tongfu",
    "002156.sz": "tongfu",
    "baiwei": "baiwei",
    "biwin": "baiwei",
    "688525": "baiwei",
    "688525.ss": "baiwei",
    "688525.sh": "baiwei",
    "zhaoshang": "zhaoshang",
    "cmes": "zhaoshang",
    "601872": "zhaoshang",
    "601872.ss": "zhaoshang",
    "601872.sh": "zhaoshang",
    "zhaoyi": "zhaoyi",
    "gigadevice": "zhaoyi",
    "603986": "zhaoyi",
    "603986.ss": "zhaoyi",
    "603986.sh": "zhaoyi",
    "dongshan": "dongshan",
    "dsbj": "dongshan",
    "002384": "dongshan",
    "002384.sz": "dongshan",
    "lixun": "lixun",
    "luxshare": "lixun",
    "lxjm": "lixun",
    "002475": "lixun",
    "002475.sz": "lixun",
    "pengding": "pengding",
    "avary": "pengding",
    "pdkg": "pengding",
    "002938": "pengding",
    "002938.sz": "pengding",
    "shenghong": "shenghong",
    "vgt": "shenghong",
    "300476": "shenghong",
    "300476.sz": "shenghong",
    "jiuan": "jiuan",
    "andon": "jiuan",
    "002432": "jiuan",
    "002432.sz": "jiuan",
    "jingce": "jingce",
    "300567": "jingce",
    "300567.sz": "jingce",
    "changdian": "changdian",
    "jcet": "changdian",
    "600584": "changdian",
    "600584.ss": "changdian",
    "600584.sh": "changdian",
    "saiwei": "saiwei",
    "silex": "saiwei",
    "300456": "saiwei",
    "300456.sz": "saiwei",
    "changshan": "changshan",
    "csbm": "changshan",
    "000158": "changshan",
    "000158.sz": "changshan",
    "wangsu": "wangsu",
    "ws": "wangsu",
    "300017": "wangsu",
    "300017.sz": "wangsu",
    "sanhua": "sanhua",
    "shzk": "sanhua",
    "002050": "sanhua",
    "002050.sz": "sanhua",
    "guojifucai": "guojifucai",
    "cpic": "guojifucai",
    "gjfc": "guojifucai",
    "301526": "guojifucai",
    "301526.sz": "guojifucai",
    "fenghua": "fenghua",
    "fhgk": "fenghua",
    "000636": "fenghua",
    "000636.sz": "fenghua",
}

UNIFIED_FACTOR_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "cross_macro",
        "label": "盘前跨资产风险偏好与海外映射 (D_us < T)",
        "prior_weight": 0.24,
        "desc": "融合 10Y 美债(20d/5d)、美元 DXY、HYG/TLT 信用利差、VIX 年均中位偏离与隔夜海外关联指数（严格 < T 收盘）。",
    },
    {
        "key": "broad_liquidity",
        "label": "本土宽基护盘资金流与市场洗盘度 (T-1)",
        "prior_weight": 0.22,
        "desc": "A 股采用昨日四大宽基 ETF (510300/510050/510500/159919) 成交占比 Z20 与大盘洗盘度；港股采用昨日恒科/恒指超跌洗盘与量能脉冲。",
    },
    {
        "key": "peer_convergence",
        "label": "板块与同业 T-1 领涨补涨收敛差 (T-1)",
        "prior_weight": 0.18,
        "desc": "同赛道可比公司昨日已收盘 5D 均值收益减个股昨日 5D 收益的因果 Z 分数（严格 < T）。",
    },
    {
        "key": "pullback_elasticity",
        "label": "个股 T-1 超跌势能释放与中周期回归 (T-1)",
        "prior_weight": 0.20,
        "desc": "融合昨日 20D/60D 涨幅均值回归、5D 波动率标准化伸展度 -S5 与 (50 - RSI) 超卖赔率（严格 < T）。",
    },
    {
        "key": "micro_calendar",
        "label": "个股 T-1 量价承接与月末流动性窗口 (T-1)",
        "prior_weight": 0.16,
        "desc": "融合昨日成交量 Z20、下影线/收盘重心 CLV 承接强度及月末月初机构调仓窗口（Turn-of-Month）。",
    },
)

SECTOR_AND_PEER_SPECS: dict[str, dict[str, Any]] = {
    "minimax": {
        "sector_name": "港股 AI 大模型与云原生应用",
        "sub_industry": "多模态通用大模型 · B2C/B2B 原生 AI 应用",
        "chain_position": "基础模型研发与全球化 AI 应用变现层（商业化层）",
        "core_drivers": (
            "全球 AI 推理 Token 消耗与海外订阅 ARR 商业化增速",
            "港股恒生科技流动性与外资风险偏好 (3033.HK)",
            "美股纳指 AI 软件与算力估值映射 (QQQ)",
        ),
        "peers": (
            {"symbol": "2513.HK", "name": "智谱华章", "relation": "港股大模型双雄（直接同业）", "sub_tag": "GLM 基座模型 + 政企/API", "path": None},
            {"symbol": "3033.HK", "name": "恒生科技ETF", "relation": "港股科技核心指数载体", "sub_tag": "港股互联网与 AI 应用龙头篮子", "path": None},
            {"symbol": "3086.HK", "name": "博时纳指100 ETF", "relation": "港股交易美股 AI 科技锚", "sub_tag": "映射海外大模型与算力链估值", "path": None},
        ),
    },
    "changjiang": {
        "sector_name": "A 股大型水电与高股息红利公用事业",
        "sub_industry": "清洁能源水力发电 · 梯级水库联调",
        "chain_position": "长江干流六座巨型梯级水电站运营龙头（现金流红利锚）",
        "core_drivers": (
            "长端无风险利率下行与股息率利差定价 (10Y国债 / TLT)",
            "乌东德-白鹤滩-溪洛渡-向家坝-三峡-葛洲坝六库来水与蓄能",
            "险资与长线宽基红利低波防御配置资金流 (510880.SS)",
        ),
        "peers": (
            {"symbol": "600025.SS", "name": "华能水电", "relation": "澜沧江流域水电龙头（直接同业）", "sub_tag": "大型水电 + 藏东南清洁能源", "path": None},
            {"symbol": "600886.SS", "name": "国投电力", "relation": "雅砻江水电核心运营方（直接同业）", "sub_tag": "水火风光协同高股息电力", "path": None},
            {"symbol": "510880.SS", "name": "红利ETF", "relation": "A 股高股息红利核心基准", "sub_tag": "高分红低波动防御资产锚", "path": None},
        ),
    },
    "xiangnong": {
        "sector_name": "A 股 AI 存储芯片与企业级半导体产业链",
        "sub_industry": "HBM/企业级存储授权分销 + 海普存储自研模组",
        "chain_position": "AI 服务器存储渠道分销枢纽 + 国产企业级 SSD/DRAM 模组（中下游应用层）",
        "core_drivers": (
            "全球 HBM / 企业级 DDR5 合约价周期与美光映射 (MU)",
            "国内智算中心服务器采购与海普国产企业级存储放量",
            "A 股半导体板块景气情绪与存储库存周转周期 (512480.SS)",
        ),
        "peers": (
            {"symbol": "688825.SS", "name": "长鑫科技", "relation": "上游国产 DRAM 晶圆制造龙头", "sub_tag": "DDR5/LPDDR5 本土存储原厂", "path": "/changxin"},
            {"symbol": "688008.SS", "name": "澜起科技", "relation": "服务器内存接口芯片龙头", "sub_tag": "DDR5 RCD/MRCD 全球核心供应商", "path": None},
            {"symbol": "688525.SS", "name": "佰维存储", "relation": "嵌入式与企业级存储封测模组", "sub_tag": "存储模组 + 先进封测一体化", "path": "/baiwei"},
            {"symbol": "603986.SS", "name": "兆易创新", "relation": "国产 NOR/利基 DRAM 存储设计龙头", "sub_tag": "存储芯片设计白马联动", "path": "/zhaoyi"},
            {"symbol": "001309.SZ", "name": "德明利", "relation": "存储主控芯片与固态存储模组", "sub_tag": "NAND 主控自研 + 企业级存储", "path": None},
            {"symbol": "688041.SS", "name": "海光信息", "relation": "AI 服务器国产 CPU+DCU 算力配套", "sub_tag": "智算服务器存算一体同频锚", "path": "/haiguang"},
        ),
    },
    "haiguang": {
        "sector_name": "A 股国产高端算力芯片与信创服务器半导体",
        "sub_industry": "x86 架构国产服务器 CPU + 类 CUDA 通用 DCU 加速卡",
        "chain_position": "国产智算中心与金融电信信创核心算力底座（上游芯片设计层）",
        "core_drivers": (
            "国内运营商/金融/互联网智算中心国产 AI 芯片招标份额",
            "DCU 深算系列迭代与生态兼容性驱动的毛利扩张",
            "全球 AI 算力芯片景气度 (SOXX) 与科创半导体资金共振 (512480.SS)",
        ),
        "peers": (
            {"symbol": "688256.SS", "name": "寒武纪", "relation": "国产云端 AI 训练/推理芯片（直接同业）", "sub_tag": "思元系列云端智能加速卡", "path": None},
            {"symbol": "603019.SS", "name": "中科曙光", "relation": "核心股东与智算液冷服务器龙头", "sub_tag": "海光服务器整机与算力中心下游", "path": "/shuguang"},
            {"symbol": "688008.SS", "name": "澜起科技", "relation": "服务器高速互连与内存接口芯片", "sub_tag": "PCIe Retimer / CXL / DDR5 算力配套", "path": None},
            {"symbol": "688825.SS", "name": "长鑫科技", "relation": "国产服务器 DRAM 存储芯片核心同业", "sub_tag": "算力 + 存力国产化双核心", "path": "/changxin"},
            {"symbol": "300475.SZ", "name": "香农芯创", "relation": "AI 服务器高端存储分销与模组配套", "sub_tag": "智算服务器供应链下游联动", "path": "/xiangnong"},
        ),
    },
    "changxin": {
        "sector_name": "A 股科创板国产 DRAM 存储晶圆制造与半导体核心资产",
        "sub_industry": "通用型/服务器 DRAM 晶圆研发制造 (IDM)",
        "chain_position": "中国大陆规模化量产通用 DRAM 晶圆原厂（产业链最上游核心制造层）",
        "core_drivers": (
            "全球 DRAM 供需格局、HBM 挤占通用产能与美光价格周期 (MU)",
            "DDR5/LPDDR5X 良率爬坡、先进制程扩产与国产服务器导入率",
            "下游模组/接口芯片协同景气度及次新科创龙头流动性溢价",
        ),
        "peers": (
            {"symbol": "300475.SZ", "name": "香农芯创", "relation": "下游企业级存储分销与海普模组", "sub_tag": "AI 服务器存储渠道与国产模组联动", "path": "/xiangnong"},
            {"symbol": "688525.SS", "name": "佰维存储", "relation": "下游存储模组与先进晶圆级封测", "sub_tag": "国产 DRAM 颗粒封测与终端应用", "path": "/baiwei"},
            {"symbol": "603986.SS", "name": "兆易创新", "relation": "战略合作利基 DRAM 与 NOR 存储设计龙头", "sub_tag": "DRAM 代工生态紧密协同", "path": "/zhaoyi"},
            {"symbol": "688008.SS", "name": "澜起科技", "relation": "DDR5 内存接口与模组配套芯片龙头", "sub_tag": "服务器内存世代升级直接共振", "path": None},
            {"symbol": "001309.SZ", "name": "德明利", "relation": "下游存储控制芯片与模组厂商", "sub_tag": "本土存储周期价格弹性同业", "path": None},
            {"symbol": "688041.SS", "name": "海光信息", "relation": "国产服务器算力 CPU/DCU 核心龙头", "sub_tag": "国产智算服务器存算一体景气锚", "path": "/haiguang"},
        ),
    },
    "jushi": {
        "sector_name": "A 股玻纤新材料与 AI 高频高速电子布产业链",
        "sub_industry": "粗纱/细纱电子纱 · Low-Dk 低介电电子布",
        "chain_position": "全球玻璃纤维成本与产能龙头 + AI 服务器 CCL 电子布上游核心材料",
        "core_drivers": (
            "玻纤粗纱/电子纱行业冷修供需拐点与提价复价落地节奏",
            "风电叶片、新能源汽车轻量化与热塑短切顺周期需求修复",
            "AI 高速覆铜板 (CCL/PCB) 对电子级细纱与 Low-Dk 玻纤布的结构性拉动",
        ),
        "peers": (
            {"symbol": "002080.SZ", "name": "中材科技", "relation": "泰山玻纤母公司 + Low-Dk 电子布龙头（直接同业）", "sub_tag": "全球第二大玻纤 + 风电叶片 + 特种电子布", "path": None},
            {"symbol": "301526.SZ", "name": "国际复材", "relation": "全球前四玻纤及细纱电子布同业（直接同业）", "sub_tag": "风电高模玻纤 + 电子级细纱弹性标的", "path": "/guojifucai"},
            {"symbol": "002463.SZ", "name": "沪电股份", "relation": "下游 AI 服务器高速 PCB 核心龙头", "sub_tag": "Low-Dk 电子布终端算力需求锚", "path": "/hudian"},
        ),
    },
    "shuguang": {
        "sector_name": "A 股智算液冷服务器与国产算力基础设施",
        "sub_industry": "高端 AI/信创服务器 · 浸没式液冷算力中心",
        "chain_position": "国产智算中心整机与液冷集群总包龙头 + 海光信息第一大股东（算力中游整机层）",
        "core_drivers": (
            "国家级智算中心、政务云与运营商国产 AI 服务器集采落地",
            "参股海光信息 CPU+DCU 算力芯片协同效应与液冷数据中心渗透率提升",
            "海外 AI 算力景气映射 (SOXX) 与国内信创半导体板块资金共振 (512480.SS)",
        ),
        "peers": (
            {"symbol": "688041.SS", "name": "海光信息", "relation": "核心参股国产 CPU+DCU 算力芯片龙头", "sub_tag": "上游核心芯片底座与利润协同", "path": "/haiguang"},
            {"symbol": "000977.SZ", "name": "浪潮信息", "relation": "国内 AI 服务器整机龙头（直接同业）", "sub_tag": "通用与 AI 训练服务器整机对标", "path": None},
            {"symbol": "000938.SZ", "name": "紫光股份", "relation": "新华三 ICT 算力网络与服务器龙头（直接同业）", "sub_tag": "交换机 + AI 服务器算力一体化", "path": None},
            {"symbol": "688256.SS", "name": "寒武纪", "relation": "国产云端 AI 加速芯片核心标的", "sub_tag": "国产智算生态上游芯片联动", "path": None},
        ),
    },
    "hudian": {
        "sector_name": "A 股 AI 服务器与 800G/1.6T 交换机高速 PCB 产业链",
        "sub_industry": "高多层高速印制电路板 (PCB) · AI 算力与数据中心交换机板",
        "chain_position": "北美与国内 AI GPU 服务器及 800G 高速交换机 PCB 核心主力供应商（算力硬件中游）",
        "core_drivers": (
            "北美云厂商 AI 资本开支、GPU 加速卡基板与 800G/1.6T 以太网交换机升级",
            "高层数高阶 HDI 良率壁垒与高端产能爬坡带来的产品结构毛利升级",
            "费城半导体算力硬件映射 (SOXX) 与光通信/算力网络板块联动 (515880.SS)",
        ),
        "peers": (
            {"symbol": "300476.SZ", "name": "胜宏科技", "relation": "AI GPU 加速卡高阶 HDI/高多层 PCB 核心同业", "sub_tag": "AI 算力板直接竞争与强共振", "path": "/shenghong"},
            {"symbol": "002916.SZ", "name": "深南电路", "relation": "通信与服务器高多层 PCB + ABF 载板龙头", "sub_tag": "高速数通板直接同业", "path": None},
            {"symbol": "002384.SZ", "name": "东山精密", "relation": "FPC 软板 + AI 服务器硬板精密制造龙头", "sub_tag": "PCB 产业链横向同业", "path": "/dongshan"},
            {"symbol": "600183.SS", "name": "生益科技", "relation": "上游高频高速覆铜板 (CCL) 核心龙头", "sub_tag": "极低损耗 CCL 原材料联动", "path": None},
            {"symbol": "600176.SS", "name": "中国巨石", "relation": "上游 AI 电子级细纱与 Low-Dk 电子布龙头", "sub_tag": "PCB 玻纤基材上游锚", "path": "/jushi"},
        ),
    },
    "tongfu": {
        "sector_name": "A 股半导体先进封装测试 (Chiplet / 2.5D / FCBGA) 产业链",
        "sub_industry": "集成电路先进封测 (OSAT) · Chiplet 大尺寸多芯片封装",
        "chain_position": "AMD 核心封测主力工厂（槟城+苏州）+ 国内高性能算力/存储先进封测龙头（半导体后道核心层）",
        "core_drivers": (
            "AMD PC/服务器 CPU 与 AI GPU 出货周期及 Chiplet 先进封装产能稼动率",
            "国内算力芯片、高带宽存储与车规芯片本土化先进封测需求放量",
            "全球半导体周期复苏 (SOXX) 与国内半导体设备封测板块共振 (512480.SS)",
        ),
        "peers": (
            {"symbol": "600584.SS", "name": "长电科技", "relation": "国内第一、全球前三大半导体封测龙头（直接同业）", "sub_tag": "XDFOI 先进封装直接对标", "path": "/changdian"},
            {"symbol": "002185.SZ", "name": "华天科技", "relation": "国内封测三巨头之一（直接同业）", "sub_tag": "传统与先进封装稼动率同步锚", "path": None},
            {"symbol": "688525.SS", "name": "佰维存储", "relation": "存储模组 + 晶圆级先进封测一体化同业", "sub_tag": "存储先进封测联动", "path": "/baiwei"},
            {"symbol": "688041.SS", "name": "海光信息", "relation": "国产 x86 CPU + DCU 算力芯片设计龙头", "sub_tag": "上游高性能芯片封测需求锚", "path": "/haiguang"},
        ),
    },
    "baiwei": {
        "sector_name": "A 股 AI 端侧/企业级存储模组与晶圆级先进封测",
        "sub_industry": "嵌入式存储 (ePOP/UFS) · 企业级存储 + 晶圆级先进封测",
        "chain_position": "研发封测一体化存储模组龙头（AI 穿戴/手机端侧存储 + 服务器企业级存储中游）",
        "core_drivers": (
            "AI 手机、AI 穿戴眼镜高集成度 ePOP/LPDDR5 存储放量与库存成本弹性",
            "全球 NAND / DRAM 现货与合约价周期及美光价格映射 (MU)",
            "晶圆级先进封测项目产能释放与国产存储供应链景气共振 (512480.SS)",
        ),
        "peers": (
            {"symbol": "300475.SZ", "name": "香农芯创", "relation": "AI 企业级存储分销与海普模组（直接同业）", "sub_tag": "存储周期高弹性双子星", "path": "/xiangnong"},
            {"symbol": "603986.SS", "name": "兆易创新", "relation": "国内 NOR Flash 与利基 DRAM 存储设计龙头", "sub_tag": "上游国产存储芯片设计锚", "path": "/zhaoyi"},
            {"symbol": "688825.SS", "name": "长鑫科技", "relation": "上游国产通用 DRAM 晶圆原厂龙头", "sub_tag": "本土 DRAM 颗粒上游核心", "path": "/changxin"},
            {"symbol": "001309.SZ", "name": "德明利", "relation": "自研主控与固态存储模组直接同业", "sub_tag": "存储模组价格弹性同业", "path": None},
            {"symbol": "002156.SZ", "name": "通富微电", "relation": "先进半导体封测龙头", "sub_tag": "晶圆级先进封测估值联动", "path": "/tongfu"},
        ),
    },
    "zhaoshang": {
        "sector_name": "A 股远洋油运 (VLCC) 与干散货航运高股息周期",
        "sub_industry": "VLCC 超大型油轮 + VLOC/干散货 + LNG 与汽车滚装船队",
        "chain_position": "全球最大 VLCC 油轮与 VLOC 船东之一（油散双核驱动 + 央企红利现金牛）",
        "core_drivers": (
            "全球 VLCC 船队老龄化供给刚性约束、长航距原油海运运价 (TD3C) 与油价映射 (USO)",
            "BDI 干散货景气周期、LNG 长约稳定现金流与汽车出海滚装船利润托底",
            "央企高分红回报与 A 股红利周期资源资产配置资金共振 (510880.SS)",
        ),
        "peers": (
            {"symbol": "600026.SS", "name": "中远海能", "relation": "国内油运与 LNG 运输双寡头（最直接同业）", "sub_tag": "VLCC 外贸油运弹性高度同步", "path": None},
            {"symbol": "601975.SS", "name": "招商南油", "relation": "招商系中小船型成品油轮龙头", "sub_tag": "内外贸成品油运价联动", "path": None},
            {"symbol": "601919.SS", "name": "中远海控", "relation": "全球集装箱航运央企高股息龙头", "sub_tag": "远洋航运板块估值与红利风向标", "path": None},
            {"symbol": "600900.SS", "name": "长江电力", "relation": "央企大盘红利现金流基准锚", "sub_tag": "高股息红利风格温度计", "path": "/changjiang"},
        ),
    },
    "zhaoyi": {
        "sector_name": "A 股存储芯片设计 (NOR Flash / 利基 DRAM) 与通用 MCU 半导体",
        "sub_industry": "NOR Flash 全球龙头 · 自研利基型 DRAM · 32 位通用/车规 MCU",
        "chain_position": "中国大陆存储与 MCU Fabless 芯片设计白马龙头（上游芯片设计层）",
        "core_drivers": (
            "海外大厂退出 DDR3/DDR4 利基产能带来的自研利基 DRAM 量价齐升与美光映射 (MU)",
            "AI PC / AIoT / 车规电子驱动高容量 NOR Flash 与 32 位 MCU 补库复苏",
            "与长鑫科技在 DRAM 代工生态的深度协同及半导体 ETF 主力资金配置 (512480.SS)",
        ),
        "peers": (
            {"symbol": "688825.SS", "name": "长鑫科技", "relation": "战略协同国产 DRAM 晶圆制造龙头", "sub_tag": "DRAM 代工与生态合作紧密锚", "path": "/changxin"},
            {"symbol": "300223.SZ", "name": "北京君正", "relation": "车规/工业 SRAM 与利基 DRAM 芯片设计直接同业", "sub_tag": "存储 Fabless 直接对标", "path": None},
            {"symbol": "688525.SS", "name": "佰维存储", "relation": "下游嵌入式与企业级存储模组封测龙头", "sub_tag": "存储周期中下游联动", "path": "/baiwei"},
            {"symbol": "300475.SZ", "name": "香农芯创", "relation": "AI 服务器存储分销与企业级模组龙头", "sub_tag": "存储涨价周期弹性联动", "path": "/xiangnong"},
            {"symbol": "688008.SS", "name": "澜起科技", "relation": "服务器 DDR5 内存接口芯片白马龙头", "sub_tag": "A 股存储芯片机构核心重仓锚", "path": None},
        ),
    },
    "dongshan": {
        "sector_name": "A 股消费电子果链 FPC 软板、新能源精密结构件与算力硬板",
        "sub_industry": "全球前二 FPC 柔性电路板 · 果链精密制造 · 新能源车结构件与算力 PCB",
        "chain_position": "苹果端侧 FPC 软板核心主力 + 北美新能源大客户精密制造双轮驱动龙头（消费电子果链中游）",
        "core_drivers": (
            "苹果 AI 手机与穿戴终端换机周期带来的高价值量 FPC 软板规格升级 (AAPL / QQQ)",
            "北美新能源车企电池结构件/水冷板放量及 AI 服务器硬板/光模块业务拓展",
            "消费电子果链核心龙头（鹏鼎/立讯/歌尔/蓝思）与通信硬件板块景气共振 (515880.SS)",
        ),
        "peers": (
            {"symbol": "002938.SZ", "name": "鹏鼎控股", "relation": "全球第一大 FPC 软板与果链 PCB 龙头（最直接同业）", "sub_tag": "果链软板份额与稼动率同步锚", "path": "/pengding"},
            {"symbol": "002475.SZ", "name": "立讯精密", "relation": "果链 AI 终端整机与高速铜连接精密制造总龙头", "sub_tag": "消费电子果链核心风向标", "path": "/lixun"},
            {"symbol": "002241.SZ", "name": "歌尔股份", "relation": "果链声学微电子与 AI/XR 智能穿戴整机精密制造同业", "sub_tag": "消费电子果链稼动率联动", "path": None},
            {"symbol": "300433.SZ", "name": "蓝思科技", "relation": "果链外观玻璃盖板与消费电子精密结构件龙头", "sub_tag": "果链新机备货周期同步锚", "path": None},
            {"symbol": "300476.SZ", "name": "胜宏科技", "relation": "英伟达链 AI 算力高阶 HDI 与高多层 PCB 龙头", "sub_tag": "AI 硬板 PCB 跨链估值参考", "path": "/shenghong"},
        ),
    },
    "lixun": {
        "sector_name": "A 股苹果消费电子整机组装、精密零组件与 AI 高速互连总龙头",
        "sub_industry": "果链消费电子整机/声学/模组 · AI 服务器高速铜连接/光模块 · 汽车电子",
        "chain_position": "中国消费电子果链平台型总龙头（iPhone/Watch/AirPods/Vision 核心组装与零组件 + AI 通信互连第二曲线）",
        "core_drivers": (
            "苹果 AI 终端换机周期、新机整机组装份额提升与垂直整合零组件毛利扩张 (AAPL)",
            "北美数据中心高速铜缆 (DAC/ACC)、液冷散热与汽车智能座舱/线束业务放量",
            "消费电子果链核心龙头（鹏鼎/东山/歌尔/蓝思）景气度与外资科技风险偏好共振 (515880.SS)",
        ),
        "peers": (
            {"symbol": "002938.SZ", "name": "鹏鼎控股", "relation": "全球第一大果链 FPC/SLP 软硬板核心龙头（直接同链）", "sub_tag": "果链核心零件稼动率同步锚", "path": "/pengding"},
            {"symbol": "002384.SZ", "name": "东山精密", "relation": "全球前二果链 FPC 软板与新能源精密结构件龙头", "sub_tag": "果链精密制造双核联动", "path": "/dongshan"},
            {"symbol": "002241.SZ", "name": "歌尔股份", "relation": "果链声学器件与 XR/穿戴智能硬件整机同业", "sub_tag": "消费电子穿戴与声学直接对标", "path": None},
            {"symbol": "300433.SZ", "name": "蓝思科技", "relation": "果链外观玻璃盖板与结构件核心供应商", "sub_tag": "果链新机备货周期风向标", "path": None},
            {"symbol": "002600.SZ", "name": "领益智造", "relation": "果链精密功能件、模切件与 AI 手机散热模组同业", "sub_tag": "消费电子精密功能件同业", "path": None},
        ),
    },
    "pengding": {
        "sector_name": "A 股全球第一大果链 PCB（FPC 软板 / SLP 类载板 / 高阶 HDI）龙头",
        "sub_industry": "全球营收第一 PCB 厂商 · 苹果 FPC 软板与 SLP 类载板 · AI 端侧/服务器高阶 HDI",
        "chain_position": "苹果核心软板 (FPC) 与类载板 (SLP) 绝对主力供应商（纯度最高的高端果链 PCB 龙头）",
        "core_drivers": (
            "苹果 AI 手机主板 SLP 升级、电池/显示/折叠屏 FPC 单机价值量提升与季度备货周期 (AAPL)",
            "AI 端侧硬件（AI 眼镜/AI PC）与高阶 AI 服务器 HDI 软硬结合板产能爬坡",
            "消费电子果链龙头（立讯/东山/歌尔/蓝思）稼动率与美元汇率/科技风险偏好联动 (515880.SS)",
        ),
        "peers": (
            {"symbol": "002384.SZ", "name": "东山精密", "relation": "全球前二果链 FPC 软板核心龙头（最直接同业）", "sub_tag": "果链 FPC 软板双寡头直接对标", "path": "/dongshan"},
            {"symbol": "002475.SZ", "name": "立讯精密", "relation": "果链消费电子整机组装与精密零组件总龙头", "sub_tag": "消费电子果链总景气风向标", "path": "/lixun"},
            {"symbol": "002241.SZ", "name": "歌尔股份", "relation": "果链声学微电子与 XR 智能穿戴核心供应商", "sub_tag": "果链消费电子旺季备货联动", "path": None},
            {"symbol": "300433.SZ", "name": "蓝思科技", "relation": "果链精密结构件与外观防护玻璃盖板龙头", "sub_tag": "苹果终端出货弹性同步锚", "path": None},
            {"symbol": "002463.SZ", "name": "沪电股份", "relation": "AI 服务器与高速交换机数通硬板 PCB 龙头", "sub_tag": "高端 PCB 板块跨链估值参考", "path": "/hudian"},
        ),
    },
    "shenghong": {
        "sector_name": "A 股 AI 算力加速卡高阶 HDI 与高多层 PCB 产业链",
        "sub_industry": "高阶高密度互连板 (HDI) · 超高多层 AI 服务器加速卡 PCB",
        "chain_position": "全球 AI GPU 加速卡高阶 HDI 与高多层服务器 PCB 核心弹性龙头（算力硬件中游）",
        "core_drivers": (
            "北美 AI 芯片龙头新一代 GPU 架构对 5 阶/6 阶高阶 HDI 算力板的需求爆发",
            "AI 服务器主板、高速交换机与智驾汽车电子 PCB 订单结构高毛利化",
            "海外 AI 芯片资本开支 (SOXX) 与国内算力通信硬件板块共振 (515880.SS)",
        ),
        "peers": (
            {"symbol": "002463.SZ", "name": "沪电股份", "relation": "AI 服务器与高速交换机 PCB 双龙头（最直接同业）", "sub_tag": "AI 数通 PCB 最强共振锚", "path": "/hudian"},
            {"symbol": "002916.SZ", "name": "深南电路", "relation": "高速通信与服务器高多层 PCB 龙头", "sub_tag": "数通 PCB 行业景气同业", "path": None},
            {"symbol": "603228.SS", "name": "景旺电子", "relation": "车规与服务器高多层/HDI 电路板同业", "sub_tag": "高阶 HDI 扩产直接同业", "path": None},
            {"symbol": "002384.SZ", "name": "东山精密", "relation": "FPC 软板 + AI 算力硬板精密制造同业", "sub_tag": "PCB 板块横向估值联动", "path": "/dongshan"},
            {"symbol": "600183.SS", "name": "生益科技", "relation": "上游极低损耗高频高速覆铜板 (CCL) 龙头", "sub_tag": "高端基材供应链联动", "path": None},
        ),
    },
    "jiuan": {
        "sector_name": "A 股家用医疗器械出海 (iHealth) 与高现金储备资产管理",
        "sub_industry": "家用慢病检测/POCT 体外诊断 · 美元固收与科技大类资产配置",
        "chain_position": "欧美家用医疗健康品牌 iHealth 运营方 + 超百亿净现金低估值医疗器械标的",
        "core_drivers": (
            "北美呼吸道多联检 POCT 试剂、家用血压血糖慢病管理及 CGM 持续血糖监测新品进展",
            "大额美元国债/固收与科技资产组合投资收益对美债利率与汇率的映射 (TLT / USD/CNY)",
            "高现金安全垫、股份回购分红与医疗器械板块估值修复联动 (512170.SS)",
        ),
        "peers": (
            {"symbol": "002223.SZ", "name": "鱼跃医疗", "relation": "国内家用医疗器械与慢病健康管理龙头（最直接同业）", "sub_tag": "血压/血糖/呼吸家用器械对标", "path": None},
            {"symbol": "300760.SZ", "name": "迈瑞医疗", "relation": "A 股医疗器械与体外诊断出海总龙头", "sub_tag": "医疗器械板块机构定价锚", "path": None},
            {"symbol": "512170.SS", "name": "医疗ETF", "relation": "A 股医疗器械与医疗服务核心指数载体", "sub_tag": "医疗板块整体贝塔基准", "path": None},
        ),
    },
    "jingce": {
        "sector_name": "A 股半导体前道量检测设备与新型显示检测装备",
        "sub_industry": "半导体前道膜厚/OCD/电子束量检测 + 存储老化测试 + 显示检测",
        "chain_position": "对标 KLA 的国产晶圆厂前道光学/电子束量检测核心突破者（半导体设备上游卡脖子层）",
        "core_drivers": (
            "国内先进逻辑与存储晶圆厂扩产对前道膜厚、明暗场缺陷检测与电子束设备国产替代订单",
            "子公司武汉精鸿在 DRAM/HBM 存储晶圆老化与 CP/FT 测试设备的批量交付",
            "OLED/Micro-OLED 显示检测需求回暖与半导体设备板块景气共振 (512480.SS)",
        ),
        "peers": (
            {"symbol": "688361.SS", "name": "中科飞测", "relation": "国产半导体前道光学量检测纯正龙头（最直接同业）", "sub_tag": "前道无图形/图形缺陷检测直接对标", "path": None},
            {"symbol": "300604.SZ", "name": "长川科技", "relation": "国产半导体后道测试机与分选机龙头", "sub_tag": "半导体测试装备联动同业", "path": None},
            {"symbol": "002371.SZ", "name": "北方华创", "relation": "国产半导体晶圆制造平台型设备总龙头", "sub_tag": "晶圆厂资本开支核心锚", "path": None},
            {"symbol": "688825.SS", "name": "长鑫科技", "relation": "下游国产 DRAM 存储晶圆扩产核心客户代表", "sub_tag": "存储产线设备招标景气锚", "path": "/changxin"},
        ),
    },
    "changdian": {
        "sector_name": "A 股半导体先进封装测试全球龙头 (XDFOI / SiP / 存储封测)",
        "sub_industry": "全球第三、中国大陆第一集成电路封测 (OSAT) · XDFOI 2.5D/3D Chiplet",
        "chain_position": "华润入主央企赋能的全球 OSAT 封测巨头 + 晟碟上海企业级闪存封测（半导体封测龙头层）",
        "core_drivers": (
            "XDFOI 高密度多维异构集成在高性能 AI 算力、网络交换芯片与 HBM 协同封装的量产放量",
            "并表晟碟半导体（上海）切入全球高端企业级/消费级 NAND 闪存封测增量",
            "全球智能手机 SiP 射频模组、车规芯片补库与半导体封测稼动率上行周期 (SOXX / 512480.SS)",
        ),
        "peers": (
            {"symbol": "002156.SZ", "name": "通富微电", "relation": "国内第二大先进封测龙头（最直接同业）", "sub_tag": "AI 算力 Chiplet 先进封测双雄", "path": "/tongfu"},
            {"symbol": "002185.SZ", "name": "华天科技", "relation": "国内封测三巨头之一（直接同业）", "sub_tag": "本土封测行业稼动率与调价联动", "path": None},
            {"symbol": "688525.SS", "name": "佰维存储", "relation": "存储模组 + 晶圆级先进封测同业", "sub_tag": "企业级与端侧存储封测共振", "path": "/baiwei"},
            {"symbol": "603986.SS", "name": "兆易创新", "relation": "上游国产存储与 MCU 芯片设计白马龙头", "sub_tag": "本土 Fabless 投片封测需求锚", "path": "/zhaoyi"},
        ),
    },
    "saiwei": {
        "sector_name": "A 股 MEMS 微机电芯片纯晶圆代工与氮化镓半导体",
        "sub_industry": "全球领先 MEMS 纯代工 (Pure-Foundry) · 硅光子/BAW 滤波器/微振镜晶圆制造",
        "chain_position": "北京亦庄 FAB3 本土稀缺 8 英寸 MEMS 特色工艺纯代工龙头（半导体晶圆制造核心层）",
        "core_drivers": (
            "北京 FAB3 产线在硅麦克风、BAW 射频滤波器、车载激光雷达微振镜与医疗生物芯片的良率爬坡放量",
            "AI 数据中心光互连硅光子芯片与高频通信 MEMS 器件国产替代订单导入",
            "全球半导体制造景气周期 (SOXX) 与本土晶圆代工/封测板块联动共振 (512480.SS)",
        ),
        "peers": (
            {"symbol": "688981.SS", "name": "中芯国际", "relation": "国内晶圆代工总龙头（特色与先进工艺核心锚）", "sub_tag": "本土晶圆厂稼动率与定价风向标", "path": None},
            {"symbol": "688396.SS", "name": "华润微", "relation": "本土 MEMS 传感器与功率半导体特色工艺 IDM/代工龙头", "sub_tag": "8英寸特色工艺代工直接对标", "path": None},
            {"symbol": "002156.SZ", "name": "通富微电", "relation": "下游高端算力与 MEMS/SiP 先进封测龙头", "sub_tag": "晶圆制造与封测稼动率联动", "path": "/tongfu"},
            {"symbol": "600584.SS", "name": "长电科技", "relation": "全球第三先进封测与 SiP 微系统集成巨头", "sub_tag": "传感器与射频微系统封测协同", "path": "/changdian"},
        ),
    },
    "changshan": {
        "sector_name": "A 股华为鸿蒙/鲲鹏/昇腾全栈生态与政企信创软件服务",
        "sub_industry": "国产信创系统集成 · 华为原生鸿蒙与昇腾智算行业解决方案",
        "chain_position": "剥离纺织聚焦软件主业的华为钻石级全栈合作伙伴与政务国资云核心实施商（信创软件应用层）",
        "core_drivers": (
            "华为鲲鹏/昇腾智算中心建设、原生鸿蒙政企应用迁移与央国企信创替代招标加速",
            "北明软件在金融、政务、能源及智慧城市数字化综合解决方案的订单转化",
            "全球云软件情绪映射 (IGV) 与 A 股国产软件/计算机信创板块资金抱团共振 (512720.SS)",
        ),
        "peers": (
            {"symbol": "300339.SZ", "name": "润和软件", "relation": "开源鸿蒙 OpenHarmony 与欧拉操作系统核心龙头（最直接同业）", "sub_tag": "华为鸿蒙软件生态最强情绪共振锚", "path": None},
            {"symbol": "002261.SZ", "name": "拓维信息", "relation": "华为昇腾 AI 服务器 + 开源鸿蒙软硬一体核心伙伴（直接同业）", "sub_tag": "昇腾算力+鸿蒙双主线直接对标", "path": None},
            {"symbol": "301236.SZ", "name": "软通动力", "relation": "国内 IT 软件技术服务与鸿蒙生态总龙头", "sub_tag": "华为生态软件研发与信创整机联动", "path": None},
            {"symbol": "600536.SS", "name": "中国软件", "relation": "麒麟国产操作系统与党政信创国家队核心旗舰", "sub_tag": "国产基础软件信创板块定价锚", "path": None},
            {"symbol": "300017.SZ", "name": "网宿科技", "relation": "边缘云计算、CDN 安全与智算液冷 IDC 服务龙头", "sub_tag": "云计算与 AI 应用基础设施横向联动", "path": "/wangsu"},
        ),
    },
    "wangsu": {
        "sector_name": "A 股全球边缘云计算、CDN 安全与浸没式液冷智算中心",
        "sub_industry": "CDN 及边缘计算平台 · 云安全零信任 · 绿色液冷 IDC 算力服务",
        "chain_position": "拥有全球分布式边缘节点网络的 AI 边缘推理加速、出海分发与液冷算力服务龙头（云算力服务层）",
        "core_drivers": (
            "中国互联网短剧/游戏/电商与多模态 AI 应用出海带来的海外 CDN 分发、边缘计算及安全高毛利增长",
            "子公司绿色云图浸没式液冷技术在智算中心节能改造及边缘 GPU 推理节点的商业化落地",
            "北美云计算软件景气映射 (IGV) 与国内计算机/IDC 算力服务板块共振 (512720.SS)",
        ),
        "peers": (
            {"symbol": "300383.SZ", "name": "光环新网", "relation": "一线城市核心 IDC 数据中心与 AWS 云计算运营龙头（直接同业）", "sub_tag": "云计算与算力中心上架率直接对标", "path": None},
            {"symbol": "300738.SZ", "name": "奥飞数据", "relation": "高弹性 AI 智算 IDC 数据中心与海外云节点同业", "sub_tag": "智算租赁与出海网络基础设施共振", "path": None},
            {"symbol": "300442.SZ", "name": "润泽科技", "relation": "园区级超大规模液冷智算中心 (AIDC) 龙头", "sub_tag": "液冷智算中心景气风向标", "path": None},
            {"symbol": "000158.SZ", "name": "常山北明", "relation": "国产智算系统集成与信创云软件服务代表", "sub_tag": "计算机信创与算力应用情绪联动", "path": "/changshan"},
        ),
    },
    "sanhua": {
        "sector_name": "A 股全球新能源汽车热管理与人形机器人机电执行器总龙头",
        "sub_industry": "车规热管理阀泵集成组件 · 人形机器人旋转/直线机电执行器 · 制冷智控部件",
        "chain_position": "深度绑定北美电动车与人形机器人巨头的全球热管理流体控制霸主（特斯拉链精密制造核心层）",
        "core_drivers": (
            "北美新能源车大客户全球排产交付与人形机器人 Optimus 机电执行器定点量产推进 (TSLA)",
            "全球变频空调/热泵能效升级及储能/智算中心液冷温控阀门出海高确定性现金流 (USD/CNY)",
            "新能源汽车热管理与人形机器人核心零部件板块机构资金共振 (515700.SS)",
        ),
        "peers": (
            {"symbol": "601689.SS", "name": "拓普集团", "relation": "特斯拉汽车底盘热管理 + 人形机器人执行器双寡头（最直接同业）", "sub_tag": "T链汽零+机器人执行器最强双生锚", "path": None},
            {"symbol": "002126.SZ", "name": "银轮股份", "relation": "新能源汽车热管理与数据中心算力液冷龙头（直接同业）", "sub_tag": "车规与储能/算力热管理直接对标", "path": None},
            {"symbol": "300124.SZ", "name": "汇川技术", "relation": "国内工业伺服系统、新能源车电控与机器人核心部件总龙头", "sub_tag": "高端机电控制与自动化制造业定价锚", "path": None},
            {"symbol": "603728.SS", "name": "鸣志电器", "relation": "人形机器人灵巧手空心杯电机与精密运动控制核心龙头", "sub_tag": "人形机器人板块高弹性共振标的", "path": None},
            {"symbol": "002475.SZ", "name": "立讯精密", "relation": "北美科技大客户全球精密制造出海白马龙头", "sub_tag": "出海精密制造大白马跨链估值参考", "path": "/lixun"},
        ),
    },
    "guojifucai": {
        "sector_name": "A 股玻璃纤维新材料、风电高模纱与 AI 电子级细纱电子布",
        "sub_industry": "无碱玻纤粗纱 · LD 低介电特种电子细纱与超薄电子布",
        "chain_position": "全球前四玻璃纤维制造商 + 风电高模玻纤与 AI 高频高速 PCB 电子布高弹性供应商（新材料上游层）",
        "core_drivers": (
            "行业池窑冷修控产与粗纱/电子纱多轮复价提价带来的吨净利底部反转弹性",
            "5G/AI 高速服务器 PCB/CCL 用 LD 低介电电子细纱与超薄电子布国产替代放量 (SOXX)",
            "大型海陆风电装机高模玻纤需求与玻纤新材料龙头联动修复 (600176.SS / 510300.SS)",
        ),
        "peers": (
            {"symbol": "600176.SS", "name": "中国巨石", "relation": "全球第一大玻璃纤维与电子布绝对龙头（最直接同业）", "sub_tag": "玻纤行业提价周期与成本定价总锚", "path": "/jushi"},
            {"symbol": "002080.SZ", "name": "中材科技", "relation": "全球第二大玻纤 + Low-Dk 特种电子布核心龙头（直接同业）", "sub_tag": "风电玻纤与 AI 特种电子布直接对标", "path": None},
            {"symbol": "600183.SS", "name": "生益科技", "relation": "下游高频高速覆铜板 (CCL) 核心客户代表", "sub_tag": "电子级玻纤布下游稼动率需求锚", "path": None},
            {"symbol": "002463.SZ", "name": "沪电股份", "relation": "终端 AI 服务器高速 PCB 核心龙头", "sub_tag": "AI 算力硬板上游电子布景气映射", "path": "/hudian"},
        ),
    },
    "fenghua": {
        "sector_name": "A 股高端被动电子元器件与车规/AI 服务器高容 MLCC 龙头",
        "sub_industry": "片式多层陶瓷电容器 (MLCC) · 片式电阻器 · 电感与电子功能材料",
        "chain_position": "广晟控股旗下大陆第一大 MLCC 制造商，突破高端车规、工控与 AI 算力高容阻容元件（电子元器件基础层）",
        "core_drivers": (
            "全球被动元件库存出清后的稼动率回升、MLCC/片式电阻结构性涨价周期与村田/三星高端份额替代",
            "AI 服务器主板/电源单机 MLCC 用量翻倍及新能源汽车三电/智驾车规级高可靠阻容放量",
            "全球半导体电子硬件周期 (SOXX) 与国内被动元件同业景气共振 (512480.SS)",
        ),
        "peers": (
            {"symbol": "300408.SZ", "name": "三环集团", "relation": "国内高容 MLCC 与电子陶瓷劈刀/基座龙头（最直接同业）", "sub_tag": "国产高容 MLCC 扩产与涨价最强共振锚", "path": None},
            {"symbol": "002138.SZ", "name": "顺络电子", "relation": "国内片式电感与 AI 服务器一体成型电感龙头（直接同业）", "sub_tag": "被动元器件稼动率与端侧/算力需求对标", "path": None},
            {"symbol": "600563.SS", "name": "法拉电子", "relation": "全球新能源车与光伏风电薄膜电容器绝对龙头", "sub_tag": "电容元器件细分白马估值锚", "path": None},
            {"symbol": "002859.SZ", "name": "洁美科技", "relation": "上游 MLCC 纸质载带与高端离型膜全球龙头", "sub_tag": "MLCC 行业下游开工率高频先行指标", "path": None},
        ),
    },
}


def resolve_any_stock_slug(key: str | None) -> str | None:
    if not key:
        return None
    return ALL_STOCK_ALIASES.get(str(key).strip().lower())


SECTOR_ARCHETYPE_EXTRA_SYMBOLS: tuple[str, ...] = (
    "USO",
    "TLT",
    "CNY=X",
    "510880.SS",
    "512480.SS",
    "512720.SS",
    "515700.SS",
    "IGV",
    "TSLA",
)

_ARCHETYPE_MODEL_CACHE: dict[str, Any] | None = None
_CRASH_RISK_MODEL_CACHE: dict[str, Any] | None = None
_TAIL_ALPHA_MODEL_CACHE: dict[str, Any] | None = None


def _load_sector_archetypes_model() -> dict[str, Any] | None:
    global _ARCHETYPE_MODEL_CACHE
    if _ARCHETYPE_MODEL_CACHE is not None:
        return _ARCHETYPE_MODEL_CACHE
    model_path = Path(__file__).resolve().parent / "models" / "sector_archetypes.json"
    if not model_path.is_file():
        return None
    try:
        _ARCHETYPE_MODEL_CACHE = json.loads(model_path.read_text(encoding="utf-8"))
        return _ARCHETYPE_MODEL_CACHE
    except Exception:
        return None


def _load_global_crash_risk_model() -> dict[str, Any] | None:
    global _CRASH_RISK_MODEL_CACHE
    if _CRASH_RISK_MODEL_CACHE is not None:
        return _CRASH_RISK_MODEL_CACHE
    model_path = Path(__file__).resolve().parent / "models" / "global_crash_risk.json"
    if not model_path.is_file():
        return None
    try:
        _CRASH_RISK_MODEL_CACHE = json.loads(model_path.read_text(encoding="utf-8"))
        return _CRASH_RISK_MODEL_CACHE
    except Exception:
        return None


def _load_global_tail_alpha_model() -> dict[str, Any] | None:
    global _TAIL_ALPHA_MODEL_CACHE
    if _TAIL_ALPHA_MODEL_CACHE is not None:
        return _TAIL_ALPHA_MODEL_CACHE
    model_path = Path(__file__).resolve().parent / "models" / "global_tail_alpha_v4.json"
    if not model_path.is_file():
        return None
    try:
        _TAIL_ALPHA_MODEL_CACHE = json.loads(model_path.read_text(encoding="utf-8"))
        return _TAIL_ALPHA_MODEL_CACHE
    except Exception:
        return None


def _safe_corr_tail(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 4:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = 0.0
    vy = 0.0
    cov = 0.0
    for k in range(n):
        dx = xs[k] - mx
        dy = ys[k] - my
        vx += dx * dx
        vy += dy * dy
        cov += dx * dy
    if vx <= 1e-12 or vy <= 1e-12:
        return 0.0
    return _clip_val(cov / math.sqrt(vx * vy), -1.0, 1.0)


def _ts_rank_scaled_tail(arr: list[float]) -> float:
    n = len(arr)
    if n < 3:
        return 0.0
    cur = arr[-1]
    less = 0
    eq = 0
    for v in arr:
        if v < cur:
            less += 1
        elif v == cur:
            eq += 1
    rk = (less + 0.5 * max(eq - 1, 0)) / max(n - 1, 1)
    return _clip_val(2.0 * rk - 1.0, -1.0, 1.0)


def _limit_pct_ashare(sym: str) -> float | None:
    if not (sym.endswith(".SS") or sym.endswith(".SZ")):
        return None
    if sym.startswith("000001"):
        return None
    code = sym.split(".")[0]
    if code.startswith(("300", "301", "688", "689")):
        return 0.195
    return 0.095


_ROTATION = json.loads(Path(__file__).with_name("rotation.json").read_text(encoding="utf-8"))

ADAPTIVE_EXIT_POLICY: dict[str, Any] = {
    "version": "adaptive-regime-v3",
    "init_stop_atr_mult": 2.8,
    "init_stop_min_pct": 6.0,
    "init_stop_max_pct": 14.0,
    "be_trigger_atr_mult": 2.2,
    "be_trigger_max_pct": 11.0,
    "be_lock_pct": 0.8,
    "trail_trigger_atr_mult": 3.2,
    "trail_trigger_max_pct": 15.5,
    "trail_atr_mult": 3.2,
    "trail_min_pct": 8.5,
    "trail_max_pct": 17.0,
    "stagnation_days": 15,
    "bear_init_stop_atr_mult": 2.4,
    "bear_init_stop_min_pct": 5.5,
    "bear_init_stop_max_pct": 11.0,
    "bear_be_trigger_atr_mult": 1.5,
    "bear_be_trigger_min_pct": 3.5,
    "bear_be_trigger_max_pct": 7.0,
    "bear_trail_trigger_atr_mult": 2.2,
    "bear_trail_trigger_min_pct": 6.5,
    "bear_trail_trigger_max_pct": 11.5,
    "bear_trail_atr_mult": 2.2,
    "bear_trail_min_pct": 6.0,
    "bear_trail_max_pct": 12.0,
    "bear_stagnation_days": 10,
    "bear_require_sniper_buy": False,
    "recede_runup_120d_min": 0.65,
    "recede_drawdown_120d_min": 0.18,
    "crash_quick_cut_z": 0.90,
    "dividend_disable_stagnation": True,
    "risk_budget_pct": 1.6,
    "sector_cap_pct": 45.0,
    **_ROTATION["policy"],
}

ROTATION_GROUP_LABELS = _ROTATION["labels"]
ROTATION_GROUPS = _ROTATION["groups"]

_ROLE_CN: dict[str, str] = {
    "breakout": "放量先锋",
    "leader": "龙头",
    "mid": "中段",
    "laggard": "弱势补涨",
}


def compute_sector_rotation(
    slug: str,
    rows_by_sym: dict[str, list[dict[str, Any]]],
    *,
    cutoff_iso: str,
    target_rows: list[dict[str, Any]] | None = None,
    align_dates: list[str] | None = None,
    series_out: dict[str, list[int]] | None = None,
) -> dict[str, Any]:
    """Compute strictly point-in-time (<= cutoff_iso) sector rotation metrics and soft-rotation risk status.

    Gracefully degrades when a stock is unknown (defaults to `def_other`) or when peer/group
    history is sparse (falls back to native per-stock risk controls without raising).
    """
    group = ROTATION_GROUPS.get(slug, "def_other")
    group_label = ROTATION_GROUP_LABELS.get(group, ROTATION_GROUP_LABELS["def_other"])
    pol = ADAPTIVE_EXIT_POLICY

    if series_out is not None and align_dates is not None:
        series_out["rot_entry_block"] = [0] * len(align_dates)
        series_out["rot_hold_weak"] = [0] * len(align_dates)

    def _fallback(note: str) -> dict[str, Any]:
        return {
            "group": group,
            "group_label": group_label,
            "as_of": cutoff_iso,
            "rs_rank": None,
            "rs_total": 0,
            "n_stocks": 0,
            "ret20_pct": None,
            "ret60_pct": None,
            "breadth20": None,
            "breadth20_pct": None,
            "is_sector_turn": False,
            "stock_role": "mid",
            "stock_role_cn": _ROLE_CN["mid"],
            "entry_size_mult": 1.0,
            "entry_blocked": False,
            "hold_tighten": False,
            "trim_fraction": 0.0,
            "tighten_mult": 1.0,
            "risk_status": "正常开仓",
            "policy_version": str(pol["rot_policy_version"]),
            "degraded": True,
            "action_note_cn": note,
        }

    if not pol["rot_enabled"]:
        return _fallback("板块轮动已关闭")

    # Collect strictly <= cutoff_iso bars for all known stocks present in rows_by_sym
    techs: dict[str, dict[str, Any]] = {}
    dmaps: dict[str, dict[str, int]] = {}
    date_set: set[str] = set()

    candidate_slugs = list(ROTATION_GROUPS.keys())
    if slug not in ROTATION_GROUPS:
        candidate_slugs.append(slug)

    for s in candidate_slugs:
        if s == slug and target_rows is not None:
            raw = target_rows
        else:
            cfg_s = STOCK_REGISTRY.get(s)
            if not cfg_s:
                continue
            raw = rows_by_sym.get(cfg_s["symbol"]) or []
        bars = [r for r in raw if r.get("date") and str(r["date"]) <= cutoff_iso and float(r.get("close") or 0.0) > 0.0]
        if not bars:
            continue
        opens = [float(r.get("open") or r["close"]) for r in bars]
        closes = [float(r["close"]) for r in bars]
        vols = [float(r.get("volume") or 0.0) for r in bars]
        dates_s = [str(r["date"]) for r in bars]
        m = len(closes)
        ma20 = [0.0] * m
        ret20: list[float | None] = [None] * m
        ret60: list[float | None] = [None] * m
        vol_ratio = [1.0] * m
        for i in range(m):
            lo_m = max(0, i - 19)
            wc = [x for x in closes[lo_m : i + 1] if x > 0.0]
            ma20[i] = sum(wc) / len(wc) if wc else closes[i]
            if i >= 20 and closes[i - 20] > 0.0 and closes[i] > 0.0:
                ret20[i] = closes[i] / closes[i - 20] - 1.0
            if i >= 60 and closes[i - 60] > 0.0 and closes[i] > 0.0:
                ret60[i] = closes[i] / closes[i - 60] - 1.0
            if i >= 20:
                pv = [v for v in vols[i - 20 : i] if v > 0.0]
                if pv and vols[i] > 0.0:
                    vol_ratio[i] = vols[i] / (sum(pv) / len(pv))
        dm: dict[str, int] = {}
        for i, d in enumerate(dates_s):
            dm[d] = i
            date_set.add(d)
        techs[s] = {"opens": opens, "closes": closes, "ma20": ma20, "ret20": ret20, "ret60": ret60, "vol_ratio": vol_ratio}
        dmaps[s] = dm

    if not date_set or slug not in techs:
        return _fallback("板块样本不足，按个股原生风控执行")

    calendar = sorted(date_set)
    groups = list(ROTATION_GROUP_LABELS.keys())
    group_slugs: dict[str, list[str]] = {g: [] for g in groups}
    for s in techs:
        g = ROTATION_GROUPS.get(s, "def_other")
        group_slugs.setdefault(g, []).append(s)

    ret20_hist: dict[str, list[float | None]] = {g: [] for g in groups}
    last_turn_t: dict[str, int] = {g: -999 for g in groups}
    final_raw: dict[str, dict[str, Any]] = {}
    align_idx_map = {dd: idx for idx, dd in enumerate(align_dates)} if align_dates is not None else None

    for t_idx, d in enumerate(calendar):
        day_raw_g: dict[str, dict[str, Any]] = {}
        for g in groups:
            r20s: list[float] = []
            r60s: list[float] = []
            above_ma = 0
            n_ma = 0
            per_stk_r20: list[tuple[str, float]] = []
            for s in group_slugs.get(g, []):
                i = dmaps[s].get(d)
                if i is None:
                    continue
                c = techs[s]["closes"][i]
                ma = techs[s]["ma20"][i]
                if ma > 0.0:
                    n_ma += 1
                    if c > ma:
                        above_ma += 1
                r20 = techs[s]["ret20"][i]
                r60 = techs[s]["ret60"][i]
                if r20 is not None:
                    r20s.append(r20)
                    per_stk_r20.append((s, r20))
                if r60 is not None:
                    r60s.append(r60)

            s_r20 = (sum(r20s) / len(r20s)) if r20s else None
            s_r60 = (sum(r60s) / len(r60s)) if r60s else None
            breadth = (above_ma / n_ma) if n_ma > 0 else 0.5

            hist = ret20_hist[g]
            prev_r20 = hist[-1] if hist else None
            is_turn = False
            if s_r20 is not None and prev_r20 is not None and prev_r20 < 0.0 and s_r20 >= 0.0:
                recent = [x for x in hist[-10:] if x is not None]
                if recent and min(recent) <= -0.03 and (t_idx - last_turn_t[g]) >= 20:
                    is_turn = True
                    last_turn_t[g] = t_idx
            hist.append(s_r20)

            day_raw_g[g] = {
                "ret20": s_r20,
                "ret60": s_r60,
                "breadth20": breadth,
                "is_turn": is_turn,
                "n_stocks": n_ma,
                "per_stk_r20": per_stk_r20,
            }
            if t_idx == len(calendar) - 1:
                final_raw[g] = day_raw_g[g]

        if series_out is not None and align_idx_map is not None:
            ai = align_idx_map.get(d)
            if ai is not None:
                d_ranked = sorted(
                    [gg for gg in groups if day_raw_g[gg]["n_stocks"] > 0],
                    key=lambda gg: (day_raw_g[gg]["ret20"] is None, -(day_raw_g[gg]["ret20"] if day_raw_g[gg]["ret20"] is not None else -999.0), gg),
                )
                d_tot = len(d_ranked)
                if d_tot >= 2 and group in d_ranked:
                    d_rank = d_ranked.index(group) + 1
                    d_gd = day_raw_g[group]
                    d_br = float(d_gd["breadth20"])
                    d_r60 = d_gd["ret60"]
                    top_k_d = int(pol["rot_top_k"])
                    if d_rank > top_k_d and (d_br < float(pol["rot_weak_breadth_entry"]) or (d_r60 is not None and d_r60 < float(pol["rot_weak_ret60_entry"]))):
                        series_out["rot_entry_block"][ai] = 1
                    if d_rank > top_k_d and d_br < float(pol["rot_hold_weak_breadth"]):
                        series_out["rot_hold_weak"][ai] = 1

    ranked = sorted(
        [g for g in groups if final_raw.get(g, {}).get("n_stocks", 0) > 0],
        key=lambda g: (final_raw[g]["ret20"] is None, -(final_raw[g]["ret20"] if final_raw[g]["ret20"] is not None else -999.0), g),
    )
    rs_total = len(ranked)
    if group not in ranked:
        return _fallback("板块样本不足，按个股原生风控执行")
    rs_rank = ranked.index(group) + 1
    gd = final_raw[group]
    last_d = calendar[-1]
    ti = dmaps[slug].get(last_d)
    if ti is None:
        return _fallback("目标股最新日缺数据，按个股原生风控执行")

    o_last = techs[slug]["opens"][ti]
    c_last = techs[slug]["closes"][ti]
    ma_last = techs[slug]["ma20"][ti]
    vr_last = techs[slug]["vol_ratio"][ti]
    r20_last = techs[slug]["ret20"][ti]
    is_breakout = (c_last > o_last) and (vr_last >= 1.3) and (ma_last > 0.0) and (c_last > ma_last)

    per_stk_r20 = gd["per_stk_r20"]
    is_leader = False
    is_laggard = False
    if len(per_stk_r20) >= 2:
        sorted_p = sorted(per_stk_r20, key=lambda x: (-x[1], x[0]))
        is_leader = sorted_p[0][0] == slug
        is_laggard = sorted_p[-1][0] == slug
    elif len(per_stk_r20) == 1 and r20_last is not None and r20_last > 0.0:
        is_leader = True

    if is_breakout:
        stock_role = "breakout"
    elif is_leader:
        stock_role = "leader"
    elif is_laggard:
        stock_role = "laggard"
    else:
        stock_role = "mid"

    s_r20 = gd["ret20"]
    s_r60 = gd["ret60"]
    breadth = float(gd["breadth20"])
    is_turn = bool(gd["is_turn"])

    # Soft rotation conditions (only enforce rank filter when >= 2 groups present)
    top_k = int(pol["rot_top_k"])
    weak_entry = (
        rs_total >= 2
        and rs_rank > top_k
        and (breadth < float(pol["rot_weak_breadth_entry"]) or (s_r60 is not None and s_r60 < float(pol["rot_weak_ret60_entry"])))
    )
    hold_weak = rs_total >= 2 and rs_rank > top_k and breadth < float(pol["rot_hold_weak_breadth"])
    trim_frac = float(pol["rot_trim_fraction"]) if hold_weak else 0.0
    tighten_mult = float(pol["rot_tighten_mult"]) if hold_weak else 1.0

    if weak_entry:
        risk_status = "弱板块半仓"
        if hold_weak:
            action_note = f"{group_label} RS {rs_rank}/{rs_total} 偏弱（宽度 {round(breadth * 100.0, 1):.1f}%）：照常保留买卖点，新开仓控半仓(50%)；满仓首次转弱时减半，持仓止损/吊灯距离收紧30%"
        else:
            action_note = f"{group_label} RS {rs_rank}/{rs_total} 偏弱：照常保留买卖点，新开仓控半仓(50%)，持仓止损距离不变"
    elif hold_weak:
        risk_status = "新开半仓，持仓收紧止盈"
        action_note = f"{group_label} RS {rs_rank}/{rs_total} 宽度 {round(breadth * 100.0, 1):.1f}% < 50%：新开半仓，满仓首次转弱时减半，持仓止损/吊灯距离收紧30%"
    elif is_turn and stock_role in ("breakout", "leader"):
        risk_status = "正常开仓"
        action_note = f"{group_label} 触发由弱转强拐点且个股为{_ROLE_CN[stock_role]}：正常仓位执行"
    else:
        risk_status = "正常开仓"
        if rs_total < 2:
            action_note = f"{group_label} 单板块样本模式（{_ROLE_CN[stock_role]}），按个股原生风控执行"
        else:
            action_note = f"{group_label} RS {rs_rank}/{rs_total} · 宽度 {round(breadth * 100.0, 1):.1f}% · {_ROLE_CN[stock_role]}：正常开仓"

    return {
        "group": group,
        "group_label": group_label,
        "as_of": last_d,
        "rs_rank": rs_rank,
        "rs_total": rs_total,
        "n_stocks": int(gd["n_stocks"]),
        "ret20_pct": round(s_r20 * 100.0, 2) if s_r20 is not None else None,
        "ret60_pct": round(s_r60 * 100.0, 2) if s_r60 is not None else None,
        "breadth20": round(breadth, 4),
        "breadth20_pct": round(breadth * 100.0, 1),
        "is_sector_turn": is_turn,
        "stock_role": stock_role,
        "stock_role_cn": _ROLE_CN[stock_role],
        "entry_size_mult": 0.5 if weak_entry or hold_weak else 1.0,
        "entry_blocked": False,
        "hold_tighten": bool(hold_weak),
        "trim_fraction": trim_frac,
        "tighten_mult": tighten_mult,
        "risk_status": risk_status,
        "policy_version": str(pol["rot_policy_version"]),
        "degraded": bool(rs_total < 2),
        "action_note_cn": action_note,
    }


def _compute_stock_regime_col(closes: list[float], is_dividend_stock: bool = False) -> tuple[list[str], list[float], list[float]]:
    n = len(closes)
    ma20_c = [0.0] * n
    ma60_c = [0.0] * n
    m60_slp = [0.0] * n
    reg_col = ["range"] * n
    for i in range(n):
        lo20 = 0 if i < 19 else (i - 19)
        acc20 = 0.0
        cnt20 = 0
        for j in range(lo20, i + 1):
            if closes[j] > 0:
                acc20 += closes[j]
                cnt20 += 1
        ma20_c[i] = acc20 / cnt20 if cnt20 > 0 else closes[i]

        lo60 = 0 if i < 59 else (i - 59)
        acc60 = 0.0
        cnt60 = 0
        for j in range(lo60, i + 1):
            if closes[j] > 0:
                acc60 += closes[j]
                cnt60 += 1
        ma60_c[i] = acc60 / cnt60 if cnt60 > 0 else closes[i]
        if i >= 10 and ma60_c[i - 10] > 0:
            m60_slp[i] = ma60_c[i] / ma60_c[i - 10] - 1.0

        c_r = closes[i]
        m20_r = ma20_c[i]
        m60_r = ma60_c[i]
        slp_r = m60_slp[i]
        is_recede = False
        if (
            not is_dividend_stock
            and i >= 20
            and c_r > 0
            and m60_r > 0
            and c_r < m60_r
            and m20_r >= m60_r
            and c_r < m20_r
            and slp_r < -0.005
            and ma20_c[i - 5] > 0
            and (m20_r / ma20_c[i - 5] - 1.0) < 0.0
        ):
            lo120 = 0 if i < 119 else (i - 119)
            hi120 = 0.0
            p_idx = lo120
            for j in range(lo120, i + 1):
                if closes[j] > hi120:
                    hi120 = closes[j]
                    p_idx = j
            pre_lo = hi120
            lo_pre = 0 if p_idx < 90 else (p_idx - 90)
            for j in range(lo_pre, p_idx + 1):
                if 0 < closes[j] < pre_lo:
                    pre_lo = closes[j]
            run120 = (hi120 / pre_lo - 1.0) if pre_lo > 0 else 0.0
            dd120 = (c_r / hi120 - 1.0) if hi120 > 0 else 0.0
            if run120 >= 0.65 and dd120 <= -0.18:
                is_recede = True

        if (c_r > 0 and m60_r > 0 and c_r < m60_r and m20_r < m60_r and slp_r < -0.005) or is_recede:
            reg_col[i] = "bear"
        elif is_dividend_stock:
            reg_col[i] = "dividend"
        elif c_r >= m60_r and (m20_r >= m60_r or slp_r >= 0.0):
            reg_col[i] = "bull"
        else:
            reg_col[i] = "range"
    return reg_col, ma20_c, ma60_c


def _compute_adaptive_exit_series(
    *,
    target_sym: str,
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    tr_raw_arr: list[float],
    buy_flags: list[int],
    sell_flags: list[int],
    vol20_ann_col: list[float | None],
    crash_risk_z_col: list[float | None],
    max_cap: float,
    risk_vol_target: float,
    crash_damp_z: float,
    start_idx: int,
    at_open: bool,
    sniper_buy_flags: list[int] | None = None,
    is_dividend_stock: bool = False,
    rot_entry_block_col: list[int] | None = None,
    rot_hold_weak_col: list[int] | None = None,
    trim_flags_out: list[int] | None = None,
    pos_frac_out: list[float] | None = None,
) -> tuple[list[int], list[str | None], list[float], list[float]]:
    n = len(closes)
    exit_flags = [0] * n
    exit_reasons: list[str | None] = [None] * n
    dyn_w_col = [0.0] * n
    port_w_col = [0.0] * n

    atr20_c = [0.025] * n
    for i in range(n):
        if i >= 1:
            lo_a = 1 if i < 20 else (i - 19)
            acc_a = 0.0
            cnt_a = i - lo_a + 1
            for j in range(lo_a, i + 1):
                acc_a += tr_raw_arr[j]
            atr20_c[i] = acc_a / cnt_a if cnt_a > 0 else 0.025
    reg_col, ma20_c, _ = _compute_stock_regime_col(closes, is_dividend_stock)

    is_ashare = target_sym.endswith(".SS") or target_sym.endswith(".SZ")
    lim_base = _limit_pct_ashare(target_sym)
    lim_exec = (0.197 if lim_base > 0.15 else 0.097) if lim_base is not None else None

    def _is_lim_up(idx: int) -> bool:
        if lim_exec is None or idx <= 0 or closes[idx - 1] <= 0:
            return False
        pc = closes[idx - 1]
        if at_open:
            o_v = opens[idx] if opens[idx] > 0 else pc
            return bool(o_v >= pc * (1.0 + lim_exec))
        c_v = closes[idx]
        h_v = highs[idx] if highs[idx] > 0 else c_v
        l_v = lows[idx] if lows[idx] > 0 else c_v
        return bool(
            c_v >= pc * (1.0 + lim_exec)
            or (abs(h_v - l_v) <= 1e-6 * max(c_v, 1.0) and c_v > pc * (1.0 + float(lim_base) * 0.95))
        )

    def _is_lim_dn(idx: int) -> bool:
        if lim_exec is None or idx <= 0 or closes[idx - 1] <= 0:
            return False
        pc = closes[idx - 1]
        if at_open:
            o_v = opens[idx] if opens[idx] > 0 else pc
            return bool(o_v <= pc * (1.0 - lim_exec))
        c_v = closes[idx]
        h_v = highs[idx] if highs[idx] > 0 else c_v
        l_v = lows[idx] if lows[idx] > 0 else c_v
        return bool(
            c_v <= pc * (1.0 - lim_exec)
            or (abs(h_v - l_v) <= 1e-6 * max(c_v, 1.0) and c_v < pc * (1.0 - float(lim_base) * 0.95))
        )

    in_pos = False
    entry_i = -1
    entry_px = 0.0
    entry_atr = 0.025
    entry_reg = "bull"
    entry_qc = False
    peak_px = 0.0
    pending_reason: str | None = None
    trimmed = False
    pos_frac = 0.0
    rot_tighten_mult = float(ADAPTIVE_EXIT_POLICY.get("rot_tighten_mult", 0.70))
    rot_trim_frac = float(ADAPTIVE_EXIT_POLICY.get("rot_trim_fraction", 0.50))
    if trim_flags_out is not None:
        trim_flags_out[:] = [0] * n
    if pos_frac_out is not None:
        pos_frac_out[:] = [0.0] * n

    for i in range(start_idx, n):
        c_i = closes[i]
        if c_i <= 0:
            continue
        o_i = opens[i] if opens[i] > 0 else c_i
        ref_px = o_i if at_open else c_i
        fi = (i - 1) if (at_open and i > 0) else i
        cur_reg = reg_col[fi] if (not at_open or i > 0) else ("dividend" if is_dividend_stock else "bull")
        is_hf_b = buy_flags[i] == 1
        is_b = is_hf_b
        is_rot_weak_entry = bool(ADAPTIVE_EXIT_POLICY["rot_enabled"] and rot_entry_block_col is not None and rot_entry_block_col[fi] == 1)
        is_rot_weak = bool(ADAPTIVE_EXIT_POLICY["rot_enabled"] and rot_hold_weak_col is not None and rot_hold_weak_col[fi] == 1)
        is_s = (not is_hf_b) and (sell_flags[i] == 1)
        can_sell = (i > entry_i) if is_ashare else (i > entry_i or (i == entry_i and at_open))

        if in_pos and can_sell:
            if at_open and i > entry_i and closes[i - 1] > peak_px:
                peak_px = closes[i - 1]
            hold_len = i - entry_i
            check_px = (closes[i - 1] if (i > 0 and closes[i - 1] > 0) else o_i) if at_open else c_i
            check_ma20 = (ma20_c[i - 1] if i > 0 else o_i) if at_open else ma20_c[i]
            cur_atr = (atr20_c[i - 1] if i > 0 else 0.025) if at_open else atr20_c[i]
            eff_atr = max(entry_atr, cur_atr, 0.008)

            if entry_reg == "dividend":
                init_d = min(0.140, max(0.065, 3.0 * entry_atr))
                be_trig = min(0.120, 2.5 * entry_atr)
                tr_trig = min(0.160, 3.5 * entry_atr)
                tr_d = min(0.170, max(0.090, 3.4 * eff_atr))
                stag_days = 0
            elif entry_reg == "bear":
                init_d = min(0.110, max(0.055, 2.4 * entry_atr))
                be_trig = min(0.070, max(0.035, 1.5 * entry_atr))
                tr_trig = min(0.115, max(0.065, 2.2 * entry_atr))
                tr_d = min(0.120, max(0.060, 2.2 * eff_atr))
                stag_days = 10
            else:
                init_d = min(0.140, max(0.060, 2.8 * entry_atr))
                be_trig = min(0.110, 2.2 * entry_atr)
                tr_trig = min(0.155, 3.2 * entry_atr)
                tr_d = min(0.170, max(0.085, 3.2 * eff_atr))
                stag_days = 15

            if is_rot_weak:
                init_d *= rot_tighten_mult
                tr_d *= rot_tighten_mult

            stop_px = entry_px * (1.0 - init_d)
            stop_tag = "stop_init_atr"

            peak_gain = (peak_px / entry_px - 1.0) if entry_px > 0 else 0.0
            if peak_gain >= be_trig:
                be_px = entry_px * 1.008
                if be_px > stop_px:
                    stop_px = be_px
                    stop_tag = "stop_breakeven_lock"
            if peak_gain >= tr_trig:
                tr_px = peak_px * (1.0 - tr_d)
                if tr_px > stop_px:
                    stop_px = tr_px
                    stop_tag = "stop_chandelier_trail"

            qc_ready = (hold_len >= 2) if at_open else (hold_len >= 1)
            if entry_qc and qc_ready and check_px < entry_px and entry_px > stop_px:
                stop_px = entry_px
                stop_tag = "stop_crash_quick_cut"

            exit_now = False
            reason = ""
            if pending_reason is not None:
                if not _is_lim_dn(i):
                    exit_now = True
                    reason = pending_reason + "_deferred"
            else:
                if check_px <= stop_px:
                    if _is_lim_dn(i):
                        pending_reason = stop_tag
                    else:
                        exit_now = True
                        reason = stop_tag
                elif stag_days > 0 and hold_len >= stag_days and check_px <= entry_px and check_px < check_ma20:
                    if _is_lim_dn(i):
                        pending_reason = "time_stagnation"
                    else:
                        exit_now = True
                        reason = "time_stagnation"
                elif is_s:
                    if _is_lim_dn(i):
                        pending_reason = "signal_sell"
                    else:
                        exit_now = True
                        reason = "signal_sell"

            if exit_now:
                exit_flags[i] = 1
                exit_reasons[i] = reason
                in_pos = False
                entry_qc = False
                pending_reason = None
                peak_px = 0.0
                trimmed = False
                pos_frac = 0.0
            else:
                if is_rot_weak and (not trimmed) and (not _is_lim_dn(i)):
                    trimmed = True
                    pos_frac = max(0.0, 1.0 - rot_trim_frac)
                    if trim_flags_out is not None:
                        trim_flags_out[i] = 1
                if (not at_open) and c_i > peak_px:
                    peak_px = c_i
        elif (not in_pos) and is_b:
            if not _is_lim_up(i):
                in_pos = True
                entry_i = i
                entry_px = ref_px
                entry_atr = (atr20_c[i - 1] if i > 0 else 0.025) if at_open else atr20_c[i]
                entry_reg = cur_reg
                cz_entry = float(crash_risk_z_col[i]) if crash_risk_z_col[i] is not None else 0.0
                entry_qc = bool((not is_dividend_stock) and cz_entry >= 0.90)
                peak_px = o_i if at_open else c_i
                pending_reason = None
                if is_rot_weak_entry or is_rot_weak:
                    trimmed = True
                    pos_frac = max(0.0, 1.0 - rot_trim_frac)
                else:
                    trimmed = False
                    pos_frac = 1.0

        if in_pos:
            v20_i = float(vol20_ann_col[i]) if (vol20_ann_col[i] is not None and float(vol20_ann_col[i]) > 0) else 0.25
            cz_i = float(crash_risk_z_col[i]) if crash_risk_z_col[i] is not None else None
            if entry_reg == "dividend":
                stop_d_w = min(0.140, max(0.065, 3.0 * entry_atr))
            elif entry_reg == "bear":
                stop_d_w = min(0.110, max(0.055, 2.4 * entry_atr))
            else:
                stop_d_w = min(0.140, max(0.060, 2.8 * entry_atr))
            vt_w = min(1.0, max(0.35, risk_vol_target / max(v20_i, 0.08)))
            slot_rb_w = min(1.0, 0.080 / stop_d_w)
            w_slot = min(vt_w, slot_rb_w)
            if entry_reg == "bear":
                w_slot = min(w_slot, 0.55)
            if cz_i is not None and cz_i >= crash_damp_z:
                w_slot = min(w_slot, 0.25)
            dyn_w_col[i] = round(w_slot * pos_frac, 3)

            w_port = min(max_cap, 0.016 / stop_d_w)
            if entry_reg == "bear":
                w_port *= 0.75
            if cz_i is not None and cz_i >= crash_damp_z:
                w_port *= 0.65
            port_w_col[i] = round(w_port * pos_frac, 4)
            if pos_frac_out is not None:
                pos_frac_out[i] = round(pos_frac, 2)

    return exit_flags, exit_reasons, dyn_w_col, port_w_col


def _compile_tail_fold_np(fobj: dict[str, Any]) -> dict[str, Any]:
    cached = fobj.get("_np")
    if cached is not None:
        return cached
    import numpy as np

    mu = np.asarray(fobj["scaler_mean"], dtype=np.float64)
    sd = np.asarray(fobj["scaler_std"], dtype=np.float64)
    nets = fobj.get("nets") or []
    comp_nets = [
        (
            np.asarray(nt["W1"], dtype=np.float64),
            np.asarray(nt["b1"], dtype=np.float64),
            np.asarray(nt["W2"], dtype=np.float64),
            np.asarray(nt["b2"], dtype=np.float64),
            np.asarray(nt["W3"], dtype=np.float64),
            np.asarray(nt["b3"], dtype=np.float64),
        )
        for nt in nets
    ]
    res = {
        "mu": mu,
        "inv_sd": 1.0 / sd,
        "nets": comp_nets,
        "score_mu": float(fobj["score_mu"]),
        "score_sd": max(float(fobj["score_sd"]), 1e-6),
    }
    fobj["_np"] = res
    return res


def _eval_global_tail_alpha(tail_bundle: dict[str, Any], x12: list[float], date_iso: str) -> float:
    """Strictly Day-T 14:45 causal evaluation of GPU GlobalTailAlphaNet V4 (1:1 identical to JS)."""
    folds = tail_bundle.get("folds") or {}
    if not folds:
        return 0.0
    live_after = str(tail_bundle.get("live_after") or "2026-12-21")
    yr = date_iso[:4]
    if date_iso > live_after and "live" in folds:
        fobj = folds["live"]
    elif yr in folds:
        fobj = folds[yr]
    elif yr < "2022" and "2022" in folds:
        fobj = folds["2022"]
    else:
        fobj = folds.get("2026") or folds.get("live") or next(iter(folds.values()))

    import numpy as np

    cf = _compile_tail_fold_np(fobj)
    nets = cf["nets"]
    if not nets:
        return 0.0
    xc = np.clip((np.asarray(x12, dtype=np.float64) - cf["mu"]) * cf["inv_sd"], -4.0, 4.0)
    acc_total = 0.0
    for W1, b1, W2, b2, W3, b3 in nets:
        a1 = xc @ W1 + b1
        h1 = a1 / (1.0 + np.exp(-np.clip(a1, -20.0, 20.0)))
        a2 = h1 @ W2 + b2
        h2 = a2 / (1.0 + np.exp(-np.clip(a2, -20.0, 20.0)))
        out = h2 @ W3 + b3
        o0 = float(out[0])
        o1 = float(out[1])
        o2 = float(out[2])
        wp = 1.0 / (1.0 + math.exp(-_clip_val(o2, -12.0, 12.0)))
        acc_total += 0.40 * o0 + 0.50 * o1 + 0.03 * (wp - 0.5)
    raw = acc_total / len(nets)
    return _clip_val((raw - cf["score_mu"]) / cf["score_sd"], -4.0, 4.0)


def _compile_crash_fold_np(fobj: dict[str, Any]) -> dict[str, Any]:
    cached = fobj.get("_np")
    if cached is not None:
        return cached
    import numpy as np

    mu = np.asarray(fobj["scaler_mean"], dtype=np.float64)
    sd = np.asarray(fobj["scaler_std"], dtype=np.float64)
    lw = np.asarray(fobj["lin_w"], dtype=np.float64)
    nets = fobj.get("nets") or []
    comp_nets = [
        (
            np.asarray(nt["W1"], dtype=np.float64),
            np.asarray(nt["b1"], dtype=np.float64),
            np.asarray(nt["W2"], dtype=np.float64),
            np.asarray(nt["b2"], dtype=np.float64),
            np.asarray(nt["W3"][0], dtype=np.float64),
            float(nt["b3"][0]),
            float(nt["p_mu"]),
            float(nt["p_sd"]),
        )
        for nt in nets
    ]
    res = {
        "mu": mu,
        "inv_sd": 1.0 / sd,
        "lw": lw,
        "lin_b": float(fobj["lin_b"]),
        "lin_mu": float(fobj["lin_mu"]),
        "lin_sd": float(fobj["lin_sd"]),
        "nets": comp_nets,
    }
    fobj["_np"] = res
    return res


def _eval_global_crash_risk(crash_bundle: dict[str, Any], x38: list[float], date_iso: str) -> float:
    """Strictly causal OOS evaluation of GPU-trained pooled GlobalCrashRiskNet (1:1 identical to JS)."""
    mobj = crash_bundle.get("stock_crash_model")
    if not mobj:
        return 0.0
    folds = mobj.get("folds") or {}
    if not folds:
        return 0.0
    yr = date_iso[:4]
    if date_iso > "2026-12-21" and "live" in folds:
        fobj = folds["live"]
    elif yr in folds:
        fobj = folds[yr]
    elif yr < "2022" and "2022" in folds:
        fobj = folds["2022"]
    else:
        fobj = folds.get("2026") or folds.get("live") or next(iter(folds.values()))

    import numpy as np

    cf = _compile_crash_fold_np(fobj)
    idxs = mobj["feature_indices"]
    xs = (np.fromiter((x38[idx] for idx in idxs), dtype=np.float64, count=len(idxs)) - cf["mu"]) * cf["inv_sd"]
    lin_raw = cf["lin_b"] + float(xs @ cf["lw"])
    lz = (lin_raw - cf["lin_mu"]) / cf["lin_sd"]

    nets = cf["nets"]
    if not nets:
        return lz
    ps_sum = 0.0
    for W1, b1, W2, b2, w3, b30, p_mu, p_sd in nets:
        a1 = W1 @ xs + b1
        h1 = a1 / (1.0 + np.exp(-np.clip(a1, -20.0, 20.0)))
        a2 = W2 @ h1 + b2
        h2 = a2 / (1.0 + np.exp(-np.clip(a2, -20.0, 20.0)))
        acc_o = b30 + float(w3 @ h2)
        p = 1.0 / (1.0 + math.exp(-_clip_val(acc_o, -15.0, 15.0)))
        ps_sum += (p - p_mu) / p_sd
    return 0.45 * lz + 0.55 * (ps_sum / len(nets))


def _clip_val(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _norm_cdf_approx(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _select_archetype_fold(arch_obj: dict[str, Any], date_iso: str) -> dict[str, Any]:
    """Select strictly out-of-sample Purged Walk-Forward fold for `date_iso` (zero future weight leakage)."""
    folds = arch_obj.get("folds")
    if not folds:
        return arch_obj
    live_after = str(arch_obj.get("live_after") or "2026-12-21")
    if date_iso > live_after and "live" in folds:
        return folds["live"]
    if date_iso >= "2026-07-01" and "2026H2" in folds:
        return folds["2026H2"]
    yr = date_iso[:4]
    if yr in folds:
        return folds[yr]
    if yr < "2022" and "2022" in folds:
        return folds["2022"]
    return folds.get("2026") or folds.get("live") or next(iter(folds.values()))


def _compile_archetype_fold_np(fold: dict[str, Any]) -> dict[str, Any]:
    cached = fold.get("_np")
    if cached is not None:
        return cached
    import numpy as np

    mu = np.asarray(fold["scaler_mean"], dtype=np.float64)
    sd = np.asarray(fold["scaler_std"], dtype=np.float64)
    wb = np.asarray(fold["ridge_buy_w"], dtype=np.float64)
    ws = np.asarray(fold["ridge_sell_w"], dtype=np.float64)
    nets = fold.get("mlp_nets") or []
    comp_nets = [
        (
            np.asarray(net["W1"], dtype=np.float64),
            np.asarray(net["b1"], dtype=np.float64),
            np.asarray(net["W2"], dtype=np.float64),
            np.asarray(net["b2"], dtype=np.float64),
            np.asarray(net["W3"], dtype=np.float64),
            np.asarray(net["b3"], dtype=np.float64),
            float(net["buy_mu"]),
            float(net["buy_sd"]),
            float(net["sell_mu"]),
            float(net["sell_sd"]),
        )
        for net in nets
    ]
    res = {
        "mu": mu,
        "inv_sd": 1.0 / sd,
        "wb": wb,
        "ws": ws,
        "rb": float(fold["ridge_buy_b"]),
        "rs": float(fold["ridge_sell_b"]),
        "nets": comp_nets,
    }
    fold["_np"] = res
    return res


def _eval_archetype_scores(arch_obj: dict[str, Any], x32: list[float], date_iso: str) -> tuple[float, float]:
    """Evaluate GPU-trained Sector Archetype model (Multi-Task Ridge + 5-seed Bagged SiLU MLP LCB).

    Uses strictly date-routed Purged Walk-Forward fold (`< YYYY-01-01` for year `YYYY`, `live` for new dates).
    Mirrors `deploy/stock_signals.mjs` line-for-line in float64.
    """
    import numpy as np

    fold = _select_archetype_fold(arch_obj, date_iso)
    cf = _compile_archetype_fold_np(fold)
    idxs = arch_obj["feature_indices"]
    xs = (np.fromiter((x32[idx] for idx in idxs), dtype=np.float64, count=len(idxs)) - cf["mu"]) * cf["inv_sd"]
    lin_b = cf["rb"] + float(xs @ cf["wb"])
    lin_s = cf["rs"] + float(xs @ cf["ws"])

    alpha = float(arch_obj.get("alpha_linear", 1.0))
    lcb = float(arch_obj.get("lcb_lambda", 0.0))
    nets = cf["nets"]
    if not nets or alpha >= 0.999:
        return lin_b, lin_s

    xc = np.clip(xs, -4.0, 4.0)
    b_preds: list[float] = []
    s_preds: list[float] = []
    for W1, b1, W2, b2, W3, b3, buy_mu, buy_sd, sell_mu, sell_sd in nets:
        a1 = xc @ W1 + b1
        h1 = a1 / (1.0 + np.exp(-np.clip(a1, -20.0, 20.0)))
        a2 = h1 @ W2 + b2
        h2 = a2 / (1.0 + np.exp(-np.clip(a2, -20.0, 20.0)))
        out = h2 @ W3 + b3
        b_raw = 0.55 * float(out[0]) + 0.30 * float(out[1]) + 0.15 * float(out[2])
        s_raw = float(out[3])
        b_preds.append((b_raw - buy_mu) / buy_sd)
        s_preds.append((s_raw - sell_mu) / sell_sd)

    mb = _mean(b_preds)
    sb = _std_pop(b_preds)
    ms = _mean(s_preds)
    ss = _std_pop(s_preds)
    buy_sc = alpha * lin_b + (1.0 - alpha) * (mb - lcb * sb)
    sell_sc = alpha * lin_s + (1.0 - alpha) * (ms - lcb * ss)
    return buy_sc, sell_sc


def required_symbols_for_stock(slug: str) -> tuple[str, ...]:
    cfg = STOCK_REGISTRY[slug]
    extra_peers = tuple(p["symbol"] for p in (SECTOR_AND_PEER_SPECS.get(slug, {}).get("peers") or ()))
    rot_syms = tuple(STOCK_REGISTRY[k]["symbol"] for k in ROTATION_GROUPS if k in STOCK_REGISTRY)
    seen: dict[str, None] = {}
    for s in (
        *cfg["local_symbols"],
        *cfg["macro_symbols"],
        *NATIONAL_TEAM_ETFS,
        *US_CORE_MACRO_SYMBOLS,
        *SECTOR_ARCHETYPE_EXTRA_SYMBOLS,
        *extra_peers,
        *rot_syms,
    ):
        seen[s] = None
    return tuple(seen.keys())


def all_required_stock_symbols() -> tuple[str, ...]:
    """汇总全部 17 只个股看板所需的目标股、板块 ETF、同业对标与跨资产符号集合。"""
    seen: dict[str, None] = {}
    for slug in STOCK_REGISTRY:
        for s in required_symbols_for_stock(slug):
            seen[s] = None
    return tuple(seen.keys())


def stock_fetch_symbols(slug: str) -> tuple[str, ...]:
    cfg = STOCK_REGISTRY[slug]
    extra_peers = tuple(p["symbol"] for p in (SECTOR_AND_PEER_SPECS.get(slug, {}).get("peers") or ()))
    return tuple(dict.fromkeys((*cfg["local_symbols"], *cfg["macro_symbols"], *extra_peers)))


def _stock_closed_only_symbols(slug: str, fetch_syms: tuple[str, ...]) -> frozenset[str]:
    """Return all cross-market foreign-timezone symbols (e.g. US peers/macro for A-share/HK stocks)
    that only need their latest closed daily bar and must never trigger intraday Yahoo fetches."""
    from forecast_log.db import timezone_for_symbol

    cfg = STOCK_REGISTRY[slug]
    local_tz = "Asia/Hong_Kong" if cfg["market_type"] == "hk" else "Asia/Shanghai"
    return frozenset(s for s in fetch_syms if timezone_for_symbol(s) != local_tz)


def stock_stale_symbols(
    root: Path,
    slug: str,
    *,
    now: datetime | None = None,
    intraday_cooldown_sec: int = 300,
    missing_bar_cooldown_sec: int = 900,
) -> list[tuple[str, Series | None]]:
    """只检查当前这一只个股自身所需的品种是否过期（完全不碰其它个股和无关指数）。

    对个股依赖的外盘宏观因子及跨市场同业（如 A 股依赖的美股 AAPL/QQQ/SOXX/^TNX 等），
    统一按 `closed_only=True` 仅要求最新已收盘日线齐全，绝不在外盘未开盘/盘中反复白拉 Yahoo。
    """
    from forecast_log.db import get_series_tail_batch, symbol_needs_refresh

    fetch_syms = stock_fetch_symbols(slug)
    closed_only_syms = _stock_closed_only_symbols(slug, fetch_syms)
    tails = get_series_tail_batch(root, fetch_syms)

    stale: list[tuple[str, Series | None]] = []
    for sym in fetch_syms:
        existing = tails.get(sym)
        if symbol_needs_refresh(
            sym,
            existing,
            now=now,
            intraday_cooldown_sec=intraday_cooldown_sec,
            missing_bar_cooldown_sec=missing_bar_cooldown_sec,
            closed_only=(sym in closed_only_syms),
        ):
            stale.append((sym, existing))
    return stale


def ensure_stock_bars(
    root: Path,
    slug: str,
    *,
    force_refresh: bool = False,
    check_stale: bool = False,
    timeout: float = 25.0,
    on_event: Any = None,
) -> dict[str, Any]:
    from forecast_log.market_data import refresh_symbols

    cfg = STOCK_REGISTRY[slug]
    start_floor = date(2024, 12, 1) if cfg["market_type"] == "hk" else date(2020, 1, 1)
    fetch_syms = stock_fetch_symbols(slug)
    closed_only_syms = _stock_closed_only_symbols(slug, fetch_syms)

    res = refresh_symbols(
        root,
        fetch_syms,
        force=False,
        smart_force=force_refresh,
        check_stale=(check_stale and not force_refresh),
        missing_only=(not force_refresh and not check_stale),
        closed_only_symbols=closed_only_syms,
        default_start=start_floor,
        timeout=timeout,
        max_workers=8,
        on_event=on_event,
    )
    return {
        "fetched": bool(res["fetched"]),
        "updated": res["updated"],
        "errors": res["errors"],
        "skipped_closed": res.get("skipped_closed") or [],
    }


# ---------------- Pure closed-form math helpers (1:1 portable to JS) ----------------

def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else float("nan")


def _std_pop(vals: list[float]) -> float:
    n = len(vals)
    if not n:
        return 0.0
    m = sum(vals) / n
    acc = 0.0
    for x in vals:
        d = x - m
        acc += d * d
    return math.sqrt(acc / n)


def _quantile_sorted(sorted_vals: list[float], q: float) -> float:
    m = len(sorted_vals)
    if m == 0:
        return float("nan")
    if q <= 0.0:
        return sorted_vals[0]
    if q >= 1.0:
        return sorted_vals[-1]
    pos = (m - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _median(vals: list[float]) -> float:
    if not vals:
        return float("nan")
    return _quantile_sorted(sorted(vals), 0.50)


def _expanding_z_list(arr: list[float], min_periods: int = 40) -> list[float]:
    n = len(arr)
    out = [float("nan")] * n
    cnt = 0
    s1 = 0.0
    s2 = 0.0
    for i, v in enumerate(arr):
        if not math.isfinite(v):
            continue
        cnt += 1
        s1 += v
        s2 += v * v
        if cnt >= min_periods:
            mu = s1 / cnt
            var = max(0.0, s2 / cnt - mu * mu)
            sd = math.sqrt(var)
            out[i] = 0.0 if sd < 1e-9 else max(-3.5, min(3.5, (v - mu) / sd))
    return out


def _roll_z_list(arr: list[float], window: int, min_periods: int) -> list[float]:
    n = len(arr)
    out = [float("nan")] * n
    if n == 0 or window <= 0:
        return out
    cnt = 0
    s1 = 0.0
    s2 = 0.0
    isfinite = math.isfinite
    sqrt = math.sqrt
    for i, v in enumerate(arr):
        if isfinite(v):
            cnt += 1
            s1 += v
            s2 += v * v
        if i >= window:
            old = arr[i - window]
            if isfinite(old):
                cnt -= 1
                s1 -= old
                s2 -= old * old
        if (i & 255) == 0 and i >= window:
            # Periodically refresh running sums to prevent float drift
            lo_r = i - window + 1
            cnt = 0
            s1 = 0.0
            s2 = 0.0
            for j in range(lo_r, i + 1):
                xj = arr[j]
                if isfinite(xj):
                    cnt += 1
                    s1 += xj
                    s2 += xj * xj
        if not isfinite(v) or cnt < min_periods:
            continue
        mu = s1 / cnt
        var = s2 / cnt - mu * mu
        if var < 1e-12:
            lo = 0 if i - window + 1 < 0 else i - window + 1
            acc = 0.0
            for j in range(lo, i + 1):
                xj = arr[j]
                if isfinite(xj):
                    d = xj - mu
                    acc += d * d
            var = acc / cnt
        sd = sqrt(var) if var > 0.0 else 0.0
        if sd < 1e-9:
            out[i] = 0.0
        else:
            z = (v - mu) / sd
            out[i] = -3.2 if z < -3.2 else (3.2 if z > 3.2 else z)
    return out


def _log_ret_list(arr: list[float], k: int) -> list[float]:
    n = len(arr)
    out = [float("nan")] * n
    for i in range(k, n):
        a = arr[i]
        b = arr[i - k]
        if math.isfinite(a) and math.isfinite(b) and a > 0.0 and b > 0.0:
            out[i] = math.log(a / b)
    return out


def _diff_k_list(arr: list[float], k: int) -> list[float]:
    n = len(arr)
    out = [float("nan")] * n
    for i in range(k, n):
        if math.isfinite(arr[i]) and math.isfinite(arr[i - k]):
            out[i] = arr[i] - arr[i - k]
    return out


def _calc_rsi_wilder(closes: list[float], period: int) -> list[float]:
    n = len(closes)
    out = [float("nan")] * n
    avg_g = float("nan")
    avg_l = float("nan")
    g_buf: list[float] = []
    l_buf: list[float] = []
    for i in range(1, n):
        c0 = closes[i - 1]
        c1 = closes[i]
        if not (math.isfinite(c0) and math.isfinite(c1)):
            continue
        d = c1 - c0
        g = d if d > 0.0 else 0.0
        l = -d if d < 0.0 else 0.0
        if not math.isfinite(avg_g):
            g_buf.append(g)
            l_buf.append(l)
            if len(g_buf) == period:
                avg_g = sum(g_buf) / period
                avg_l = sum(l_buf) / period
                out[i] = 100.0 if avg_l < 1e-12 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
        else:
            avg_g = (avg_g * (period - 1) + g) / period
            avg_l = (avg_l * (period - 1) + l) / period
            out[i] = 100.0 if avg_l < 1e-12 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    return out


def _norm_ssec_vol(vol: float | int | None) -> float | None:
    if vol is None:
        return None
    v = float(vol)
    if not math.isfinite(v) or v <= 0.0:
        return None
    return v / 10000.0 if v > 50_000_000.0 else v


def _series_snapshot_at_cutoff(
    rows: list[dict[str, Any]],
    cutoff_iso: str,
    target_ret_map: dict[str, float],
    *,
    is_target: bool = False,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    s_rows = [r for r in rows if r["date"] <= cutoff_iso and float(r["close"]) > 0]
    if not s_rows:
        return None, []
    m = len(s_rows)
    c_arr = [float(r["close"]) for r in s_rows]
    v_arr = [math.log(float(r["volume"])) if float(r["volume"]) > 0 else float("nan") for r in s_rows]
    c_last = c_arr[-1]
    d_last = s_rows[-1]["date"]
    r1 = round((c_last / c_arr[-2] - 1.0) * 100.0, 2) if m >= 2 else None
    r5 = round((c_last / c_arr[-6] - 1.0) * 100.0, 2) if m >= 6 else None
    r20 = round((c_last / c_arr[-21] - 1.0) * 100.0, 2) if m >= 21 else None
    r60 = round((c_last / c_arr[-61] - 1.0) * 100.0, 2) if m >= 61 else None
    rsi_arr = _calc_rsi_wilder(c_arr, 7 if m < 40 else 14)
    rsi_val = round(rsi_arr[-1], 1) if math.isfinite(rsi_arr[-1]) else None
    vz_arr = _roll_z_list(v_arr, 20 if m >= 25 else 12, 8 if m >= 25 else 5)
    vz_val = round(vz_arr[-1], 2) if math.isfinite(vz_arr[-1]) else None

    corr60: float | None = 1.0 if is_target else None
    if not is_target and m >= 10 and target_ret_map:
        xs: list[float] = []
        ys: list[float] = []
        start_k = max(1, m - 75)
        for k in range(start_k, m):
            dk = s_rows[k]["date"]
            tr = target_ret_map.get(dk)
            if tr is not None and c_arr[k - 1] > 0:
                xs.append(tr)
                ys.append(math.log(c_arr[k] / c_arr[k - 1]))
        if len(xs) > 60:
            xs = xs[-60:]
            ys = ys[-60:]
        if len(xs) >= 12:
            sx = _std_pop(xs)
            sy = _std_pop(ys)
            if sx > 1e-9 and sy > 1e-9:
                mx = _mean(xs)
                my = _mean(ys)
                cov = sum((xs[idx] - mx) * (ys[idx] - my) for idx in range(len(xs))) / len(xs)
                corr60 = round(max(-1.0, min(1.0, cov / (sx * sy))), 2)

    snap = {
        "date": d_last,
        "close": round(c_last, 2),
        "ret_1d_pct": r1,
        "ret_5d_pct": r5,
        "ret_20d_pct": r20,
        "ret_60d_pct": r60,
        "rsi14": rsi_val,
        "vol_z20": vz_val,
        "corr_60d": corr60,
    }
    return snap, s_rows


def _series_up_1_5_on_date(s_rows: list[dict[str, Any]], s_dates: list[str], sig_date: str) -> bool | None:
    if not s_rows:
        return None
    idx = bisect_left(s_dates, sig_date)
    if idx >= len(s_rows):
        return None
    d_ord = date.fromisoformat(sig_date).toordinal()
    if int(s_rows[idx]["ord"]) - d_ord > 5:
        return None
    if idx + HORIZON - 1 >= len(s_rows):
        return None
    b0 = float(s_rows[idx]["open"]) if float(s_rows[idx]["open"]) > 0 else float(s_rows[idx]["close"])
    if b0 <= 0:
        return None
    max_c = max(float(s_rows[idx + off]["close"]) for off in range(HORIZON))
    return max_c > b0


def _compute_sector_and_peer_analysis(
    slug: str,
    cfg: dict[str, Any],
    rows_by_sym: dict[str, list[dict[str, Any]]],
    closed_rows: list[dict[str, Any]],
    *,
    dates: list[str],
    warmup: int,
    holdout_from: str,
    hf_buy_flags: list[int],
    hit_1_5_col: list[int | None],
) -> tuple[dict[str, Any], dict[str, Any]]:
    spec = SECTOR_AND_PEER_SPECS.get(slug) or {}
    cutoff_iso = closed_rows[-1]["date"]
    tgt_ret_map: dict[str, float] = {}
    for k in range(1, len(closed_rows)):
        c0 = float(closed_rows[k - 1]["close"])
        c1 = float(closed_rows[k]["close"])
        if c0 > 0 and c1 > 0:
            tgt_ret_map[closed_rows[k]["date"]] = math.log(c1 / c0)

    tgt_snap, _ = _series_snapshot_at_cutoff(closed_rows, cutoff_iso, tgt_ret_map, is_target=True)
    sec_snap, sec_rows = _series_snapshot_at_cutoff(rows_by_sym.get(cfg["bench_symbol"]) or [], cutoff_iso, tgt_ret_map)
    brd_snap, _ = _series_snapshot_at_cutoff(rows_by_sym.get(cfg["broad_symbol"]) or [], cutoff_iso, tgt_ret_map)
    glb_snap, _ = _series_snapshot_at_cutoff(rows_by_sym.get(cfg["us_lead_symbol"]) or [], cutoff_iso, tgt_ret_map)

    assert tgt_snap is not None
    tgt_r5 = tgt_snap["ret_5d_pct"]
    tgt_r20 = tgt_snap["ret_20d_pct"]
    sec_r5 = sec_snap["ret_5d_pct"] if sec_snap else None
    sec_r20 = sec_snap["ret_20d_pct"] if sec_snap else None
    brd_r20 = brd_snap["ret_20d_pct"] if brd_snap else None

    alpha_sec_5 = round(tgt_r5 - sec_r5, 2) if (tgt_r5 is not None and sec_r5 is not None) else None
    alpha_sec_20 = round(tgt_r20 - sec_r20, 2) if (tgt_r20 is not None and sec_r20 is not None) else None
    alpha_brd_20 = round(tgt_r20 - brd_r20, 2) if (tgt_r20 is not None and brd_r20 is not None) else None
    sec_vs_brd_20 = round(sec_r20 - brd_r20, 2) if (sec_r20 is not None and brd_r20 is not None) else None

    if sec_r20 is not None and sec_r5 is not None:
        if sec_r20 >= 3.0 and sec_r5 >= 0.0:
            sector_regime, regime_tone = "板块主升景气", "bull"
        elif sec_r20 >= 0.0 and sec_r5 < 0.0:
            sector_regime, regime_tone = "上升趋势回踩", "neutral"
        elif sec_r20 < 0.0 and sec_r5 >= 0.5:
            sector_regime, regime_tone = "超跌企稳修复", "bull"
        elif sec_r20 <= -4.0:
            sector_regime, regime_tone = "板块缩量承压", "bear"
        else:
            sector_regime, regime_tone = "区间震荡轮动", "neutral"
    else:
        sector_regime, regime_tone = "样本预热中", "neutral"

    if alpha_sec_20 is not None and alpha_sec_5 is not None:
        if alpha_sec_20 >= 3.0 and alpha_sec_5 >= 0.0:
            rel_pos = "板块领涨龙头"
        elif alpha_sec_20 >= 2.0 and alpha_sec_5 < -1.0:
            rel_pos = "强势股短线回档"
        elif alpha_sec_20 <= -3.0 and alpha_sec_5 >= 0.8:
            rel_pos = "低位滞涨补涨"
        elif alpha_sec_20 <= -3.0:
            rel_pos = "弱于板块待企稳"
        else:
            rel_pos = "与板块同步联动"
    else:
        rel_pos = "板块联动跟踪"

    oos_buy_idxs = [
        i
        for i in range(warmup, len(dates))
        if dates[i] >= holdout_from and hf_buy_flags[i] == 1 and hit_1_5_col[i] is not None
    ]
    sec_dates = [r["date"] for r in sec_rows]
    comove_eval = 0
    sec_up_cnt = 0
    hit_when_sec_up = 0
    sec_dn_cnt = 0
    hit_when_sec_dn = 0
    for i in oos_buy_idxs:
        su = _series_up_1_5_on_date(sec_rows, sec_dates, dates[i])
        if su is None:
            continue
        comove_eval += 1
        sh = int(hit_1_5_col[i] == 1)
        if su:
            sec_up_cnt += 1
            hit_when_sec_up += sh
        else:
            sec_dn_cnt += 1
            hit_when_sec_dn += sh

    benchmarks: list[dict[str, Any]] = [
        {
            "role": "本股",
            "symbol": cfg["symbol"],
            "name": cfg["short_name"],
            **tgt_snap,
        }
    ]
    if sec_snap is not None:
        benchmarks.append({"role": "板块ETF", "symbol": cfg["bench_symbol"], "name": cfg["bench_name"], **sec_snap})
    if brd_snap is not None:
        benchmarks.append({"role": "宽基指数", "symbol": cfg["broad_symbol"], "name": cfg["broad_name"], **brd_snap})
    if glb_snap is not None:
        benchmarks.append({"role": "海外映射", "symbol": cfg["us_lead_symbol"], "name": cfg["us_lead_label"], **glb_snap})

    corr_sec_txt = f"，60日板块相关系数 {sec_snap['corr_60d']:.2f}" if (sec_snap and sec_snap["corr_60d"] is not None) else ""
    a5_txt = f"{alpha_sec_5:+.2f}%" if alpha_sec_5 is not None else "—"
    a20_txt = f"{alpha_sec_20:+.2f}%" if alpha_sec_20 is not None else "—"
    sec_takeaway = (
        f"{cfg['bench_name']} 当前处于「{sector_regime}」，{cfg['short_name']} 属「{rel_pos}」"
        f"（近 5 日较板块超额 {a5_txt}，近 20 日超额 {a20_txt}{corr_sec_txt}）。"
    )

    sector_analysis = {
        "as_of": cutoff_iso,
        "sector_name": spec.get("sector_name", cfg["bench_name"]),
        "sub_industry": spec.get("sub_industry", ""),
        "chain_position": spec.get("chain_position", ""),
        "core_drivers": list(spec.get("core_drivers") or ()),
        "bench_symbol": cfg["bench_symbol"],
        "bench_name": cfg["bench_name"],
        "broad_symbol": cfg["broad_symbol"],
        "broad_name": cfg["broad_name"],
        "global_symbol": cfg["us_lead_symbol"],
        "global_name": cfg["us_lead_label"],
        "sector_regime": sector_regime,
        "regime_tone": regime_tone,
        "relative_position": rel_pos,
        "alpha_vs_sector_5d_pct": alpha_sec_5,
        "alpha_vs_sector_20d_pct": alpha_sec_20,
        "alpha_vs_broad_20d_pct": alpha_brd_20,
        "sector_vs_broad_20d_pct": sec_vs_brd_20,
        "corr_with_sector_60d": sec_snap["corr_60d"] if sec_snap else None,
        "signal_comove": {
            "buy_signals_evaluated": comove_eval,
            "sector_up_1_5_rate": round(sec_up_cnt / comove_eval, 4) if comove_eval else None,
            "stock_hit_1_5_when_sector_up": round(hit_when_sec_up / sec_up_cnt, 4) if sec_up_cnt else None,
            "stock_hit_1_5_when_sector_down": round(hit_when_sec_dn / sec_dn_cnt, 4) if sec_dn_cnt else None,
        },
        "benchmarks": benchmarks,
        "takeaway": sec_takeaway,
    }

    peer_items: list[dict[str, Any]] = []
    for p_meta in (spec.get("peers") or ()):
        psym = p_meta["symbol"]
        psnap, prows = _series_snapshot_at_cutoff(rows_by_sym.get(psym) or [], cutoff_iso, tgt_ret_map)
        if psnap is None:
            continue
        pr5 = psnap["ret_5d_pct"]
        pr20 = psnap["ret_20d_pct"]
        sp5 = round(pr5 - tgt_r5, 2) if (pr5 is not None and tgt_r5 is not None) else None
        sp20 = round(pr20 - tgt_r20, 2) if (pr20 is not None and tgt_r20 is not None) else None
        pdates = [r["date"] for r in prows]
        p_eval = 0
        p_co_up = 0
        for i in oos_buy_idxs:
            pu = _series_up_1_5_on_date(prows, pdates, dates[i])
            if pu is not None:
                p_eval += 1
                if pu and hit_1_5_col[i] == 1:
                    p_co_up += 1
        if sp5 is not None and sp5 >= 1.5:
            p_status = "同业先行领涨"
        elif sp5 is not None and sp5 <= -1.5:
            p_status = "相对本股滞后"
        else:
            p_status = "同频同步震荡"
        peer_items.append(
            {
                "symbol": psym,
                "name": p_meta["name"],
                "relation": p_meta["relation"],
                "sub_tag": p_meta["sub_tag"],
                "path": p_meta.get("path"),
                **psnap,
                "spread_5d_pct": sp5,
                "spread_20d_pct": sp20,
                "signal_co_hit_1_5_rate": round(p_co_up / p_eval, 4) if p_eval else None,
                "status": p_status,
            }
        )

    p_r1s = [p["ret_1d_pct"] for p in peer_items if p["ret_1d_pct"] is not None]
    p_r5s = [p["ret_5d_pct"] for p in peer_items if p["ret_5d_pct"] is not None]
    p_r20s = [p["ret_20d_pct"] for p in peer_items if p["ret_20d_pct"] is not None]
    p_corrs = [p["corr_60d"] for p in peer_items if p["corr_60d"] is not None]

    p_avg1 = round(_mean(p_r1s), 2) if p_r1s else None
    p_avg5 = round(_mean(p_r5s), 2) if p_r5s else None
    p_avg20 = round(_mean(p_r20s), 2) if p_r20s else None
    p_avg_corr = round(_mean(p_corrs), 2) if p_corrs else None
    lead_lag_5 = round(p_avg5 - tgt_r5, 2) if (p_avg5 is not None and tgt_r5 is not None) else None

    rank5_txt = None
    if tgt_r5 is not None and p_r5s:
        higher5 = sum(1 for x in p_r5s if x > tgt_r5)
        rank5_txt = f"{higher5 + 1}/{len(p_r5s) + 1}"
    rank20_txt = None
    if tgt_r20 is not None and p_r20s:
        higher20 = sum(1 for x in p_r20s if x > tgt_r20)
        rank20_txt = f"{higher20 + 1}/{len(p_r20s) + 1}"

    if lead_lag_5 is not None:
        if lead_lag_5 >= 1.5:
            peer_note = f"相邻同业近 5 日均值 ({p_avg5:+.2f}%) 领先 {cfg['short_name']} {lead_lag_5:+.2f}%，存在板块补涨收敛支撑。"
        elif lead_lag_5 <= -1.5:
            peer_note = f"{cfg['short_name']} 近 5 日跑赢相邻同业均值 {-lead_lag_5:.2f}%（板块强度排名 {rank5_txt or '前列'}），短线不宜追高开跳空。"
        else:
            peer_note = f"{cfg['short_name']} 与 {len(peer_items)} 只相邻股票近 5 日走势基本同步（均值差 {lead_lag_5:+.2f}%，排名 {rank5_txt or '中位'}）。"
    else:
        peer_note = f"已纳入 {len(peer_items)} 只同板块上下游及直接竞争可比股票联动监控。"

    peer_analysis = {
        "as_of": cutoff_iso,
        "peers": peer_items,
        "summary": {
            "peer_count": len(peer_items),
            "peer_avg_1d_pct": p_avg1,
            "peer_avg_5d_pct": p_avg5,
            "peer_avg_20d_pct": p_avg20,
            "lead_lag_5d_pct": lead_lag_5,
            "avg_corr_60d": p_avg_corr,
            "target_rank_5d": rank5_txt,
            "target_rank_20d": rank20_txt,
            "takeaway": peer_note,
        },
    }
    return sector_analysis, peer_analysis


def _closed_rows_from_series(series: Series | None) -> list[dict[str, Any]]:
    if series is None or not series.bars:
        return []
    out: list[dict[str, Any]] = []
    for b in series.bars:
        if b.is_closed and math.isfinite(b.close) and b.close > 0:
            out.append(
                {
                    "date": b.date.isoformat(),
                    "ord": b.date.toordinal(),
                    "open": float(b.open) if (b.open is not None and math.isfinite(b.open) and b.open > 0) else float(b.close),
                    "high": float(b.high) if (b.high is not None and math.isfinite(b.high) and b.high > 0) else float(b.close),
                    "low": float(b.low) if (b.low is not None and math.isfinite(b.low) and b.low > 0) else float(b.close),
                    "close": float(b.close),
                    "volume": float(b.volume) if (b.volume is not None and math.isfinite(b.volume) and b.volume >= 0) else 0.0,
                }
            )
    return out


def _intraday_tail_from_series(series: Series | None, last_closed_iso: str | None) -> dict[str, Any] | None:
    if series is None or not series.bars:
        return None
    tail = series.bars[-1]
    if tail.is_closed:
        return None
    t_iso = tail.date.isoformat()
    if last_closed_iso is not None and t_iso <= last_closed_iso:
        return None
    return {
        "date": t_iso,
        "ord": tail.date.toordinal(),
        "open": round(float(tail.open), 2) if (tail.open is not None and tail.open > 0) else round(float(tail.close), 2),
        "high": round(float(tail.high), 2) if (tail.high is not None and tail.high > 0) else round(float(tail.close), 2),
        "low": round(float(tail.low), 2) if (tail.low is not None and tail.low > 0) else round(float(tail.close), 2),
        "close": round(float(tail.close), 2),
        "volume": int(tail.volume) if tail.volume is not None else None,
        "fetched_at": series.fetched_at,
    }


def _align_closed_rows(
    target_dates: list[str],
    target_ords: list[int],
    rows: list[dict[str, Any]],
    *,
    strict_before: bool = True,
    max_staleness_days: int = MAX_STALENESS_DAYS,
) -> tuple[list[float], list[float], list[str | None], int | None]:
    n = len(target_dates)
    out_c = [float("nan")] * n
    out_v = [float("nan")] * n
    out_d: list[str | None] = [None] * n
    if not rows:
        return out_c, out_v, out_d, None
    odates = [r["date"] for r in rows]
    oords = [int(r["ord"]) for r in rows]
    last_gap: int | None = None
    for i in range(n):
        td = target_dates[i]
        idx = bisect_left(odates, td) - 1 if strict_before else bisect_right(odates, td) - 1
        if idx >= 0:
            gap = target_ords[i] - oords[idx]
            if i == n - 1:
                last_gap = gap
            if gap <= max_staleness_days:
                out_c[i] = float(rows[idx]["close"])
                out_v[i] = float(rows[idx]["volume"])
                out_d[i] = odates[idx]
    return out_c, out_v, out_d, last_gap


_US_MACRO_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_HUIJIN_CACHE: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}


def _rows_sig(rows_by_sym: dict[str, list[dict[str, Any]]], syms: tuple[str, ...]) -> tuple[Any, ...]:
    sig: list[Any] = []
    for s in syms:
        r = rows_by_sym.get(s) or []
        if r:
            last = r[-1]
            mid = r[len(r) // 2]
            sig.append((s, len(r), last["date"], round(float(last["close"]), 6), round(float(mid["close"]), 6), round(float(last["volume"]), 2)))
        else:
            sig.append((s, 0))
    return tuple(sig)


def _build_us_macro_table(rows_by_sym: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    cache_key = _rows_sig(rows_by_sym, US_CORE_MACRO_SYMBOLS)
    cached = _US_MACRO_CACHE.get(cache_key)
    if cached is not None:
        return cached
    anchor = rows_by_sym.get("SPY") or rows_by_sym.get("QQQ") or rows_by_sym.get("^TNX") or []
    if len(anchor) < 60:
        return {"dates": [], "ords": []}

    u_dates = [r["date"] for r in anchor]
    u_ords = [int(r["ord"]) for r in anchor]
    m = len(u_dates)

    tnx_c, _, _, _ = _align_closed_rows(u_dates, u_ords, rows_by_sym.get("^TNX") or [], strict_before=False)
    dxy_c, _, _, _ = _align_closed_rows(u_dates, u_ords, rows_by_sym.get("DX-Y.NYB") or [], strict_before=False)
    hyg_c, _, _, _ = _align_closed_rows(u_dates, u_ords, rows_by_sym.get("HYG") or [], strict_before=False)
    tlt_c, _, _, _ = _align_closed_rows(u_dates, u_ords, rows_by_sym.get("TLT") or [], strict_before=False)
    vix_c, _, _, _ = _align_closed_rows(u_dates, u_ords, rows_by_sym.get("^VIX") or [], strict_before=False)
    spy_c, spy_v, _, _ = _align_closed_rows(u_dates, u_ords, rows_by_sym.get("SPY") or [], strict_before=False)
    qqq_c, qqq_v, _, _ = _align_closed_rows(u_dates, u_ords, rows_by_sym.get("QQQ") or [], strict_before=False)

    hyg_tlt = [
        (hyg_c[i] / tlt_c[i]) if (math.isfinite(hyg_c[i]) and math.isfinite(tlt_c[i]) and tlt_c[i] > 0) else float("nan")
        for i in range(m)
    ]
    vix_off = [float("nan")] * m
    for i in range(252, m):
        win = [vix_c[j] for j in range(i - 251, i + 1) if math.isfinite(vix_c[j]) and vix_c[j] > 0]
        if len(win) == 252 and math.isfinite(vix_c[i]) and vix_c[i] > 0:
            med = _median(win)
            if med > 0:
                vix_off[i] = math.log(vix_c[i] / med)

    tnx_d20 = _diff_k_list(tnx_c, 20)
    tnx_d5 = _diff_k_list(tnx_c, 5)
    dxy_r20 = _log_ret_list(dxy_c, 20)
    ht_r20 = _log_ret_list(hyg_tlt, 20)

    min_exp = 60 if m < 400 else 120
    z1 = [-x if math.isfinite(x) else float("nan") for x in _expanding_z_list(tnx_d20, min_exp)]
    z2 = [-x if math.isfinite(x) else float("nan") for x in _expanding_z_list(tnx_d5, min_exp)]
    z3 = [-x if math.isfinite(x) else float("nan") for x in _expanding_z_list(dxy_r20, min_exp)]
    z4 = _expanding_z_list(ht_r20, min_exp)
    z5 = _expanding_z_list(vix_off, min_exp)

    comp = [float("nan")] * m
    warmed = False
    for i in range(m):
        vals = [z1[i], z2[i], z3[i], z4[i], z5[i]]
        fin = [v for v in vals if math.isfinite(v)]
        if len(fin) == 5:
            warmed = True
        if len(fin) == 5 or (warmed and len(fin) >= 4):
            comp[i] = sum(fin) / len(fin)

    q90 = [float("nan")] * m
    q50 = [float("nan")] * m
    q10 = [float("nan")] * m
    hist_sorted: list[float] = []
    min_q_hist = min(252, max(30, m // 3))
    for i, val in enumerate(comp):
        if math.isfinite(val):
            insort(hist_sorted, val)
            if len(hist_sorted) >= min_q_hist:
                q90[i] = _quantile_sorted(hist_sorted, 0.90)
                q50[i] = _quantile_sorted(hist_sorted, 0.50)
                q10[i] = _quantile_sorted(hist_sorted, 0.10)

    qqq_spy = [
        (qqq_c[i] / spy_c[i]) if (math.isfinite(qqq_c[i]) and math.isfinite(spy_c[i]) and spy_c[i] > 0) else float("nan")
        for i in range(m)
    ]
    qqq_spy_r20 = _log_ret_list(qqq_spy, 20)

    sh_c, sh_v, _, _ = _align_closed_rows(u_dates, u_ords, rows_by_sym.get("SH") or [], strict_before=False)
    sds_c, sds_v, _, _ = _align_closed_rows(u_dates, u_ords, rows_by_sym.get("SDS") or [], strict_before=False)
    psq_c, psq_v, _, _ = _align_closed_rows(u_dates, u_ords, rows_by_sym.get("PSQ") or [], strict_before=False)
    qid_c, qid_v, _, _ = _align_closed_rows(u_dates, u_ords, rows_by_sym.get("QID") or [], strict_before=False)
    short_log = [float("nan")] * m
    for i in range(m):
        if all(
            math.isfinite(x) and x > 0
            for x in (sh_c[i], sh_v[i], sds_c[i], sds_v[i], psq_c[i], psq_v[i], qid_c[i], qid_v[i], spy_c[i], spy_v[i], qqq_c[i], qqq_v[i])
        ):
            num = sh_c[i] * sh_v[i] + 2.0 * sds_c[i] * sds_v[i] + psq_c[i] * psq_v[i] + 2.0 * qid_c[i] * qid_v[i]
            den = spy_c[i] * spy_v[i] + qqq_c[i] * qqq_v[i]
            if num > 0 and den > 0:
                short_log[i] = math.log(num / den)
    short_z20 = _roll_z_list(short_log, 20, 20)

    res = {
        "dates": u_dates,
        "ords": u_ords,
        "comp": comp,
        "q90": q90,
        "q50": q50,
        "q10": q10,
        "f3_dxy": z3,
        "f4_hyg": z4,
        "tnx_c": tnx_c,
        "tnx_d5": tnx_d5,
        "qqq_spy_r20": qqq_spy_r20,
        "short_z20": short_z20,
    }
    if len(_US_MACRO_CACHE) > 8:
        _US_MACRO_CACHE.clear()
    _US_MACRO_CACHE[cache_key] = res
    return res


def _build_huijin_table(rows_by_sym: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    cache_key = _rows_sig(rows_by_sym, ("000001.SS", *NATIONAL_TEAM_ETFS))
    cached = _HUIJIN_CACHE.get(cache_key)
    if cached is not None:
        return cached
    ssec_rows = rows_by_sym.get("000001.SS") or []
    if not ssec_rows:
        return {}
    ssec_denom: dict[str, float] = {}
    for r in ssec_rows:
        nv = _norm_ssec_vol(r["volume"])
        if nv is not None and nv > 0 and r["close"] > 0:
            ssec_denom[r["date"]] = float(r["close"]) * nv
    if not ssec_denom:
        return {}

    per_z: dict[str, dict[str, float]] = {}
    per_yi: dict[str, dict[str, float]] = {}
    for sym in NATIONAL_TEAM_ETFS:
        erows = rows_by_sym.get(sym) or []
        pts_d: list[str] = []
        pts_v: list[float] = []
        yi_m: dict[str, float] = {}
        for r in erows:
            if r["close"] > 0 and r["volume"] > 0:
                dv = float(r["close"]) * float(r["volume"])
                yi_m[r["date"]] = dv / 1e8
                den = ssec_denom.get(r["date"])
                if den and den > 0:
                    pts_d.append(r["date"])
                    pts_v.append(math.log(dv / den))
        per_yi[sym] = yi_m
        if len(pts_v) >= 20:
            z_arr = _roll_z_list(pts_v, 20, 20)
            per_z[sym] = {pts_d[k]: z_arr[k] for k in range(len(pts_d)) if math.isfinite(z_arr[k])}

    out: dict[str, dict[str, Any]] = {}
    for d_iso in sorted(ssec_denom):
        zs = [per_z[sym][d_iso] for sym in NATIONAL_TEAM_ETFS if sym in per_z and d_iso in per_z[sym]]
        total_yi = sum(per_yi[sym][d_iso] for sym in NATIONAL_TEAM_ETFS if sym in per_yi and d_iso in per_yi[sym])
        if not zs and total_yi <= 0:
            continue
        mz = _mean(zs) if zs else None
        trig = bool(len(zs) >= 3 and mz is not None and mz >= HUIJIN_SHARE_Z20_THRESHOLD)
        out[d_iso] = {
            "date": d_iso,
            "active_count": len(zs),
            "mean_z20": mz,
            "total_rmb_yi": round(total_yi, 2),
            "triggered": trig,
        }
    if len(_HUIJIN_CACHE) > 8:
        _HUIJIN_CACHE.clear()
    _HUIJIN_CACHE[cache_key] = out
    return out


def _days_to_next_event(sorted_event_ords: list[int], cur_ord: int) -> int:
    if not sorted_event_ords:
        return 999
    pos = bisect_left(sorted_event_ords, cur_ord)
    return (sorted_event_ords[pos] - cur_ord) if pos < len(sorted_event_ords) else 999


def _lockup_active_at(cur_ord: int, lockups: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> tuple[bool, dict[str, Any] | None]:
    active = False
    nearest: dict[str, Any] | None = None
    nearest_days: int | None = None
    for lk in lockups:
        ev_ord = date.fromisoformat(lk["date"]).toordinal()
        days_to = ev_ord - cur_ord
        pre_d = int(lk.get("pre", 12))
        post_d = int(lk.get("post", 3))
        if -post_d <= days_to <= pre_d:
            active = True
        if days_to >= -post_d and (nearest_days is None or days_to < nearest_days):
            nearest_days = days_to
            nearest = {
                "date": lk["date"],
                "label": lk["label"],
                "days_to": days_to,
                "in_window": -post_d <= days_to <= pre_d,
                "is_lockup": True,
            }
    return active, nearest


def _stock_contexts(cfg: dict[str, Any], first_day: str | None) -> list[dict[str, Any]]:
    is_hk = cfg["market_type"] == "hk"
    broad_lbl = (
        "HK Tech panic-washout surge (3033.HK Washout Z ≥ +1.35)"
        if is_hk
        else "National Team broad-ETF surge (Share Z20 ≥ +1.5)"
    )
    broad_note = (
        "昨日恒生科技 3033.HK 超跌放量洗盘 Z ≥ +1.35 时触发港股买点并豁免个股放量门槛"
        if is_hk
        else "昨日四大宽基 ETF (510300/510050/510500/159919) 占大盘成交比均值 Z20 ≥ +1.5 触发护盘买点并屏蔽做空"
    )
    return [
        {
            "key": "composite",
            "label": "Pre-open 5-factor trend & cross-asset composite (≥ 90th pct)",
            "kind": "trigger",
            "required": True,
            "note": "严格开盘前 (< T) 跨资产 5 因子复合得分达到扩张历史前 10% 分位时触发买点",
            "available_from": first_day,
        },
        {
            "key": "cal_cpi",
            "label": "CPI window (0–3 days before, score ≥ median)",
            "kind": "trigger",
            "default": True,
            "note": "距下一次美国 CPI 披露 0–3 天且盘前复合分 ≥ 历史中位数时增补买点",
            "available_from": first_day,
        },
        {
            "key": "cal_nfp",
            "label": "NFP window (3–7 days before, score ≥ median)",
            "kind": "trigger",
            "default": True,
            "note": "距下一次非农就业 NFP 披露 3–7 天且盘前复合分 ≥ 历史中位数时增补买点",
            "available_from": first_day,
        },
        {
            "key": "huijin_etf_buy",
            "label": broad_lbl,
            "kind": "trigger",
            "default": True,
            "note": broad_note,
            "available_from": first_day,
        },
        {
            "key": "ssec_vol_confirm",
            "label": f"{cfg['short_name']} T-1 volume / peer confirmation (Vol Z20 ≥ +0.8, rescue/oversold exempt)",
            "kind": "buy_confirm",
            "default": True,
            "exempt_triggers": ["huijin_etf_buy"],
            "exempt_by": ["ssec_oversold_exempt"],
            "note": "T-1 放量或同业共振确认：盘前常规买点需昨日个股成交量 Z20 ≥ +0.8 或同业领涨确认（宽基护盘脉冲与 S5 ≤ -1.15 深跌坑自动豁免）",
            "available_from": first_day,
        },
        {
            "key": "ssec_oversold_exempt",
            "label": f"{cfg['short_name']} T-1 deep-oversold exemption (S5 ≤ -1.15 or RSI ≤ 38)",
            "kind": "buy_exempt",
            "default": True,
            "note": "深跌负势能地量豁免：昨日个股 5 日无量纲跌幅 S5 ≤ -1.15 或 RSI ≤ 38 时豁免放量门槛，保留缩量回调买点",
            "available_from": first_day,
        },
        {
            "key": "tnx_surge_veto",
            "label": "US 10Y Treasury pre-open guard (5d ≥ +15bp)",
            "kind": "veto",
            "required": True,
            "note": "基本必选否决：开盘前 10Y 美债收益率 5 日急升 ≥ +15bp 时否决追多",
            "available_from": first_day,
        },
        {
            "key": "stock_gap_veto",
            "label": f"{cfg['short_name']} open gap (Gap Z > +1.25) & high-stretch guard",
            "kind": "veto",
            "default": True,
            "note": "开盘防追高与限售解禁门控：T 日开盘大幅高开 (Gap Z > +1.25)、T-1 高位无量虚涨 (S5 ≥ +1.25 且 Vol Z20 < +0.8) 或处于首发解禁保护窗时否决买入",
            "available_from": first_day,
        },
        {
            "key": "short_vol_resonance",
            "label": "Short-volume / T-1 overbought resonance (Short Z20 ≥ +1.0 or S5 ≥ +1.0)",
            "kind": "sell_confirm",
            "default": True,
            "note": "卖出共振确认：盘前复合分 ≤ 10% 分位，且叠加隔夜反向 ETF 做空放量 (Z20 ≥ +1.0) 或昨日短线过热拉伸 (S5 ≥ +1.0) 时确认看跌信号",
            "available_from": first_day,
        },
    ]


def compute_stock_signals_from_rows(
    slug: str,
    rows_by_sym: dict[str, list[dict[str, Any]]],
    *,
    calendar: dict[str, list[str]] | None = None,
    intraday_preview: dict[str, Any] | None = None,
    fetched_at: str | None = None,
    reference_date_iso: str | None = None,
    refresh_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = STOCK_REGISTRY[slug]
    target_sym = cfg["symbol"]
    is_hk = cfg["market_type"] == "hk"
    closed_rows = rows_by_sym.get(target_sym) or []

    min_bars_needed = 22 if len(closed_rows) < 150 else 32
    if len(closed_rows) < min_bars_needed:
        raise RuntimeError(f"{target_sym} 已收盘日线不足（当前 {len(closed_rows)} 根，至少需要 {min_bars_needed} 根）")

    session_rows = [dict(r, is_closed=1) for r in closed_rows]
    if (
        intraday_preview is not None
        and intraday_preview.get("date")
        and str(intraday_preview["date"]) > closed_rows[-1]["date"]
        and intraday_preview.get("open") is not None
        and float(intraday_preview["open"]) > 0
    ):
        ic = float(intraday_preview.get("close") or intraday_preview["open"])
        io = float(intraday_preview["open"])
        ih = float(intraday_preview.get("high") or max(io, ic))
        il = float(intraday_preview.get("low") or min(io, ic))
        iv = float(intraday_preview.get("volume") or 0.0)
        d_iso = str(intraday_preview["date"])
        session_rows.append(
            {
                "date": d_iso,
                "ord": date.fromisoformat(d_iso).toordinal(),
                "open": io,
                "high": ih,
                "low": il,
                "close": ic,
                "volume": iv,
                "is_closed": 0,
            }
        )

    n = len(session_rows)
    dates = [r["date"] for r in session_rows]
    ords = [int(r["ord"]) for r in session_rows]
    opens = [float(r["open"]) for r in session_rows]
    highs = [float(r["high"]) for r in session_rows]
    lows = [float(r["low"]) for r in session_rows]
    closes = [float(r["close"]) for r in session_rows]
    volumes = [int(round(float(r["volume"]))) for r in session_rows]
    is_closed_col = [int(r["is_closed"]) for r in session_rows]

    is_short = len(closed_rows) < 150
    is_medium = len(closed_rows) < 320
    z_win = 30 if is_short else (60 if is_medium else 120)
    z_min = 8 if is_short else (14 if is_medium else 22)
    rsi_period = 7 if is_short else 14
    warmup = 15 if is_short else (25 if is_medium else 45)

    c_prev = [float("nan")] * n
    o_prev = [float("nan")] * n
    h_prev = [float("nan")] * n
    l_prev = [float("nan")] * n
    v_prev = [float("nan")] * n
    for i in range(1, n):
        c_prev[i] = closes[i - 1]
        o_prev[i] = opens[i - 1]
        h_prev[i] = highs[i - 1]
        l_prev[i] = lows[i - 1]
        v_prev[i] = float(volumes[i - 1])

    r1_p = _log_ret_list(c_prev, 1)
    r5_p = _log_ret_list(c_prev, 5)
    r20_p = _log_ret_list(c_prev, 20)
    r60_p = _log_ret_list(c_prev, 60)

    sig20 = [float("nan")] * n
    atr20_pct = [float("nan")] * n
    for i in range(7, n):
        rw = [r1_p[j] for j in range(max(2, i - 19), i + 1) if math.isfinite(r1_p[j])]
        if len(rw) >= 5:
            sig20[i] = max(_std_pop(rw), 0.005)
        tr_w: list[float] = []
        for j in range(max(2, i - 19), i + 1):
            if math.isfinite(h_prev[j]) and math.isfinite(l_prev[j]) and math.isfinite(c_prev[j - 1]) and c_prev[j - 1] > 0:
                tr = max(
                    h_prev[j] - l_prev[j],
                    abs(h_prev[j] - c_prev[j - 1]),
                    abs(l_prev[j] - c_prev[j - 1]),
                )
                tr_w.append(tr / c_prev[j - 1])
        if len(tr_w) >= 5:
            atr20_pct[i] = _mean(tr_w)

    s5_p = [
        (r5_p[i] / (math.sqrt(5.0) * sig20[i])) if (math.isfinite(r5_p[i]) and math.isfinite(sig20[i]) and sig20[i] > 0) else float("nan")
        for i in range(n)
    ]
    rsi_p = _calc_rsi_wilder(c_prev, rsi_period)
    log_vp = [math.log(v_prev[i]) if (math.isfinite(v_prev[i]) and v_prev[i] > 0) else float("nan") for i in range(n)]
    vol_z20 = _roll_z_list(log_vp, 20 if not is_short else 12, 8 if not is_short else 6)

    clv_wick_raw = [float("nan")] * n
    vwap5_z_arr = [0.0] * n
    for i in range(1, n):
        if math.isfinite(h_prev[i]) and math.isfinite(l_prev[i]) and math.isfinite(c_prev[i]) and math.isfinite(o_prev[i]):
            rng = max(h_prev[i] - l_prev[i], 1e-6)
            clv = ((c_prev[i] - l_prev[i]) - (h_prev[i] - c_prev[i])) / rng
            lwick = (min(o_prev[i], c_prev[i]) - l_prev[i]) / rng
            uwick = (h_prev[i] - max(o_prev[i], c_prev[i])) / rng
            clv_wick_raw[i] = 0.50 * clv + 0.50 * (lwick - uwick)
        if i >= 6 and math.isfinite(sig20[i]) and sig20[i] > 0 and math.isfinite(c_prev[i]) and c_prev[i] > 0:
            v_num = 0.0
            v_den = 0.0
            for j in range(i - 4, i + 1):
                if math.isfinite(c_prev[j]) and math.isfinite(h_prev[j]) and math.isfinite(l_prev[j]) and math.isfinite(v_prev[j]) and v_prev[j] > 0:
                    tp = (h_prev[j] + l_prev[j] + 2.0 * c_prev[j]) / 4.0
                    v_num += tp * v_prev[j]
                    v_den += v_prev[j]
            if v_den > 0 and v_num > 0:
                vw5 = v_num / v_den
                vwap5_z_arr[i] = _clip_val(math.log(c_prev[i] / vw5) / (math.sqrt(3.0) * sig20[i]), -3.5, 3.5)

    gap_ret = [float("nan")] * n
    gap_z = [0.0] * n
    for i in range(1, n):
        if opens[i] > 0 and math.isfinite(c_prev[i]) and c_prev[i] > 0:
            gr = math.log(opens[i] / c_prev[i])
            gap_ret[i] = opens[i] / c_prev[i] - 1.0
            s_ref = sig20[i] if (math.isfinite(sig20[i]) and sig20[i] > 0) else 0.02
            gap_z[i] = max(-6.0, min(6.0, gr / s_ref))

    feed_gaps: dict[str, int | None] = {}
    bench_c, bench_v, _, bench_gap = _align_closed_rows(dates, ords, rows_by_sym.get(cfg["bench_symbol"]) or [], strict_before=True)
    broad_c, broad_v, _, broad_gap = _align_closed_rows(dates, ords, rows_by_sym.get(cfg["broad_symbol"]) or [], strict_before=True)
    bench_c_incl, _, _, _ = _align_closed_rows(dates, ords, rows_by_sym.get(cfg["bench_symbol"]) or [], strict_before=False)
    broad_c_incl, _, _, _ = _align_closed_rows(dates, ords, rows_by_sym.get(cfg["broad_symbol"]) or [], strict_before=False)
    us_lead_c, _, _, us_lead_gap = _align_closed_rows(dates, ords, rows_by_sym.get(cfg["us_lead_symbol"]) or [], strict_before=True)
    feed_gaps[cfg["bench_symbol"]] = bench_gap
    feed_gaps[cfg["broad_symbol"]] = broad_gap
    feed_gaps[cfg["us_lead_symbol"]] = us_lead_gap

    peer_closes: list[list[float]] = []
    for psym in cfg["peers"]:
        pc, _, _, pgap = _align_closed_rows(dates, ords, rows_by_sym.get(psym) or [], strict_before=True)
        peer_closes.append(pc)
        feed_gaps[psym] = pgap

    us_tbl = _build_us_macro_table(rows_by_sym)
    u_dates = us_tbl["dates"]
    u_ords = us_tbl["ords"]
    nt_tbl = _build_huijin_table(rows_by_sym) if not is_hk else {}
    nt_dates = sorted(nt_tbl.keys())

    cpi_ords = sorted(date.fromisoformat(d).toordinal() for d in (calendar or {}).get("cpi", []))
    nfp_ords = sorted(date.fromisoformat(d).toordinal() for d in (calendar or {}).get("nfp", []))

    bench_r5 = _log_ret_list(bench_c, 5)
    bench_r10 = _log_ret_list(bench_c, 10)
    bench_r20 = _log_ret_list(bench_c, 20)
    broad_r1 = _log_ret_list(broad_c, 1)
    broad_r5 = _log_ret_list(broad_c, 5)
    broad_r20 = _log_ret_list(broad_c, 20)
    broad_vol20 = [float("nan")] * n
    for i in range(20, n):
        bw = [broad_r1[j] for j in range(i - 19, i + 1) if math.isfinite(broad_r1[j])]
        if len(bw) >= 12:
            broad_vol20[i] = _std_pop(bw)
    broad_vol20_z = _roll_z_list(broad_vol20, 60, 20)

    us_lead_r3 = _log_ret_list(us_lead_c, 3)
    us_lead_r20 = _log_ret_list(us_lead_c, 20)
    us_lead_z = _roll_z_list(us_lead_r3, z_win, z_min)
    bench_vz = _roll_z_list([math.log(v) if (math.isfinite(v) and v > 0) else float("nan") for v in bench_v], 20, 8)

    tlt_c_al, _, _, _ = _align_closed_rows(dates, ords, rows_by_sym.get("TLT") or [], strict_before=True)
    uso_c_al, _, _, _ = _align_closed_rows(dates, ords, rows_by_sym.get("USO") or [], strict_before=True)
    cny_c_al, _, _, _ = _align_closed_rows(dates, ords, rows_by_sym.get("CNY=X") or [], strict_before=True)
    div_c_al, _, _, _ = _align_closed_rows(dates, ords, rows_by_sym.get("510880.SS") or [], strict_before=True)
    semi_c_al, _, _, _ = _align_closed_rows(dates, ords, rows_by_sym.get("512480.SS") or [], strict_before=True)
    tlt_r20_al = _log_ret_list(tlt_c_al, 20)
    uso_r20_al = _log_ret_list(uso_c_al, 20)
    cny_r20_al = _log_ret_list(cny_c_al, 20)
    div_r5_al = _log_ret_list(div_c_al, 5)
    div_r20_al = _log_ret_list(div_c_al, 20)
    semi_r5_al = _log_ret_list(semi_c_al, 5)
    semi_r20_al = _log_ret_list(semi_c_al, 20)
    peer_r5s_all = [_log_ret_list(pc, 5) for pc in peer_closes]
    tnx_d20_us = _diff_k_list(us_tbl.get("tnx_c") or [], 20) if us_tbl.get("tnx_c") else []
    us_tnx_d20 = [float("nan")] * n

    peer_k = 3 if is_short else 5
    self_rk = _log_ret_list(c_prev, peer_k)
    peer_rks = [_log_ret_list(pc, peer_k) for pc in peer_closes]
    peer_lag_raw = [float("nan")] * n
    for i in range(n):
        if math.isfinite(self_rk[i]):
            pvals = [pr[i] for pr in peer_rks if math.isfinite(pr[i])]
            if pvals:
                peer_lag_raw[i] = _mean(pvals) - self_rk[i]

    hs300_c, hs300_v, _, _ = _align_closed_rows(dates, ords, rows_by_sym.get("510300.SS") or [], strict_before=True)
    cyb_c, cyb_v, _, _ = _align_closed_rows(dates, ords, rows_by_sym.get("159915.SZ") or [], strict_before=True)
    broad_etf_dv = [
        math.log(hs300_c[i] * hs300_v[i] + (cyb_c[i] * cyb_v[i] if (math.isfinite(cyb_c[i]) and math.isfinite(cyb_v[i]) and cyb_v[i] > 0) else 0.0))
        if (math.isfinite(hs300_c[i]) and math.isfinite(hs300_v[i]) and hs300_c[i] > 0 and hs300_v[i] > 0)
        else float("nan")
        for i in range(n)
    ]
    broad_etf_dv_z20 = _roll_z_list(broad_etf_dv, 20, 10)

    raw_f1 = [float("nan")] * n
    raw_f2 = [float("nan")] * n
    raw_f3 = peer_lag_raw
    raw_f4 = [float("nan")] * n
    raw_f5 = [float("nan")] * n

    us_ref_dates: list[str | None] = [None] * n
    us_comp_aligned = [float("nan")] * n
    us_q90_aligned = [float("nan")] * n
    us_q10_aligned = [float("nan")] * n
    us_f3_dxy = [0.0] * n
    us_f4_hyg = [0.0] * n
    us_qs20 = [0.0] * n
    us_tnx_c = [float("nan")] * n
    us_tnx_d5 = [float("nan")] * n
    us_short_z = [float("nan")] * n
    us_comp_hit = [0] * n
    us_sell_hit = [0] * n
    cal_cpi_col = [0] * n
    cal_nfp_col = [0] * n
    tnx_veto_col = [0] * n
    huijin_z_col = [0.0] * n
    huijin_buy_col = [0] * n

    for i in range(n):
        d_iso = dates[i]
        d_ord = ords[i]

        has_us = False
        if u_dates:
            uidx = bisect_left(u_dates, d_iso) - 1
            if uidx >= 0 and (d_ord - u_ords[uidx]) <= MAX_STALENESS_DAYS:
                us_ref_dates[i] = u_dates[uidx]
                uc = us_tbl["comp"][uidx]
                us_tnx_c[i] = us_tbl["tnx_c"][uidx]
                us_tnx_d5[i] = us_tbl["tnx_d5"][uidx]
                if uidx < len(tnx_d20_us):
                    us_tnx_d20[i] = tnx_d20_us[uidx]
                us_short_z[i] = us_tbl["short_z20"][uidx]
                if math.isfinite(us_tnx_d5[i]) and us_tnx_d5[i] >= TNX_SURGE_5D_BP:
                    tnx_veto_col[i] = 1
                if math.isfinite(uc):
                    has_us = True
                    us_comp_aligned[i] = uc
                    us_q90_aligned[i] = us_tbl["q90"][uidx]
                    us_q10_aligned[i] = us_tbl["q10"][uidx]
                    if math.isfinite(us_tbl["f3_dxy"][uidx]):
                        us_f3_dxy[i] = us_tbl["f3_dxy"][uidx]
                    if math.isfinite(us_tbl["f4_hyg"][uidx]):
                        us_f4_hyg[i] = us_tbl["f4_hyg"][uidx]
                    if math.isfinite(us_tbl["qqq_spy_r20"][uidx]):
                        us_qs20[i] = us_tbl["qqq_spy_r20"][uidx]
                    if math.isfinite(us_tbl["q90"][uidx]) and uc >= us_tbl["q90"][uidx]:
                        us_comp_hit[i] = 1
                    if math.isfinite(us_tbl["q10"][uidx]) and uc <= us_tbl["q10"][uidx]:
                        us_sell_hit[i] = 1
                    if math.isfinite(us_tbl["q50"][uidx]) and uc >= us_tbl["q50"][uidx]:
                        if _days_to_next_event(cpi_ords, d_ord) <= 3:
                            cal_cpi_col[i] = 1
                        nfp_d = _days_to_next_event(nfp_ords, d_ord)
                        if 3 <= nfp_d <= 7:
                            cal_nfp_col[i] = 1

        if has_us:
            ul = us_lead_z[i] if math.isfinite(us_lead_z[i]) else 0.0
            raw_f1[i] = 0.72 * us_comp_aligned[i] + 0.28 * ul
        elif math.isfinite(us_lead_z[i]):
            raw_f1[i] = us_lead_z[i]
        elif is_hk:
            hk_ndq_c, _, _, _ = _align_closed_rows([d_iso], [d_ord], rows_by_sym.get("3086.HK") or [], strict_before=True)
            if math.isfinite(hk_ndq_c[0]) and math.isfinite(broad_r5[i]):
                raw_f1[i] = -broad_r5[i]
        elif math.isfinite(broad_r5[i]) and math.isfinite(bench_r5[i]):
            raw_f1[i] = 0.5 * (-broad_r5[i]) + 0.5 * bench_r5[i]

        if is_hk:
            if math.isfinite(bench_r10[i]):
                bv = bench_vz[i] if math.isfinite(bench_vz[i]) else 0.0
                wash = -bench_r10[i] * 8.0 + 0.25 * max(0.0, bv)
                raw_f2[i] = wash
                huijin_z_col[i] = wash
                if wash >= 1.35:
                    huijin_buy_col[i] = 1
        else:
            nt_idx = bisect_left(nt_dates, d_iso) - 1
            hz = float("nan")
            if nt_idx >= 0 and (d_ord - date.fromisoformat(nt_dates[nt_idx]).toordinal()) <= MAX_STALENESS_DAYS:
                rec = nt_tbl[nt_dates[nt_idx]]
                if rec.get("mean_z20") is not None:
                    hz = float(rec["mean_z20"])
                if rec.get("triggered"):
                    huijin_buy_col[i] = 1
            elif math.isfinite(broad_etf_dv_z20[i]):
                hz = broad_etf_dv_z20[i]
                if hz >= HUIJIN_SHARE_Z20_THRESHOLD:
                    huijin_buy_col[i] = 1
            if math.isfinite(hz):
                huijin_z_col[i] = hz
            if math.isfinite(broad_r5[i]):
                raw_f2[i] = -broad_r5[i] * 8.0 + 0.45 * (hz if math.isfinite(hz) else 0.0)
            elif math.isfinite(hz):
                raw_f2[i] = hz

        r_med = r60_p[i] if math.isfinite(r60_p[i]) else r20_p[i]
        if math.isfinite(s5_p[i]) or math.isfinite(rsi_p[i]):
            s5_term = -0.45 * max(-2.2, min(2.2, s5_p[i])) if math.isfinite(s5_p[i]) else 0.0
            rsi_term = 0.35 * ((50.0 - rsi_p[i]) / 15.0) if math.isfinite(rsi_p[i]) else 0.0
            med_term = -3.0 * max(-0.22, min(0.22, r_med)) if math.isfinite(r_med) else 0.0
            raw_f4[i] = s5_term + rsi_term + med_term

        day_num = int(d_iso[8:10])
        tom = 1.0 if (day_num <= 4 or day_num >= 27) else 0.0
        if math.isfinite(vol_z20[i]) or math.isfinite(clv_wick_raw[i]):
            vz_t = 0.35 * max(-1.0, min(2.2, vol_z20[i])) if math.isfinite(vol_z20[i]) else 0.0
            cw_t = 0.40 * clv_wick_raw[i] if math.isfinite(clv_wick_raw[i]) else 0.0
            raw_f5[i] = vz_t + cw_t + 0.55 * tom

    z_f1 = _roll_z_list(raw_f1, z_win, z_min)
    z_f2 = _roll_z_list(raw_f2, z_win, z_min)
    z_f3 = _roll_z_list(raw_f3, z_win, z_min)
    z_f4 = _roll_z_list(raw_f4, z_win, z_min)
    z_f5 = _roll_z_list(raw_f5, z_win, z_min)
    z_cols = [z_f1, z_f2, z_f3, z_f4, z_f5]
    prior_weights = [float(s["prior_weight"]) for s in UNIFIED_FACTOR_SPECS]
    factor_keys = [str(s["key"]) for s in UNIFIED_FACTOR_SPECS]

    base_close = [None] * n
    entry_col = [None] * n
    entry_at_col: list[str | None] = [None] * n
    close3_col = [None] * n
    close5_col = [None] * n
    hit3_col: list[int | None] = [None] * n
    outcome_col: list[int | None] = [None] * n
    hit_1_3_col: list[int | None] = [None] * n
    hit_3_5_col: list[int | None] = [None] * n
    hit_1_5_col: list[int | None] = [None] * n
    sell_hit_1_3_col: list[int | None] = [None] * n
    sell_hit_3_5_col: list[int | None] = [None] * n
    sell_hit_1_5_col: list[int | None] = [None] * n
    target_col: list[str | None] = [None] * n
    peak_col = [None] * n
    peak_at_col: list[str | None] = [None] * n
    ret5_open_to_c5 = [float("nan")] * n
    peak_tp_hit = [0] * n

    for i in range(n):
        if opens[i] > 0:
            entry_col[i] = round(opens[i], 2)
            entry_at_col[i] = dates[i]
            base_close[i] = round(opens[i], 2)
        if i + HORIZON - 1 < n and opens[i] > 0 and all(is_closed_col[k] == 1 for k in range(i, i + HORIZON)):
            b0 = opens[i]
            c3 = closes[i + 2]
            c5 = closes[i + HORIZON - 1]
            win_c = closes[i : i + HORIZON]
            win_h = highs[i : i + HORIZON]
            best_off = 0
            for off in range(1, HORIZON):
                if win_c[off] > win_c[best_off]:
                    best_off = off
            close3_col[i] = round(c3, 2)
            close5_col[i] = round(c5, 2)
            hit3_col[i] = 1 if c3 > b0 else 0
            outcome_col[i] = 1 if c5 > b0 else 0
            hit_1_3_col[i] = 1 if max(win_c[0], win_c[1], win_c[2]) > b0 else 0
            hit_3_5_col[i] = 1 if max(win_c[2], win_c[3], win_c[4]) > b0 else 0
            hit_1_5_col[i] = 1 if max(win_c) > b0 else 0
            sell_hit_1_3_col[i] = 1 if min(win_c[0], win_c[1], win_c[2]) < b0 else 0
            sell_hit_3_5_col[i] = 1 if min(win_c[2], win_c[3], win_c[4]) < b0 else 0
            sell_hit_1_5_col[i] = 1 if min(win_c) < b0 else 0
            target_col[i] = dates[i + HORIZON - 1]
            peak_col[i] = round(win_c[best_off], 2)
            peak_at_col[i] = dates[i + best_off]
            if c5 > 0:
                ret5_open_to_c5[i] = math.log(c5 / b0)
            sig_ref = sig20[i] if (math.isfinite(sig20[i]) and sig20[i] > 0) else 0.02
            if max(win_h) >= b0 * (1.0 + max(0.015, 1.1 * sig_ref)):
                peak_tp_hit[i] = 1

    composite = [float("nan")] * n
    active_counts = [0] * n
    eff_weights_last = list(prior_weights)
    warmed_up = False
    shrink_k = 24.0 if is_short else 65.0
    min_ic_obs = 12 if is_short else 30

    # Precompute O(N) prefix sums per factor for rolling 451-bar Pearson IC
    _isfinite = math.isfinite
    _sqrt = math.sqrt
    ic_pc: list[list[int]] = []
    ic_px: list[list[float]] = []
    ic_py: list[list[float]] = []
    ic_pxx: list[list[float]] = []
    ic_pyy: list[list[float]] = []
    ic_pxy: list[list[float]] = []
    for j in range(5):
        zj = z_cols[j]
        pc = [0] * (n + 1)
        px = [0.0] * (n + 1)
        py = [0.0] * (n + 1)
        pxx = [0.0] * (n + 1)
        pyy = [0.0] * (n + 1)
        pxy = [0.0] * (n + 1)
        c_acc = 0
        x_acc = 0.0
        y_acc = 0.0
        xx_acc = 0.0
        yy_acc = 0.0
        xy_acc = 0.0
        for k in range(n):
            xk = zj[k]
            rk = ret5_open_to_c5[k]
            if _isfinite(xk) and _isfinite(rk):
                yk = -0.25 if rk < -0.25 else (0.25 if rk > 0.25 else rk)
                c_acc += 1
                x_acc += xk
                y_acc += yk
                xx_acc += xk * xk
                yy_acc += yk * yk
                xy_acc += xk * yk
            pc[k + 1] = c_acc
            px[k + 1] = x_acc
            py[k + 1] = y_acc
            pxx[k + 1] = xx_acc
            pyy[k + 1] = yy_acc
            pxy[k + 1] = xy_acc
        ic_pc.append(pc)
        ic_px.append(px)
        ic_py.append(py)
        ic_pxx.append(pxx)
        ic_pyy.append(pyy)
        ic_pxy.append(pxy)

    for i in range(n):
        mask = [_isfinite(z_cols[j][i]) for j in range(5)]
        cnt = sum(1 for ok in mask if ok)
        active_counts[i] = cnt
        if cnt == 5:
            warmed_up = True
        bench_ok = _isfinite(bench_c[i])
        if not bench_ok or not (cnt == 5 or (warmed_up and cnt >= MIN_ACTIVE_FACTORS)):
            continue

        hi_k = i - HORIZON
        lo_k = max(z_min, hi_k - 450)
        w_raw = [0.0] * 5
        has_span = hi_k >= lo_k
        hi1 = hi_k + 1
        for j in range(5):
            if not mask[j]:
                continue
            m_obs = (ic_pc[j][hi1] - ic_pc[j][lo_k]) if has_span else 0
            ic = 0.0
            if m_obs >= min_ic_obs:
                inv_m = 1.0 / m_obs
                mx = (ic_px[j][hi1] - ic_px[j][lo_k]) * inv_m
                my = (ic_py[j][hi1] - ic_py[j][lo_k]) * inv_m
                vx = (ic_pxx[j][hi1] - ic_pxx[j][lo_k]) * inv_m - mx * mx
                vy = (ic_pyy[j][hi1] - ic_pyy[j][lo_k]) * inv_m - my * my
                sx = _sqrt(vx) if vx > 0.0 else 0.0
                sy = _sqrt(vy) if vy > 0.0 else 0.0
                if sx > 1e-9 and sy > 1e-9:
                    cov = (ic_pxy[j][hi1] - ic_pxy[j][lo_k]) * inv_m - mx * my
                    ic = cov / (sx * sy)
            emp = max(0.03, min(0.45, prior_weights[j] + 0.55 * ic))
            lam = m_obs / (m_obs + shrink_k)
            w_raw[j] = (1.0 - lam) * prior_weights[j] + lam * emp

        denom = sum(abs(w_raw[j]) for j in range(5) if mask[j])
        if denom > 1e-9:
            w_norm = [w_raw[j] / denom if mask[j] else 0.0 for j in range(5)]
            composite[i] = sum(z_cols[j][i] * w_norm[j] for j in range(5) if mask[j])
            if i == n - 1:
                eff_weights_last = w_norm

    comp_trig_col = [0] * n
    sell_comp_col = [0] * n
    vol_confirm_col = [0] * n
    oversold_exempt_col = [0] * n
    gap_veto_col = [0] * n
    short_res_col = [0] * n
    rule_buy_flags = [0] * n
    rule_sell_flags = [0] * n
    threshold_col = [None] * n
    sell_threshold_col = [None] * n

    prior_score = [float("nan")] * n
    sell_score_arr = [float("nan")] * n
    p_up_5d = [None] * n
    p_tp_5d = [None] * n
    p_sniper_buy = [None] * n
    hf_buy_flags = [0] * n
    hf_sell_flags = [0] * n
    lf_buy_flags = [0] * n
    lf_sell_flags = [0] * n
    ai_gate_mask_col = [0] * n
    lockup_flags = [False] * n
    arch_veto_col = [0] * n
    crash_risk_z_col: list[float | None] = [None] * n
    crash_veto_col = [0] * n
    vol20_ann_col: list[float | None] = [None] * n
    dyn_weight_col = [0.0] * n
    in_pos_risk = False

    # Strictly causal low-volume breakout veto (confirmed 5L/5R swing high + vol_ratio20 < 1.0)
    low_vol_bo_bar = [0] * n
    last_sh = float("nan")
    for k in range(10, n):
        p = k - 5
        hp = highs[p] if (highs[p] is not None and math.isfinite(highs[p]) and highs[p] > 0.0) else float("nan")
        if math.isfinite(hp):
            is_uniq_max = True
            for j in range(p - 5, p + 6):
                if j == p:
                    continue
                hj = highs[j] if (highs[j] is not None and math.isfinite(highs[j]) and highs[j] > 0.0) else float("nan")
                if not math.isfinite(hj) or hj >= hp:
                    is_uniq_max = False
                    break
            if is_uniq_max:
                last_sh = hp
        if (
            math.isfinite(last_sh)
            and closes[k] > last_sh
            and closes[k - 1] <= last_sh
            and k >= 19
            and volumes[k] is not None
            and volumes[k] > 0
        ):
            pv = [float(volumes[j]) for j in range(k - 19, k + 1) if volumes[j] is not None and volumes[j] > 0]
            if len(pv) >= 10:
                vol_avg = sum(pv) / len(pv)
                if vol_avg > 0.0 and (float(volumes[k]) / vol_avg) < 1.0:
                    low_vol_bo_bar[k] = 1
    low_vol_bo_pre_col = [0] * n
    for k in range(1, n):
        low_vol_bo_pre_col[k] = low_vol_bo_bar[k - 1]

    # Strictly causal (<= T-1) daily return & true-range series for Regime/Vol + Crash-Risk features
    ret1_raw_arr = [0.0] * n
    tr_raw_arr = [0.0] * n
    for k in range(1, n):
        pc_k = closes[k - 1]
        if pc_k > 0 and closes[k] > 0:
            ret1_raw_arr[k] = closes[k] / pc_k - 1.0
            hk = highs[k] if highs[k] > 0 else closes[k]
            lk = lows[k] if lows[k] > 0 else closes[k]
            tr_raw_arr[k] = max(hk - lk, abs(hk - pc_k), abs(lk - pc_k)) / pc_k

    arch_bundle = _load_sector_archetypes_model()
    arch_name = (arch_bundle.get("stock_archetype") or {}).get(slug) if arch_bundle else None
    arch_obj = (arch_bundle.get("archetypes") or {}).get(arch_name) if (arch_bundle and arch_name) else None
    crash_bundle = _load_global_crash_risk_model()
    crash_veto_z = float(crash_bundle.get("veto_z", 1.0)) if crash_bundle else 1.0
    crash_damp_z = float(crash_bundle.get("damp_z", 0.8)) if crash_bundle else 0.8
    risk_vol_target = float(crash_bundle.get("vol_target", 0.35)) if crash_bundle else 0.35

    # 14:45 Tail-Close Multi-Factor V4 (strictly <= T Day-T microstructure + A-share limit-up skip)
    tail_bundle = _load_global_tail_alpha_model()
    tail_alpha_buy = float(tail_bundle.get("alpha_buy", 0.40)) if tail_bundle else 0.0
    tail_hf_buy_flags = [0] * n
    tail_hf_sell_flags = [0] * n
    tail_lf_buy_flags = [0] * n
    tail_lf_sell_flags = [0] * n
    tail_micro_z_col: list[float | None] = [None] * n
    tail_lim_up_col = [0] * n
    tail_dyn_weight_col = [0.0] * n
    tail_in_pos = False
    tail_hist_sorted: list[float] = []

    log_ret1_arr = [0.0] * n
    logv_tail_arr = [math.log(float(v) + 1.0) if (v and v > 0) else float("nan") for v in volumes]
    dlogv_tail_arr = [0.0] * n
    lim_pct_target = _limit_pct_ashare(target_sym)
    for k in range(1, n):
        if closes[k - 1] > 0 and closes[k] > 0:
            r1_k = closes[k] / closes[k - 1] - 1.0
            log_ret1_arr[k] = math.log(closes[k] / closes[k - 1])
            if lim_pct_target is not None:
                hk = highs[k] if highs[k] > 0 else closes[k]
                lk = lows[k] if lows[k] > 0 else closes[k]
                is_ow = hk <= lk * 1.0005
                if r1_k >= lim_pct_target or (is_ow and r1_k > 0.04):
                    tail_lim_up_col[k] = 1
        if math.isfinite(logv_tail_arr[k]) and math.isfinite(logv_tail_arr[k - 1]):
            dlogv_tail_arr[k] = logv_tail_arr[k] - logv_tail_arr[k - 1]
    amihud_tail_arr = [0.0] * n
    for k in range(20, n):
        vp_k = [float(volumes[j]) for j in range(k - 20, k) if volumes[j] and volumes[j] > 0]
        mv_k = sum(vp_k) / len(vp_k) if vp_k else 0.0
        vrat_k = (float(volumes[k]) / mv_k) if (mv_k > 0 and volumes[k] and volumes[k] > 0) else 1.0
        amihud_tail_arr[k] = abs(log_ret1_arr[k]) / max(vrat_k, 0.25)

    comp_hist_sorted: list[float] = []
    prior_hist_sorted: list[float] = []
    sell_hist_sorted: list[float] = []
    # Incremental O(1) accumulators for purged calibration (k in warmup..i-HORIZON)
    cal_k_next = warmup
    cal_n = 0
    cal_sc = 0.0
    cal_scc = 0.0
    cal_sy = 0.0
    cal_scy = 0.0
    cal_sh15 = 0.0
    # Incremental O(1) sliding window (251 bars) for pre-open prior_score z-score
    pre_win_cnt = 0
    pre_win_s1 = 0.0
    pre_win_s2 = 0.0
    pre_win_hi = -1
    pre_win_lo = 0

    for i in range(n):
        lk_act, _ = _lockup_active_at(ords[i], cfg["lockups"])
        lockup_flags[i] = lk_act

        vz = vol_z20[i] if math.isfinite(vol_z20[i]) else float("nan")
        p_lag = z_f3[i] if math.isfinite(z_f3[i]) else 0.0
        if (math.isfinite(vz) and vz >= VOL_SURGE_Z20) or p_lag >= 1.10:
            vol_confirm_col[i] = 2
        elif (math.isfinite(vz) and vz >= VOL_CONFIRM_Z20) or p_lag >= 0.55:
            vol_confirm_col[i] = 1

        s5v = s5_p[i] if math.isfinite(s5_p[i]) else float("nan")
        rsiv = rsi_p[i] if math.isfinite(rsi_p[i]) else float("nan")
        if (math.isfinite(s5v) and s5v <= DEEP_OVERSOLD_S5) or (math.isfinite(rsiv) and rsiv <= 30.0):
            oversold_exempt_col[i] = 2
        elif (math.isfinite(s5v) and s5v <= OVERSOLD_EXEMPT_S5) or (math.isfinite(rsiv) and rsiv <= 38.0):
            oversold_exempt_col[i] = 1

        stretch_bad = (
            math.isfinite(s5v)
            and s5v >= STRETCH_VETO_S5
            and (not math.isfinite(vz) or vz < STRETCH_WEAK_VOL_Z20)
        )
        if gap_z[i] > GAP_VETO_Z or stretch_bad or lk_act:
            gap_veto_col[i] = 1

        sz = us_short_z[i]
        if (math.isfinite(sz) and sz >= SHORT_SQUEEZE_Z20) or (math.isfinite(s5v) and s5v >= 1.45):
            short_res_col[i] = 2
        elif (math.isfinite(sz) and sz >= SHORT_RESONANCE_Z20) or (math.isfinite(s5v) and s5v >= 1.00) or (math.isfinite(rsiv) and rsiv >= 68.0):
            short_res_col[i] = 1

        c_val = composite[i]
        has_us_row = math.isfinite(us_comp_aligned[i])
        if math.isfinite(c_val):
            insort(comp_hist_sorted, c_val)
            if i >= warmup and len(comp_hist_sorted) >= z_min:
                th_b = us_q90_aligned[i] if (has_us_row and math.isfinite(us_q90_aligned[i])) else _quantile_sorted(comp_hist_sorted, 0.88)
                th_m = _quantile_sorted(comp_hist_sorted, 0.50)
                th_s = us_q10_aligned[i] if (has_us_row and math.isfinite(us_q10_aligned[i])) else _quantile_sorted(comp_hist_sorted, 0.12)
                threshold_col[i] = round(th_b, 4)
                sell_threshold_col[i] = round(th_s, 4)

                if has_us_row:
                    comp_trig_col[i] = us_comp_hit[i]
                    sell_comp_col[i] = us_sell_hit[i]
                else:
                    if c_val >= th_b:
                        comp_trig_col[i] = 1
                    if c_val <= th_s:
                        sell_comp_col[i] = 1
                    if c_val >= th_m:
                        if _days_to_next_event(cpi_ords, ords[i]) <= 3:
                            cal_cpi_col[i] = 1
                        nfp_d = _days_to_next_event(nfp_ords, ords[i])
                        if 3 <= nfp_d <= 7:
                            cal_nfp_col[i] = 1

                base_trig = bool(comp_trig_col[i] or cal_cpi_col[i] or cal_nfp_col[i])
                confirmed = vol_confirm_col[i] >= 1 or oversold_exempt_col[i] >= 1
                vetoed = bool(tnx_veto_col[i] or gap_veto_col[i] or low_vol_bo_pre_col[i])
                rb = int(opens[i] > 0 and ((base_trig and confirmed) or bool(huijin_buy_col[i])) and not vetoed)
                rs = int(opens[i] > 0 and not rb and bool(sell_comp_col[i]) and short_res_col[i] >= 1)
                rule_buy_flags[i] = rb
                rule_sell_flags[i] = rs

        if i >= z_min and math.isfinite(c_val):
            # Strictly pre-open (< T closed bars, ZERO Open[T] / gap_z peeking) 32-D archetype feature vector
            s20_ref = sig20[i] if (math.isfinite(sig20[i]) and sig20[i] > 0.0) else 0.025
            f_us_comp = _clip_val(us_comp_aligned[i], -3.5, 3.5) if has_us_row else 0.0
            f_tnx_d5 = _clip_val(-us_tnx_d5[i] / 0.15, -3.5, 3.5) if math.isfinite(us_tnx_d5[i]) else 0.0
            f_tnx_d20 = _clip_val(-us_tnx_d20[i] / 0.30, -3.5, 3.5) if math.isfinite(us_tnx_d20[i]) else 0.0
            f_dxy = _clip_val(us_f3_dxy[i], -3.5, 3.5)
            f_hyg = _clip_val(us_f4_hyg[i], -3.5, 3.5)
            f_tlt = _clip_val(tlt_r20_al[i] / 0.04, -3.5, 3.5) if math.isfinite(tlt_r20_al[i]) else 0.0
            f_uso = _clip_val(uso_r20_al[i] / 0.08, -3.5, 3.5) if math.isfinite(uso_r20_al[i]) else 0.0
            f_cny = _clip_val(cny_r20_al[i] / 0.015, -3.5, 3.5) if math.isfinite(cny_r20_al[i]) else 0.0
            f_qs20 = _clip_val(us_qs20[i] / 0.025, -3.5, 3.5)
            f_ul3 = _clip_val(us_lead_r3[i] / 0.035, -3.5, 3.5) if math.isfinite(us_lead_r3[i]) else 0.0
            f_ul20 = _clip_val(us_lead_r20[i] / 0.08, -3.5, 3.5) if math.isfinite(us_lead_r20[i]) else 0.0
            f_short = _clip_val(us_short_z[i], -3.2, 3.2) if math.isfinite(us_short_z[i]) else 0.0
            f_br5 = _clip_val(bench_r5[i] / 0.035, -3.5, 3.5) if math.isfinite(bench_r5[i]) else 0.0
            f_br20 = _clip_val(bench_r20[i] / 0.075, -3.5, 3.5) if math.isfinite(bench_r20[i]) else 0.0
            f_dvs5 = _clip_val((div_r5_al[i] - semi_r5_al[i]) / 0.04, -3.5, 3.5) if (not is_hk and math.isfinite(div_r5_al[i]) and math.isfinite(semi_r5_al[i])) else 0.0
            f_dvs20 = _clip_val((div_r20_al[i] - semi_r20_al[i]) / 0.08, -3.5, 3.5) if (not is_hk and math.isfinite(div_r20_al[i]) and math.isfinite(semi_r20_al[i])) else 0.0
            f_brd5 = _clip_val(broad_r5[i] / 0.025, -3.5, 3.5) if math.isfinite(broad_r5[i]) else 0.0
            f_brd20 = _clip_val(broad_r20[i] / 0.05, -3.5, 3.5) if math.isfinite(broad_r20[i]) else 0.0
            f_brdv = _clip_val(broad_vol20_z[i], -3.2, 3.2) if math.isfinite(broad_vol20_z[i]) else 0.0
            f_hj = _clip_val(huijin_z_col[i], -3.2, 3.2) if math.isfinite(huijin_z_col[i]) else 0.0

            pvals_5 = [pr[i] for pr in peer_r5s_all if math.isfinite(pr[i])]
            p_m5 = _mean(pvals_5) if pvals_5 else float("nan")
            f_pr5 = _clip_val(p_m5 / 0.05, -3.5, 3.5) if math.isfinite(p_m5) else 0.0
            f_plag = _clip_val((p_m5 - r5_p[i]) / (math.sqrt(5.0) * s20_ref), -3.5, 3.5) if (math.isfinite(p_m5) and math.isfinite(r5_p[i])) else 0.0
            f_asec20 = _clip_val((r20_p[i] - bench_r20[i]) / (math.sqrt(20.0) * s20_ref), -3.5, 3.5) if (math.isfinite(r20_p[i]) and math.isfinite(bench_r20[i])) else 0.0
            f_ss5 = _clip_val(r5_p[i] / (math.sqrt(5.0) * s20_ref), -3.5, 3.5) if math.isfinite(r5_p[i]) else 0.0
            f_ss20 = _clip_val(r20_p[i] / (math.sqrt(20.0) * s20_ref), -3.5, 3.5) if math.isfinite(r20_p[i]) else 0.0
            f_sr60 = _clip_val(r60_p[i] / (math.sqrt(60.0) * s20_ref), -3.5, 3.5) if math.isfinite(r60_p[i]) else 0.0
            f_rsic = _clip_val((50.0 - rsiv) / 15.0, -3.5, 3.5) if math.isfinite(rsiv) else 0.0
            f_vz = _clip_val(vz, -3.2, 3.2) if math.isfinite(vz) else 0.0
            f_cw = _clip_val(clv_wick_raw[i], -2.0, 2.0) if math.isfinite(clv_wick_raw[i]) else 0.0
            f_vw5 = vwap5_z_arr[i]
            day_num = int(dates[i][8:10])
            f_tom = 1.0 if (day_num <= 4 or day_num >= 27) else 0.0
            f_div20 = _clip_val(div_r20_al[i] / 0.04, -3.5, 3.5) if (not is_hk and math.isfinite(div_r20_al[i])) else 0.0

            x32 = [
                f_us_comp, f_tnx_d5, f_tnx_d20, f_dxy, f_hyg, f_tlt, f_uso, f_cny,
                f_qs20, f_ul3, f_ul20, f_short, f_br5, f_br20, f_dvs5, f_dvs20,
                f_brd5, f_brd20, f_brdv, f_hj, f_pr5, f_plag, f_asec20,
                f_ss5, f_ss20, f_sr60, f_rsic, f_vz, f_cw, f_vw5, f_tom, f_div20,
            ]

            if arch_obj is not None:
                sc, sc_sell = _eval_archetype_scores(arch_obj, x32, dates[i])
            else:
                uc = us_comp_aligned[i] if has_us_row else c_val
                r_med = r60_p[i] if math.isfinite(r60_p[i]) else (r20_p[i] if math.isfinite(r20_p[i]) else 0.0)
                s5_clean = s5v if math.isfinite(s5v) else 0.0
                vz_clean = vz if math.isfinite(vz) else 0.0
                sc = (
                    0.45 * uc
                    - 3.5 * max(-0.20, min(0.20, r_med))
                    - 0.28 * max(-1.5, min(2.0, s5_clean - 0.4))
                    + 0.50 * f_tom
                    + 4.5 * max(-0.04, min(0.05, us_qs20[i]))
                    + 0.30 * max(-1.5, min(2.0, us_f4_hyg[i]))
                    + 0.22 * max(-1.5, min(2.0, us_f3_dxy[i]))
                    + 0.38 * max(0.0, min(3.0, huijin_z_col[i]))
                    + 0.22 * max(-0.5, min(2.2, vz_clean))
                    + 0.12 * max(-1.5, min(2.0, p_lag))
                )
                sc_sell = -sc

            # Strictly pre-open (< T) sector-archetype structural guard (ZERO Open[T] peeking)
            a_veto = False
            if arch_name in ("tech_high_beta", "hk_ai_tech") and f_br20 <= -1.87:
                a_veto = True
            elif arch_name == "dividend_bond_proxy" and (f_dvs5 <= -1.25 or f_brd20 >= 1.80):
                a_veto = True
            arch_veto_col[i] = 1 if a_veto else 0

            # Strictly pre-open (< T) 6-D Regime/Vol features + GPU GlobalCrashRiskNet risk gate
            c_risk_z = 0.0
            vol20_ann_i = 0.25
            if i >= 20:
                vol20_ann_i = max(0.08, _std_pop(ret1_raw_arr[i - 20 : i]) * math.sqrt(252.0))
                vol20_ann_col[i] = round(vol20_ann_i, 4)
            if crash_bundle is not None and i >= 62 and closes[i - 1] > 0:
                cp_r = closes[i - 1]
                ma20_r = sum(closes[i - 20 : i]) / 20.0
                ma20_5r = sum(closes[i - 25 : i - 5]) / 20.0
                ma60_r = sum(closes[i - 60 : i]) / 60.0
                hi60_r = max(closes[i - 60 : i])
                sig20_r = max(_std_pop(ret1_raw_arr[i - 20 : i]), 0.008)
                sig10_r = _std_pop(ret1_raw_arr[i - 10 : i])
                sig60_r = max(_std_pop(ret1_raw_arr[i - 60 : i]), 0.006)
                atr20_r = sum(tr_raw_arr[i - 20 : i]) / 20.0
                f_ma20_d = _clip_val(((cp_r / ma20_r - 1.0) / (math.sqrt(20.0) * sig20_r)) if ma20_r > 0 else 0.0, -3.5, 3.5)
                f_ma60_d = _clip_val(((cp_r / ma60_r - 1.0) / (math.sqrt(60.0) * sig20_r)) if ma60_r > 0 else 0.0, -3.5, 3.5)
                f_ma20_s = _clip_val(((ma20_r / ma20_5r - 1.0) / (math.sqrt(5.0) * sig20_r)) if ma20_5r > 0 else 0.0, -3.5, 3.5)
                f_dd60_r = _clip_val(((cp_r / hi60_r - 1.0) / (math.sqrt(20.0) * sig20_r)) if hi60_r > 0 else 0.0, -3.5, 0.5)
                f_vrat_r = _clip_val((sig10_r / sig60_r - 1.0) / 0.50, -3.0, 3.5)
                f_atr20_r = _clip_val((atr20_r - 0.025) / 0.015, -2.5, 3.5)
                x38 = x32 + [f_ma20_d, f_ma60_d, f_ma20_s, f_dd60_r, f_vrat_r, f_atr20_r]
                c_risk_z = _eval_global_crash_risk(crash_bundle, x38, dates[i])
                crash_risk_z_col[i] = round(c_risk_z, 3)
            crash_veto_now = bool((not is_short) and (not is_hk) and (crash_risk_z_col[i] is not None) and (c_risk_z >= crash_veto_z))
            crash_veto_col[i] = 1 if crash_veto_now else 0

            prior_score[i] = sc
            sell_score_arr[i] = sc_sell
            insort(prior_hist_sorted, sc)
            insort(sell_hist_sorted, sc_sell)

            # 14:45 Tail-Close Multi-Factor V4 score (strictly <= T, zero > T peeking)
            tail_sc_i = sc
            if tail_bundle is not None and (not is_hk) and i >= 25 and closes[i] > 0 and closes[i - 1] > 0:
                c_i = closes[i]
                o_i = opens[i] if opens[i] > 0 else c_i
                h_i = highs[i] if highs[i] > 0 else c_i
                l_i = lows[i] if lows[i] > 0 else c_i
                sig20_t = max(_std_pop(log_ret1_arr[i - 20 : i]), 0.008)
                t_intra = _clip_val(math.log(c_i / o_i) / sig20_t, -3.5, 3.5)
                rng_t = max(h_i - l_i, 1e-6 * c_i)
                t_clv = _clip_val(((c_i - l_i) - (h_i - c_i)) / rng_t, -1.0, 1.0)
                lwick_t = max(0.0, min(o_i, c_i) - l_i) / rng_t
                uwick_t = max(0.0, h_i - max(o_i, c_i)) / rng_t
                t_wick = _clip_val(lwick_t - uwick_t, -1.0, 1.0)
                vw_num = 0.0
                vw_den = 0.0
                for j in range(i - 4, i + 1):
                    if closes[j] > 0 and volumes[j] and volumes[j] > 0:
                        hj = highs[j] if highs[j] > 0 else closes[j]
                        lj = lows[j] if lows[j] > 0 else closes[j]
                        vw_num += ((hj + lj + 2.0 * closes[j]) / 4.0) * float(volumes[j])
                        vw_den += float(volumes[j])
                t_vwap = _clip_val(math.log(c_i / (vw_num / vw_den)) / (math.sqrt(3.0) * sig20_t), -3.5, 3.5) if (vw_den > 0 and vw_num > 0) else 0.0
                vp20_t = [float(volumes[j]) for j in range(i - 20, i) if volumes[j] and volumes[j] > 0]
                vi5_t = [float(volumes[j]) for j in range(i - 4, i + 1) if volumes[j] and volumes[j] > 0]
                vi20_t = [float(volumes[j]) for j in range(i - 19, i + 1) if volumes[j] and volumes[j] > 0]
                t_vrat = _clip_val(math.log(float(volumes[i]) / (sum(vp20_t) / len(vp20_t))) / 0.65, -3.5, 3.5) if (vp20_t and volumes[i] and volumes[i] > 0) else 0.0
                t_pmo = _clip_val(math.log((sum(vi5_t) / len(vi5_t)) / max(sum(vi20_t) / len(vi20_t), 1e-6)) / 0.45, -3.5, 3.5) if (vi5_t and vi20_t) else 0.0
                lv10_t = [logv_tail_arr[j] for j in range(i - 9, i + 1)]
                if all(math.isfinite(x) for x in lv10_t):
                    t_pv10 = _safe_corr_tail(closes[i - 9 : i + 1], lv10_t)
                    t_rv10 = _safe_corr_tail(log_ret1_arr[i - 9 : i + 1], dlogv_tail_arr[i - 9 : i + 1])
                else:
                    t_pv10, t_rv10 = 0.0, 0.0
                am_p = amihud_tail_arr[i - 20 : i]
                am_m = sum(am_p) / len(am_p)
                am_s = max(_std_pop(am_p), 0.005)
                t_ami = _clip_val((amihud_tail_arr[i] - am_m) / am_s, -3.5, 3.5)
                t_tsv20 = _ts_rank_scaled_tail([float(volumes[j] or 0.0) for j in range(i - 19, i + 1)]) if (volumes[i] and volumes[i] > 0) else 0.0
                bd1_t = math.log(broad_c_incl[i] / broad_c_incl[i - 1]) if (math.isfinite(broad_c_incl[i]) and math.isfinite(broad_c_incl[i - 1]) and broad_c_incl[i] > 0 and broad_c_incl[i - 1] > 0) else float("nan")
                br1_t = math.log(bench_c_incl[i] / bench_c_incl[i - 1]) if (math.isfinite(bench_c_incl[i]) and math.isfinite(bench_c_incl[i - 1]) and bench_c_incl[i] > 0 and bench_c_incl[i - 1] > 0) else float("nan")
                t_brd1 = _clip_val(bd1_t / 0.015, -3.5, 3.5) if math.isfinite(bd1_t) else 0.0
                t_ab1 = _clip_val((log_ret1_arr[i] - br1_t) / sig20_t, -3.5, 3.5) if math.isfinite(br1_t) else 0.0
                x12_t = [t_intra, t_clv, t_wick, t_vwap, t_vrat, t_pmo, t_pv10, t_rv10, t_ami, t_tsv20, t_brd1, t_ab1]
                tz_i = _eval_global_tail_alpha(tail_bundle, x12_t, dates[i])
                tail_micro_z_col[i] = round(tz_i, 3)
                # Causal rolling z-score of pre-open prior_score over trailing 250 bars (O(1) sliding window)
                lo_p = max(0, i - 250)
                while pre_win_hi < i:
                    pre_win_hi += 1
                    pv_add = prior_score[pre_win_hi]
                    if _isfinite(pv_add):
                        pre_win_cnt += 1
                        pre_win_s1 += pv_add
                        pre_win_s2 += pv_add * pv_add
                while pre_win_lo < lo_p:
                    pv_rem = prior_score[pre_win_lo]
                    if _isfinite(pv_rem):
                        pre_win_cnt -= 1
                        pre_win_s1 -= pv_rem
                        pre_win_s2 -= pv_rem * pv_rem
                    pre_win_lo += 1
                if pre_win_cnt >= 20:
                    mb_p = pre_win_s1 / pre_win_cnt
                    var_p = pre_win_s2 / pre_win_cnt - mb_p * mb_p
                    sb_p = max(_sqrt(var_p) if var_p > 0.0 else 0.0, 1e-4)
                    pre_bz_i = _clip_val((sc - mb_p) / sb_p, -4.0, 4.0)
                    tail_sc_i = (1.0 - tail_alpha_buy) * pre_bz_i + tail_alpha_buy * tz_i
                else:
                    tail_sc_i = tz_i
            insort(tail_hist_sorted, tail_sc_i)

            # Purged & embargoed calibration strictly using k <= i - 5 resolved windows (O(1) incremental)
            hi_k = i - HORIZON
            while cal_k_next <= hi_k:
                pk = prior_score[cal_k_next]
                ok = outcome_col[cal_k_next]
                hk = hit_1_5_col[cal_k_next]
                if _isfinite(pk) and ok is not None and hk is not None:
                    yv = float(ok)
                    cal_n += 1
                    cal_sc += pk
                    cal_scc += pk * pk
                    cal_sy += yv
                    cal_scy += pk * yv
                    cal_sh15 += float(hk)
                cal_k_next += 1
            p_base = (16.0 * 0.50 + cal_sy) / (16.0 + cal_n) if cal_n else 0.50
            h15_base = (16.0 * 0.75 + cal_sh15) / (16.0 + cal_n) if cal_n else 0.75
            b0 = math.log(max(0.05, min(0.95, p_base)) / max(0.05, 1.0 - p_base))
            b1 = 0.42
            if cal_n >= min_ic_obs:
                mc = cal_sc / cal_n
                my = cal_sy / cal_n
                var_c = max(0.0, cal_scc / cal_n - mc * mc)
                cov_cy = cal_scy / cal_n - mc * my
                b1_emp = max(0.08, min(1.20, (cov_cy / max(var_c, 0.08)) / max(p_base * (1.0 - p_base), 0.18)))
                b1 = (30.0 * 0.42 + cal_n * b1_emp) / (30.0 + cal_n)

            sc_cent = sc - (_quantile_sorted(prior_hist_sorted, 0.50) if prior_hist_sorted else 0.0)
            raw_p5 = 1.0 / (1.0 + math.exp(-max(-6.0, min(6.0, b0 + b1 * sc_cent))))
            if active_counts[i] < 5:
                raw_p5 = 0.50 + (raw_p5 - 0.50) * 0.88
            p5_clamped = max(0.12, min(0.88, raw_p5))
            ptp_clamped = max(p5_clamped, min(0.94, h15_base + 0.65 * (p5_clamped - p_base)))
            p_up_5d[i] = round(p5_clamped, 4)
            p_tp_5d[i] = round(ptp_clamped, 4)
            p_sniper_buy[i] = round(max(0.08, min(0.92, 0.50 + 1.15 * (p5_clamped - 0.50))), 4)

            if i >= warmup and len(prior_hist_sorted) >= z_min and opens[i] > 0:
                hf_bq = float(arch_obj.get("hf_buy_q", 0.85)) if arch_obj else 0.85
                lf_bq = float(arch_obj.get("lf_buy_q", 0.94)) if arch_obj else 0.94
                hf_sq = float(arch_obj.get("hf_sell_q", 0.88)) if arch_obj else 0.88
                lf_sq = float(arch_obj.get("lf_sell_q", 0.95)) if arch_obj else 0.95
                if is_short:
                    hf_bq = min(hf_bq, 0.82)
                    lf_bq = min(lf_bq, 0.92)
                    hf_sq = min(hf_sq, 0.93)
                    lf_sq = min(lf_sq, 0.96)
                q_hf_buy = _quantile_sorted(prior_hist_sorted, hf_bq)
                q_lf_buy = _quantile_sorted(prior_hist_sorted, lf_bq)
                q_hf_sell = _quantile_sorted(sell_hist_sorted, hf_sq)
                q_lf_sell = _quantile_sorted(sell_hist_sorted, lf_sq)
                raw_hf_b = sc >= q_hf_buy
                raw_lf_b = sc >= q_lf_buy
                raw_hf_s = sc_sell >= q_hf_sell
                raw_lf_s = sc_sell >= q_lf_sell
                ml_veto_now = bool(tnx_veto_col[i] or lk_act or a_veto or crash_veto_now or low_vol_bo_pre_col[i])
                if not ml_veto_now and raw_hf_b:
                    hf_buy_flags[i] = 1
                if not ml_veto_now and raw_lf_b:
                    lf_buy_flags[i] = 1
                if not hf_buy_flags[i] and raw_hf_s:
                    hf_sell_flags[i] = 1
                if not lf_buy_flags[i] and raw_lf_s:
                    lf_sell_flags[i] = 1

                # 14:45 Tail-Close V4 signals (asymmetric: fused buy + limit-up skip, preserved medium-term sell)
                if tail_bundle is not None and not is_hk:
                    q_hf_buy_t = _quantile_sorted(tail_hist_sorted, hf_bq)
                    q_lf_buy_t = _quantile_sorted(tail_hist_sorted, lf_bq)
                    raw_tail_hf_b = tail_sc_i >= q_hf_buy_t
                    raw_tail_lf_b = tail_sc_i >= q_lf_buy_t
                    tail_veto_now = bool(ml_veto_now or tail_lim_up_col[i] == 1 or low_vol_bo_bar[i] == 1)
                    if not tail_veto_now and raw_tail_hf_b:
                        tail_hf_buy_flags[i] = 1
                    if not tail_veto_now and raw_tail_lf_b:
                        tail_lf_buy_flags[i] = 1
                    if not tail_hf_buy_flags[i] and raw_hf_s:
                        tail_hf_sell_flags[i] = 1
                    if not tail_lf_buy_flags[i] and raw_lf_s:
                        tail_lf_sell_flags[i] = 1
                else:
                    raw_tail_hf_b = raw_hf_b
                    raw_tail_lf_b = raw_lf_b
                    tail_hf_buy_flags[i] = hf_buy_flags[i]
                    tail_lf_buy_flags[i] = lf_buy_flags[i]
                    tail_hf_sell_flags[i] = hf_sell_flags[i]
                    tail_lf_sell_flags[i] = lf_sell_flags[i]

                g_mask = 0
                if raw_hf_b:
                    g_mask |= 1
                if raw_lf_b:
                    g_mask |= 2
                if raw_hf_s:
                    g_mask |= 4
                if raw_lf_s:
                    g_mask |= 8
                if raw_tail_hf_b:
                    g_mask |= 16
                if raw_tail_lf_b:
                    g_mask |= 32
                if low_vol_bo_pre_col[i]:
                    g_mask |= 64
                if tail_bundle is not None and not is_hk and low_vol_bo_bar[i] == 1:
                    g_mask |= 128
                if crash_veto_now:
                    g_mask |= 256
                if a_veto:
                    g_mask |= 512
                if tnx_veto_col[i]:
                    g_mask |= 1024
                if lk_act:
                    g_mask |= 2048
                if tail_bundle is not None and not is_hk and tail_lim_up_col[i] == 1:
                    g_mask |= 4096
                ai_gate_mask_col[i] = g_mask

    last_i = n - 1
    last_closed_ord = int(closed_rows[-1]["ord"])
    if reference_date_iso:
        ref_ord = date.fromisoformat(reference_date_iso).toordinal()
    else:
        tz = HONG_KONG if is_hk else SHANGHAI
        today_ord = datetime.now(tz).date().toordinal()
        ref_ord = max(last_closed_ord, min(today_ord, last_closed_ord + MAX_STALENESS_DAYS))
    target_staleness_days = ref_ord - last_closed_ord
    feed_gaps[target_sym] = target_staleness_days

    blind_reasons: list[str] = []
    if target_staleness_days > MAX_STALENESS_DAYS:
        blind_reasons.append(f"{target_sym} 日线停更 {target_staleness_days} 天 (> {MAX_STALENESS_DAYS} 天上限)")
    if active_counts[last_i] < MIN_ACTIVE_FACTORS:
        blind_reasons.append(f"有效盘前子因子不足 ({active_counts[last_i]}/5 < {MIN_ACTIVE_FACTORS})")
    if bench_gap is None or bench_gap > MAX_STALENESS_DAYS or not math.isfinite(bench_c[last_i]):
        blind_reasons.append(f"核心板块基准 {cfg['bench_symbol']} 缺失或超期")

    blind_live = len(blind_reasons) > 0
    if blind_live:
        rule_buy_flags[last_i] = 0
        rule_sell_flags[last_i] = 0
        hf_buy_flags[last_i] = 0
        hf_sell_flags[last_i] = 0
        lf_buy_flags[last_i] = 0
        lf_sell_flags[last_i] = 0
        tail_hf_buy_flags[last_i] = 0
        tail_hf_sell_flags[last_i] = 0
        tail_lf_buy_flags[last_i] = 0
        tail_lf_sell_flags[last_i] = 0
        ai_gate_mask_col[last_i] = 0
        p_up_5d[last_i] = None
        p_tp_5d[last_i] = None
        p_sniper_buy[last_i] = None

    max_cap_cfg = float(cfg["single_stock_max_weight"])
    is_div_stock = ("dividend" in (arch_name or "")) or (target_sym in ("600900.SS", "601872.SS"))
    regime_code_col, _, _ = _compute_stock_regime_col(closes, is_div_stock)
    rot_series_box: dict[str, list[int]] = {}
    sector_rotation = compute_sector_rotation(
        slug,
        rows_by_sym,
        cutoff_iso=dates[last_i],
        target_rows=closed_rows,
        align_dates=dates,
        series_out=rot_series_box,
    )
    rot_entry_block_col = rot_series_box.get("rot_entry_block", [0] * n)
    rot_hold_weak_col = rot_series_box.get("rot_hold_weak", [0] * n)
    hf_trim_flags: list[int] = [0] * n
    hf_pos_frac_col: list[float] = [0.0] * n
    tail_trim_flags: list[int] = [0] * n
    tail_pos_frac_col: list[float] = [0.0] * n

    hf_exit_flags, hf_exit_reasons, dyn_weight_col, port_weight_col = _compute_adaptive_exit_series(
        target_sym=target_sym,
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
        tr_raw_arr=tr_raw_arr,
        buy_flags=hf_buy_flags,
        sell_flags=hf_sell_flags,
        vol20_ann_col=vol20_ann_col,
        crash_risk_z_col=crash_risk_z_col,
        max_cap=max_cap_cfg,
        risk_vol_target=risk_vol_target,
        crash_damp_z=crash_damp_z,
        start_idx=warmup,
        at_open=True,
        sniper_buy_flags=lf_buy_flags,
        is_dividend_stock=is_div_stock,
        rot_entry_block_col=rot_entry_block_col,
        rot_hold_weak_col=rot_hold_weak_col,
        trim_flags_out=hf_trim_flags,
        pos_frac_out=hf_pos_frac_col,
    )
    tail_exit_flags, tail_exit_reasons, tail_dyn_weight_col, tail_port_weight_col = _compute_adaptive_exit_series(
        target_sym=target_sym,
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
        tr_raw_arr=tr_raw_arr,
        buy_flags=tail_hf_buy_flags,
        sell_flags=tail_hf_sell_flags,
        vol20_ann_col=vol20_ann_col,
        crash_risk_z_col=crash_risk_z_col,
        max_cap=max_cap_cfg,
        risk_vol_target=risk_vol_target,
        crash_damp_z=crash_damp_z,
        start_idx=warmup,
        at_open=False,
        sniper_buy_flags=tail_lf_buy_flags,
        is_dividend_stock=is_div_stock,
        rot_entry_block_col=rot_entry_block_col,
        rot_hold_weak_col=rot_hold_weak_col,
        trim_flags_out=tail_trim_flags,
        pos_frac_out=tail_pos_frac_col,
    )

    degraded_factors = [factor_keys[j] for j in range(5) if not math.isfinite(z_cols[j][last_i])]

    holdout_from = cfg["holdout_from"]

    def _window_summary(low_iso: str, flags_arr: list[int], *, sell: bool = False) -> dict[str, Any]:
        usable = [
            i
            for i in range(warmup, n)
            if dates[i] >= low_iso and outcome_col[i] is not None and base_close[i] is not None and close5_col[i] is not None
        ]
        chosen = [i for i in usable if flags_arr[i] == 1]

        def _is_hit5(idx: int) -> int:
            if sell:
                return 1 if float(close5_col[idx]) < float(base_close[idx]) else 0
            return int(outcome_col[idx])

        def _is_hit3(idx: int) -> int:
            if sell:
                return 1 if (close3_col[idx] is not None and float(close3_col[idx]) < float(base_close[idx])) else 0
            return int(hit3_col[idx] == 1)

        def _split(sample: list[int]) -> dict[str, Any]:
            if not sample:
                return {"hit3": None, "hit45": None, "miss": None, "hit35": None, "hits": 0, "misses": 0}
            m_s = len(sample)
            fast_cnt = sum(1 for i in sample if _is_hit5(i) == 1 and _is_hit3(i) == 1)
            late_cnt = sum(1 for i in sample if _is_hit5(i) == 1 and _is_hit3(i) == 0)
            miss_cnt = m_s - fast_cnt - late_cnt
            any35_cnt = sum(1 for i in sample if _is_hit5(i) == 1 or _is_hit3(i) == 1)
            return {
                "hit3": round(fast_cnt / m_s, 4),
                "hit45": round(late_cnt / m_s, 4),
                "miss": round(miss_cnt / m_s, 4),
                "hit35": round(any35_cnt / m_s, 4),
                "fast_count": fast_cnt,
                "late_count": late_cnt,
                "hits": fast_cnt + late_cnt,
                "misses": miss_cnt,
            }

        base_r = round(_mean([float(_is_hit5(i)) for i in usable]), 4) if usable else None
        hit_r = round(_mean([float(_is_hit5(i)) for i in chosen]), 4) if chosen else None
        cs = _split(chosen)
        us = _split(usable)
        rets = [
            ((float(base_close[i]) / float(close5_col[i]) - 1.0) if sell else (float(close5_col[i]) / float(base_close[i]) - 1.0)) * 100.0
            for i in chosen
        ]
        return {
            "sessions": len(usable),
            "signals": len(chosen),
            "hits": cs["hits"],
            "misses": cs["misses"],
            "fast_count": cs.get("fast_count", 0),
            "late_count": cs.get("late_count", 0),
            "hit": hit_r,
            "miss": cs["miss"],
            "hit3": cs["hit3"],
            "hit45": cs["hit45"],
            "hit35": cs["hit35"],
            "base_rate": base_r,
            "base3": us["hit3"],
            "base45": us["hit45"],
            "base35": us["hit35"],
            "lift": round(hit_r - base_r, 4) if (hit_r is not None and base_r is not None) else None,
            "mean_ret_5d_pct": round(_mean(rets), 2) if rets else None,
            "median_ret_5d_pct": round(_median(rets), 2) if rets else None,
        }

    bench_row_map = {r["date"]: r for r in (rows_by_sym.get(cfg["bench_symbol"]) or [])}
    bench_usable: list[tuple[int, int]] = []
    for i in range(warmup, n - HORIZON + 1):
        b_t = bench_row_map.get(dates[i])
        b_t4 = bench_row_map.get(dates[i + HORIZON - 1])
        if b_t and b_t4 and b_t["open"] > 0 and b_t4["close"] > 0:
            bench_usable.append((i, 1 if b_t4["close"] > b_t["open"] else 0))

    def _bench_ref_stats(flags_arr: list[int]) -> dict[str, Any]:
        all_u = bench_usable
        held_u = [(i, h) for i, h in bench_usable if dates[i] >= holdout_from]
        all_c = [(i, h) for i, h in all_u if flags_arr[i] == 1]
        held_c = [(i, h) for i, h in held_u if flags_arr[i] == 1]
        b_all = round(_mean([float(h) for _, h in all_u]), 4) if all_u else None
        h_all = round(_mean([float(h) for _, h in all_c]), 4) if all_c else None
        b_hld = round(_mean([float(h) for _, h in held_u]), 4) if held_u else None
        h_hld = round(_mean([float(h) for _, h in held_c]), 4) if held_c else None
        return {
            "instrument": cfg["bench_symbol"],
            "name": cfg["bench_name"],
            "signals": len(all_c),
            "hit": h_all,
            "base_rate": b_all,
            "lift": round(h_all - b_all, 4) if (h_all is not None and b_all is not None) else None,
            "holdout_signals": len(held_c),
            "holdout_hit": h_hld,
            "holdout_base_rate": b_hld,
            "holdout_lift": round(h_hld - b_hld, 4) if (h_hld is not None and b_hld is not None) else None,
        }

    scored_pairs = [
        (prior_score[i], int(outcome_col[i]))
        for i in range(warmup, n)
        if math.isfinite(prior_score[i]) and outcome_col[i] is not None
    ]
    bands: list[dict[str, Any]] = []
    if len(scored_pairs) >= 20:
        ordered = sorted(scored_pairs, key=lambda kv: (kv[0], kv[1]))
        b_cnt = 5 if len(ordered) < 100 else 10
        sz_b = len(ordered) // b_cnt
        for b_idx in range(b_cnt):
            chunk = ordered[b_idx * sz_b : (b_idx + 1) * sz_b] if b_idx < b_cnt - 1 else ordered[(b_cnt - 1) * sz_b :]
            bands.append(
                {
                    "band": b_idx + 1,
                    "n": len(chunk),
                    "hit": round(_mean([float(h) for _, h in chunk]), 4),
                }
            )

    hf_all = _window_summary("1900-01-01", hf_buy_flags, sell=False)
    hf_hold = _window_summary(holdout_from, hf_buy_flags, sell=False)
    hf_sell_all = _window_summary("1900-01-01", hf_sell_flags, sell=True)
    hf_sell_hold = _window_summary(holdout_from, hf_sell_flags, sell=True)
    lf_hold = _window_summary(holdout_from, lf_buy_flags, sell=False)
    rule_all = _window_summary("1900-01-01", rule_buy_flags, sell=False)
    rule_hold = _window_summary(holdout_from, rule_buy_flags, sell=False)
    rule_sell_all = _window_summary("1900-01-01", rule_sell_flags, sell=True)
    rule_sell_hold = _window_summary(holdout_from, rule_sell_flags, sell=True)

    def _tally_range_pairs(
        pairs: list[tuple[int, bool]],
        base13: float | None = None,
        base35: float | None = None,
        base15: float | None = None,
    ) -> dict[str, Any]:
        m_p = len(pairs)
        if m_p == 0:
            return {
                "signals": 0,
                "hits_1_3": 0,
                "hits_3_5": 0,
                "hits_1_5": 0,
                "late_4_5": 0,
                "misses": 0,
                "rate_1_3": None,
                "rate_3_5": None,
                "rate_1_5": None,
                "miss_rate": None,
                "base_rate_1_3": base13,
                "base_rate_3_5": base35,
                "base_rate_1_5": base15,
                "lift_1_3": None,
                "lift_3_5": None,
                "lift_1_5": None,
                "n_eff": 0.0,
                "t_stat_1_5": None,
                "p_value_1_5": None,
                "significant_1_5": False,
                "mean_ret_5d_pct": None,
                "mean_max_5d_pct": None,
            }
        c13 = sum(1 for idx, is_s in pairs if (sell_hit_1_3_col[idx] if is_s else hit_1_3_col[idx]) == 1)
        c35 = sum(1 for idx, is_s in pairs if (sell_hit_3_5_col[idx] if is_s else hit_3_5_col[idx]) == 1)
        c15 = sum(1 for idx, is_s in pairs if (sell_hit_1_5_col[idx] if is_s else hit_1_5_col[idx]) == 1)
        miss_c = m_p - c15
        r13 = c13 / m_p
        r35 = c35 / m_p
        r15 = c15 / m_p
        l13 = round(r13 - base13, 4) if base13 is not None else None
        l35 = round(r35 - base35, 4) if base35 is not None else None
        l15 = round(r15 - base15, 4) if base15 is not None else None
        n_eff = max(1.0, m_p / float(HORIZON))
        t15: float | None = None
        p15: float | None = None
        sig15 = False
        if base15 is not None:
            se = math.sqrt(max(base15 * (1.0 - base15), 1e-4) / n_eff)
            t_raw = (r15 - base15) / se if se > 1e-9 else 0.0
            t15 = round(t_raw, 2)
            p15 = round(1.0 - _norm_cdf_approx(t_raw), 4)
            sig15 = bool(n_eff >= 6.0 and t_raw >= 1.28)
        rets5: list[float] = []
        max5s: list[float] = []
        for idx, is_s in pairs:
            b0 = opens[idx]
            if b0 > 0 and idx + HORIZON - 1 < n:
                c5 = closes[idx + HORIZON - 1]
                win_c = closes[idx : idx + HORIZON]
                if is_s:
                    rets5.append((b0 / c5 - 1.0) * 100.0 if c5 > 0 else 0.0)
                    max5s.append((b0 / min(win_c) - 1.0) * 100.0 if min(win_c) > 0 else 0.0)
                else:
                    rets5.append((c5 / b0 - 1.0) * 100.0)
                    max5s.append((max(win_c) / b0 - 1.0) * 100.0)
        return {
            "signals": m_p,
            "hits_1_3": c13,
            "hits_3_5": c35,
            "hits_1_5": c15,
            "late_4_5": c15 - c13,
            "misses": miss_c,
            "rate_1_3": round(r13, 4),
            "rate_3_5": round(r35, 4),
            "rate_1_5": round(r15, 4),
            "miss_rate": round(miss_c / m_p, 4),
            "base_rate_1_3": base13,
            "base_rate_3_5": base35,
            "base_rate_1_5": base15,
            "lift_1_3": l13,
            "lift_3_5": l35,
            "lift_1_5": l15,
            "n_eff": round(n_eff, 1),
            "t_stat_1_5": t15,
            "p_value_1_5": p15,
            "significant_1_5": sig15,
            "mean_ret_5d_pct": round(_mean(rets5), 2) if rets5 else None,
            "mean_max_5d_pct": round(_mean(max5s), 2) if max5s else None,
        }

    def _range_mode_summary(low_iso: str, buy_arr: list[int], sell_arr: list[int]) -> dict[str, Any]:
        usable_r = [i for i in range(warmup, n) if dates[i] >= low_iso and hit_1_5_col[i] is not None]
        b_pairs = [(i, False) for i in usable_r if buy_arr[i] == 1]
        s_pairs = [(i, True) for i in usable_r if sell_arr[i] == 1]
        m_u = len(usable_r)
        bb13 = round(sum(1 for i in usable_r if hit_1_3_col[i] == 1) / m_u, 4) if m_u else None
        bb35 = round(sum(1 for i in usable_r if hit__3_5 == 1) / m_u, 4) if False else (round(sum(1 for i in usable_r if hit_3_5_col[i] == 1) / m_u, 4) if m_u else None)
        bb15 = round(sum(1 for i in usable_r if hit_1_5_col[i] == 1) / m_u, 4) if m_u else None
        sb13 = round(sum(1 for i in usable_r if sell_hit_1_3_col[i] == 1) / m_u, 4) if m_u else None
        sb35 = round(sum(1 for i in usable_r if sell_hit_3_5_col[i] == 1) / m_u, 4) if m_u else None
        sb15 = round(sum(1 for i in usable_r if sell_hit_1_5_col[i] == 1) / m_u, 4) if m_u else None
        tot_n = len(b_pairs) + len(s_pairs)
        if tot_n > 0 and bb15 is not None and sb15 is not None and bb13 is not None and sb13 is not None and bb35 is not None and sb35 is not None:
            wb = len(b_pairs) / tot_n
            ws = len(s_pairs) / tot_n
            tb13 = round(wb * bb13 + ws * sb13, 4)
            tb35 = round(wb * bb35 + ws * sb35, 4)
            tb15 = round(wb * bb15 + ws * sb15, 4)
        else:
            tb13, tb35, tb15 = bb13, bb35, bb15
        return {
            "sessions": m_u,
            "baseline_buy": {"rate_1_3": bb13, "rate_3_5": bb35, "rate_1_5": bb15},
            "baseline_sell": {"rate_1_3": sb13, "rate_3_5": sb35, "rate_1_5": sb15},
            "total": _tally_range_pairs(b_pairs + s_pairs, tb13, tb35, tb15),
            "buy": _tally_range_pairs(b_pairs, bb13, bb35, bb15),
            "sell": _tally_range_pairs(s_pairs, sb13, sb35, sb15),
        }

    range_summary = {
        "holdout_from": holdout_from,
        "holdout": {
            "high": _range_mode_summary(holdout_from, hf_buy_flags, hf_sell_flags),
            "low": _range_mode_summary(holdout_from, lf_buy_flags, lf_sell_flags),
            "rules": _range_mode_summary(holdout_from, rule_buy_flags, rule_sell_flags),
        },
        "all": {
            "high": _range_mode_summary("1900-01-01", hf_buy_flags, hf_sell_flags),
            "low": _range_mode_summary("1900-01-01", lf_buy_flags, lf_sell_flags),
            "rules": _range_mode_summary("1900-01-01", rule_buy_flags, rule_sell_flags),
        },
    }

    sector_analysis, peer_analysis = _compute_sector_and_peer_analysis(
        slug,
        cfg,
        rows_by_sym,
        closed_rows,
        dates=dates,
        warmup=warmup,
        holdout_from=holdout_from,
        hf_buy_flags=hf_buy_flags,
        hit_1_5_col=hit_1_5_col,
    )


    sig_last = sig20[last_i] if (math.isfinite(sig20[last_i]) and sig20[last_i] > 0) else 0.022
    ann_vol = sig_last * math.sqrt(252.0)
    tgt_vol = float(cfg["target_portfolio_vol"])
    max_cap = float(cfg["single_stock_max_weight"])
    vol_cap = min(max_cap, tgt_vol / max(ann_vol, 0.14))
    p5_live = float(p_up_5d[last_i]) if p_up_5d[last_i] is not None else 0.50
    q_kelly = 0.25 * max(0.0, p5_live - (1.0 - p5_live) / 1.15)
    atr_last = atr20_pct[last_i] if (math.isfinite(atr20_pct[last_i]) and atr20_pct[last_i] > 0) else sig_last * 1.25
    live_reg = regime_code_col[last_i]
    if live_reg == "dividend":
        stop_dist_last = min(0.140, max(0.065, 3.0 * atr_last))
        breakeven_trigger_pct = round(min(12.0, 2.5 * atr_last * 100.0), 1)
        chandelier_trail_pct = round(min(17.0, max(9.0, 3.4 * atr_last * 100.0)), 1)
        stag_days_last = 0
        regime_label = "红利慢牛期"
        regime_playbook = "慢牛波段持有（去15d横盘洗盘）"
    elif live_reg == "bear":
        stop_dist_last = min(0.110, max(0.055, 2.4 * atr_last))
        breakeven_trigger_pct = round(min(7.0, max(3.5, 1.5 * atr_last * 100.0)), 1)
        chandelier_trail_pct = round(min(12.0, max(6.0, 2.2 * atr_last * 100.0)), 1)
        stag_days_last = 10
        regime_label = "空头防守期"
        regime_playbook = "紧止损 · 反弹快锁止盈"
    elif live_reg == "bull":
        stop_dist_last = min(0.140, max(0.060, 2.8 * atr_last))
        breakeven_trigger_pct = round(min(11.0, 2.2 * atr_last * 100.0), 1)
        chandelier_trail_pct = round(min(17.0, max(8.5, 3.2 * atr_last * 100.0)), 1)
        stag_days_last = 15
        regime_label = "多头主升期"
        regime_playbook = "高频宽吊灯吃趋势"
    else:
        stop_dist_last = min(0.140, max(0.060, 2.8 * atr_last))
        breakeven_trigger_pct = round(min(11.0, 2.2 * atr_last * 100.0), 1)
        chandelier_trail_pct = round(min(17.0, max(8.5, 3.2 * atr_last * 100.0)), 1)
        stag_days_last = 15
        regime_label = "震荡轮动期"
        regime_playbook = "封顶快锁 · 防冲高回吐"
    stop_loss_pct = round(stop_dist_last * 100.0, 1)
    risk_budget_cap = min(max_cap, 0.016 / stop_dist_last)
    cz_last = float(crash_risk_z_col[last_i]) if crash_risk_z_col[last_i] is not None else None
    active_cap = 0.0 if blind_live else min(vol_cap, risk_budget_cap)
    if (not blind_live) and live_reg == "bear":
        active_cap *= 0.75
    if (not blind_live) and cz_last is not None and cz_last >= crash_damp_z:
        active_cap *= 0.65
    if degraded_factors and active_cap > 0:
        active_cap = min(active_cap, 0.08)
    live_buy_active = (
        (lf_buy_flags[last_i] == 1 or tail_lf_buy_flags[last_i] == 1)
        if live_reg == "bear"
        else (hf_buy_flags[last_i] == 1 or tail_hf_buy_flags[last_i] == 1)
    )
    rec_pos = active_cap if (not blind_live and live_buy_active) else 0.0

    _, next_lk = _lockup_active_at(ords[last_i], cfg["lockups"])

    factor_breakdown = []
    for j, spec in enumerate(UNIFIED_FACTOR_SPECS):
        zv = z_cols[j][last_i]
        ok = math.isfinite(zv)
        ew = eff_weights_last[j] if ok else 0.0
        factor_breakdown.append(
            {
                "key": spec["key"],
                "label": spec["label"],
                "weight": round(abs(ew), 3),
                "signed_weight": round(ew, 3),
                "prior_weight": spec["prior_weight"],
                "z": round(zv, 3) if ok else None,
                "contribution": round(zv * ew, 3) if ok else None,
                "active": ok,
                "desc": spec["desc"],
            }
        )

    day_details: dict[str, list[dict[str, Any]]] = {}
    for i in range(warmup, n):
        if hf_buy_flags[i] or hf_sell_flags[i] or lf_buy_flags[i] or lf_sell_flags[i] or rule_buy_flags[i] or rule_sell_flags[i] or i == last_i:
            items: list[dict[str, Any]] = []
            if p_up_5d[i] is not None:
                items.append(
                    {
                        "symbol": "AI·5D",
                        "label": "盘前 5d 看涨概率 (Platt 因果校准)",
                        "date": dates[i],
                        "close": round(float(p_up_5d[i]) * 100.0, 1),
                        "display": f"{float(p_up_5d[i]) * 100.0:.1f}%",
                        "metric": f"5d止盈 {float(p_tp_5d[i] or p_up_5d[i]) * 100.0:.1f}%",
                        "tone": "bull" if float(p_up_5d[i]) >= 0.54 else "bear" if float(p_up_5d[i]) <= 0.46 else "neutral",
                        "note": "仅使用 k <= T-5 已完结样本校准，零未来函数",
                    }
                )
            if math.isfinite(us_comp_aligned[i]):
                d5_bp = round(us_tnx_d5[i] * 100) if math.isfinite(us_tnx_d5[i]) else None
                items.append(
                    {
                        "symbol": "US·5F",
                        "label": f"隔夜美股跨资产复合 ({us_ref_dates[i] or '<T'})",
                        "date": us_ref_dates[i] or dates[i],
                        "close": round(us_comp_aligned[i], 3),
                        "display": f"{us_comp_aligned[i]:+.2f}",
                        "metric": f"10Y 5d {d5_bp:+d}bp" if d5_bp is not None else "已收盘 <T",
                        "tone": "bear" if tnx_veto_col[i] else ("bull" if us_comp_aligned[i] > 0.3 else "neutral"),
                        "note": "严格早于 T 日开盘的已收盘美股 5 因子风险偏好",
                    }
                )
            items.append(
                {
                    "symbol": "BROAD",
                    "label": "昨日港科洗盘脉冲 (T-1)" if is_hk else "昨日四大宽基护盘 Z20 (T-1)",
                    "date": dates[i - 1] if i > 0 else dates[i],
                    "close": round(huijin_z_col[i], 2),
                    "display": f"Z {huijin_z_col[i]:+.2f}",
                    "metric": "触发买点" if huijin_buy_col[i] else "常规区间",
                    "tone": "bull" if huijin_buy_col[i] else "neutral",
                    "note": "昨日已收盘宽基资金流与洗盘强度",
                }
            )
            if math.isfinite(z_f3[i]):
                items.append(
                    {
                        "symbol": "PEERS",
                        "label": f"同业领涨收敛 ({cfg['peer_labels'][:16]})",
                        "date": dates[i - 1] if i > 0 else dates[i],
                        "close": round(z_f3[i], 2),
                        "display": f"Z {z_f3[i]:+.2f}",
                        "metric": "同业先行领涨" if z_f3[i] >= 0.55 else ("个股短期抢跑" if z_f3[i] <= -0.55 else "同步震荡"),
                        "tone": "bull" if z_f3[i] >= 0.45 else ("bear" if z_f3[i] <= -0.65 else "neutral"),
                        "note": cfg["peer_labels"],
                    }
                )
            if math.isfinite(s5_p[i]) or math.isfinite(rsi_p[i]):
                s5_txt = f"S5 {s5_p[i]:+.2f}" if math.isfinite(s5_p[i]) else "—"
                rsi_txt = f"RSI {rsi_p[i]:.1f}" if math.isfinite(rsi_p[i]) else "—"
                vz_txt = f" · VolZ {vol_z20[i]:+.2f}" if math.isfinite(vol_z20[i]) else ""
                items.append(
                    {
                        "symbol": f"{cfg['code']}·T-1",
                        "label": "昨日个股势能与量能 (T-1)",
                        "date": dates[i - 1] if i > 0 else dates[i],
                        "close": round(s5_p[i], 2) if math.isfinite(s5_p[i]) else 0.0,
                        "display": s5_txt,
                        "metric": rsi_txt + vz_txt,
                        "tone": "bull" if oversold_exempt_col[i] >= 1 else ("bear" if (math.isfinite(s5_p[i]) and s5_p[i] >= 1.2) else "neutral"),
                        "note": "仅使用 T-1 已收盘 K 线，零当日收盘偷看",
                    }
                )
            if math.isfinite(gap_ret[i]):
                gp = gap_ret[i] * 100.0
                items.append(
                    {
                        "symbol": "OPEN·T",
                        "label": "T 日集合竞价开盘跳空 (Open[T])",
                        "date": dates[i],
                        "close": round(opens[i], 2),
                        "display": f"{opens[i]:.2f}",
                        "metric": f"{gp:+.2f}% (GapZ {gap_z[i]:+.2f})",
                        "tone": "bear" if gap_veto_col[i] else "neutral",
                        "note": "入场成交价与 3d/5d 胜负判定唯一基准价",
                    }
                )
            day_details[dates[i]] = items

    first_day = dates[0] if dates else None
    contexts = _stock_contexts(cfg, first_day)
    score_col = [round(us_comp_aligned[i] if math.isfinite(us_comp_aligned[i]) else composite[i], 4) if math.isfinite(composite[i]) else None for i in range(n)]

    stag_txt_last = "无横盘强退" if stag_days_last == 0 else f"{stag_days_last}d滞涨退"
    rw_summary = {
        "target_portfolio_vol_pct": round(tgt_vol * 100.0, 1),
        "single_stock_hard_cap_pct": round(max_cap * 100.0, 1),
        "vol_budget_cap_pct": round(vol_cap * 100.0, 1),
        "risk_budget_cap_pct": round(risk_budget_cap * 100.0, 1),
        "quarter_kelly_pct": round(q_kelly * 100.0, 1),
        "active_cap_if_triggered_pct": round(active_cap * 100.0, 1),
        "recommended_max_position_pct": round(rec_pos * 100.0, 1),
        "stop_loss_pct": stop_loss_pct,
        "breakeven_trigger_pct": breakeven_trigger_pct,
        "chandelier_trail_pct": chandelier_trail_pct,
        "stagnation_exit_days": stag_days_last,
        "regime_code": live_reg,
        "regime_label": regime_label,
        "regime_playbook": regime_playbook,
        "risk_budget_pct": 1.6,
        "sector_cap_pct": 45.0,
        "drift_tripped": False,
        "summary_cn": (
            f"【{regime_label}】风控仓位上限 ≤{round(active_cap * 100.0)}%（止损 -{stop_loss_pct:.1f}% · "
            f"吊灯止盈 -{chandelier_trail_pct:.1f}% · {stag_txt_last}"
            + (
                f" · 轮动 RS {sector_rotation['rs_rank']}/{sector_rotation['rs_total']} {sector_rotation['risk_status']}"
                if sector_rotation.get("rs_rank") is not None and sector_rotation.get("rs_total", 0) >= 2
                else ""
            )
            + "）"
        ),
    }

    hf_sig_now = "BUY" if hf_buy_flags[last_i] else ("SELL" if hf_sell_flags[last_i] else "HOLD")
    lf_sig_now = "BUY" if lf_buy_flags[last_i] else ("SELL" if lf_sell_flags[last_i] else "HOLD")
    tail_hf_sig_now = "BUY" if tail_hf_buy_flags[last_i] else ("SELL" if tail_hf_sell_flags[last_i] else "HOLD")
    tail_lf_sig_now = "BUY" if tail_lf_buy_flags[last_i] else ("SELL" if tail_lf_sell_flags[last_i] else "HOLD")

    return {
        "ok": True,
        "slug": slug,
        "market_type": cfg["market_type"],
        "instrument": target_sym,
        "symbol": target_sym,
        "code": cfg["code"],
        "exchange": cfg["exchange"],
        "short_name": cfg["short_name"],
        "name": cfg["name"],
        "full_name": cfg["full_name"],
        "currency": cfg["currency"],
        "timezone": cfg["timezone"],
        "ipo_date": cfg.get("ipo_date"),
        "ipo_offer_price": cfg.get("ipo_offer_price"),
        "question": {
            "horizon": HORIZON,
            "text": (
                f"Pre-open cross-asset + broad ETF flow + T-1 trend/pullback → is {cfg['name']} close "
                f"{HORIZON} sessions from open above today's open (Open[T] → d3 Close[T+2] / d5 Close[T+4])?"
            ),
            "factors": [
                f"Factor 1 — Overnight US 5-factor cross-asset risk appetite + {cfg['us_lead_label']} (< T closed)",
                f"Factor 2 — {'HK Tech 3033.HK washout & turnover Z20' if is_hk else 'National Team 4 broad-ETF share-of-turnover Z20 + SSEC washout'} (T-1 closed)",
                f"Factor 3 — Sector & peer 5-day lead-lag convergence ({cfg['peer_labels']}, T-1 closed)",
                "Factor 4 — Stock T-1 medium-term mean reversion + S5 & RSI oversold elasticity (T-1 closed)",
                "Factor 5 — Stock T-1 volume Z20, lower-wick/CLV absorption & Turn-of-Month liquidity window",
                "Guards — Veto BUY on US 10Y 5d ≥ +15bp, open gap GapZ > +1.25, T-1 high-stretch weak-vol, or IPO lockup window",
            ],
            "rule": (
                "100% pre-open (`< T` closed bars only) + day-T opening price `Open[T]` entry basis: "
                "settle 1–3d hit at `Close[T+2] > Open[T]` (green/red), 4–5d hit at `Close[T+4] > Open[T]` (amber/violet), "
                "and 5d miss/wrong guess at `Close[T+4] <= Open[T]` (grey)."
            ),
        },
        "fetched_at": fetched_at,
        "refresh": refresh_meta or {"fetched": False, "updated": {}, "errors": {}},
        "intraday_preview": intraday_preview,
        "first_session": first_day,
        "last_session": dates[-1] if dates else None,
        "time": dates,
        "open": [round(x, 2) for x in opens],
        "high": [round(x, 2) for x in highs],
        "low": [round(x, 2) for x in lows],
        "close": [round(x, 2) for x in closes],
        "volume": volumes,
        "is_closed": is_closed_col,
        "entry": entry_col,
        "entry_at": entry_at_col,
        "base_close": base_close,
        "close3": close3_col,
        "close5": close5_col,
        "hit3": hit3_col,
        "outcome": outcome_col,
        "hit_1_3": hit_1_3_col,
        "hit_3_5": hit_3_5_col,
        "hit_1_5": hit_1_5_col,
        "sell_hit_1_3": sell_hit_1_3_col,
        "sell_hit_3_5": sell_hit_3_5_col,
        "sell_hit_1_5": sell_hit_1_5_col,
        "target": target_col,
        "peak": peak_col,
        "peak_at": peak_at_col,
        "score": score_col,
        "threshold": threshold_col,
        "sell_threshold": sell_threshold_col,
        "flag": rule_buy_flags,
        "sell_flag": rule_sell_flags,
        "us_date": us_ref_dates,
        "components": {
            "composite": comp_trig_col,
            "cal_cpi": cal_cpi_col,
            "cal_nfp": cal_nfp_col,
            "huijin_etf_buy": huijin_buy_col,
            "ssec_vol_confirm": vol_confirm_col,
            "ssec_oversold_exempt": oversold_exempt_col,
            "tnx_surge_veto": tnx_veto_col,
            "stock_gap_veto": gap_veto_col,
            "short_vol_resonance": short_res_col,
            "sell_composite": sell_comp_col,
        },
        "contexts": contexts,
        "summary": {
            "all": hf_all,
            "holdout": hf_hold,
            "rule_all": rule_all,
            "rule_holdout": rule_hold,
            "holdout_from": holdout_from,
        },
        "summary_sell": {
            "all": hf_sell_all,
            "holdout": hf_sell_hold,
            "rule_all": rule_sell_all,
            "rule_holdout": rule_sell_hold,
            "holdout_from": holdout_from,
        },
        "range_summary": range_summary,
        "archetype_model": (
            {
                "version": arch_bundle.get("version") if arch_bundle else "fallback",
                "trained_on": arch_bundle.get("trained_on") if arch_bundle else None,
                "trained_at": arch_bundle.get("trained_at") if arch_bundle else None,
                "archetype": arch_name,
                "label": arch_obj["label"],
                "short_label": arch_obj["short_label"],
                "selected_family": arch_obj["selected_family"],
                "alpha_linear": arch_obj["alpha_linear"],
                "lcb_lambda": arch_obj["lcb_lambda"],
                "oos_summary": arch_obj.get("oos_summary"),
                "top_factors": arch_obj.get("top_factors"),
            }
            if arch_obj is not None
            else None
        ),
        "sector_analysis": sector_analysis,
        "peer_analysis": peer_analysis,
        "sector_rotation": sector_rotation,
        "bands": bands,
        "reference": _bench_ref_stats(hf_buy_flags),
        "reference_rule": _bench_ref_stats(rule_buy_flags),
        "champion": {
            "model_version": (arch_bundle.get("version") if arch_bundle else "stock-preopen-v6.2"),
            "architecture": (
                f"GPU Pooled Sector Archetype [{arch_obj['short_label']} · {arch_obj['selected_family']}] (Strictly <T Pre-Open, Zero Open[T] Peeking)"
                if arch_obj is not None
                else "Unified Pre-Open (<T) Cross-Asset + Broad-ETF + T-1 Pullback/Microstructure Stationary Ensemble"
            ),
            "p_up_5d": p_up_5d,
            "p_tp_5d": p_tp_5d,
            "p_sniper_buy": p_sniper_buy,
            "buy_flag": hf_buy_flags,
            "sell_flag": hf_sell_flags,
            "exit_flag": hf_exit_flags,
            "exit_reason": hf_exit_reasons,
            "trim_flag": hf_trim_flags,
            "pos_frac": hf_pos_frac_col,
            "tail_trim_flag": tail_trim_flags,
            "tail_pos_frac": tail_pos_frac_col,
            "rot_entry_block": rot_entry_block_col,
            "rot_hold_weak": rot_hold_weak_col,
            "portfolio_weight": port_weight_col,
            "sniper_buy_flag": lf_buy_flags,
            "sniper_sell_flag": lf_sell_flags,
            "ai_gate_mask": ai_gate_mask_col,
            "tail_model_version": (tail_bundle.get("model_version") if (tail_bundle and not is_hk) else None),
            "tail_buy_flag": tail_hf_buy_flags,
            "tail_sell_flag": tail_hf_sell_flags,
            "tail_exit_flag": tail_exit_flags,
            "tail_exit_reason": tail_exit_reasons,
            "tail_portfolio_weight": tail_port_weight_col,
            "tail_sniper_buy_flag": tail_lf_buy_flags,
            "tail_sniper_sell_flag": tail_lf_sell_flags,
            "tail_micro_z": tail_micro_z_col,
            "tail_limit_up_skip": tail_lim_up_col,
            "tail_dyn_weight": tail_dyn_weight_col,
            "regime_code": regime_code_col,
            "exit_policy": dict(ADAPTIVE_EXIT_POLICY),
            "tail_latest": {
                "signal": tail_hf_sig_now,
                "sniper_signal": tail_lf_sig_now,
                "exit_flag": tail_exit_flags[last_i],
                "exit_reason": tail_exit_reasons[last_i],
                "tail_micro_z": tail_micro_z_col[last_i],
                "limit_up_skip": tail_lim_up_col[last_i],
                "dyn_weight": tail_dyn_weight_col[last_i],
                "portfolio_weight": tail_port_weight_col[last_i],
                "model_version": (tail_bundle.get("model_version") if (tail_bundle and not is_hk) else None),
            },
            "crash_risk_z": crash_risk_z_col,
            "crash_veto_flag": crash_veto_col,
            "vol20_ann": vol20_ann_col,
            "dyn_weight": dyn_weight_col,
            "oos_metrics": {
                "holdout_from": holdout_from,
                "hf_buy_signals": hf_hold["signals"],
                "hf_buy_hits": hf_hold["hits"],
                "hf_buy_misses": hf_hold["misses"],
                "hf_buy_hit5": hf_hold["hit"],
                "hf_buy_miss5": hf_hold["miss"],
                "hf_buy_hit35": hf_hold["hit35"],
                "lf_buy_signals": lf_hold["signals"],
                "lf_buy_hit5": lf_hold["hit"],
                "sniper_buy_tp_hit": lf_hold["hit35"],
            },
            "latest": {
                "date": dates[last_i],
                "blind": blind_live,
                "blind_reasons": blind_reasons,
                "signal": hf_sig_now,
                "high_freq_signal": hf_sig_now,
                "low_freq_signal": lf_sig_now,
                "p_up_5d": p_up_5d[last_i],
                "p_tp_5d": p_tp_5d[last_i],
                "p_sniper_buy": p_sniper_buy[last_i],
                "risk_wall": rw_summary,
            },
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
            "tnx_surge_veto": bool(tnx_veto_col[last_i]),
            "open_gap_or_stretch_veto": bool(gap_veto_col[last_i]),
            "low_vol_breakout_veto": bool(low_vol_bo_pre_col[last_i]),
            "low_vol_breakout_tail_veto": bool(low_vol_bo_bar[last_i]),
            "lockup_veto": bool(lockup_flags[last_i]),
            "next_lockup": next_lk,
        },
        "risk_wall": rw_summary,
        "factors": factor_breakdown,
        "day_details": day_details,
        "latest": {
            "date": dates[last_i],
            "open": round(opens[last_i], 2),
            "high": round(highs[last_i], 2),
            "low": round(lows[last_i], 2),
            "close": round(closes[last_i], 2),
            "volume": volumes[last_i],
            "us_date": us_ref_dates[last_i],
            "score": score_col[last_i],
            "composite": score_col[last_i],
            "threshold": threshold_col[last_i],
            "sell_threshold": sell_threshold_col[last_i],
            "prob_up_5d": p_up_5d[last_i],
            "p_tp_5d": p_tp_5d[last_i],
            "flag": rule_buy_flags[last_i],
            "sell_flag": rule_sell_flags[last_i],
            "buy_flag": hf_buy_flags[last_i],
            "hf_sell_flag": hf_sell_flags[last_i],
            "lf_buy_flag": lf_buy_flags[last_i],
            "lf_sell_flag": lf_sell_flags[last_i],
            "ann_vol_pct": round(ann_vol * 100.0, 1),
            "rsi14": round(rsi_p[last_i], 1) if math.isfinite(rsi_p[last_i]) else None,
            "vol_z20": round(vol_z20[last_i], 2) if math.isfinite(vol_z20[last_i]) else None,
            "is_closed": bool(is_closed_col[last_i]),
        },
    }


def _load_calendar_strings(root: Path) -> dict[str, list[str]]:
    ev_path = root / "data" / "events.json"
    if not ev_path.is_file():
        return {"cpi": [], "nfp": [], "fomc": []}
    try:
        raw = json.loads(ev_path.read_text(encoding="utf-8"))
        cal = raw.get("calendar") or {}
        return {
            "cpi": [str(x)[:10] for x in (cal.get("cpi") or [])],
            "nfp": [str(x)[:10] for x in (cal.get("nfp") or [])],
            "fomc": [str(x)[:10] for x in (cal.get("fomc") or [])],
        }
    except Exception:
        return {"cpi": [], "nfp": [], "fomc": []}


def save_stock_signals(root: Path, slug: str, doc: dict[str, Any]) -> int:
    """将个股盘前 5 日涨跌信号与结算结果直接持久化写入 SQLite `data/forecast.db` 的 `signals` 表。"""
    from forecast_log.artifacts_db import save_cross_market

    n = len(doc.get("time") or [])
    champ = doc.get("champion") or {}
    hf_buy = champ.get("buy_flag") or doc.get("flag") or [0] * n
    hf_sell = champ.get("sell_flag") or doc.get("sell_flag") or [0] * n
    rule_buy = doc.get("flag") or [0] * n
    db_doc = {
        **doc,
        "flag": hf_buy,
        "flag_price_only": rule_buy,
        "sell_flag": hf_sell,
        "news_veto": [0] * n,
    }
    return save_cross_market(root, slug, db_doc)


_SYMBOL_ROWS_CACHE: dict[tuple[str, str], tuple[tuple[Any, ...], list[dict[str, Any]], dict[str, Any] | None, str]] = {}
_SYMBOL_ROWS_LOCK = threading.Lock()
_STOCK_DOC_CACHE: dict[tuple[str, str], tuple[tuple[Any, ...], dict[str, Any], bool]] = {}
_STOCK_SLUG_LOCKS: dict[str, threading.Lock] = {}
_STOCK_SLUG_LOCKS_GUARD = threading.Lock()


def _slug_lock(slug: str) -> threading.Lock:
    with _STOCK_SLUG_LOCKS_GUARD:
        lk = _STOCK_SLUG_LOCKS.get(slug)
        if lk is None:
            lk = threading.Lock()
            _STOCK_SLUG_LOCKS[slug] = lk
        return lk


def _load_stock_rows_batch(
    root: Path,
    syms: tuple[str, ...],
    target_sym: str,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any] | None, str | None, tuple[Any, ...]]:
    """Load closed rows for all required symbols in a single batched SQLite query with per-symbol freshness cache."""
    from forecast_log.db import connect, db_path

    dbp = db_path(root)
    if not dbp.is_file() or not syms:
        return {s: [] for s in syms}, None, None, ()

    db_key = str(dbp.resolve())
    conn = connect(dbp)
    try:
        placeholders = ",".join("?" for _ in syms)
        meta_rows = conn.execute(
            f"""
            SELECT symbol, COUNT(*) AS cnt, MAX(date) AS max_d, MAX(fetched_at) AS max_f,
                   SUM(CASE WHEN is_closed = 0 THEN 1 ELSE 0 END) AS open_cnt,
                   ROUND(SUM(close), 4) AS sum_c
            FROM bars
            WHERE symbol IN ({placeholders})
            GROUP BY symbol
            """,
            syms,
        ).fetchall()
        sigs: dict[str, tuple[Any, ...]] = {
            str(r[0]): (
                int(r[1]),
                str(r[2] or ""),
                str(r[3] or "") if str(r[0]) == target_sym else "",
                int(r[4] or 0),
                float(r[5] or 0.0),
            )
            for r in meta_rows
        }
        bundle_sig = tuple((s, sigs.get(s)) for s in syms)

        rows_by_sym: dict[str, list[dict[str, Any]]] = {}
        to_load: list[str] = []
        target_intraday: dict[str, Any] | None = None
        target_fetched_at: str | None = None

        with _SYMBOL_ROWS_LOCK:
            for s in syms:
                sig = sigs.get(s)
                if sig is None:
                    rows_by_sym[s] = []
                    continue
                hit = _SYMBOL_ROWS_CACHE.get((db_key, s))
                if hit is not None and hit[0] == sig:
                    rows_by_sym[s] = hit[1]
                    if s == target_sym:
                        target_intraday = hit[2]
                        target_fetched_at = hit[3] or None
                else:
                    to_load.append(s)

        if to_load:
            p2 = ",".join("?" for _ in to_load)
            cur = conn.execute(
                f"""
                SELECT symbol, date, open, high, low, close, volume, is_closed, fetched_at
                FROM bars
                WHERE symbol IN ({p2})
                ORDER BY symbol ASC, date ASC
                """,
                to_load,
            )
            grouped_closed: dict[str, list[dict[str, Any]]] = {s: [] for s in to_load}
            last_raw: dict[str, tuple[Any, ...]] = {}
            last_fetched: dict[str, str] = {}
            fromiso = date.fromisoformat
            isfinite = math.isfinite

            for sym, d_str, o_v, h_v, l_v, c_v, vol_v, is_cl, f_at in cur:
                if f_at:
                    last_fetched[sym] = str(f_at)
                last_raw[sym] = (d_str, o_v, h_v, l_v, c_v, vol_v, is_cl)
                closed_flag = True if is_cl is None else bool(is_cl)
                if closed_flag and c_v is not None:
                    cf = float(c_v)
                    if isfinite(cf) and cf > 0.0:
                        of = float(o_v) if (o_v is not None and isfinite(float(o_v)) and float(o_v) > 0.0) else cf
                        hf = float(h_v) if (h_v is not None and isfinite(float(h_v)) and float(h_v) > 0.0) else cf
                        lf = float(l_v) if (l_v is not None and isfinite(float(l_v)) and float(l_v) > 0.0) else cf
                        vf = float(vol_v) if (vol_v is not None and isfinite(float(vol_v)) and float(vol_v) >= 0.0) else 0.0
                        grouped_closed[sym].append(
                            {
                                "date": d_str,
                                "ord": fromiso(d_str).toordinal(),
                                "open": of,
                                "high": hf,
                                "low": lf,
                                "close": cf,
                                "volume": vf,
                            }
                        )

            with _SYMBOL_ROWS_LOCK:
                if len(_SYMBOL_ROWS_CACHE) > 256:
                    _SYMBOL_ROWS_CACHE.clear()
                for s in to_load:
                    cl_rows = grouped_closed[s]
                    f_str = last_fetched.get(s, "")
                    intra: dict[str, Any] | None = None
                    tail = last_raw.get(s)
                    if tail is not None:
                        td, to_v, th_v, tl_v, tc_v, tvol_v, t_cl = tail
                        if t_cl is not None and not bool(t_cl):
                            last_closed_iso = cl_rows[-1]["date"] if cl_rows else None
                            if last_closed_iso is None or td > last_closed_iso:
                                tcf = float(tc_v)
                                intra = {
                                    "date": td,
                                    "ord": fromiso(td).toordinal(),
                                    "open": round(float(to_v), 2) if (to_v is not None and float(to_v) > 0) else round(tcf, 2),
                                    "high": round(float(th_v), 2) if (th_v is not None and float(th_v) > 0) else round(tcf, 2),
                                    "low": round(float(tl_v), 2) if (tl_v is not None and float(tl_v) > 0) else round(tcf, 2),
                                    "close": round(tcf, 2),
                                    "volume": int(tvol_v) if tvol_v is not None else None,
                                    "fetched_at": f_str,
                                }
                    _SYMBOL_ROWS_CACHE[(db_key, s)] = (sigs[s], cl_rows, intra, f_str)
                    rows_by_sym[s] = cl_rows
                    if s == target_sym:
                        target_intraday = intra
                        target_fetched_at = f_str or None

        return rows_by_sym, target_intraday, target_fetched_at, bundle_sig
    finally:
        conn.close()


def compute_stock_forecast(
    root: Path,
    slug_or_code: str,
    *,
    auto_fetch: bool = True,
    force_refresh: bool = False,
    check_stale: bool = False,
    reference_date: date | None = None,
    persist_signals: bool = True,
    on_event: Any = None,
) -> dict[str, Any]:
    slug = resolve_any_stock_slug(slug_or_code)
    if slug is None or slug not in STOCK_REGISTRY:
        raise ValueError(f"Unsupported stock slug or code: {slug_or_code}")

    from forecast_log.db import db_path

    db_key = str(db_path(root).resolve())
    syms = required_symbols_for_stock(slug)
    target_sym = STOCK_REGISTRY[slug]["symbol"]

    with _slug_lock(slug):
        refresh_meta: dict[str, Any] = {"fetched": False, "updated": {}, "errors": {}, "skipped_closed": []}
        if auto_fetch or force_refresh or check_stale:
            refresh_meta = ensure_stock_bars(
                root,
                slug,
                force_refresh=force_refresh,
                check_stale=check_stale,
                on_event=on_event,
            )

        if on_event is not None:
            on_event({"type": "stage", "stage": "compute", "status": "active"})
        t_comp = time.perf_counter()
        rows_by_sym, intraday, fetched_at, bundle_sig = _load_stock_rows_batch(root, syms, target_sym)

        can_cache = reference_date is None and not refresh_meta.get("fetched")
        cache_key = (db_key, slug)
        if can_cache:
            hit = _STOCK_DOC_CACHE.get(cache_key)
            if hit is not None and hit[0] == bundle_sig:
                cached_doc, was_persisted = hit[1], hit[2]
                if persist_signals and not was_persisted:
                    saved_rows = save_stock_signals(root, slug, cached_doc)
                    cached_doc = {
                        **cached_doc,
                        "storage": {**cached_doc["storage"], "signals_upserted": saved_rows},
                    }
                    _STOCK_DOC_CACHE[cache_key] = (bundle_sig, cached_doc, True)
                if on_event is not None:
                    on_event(
                        {
                            "type": "stage",
                            "stage": "compute",
                            "status": "done",
                            "cached": True,
                            "dur_ms": round((time.perf_counter() - t_comp) * 1000.0, 1),
                        }
                    )
                return {**cached_doc, "refresh_meta": refresh_meta}

        doc = compute_stock_signals_from_rows(
            slug,
            rows_by_sym,
            calendar=_load_calendar_strings(root),
            intraday_preview=intraday,
            fetched_at=fetched_at,
            reference_date_iso=reference_date.isoformat() if reference_date else None,
            refresh_meta=refresh_meta,
        )
        saved_rows = 0
        if persist_signals and reference_date is None:
            saved_rows = save_stock_signals(root, slug, doc)
        doc["storage"] = {
            "database": "data/forecast.db",
            "tables": ["bars", "signals"],
            "market": slug,
            "symbol": target_sym,
            "signals_upserted": saved_rows,
        }
        if reference_date is None:
            if len(_STOCK_DOC_CACHE) > 64:
                _STOCK_DOC_CACHE.clear()
            _STOCK_DOC_CACHE[cache_key] = (bundle_sig, doc, bool(persist_signals))
        if on_event is not None:
            on_event(
                {
                    "type": "stage",
                    "stage": "compute",
                    "status": "done",
                    "cached": False,
                    "dur_ms": round((time.perf_counter() - t_comp) * 1000.0, 1),
                }
            )
        return {**doc}


def compute_stock_forecast_json_bytes(
    root: Path,
    slug_or_code: str,
    *,
    auto_fetch: bool = True,
    force_refresh: bool = False,
    check_stale: bool = False,
) -> bytes:
    """Return pre-encoded UTF-8 JSON bytes for a stock forecast, reusing the unified cache."""
    from forecast_log.cache import encode_json_bytes, get_or_encode_json_bytes

    slug = resolve_any_stock_slug(slug_or_code)
    if slug is None or slug not in STOCK_REGISTRY:
        raise ValueError(f"Unsupported stock slug or code: {slug_or_code}")

    if force_refresh or check_stale:
        doc = compute_stock_forecast(
            root,
            slug,
            auto_fetch=auto_fetch,
            force_refresh=force_refresh,
            check_stale=check_stale,
        )
        return encode_json_bytes(doc)

    # Fast path: reuse cached JSON bytes when no bar values changed for this stock's symbol bundle.
    from forecast_log.db import db_path

    dbp = db_path(root)
    syms = required_symbols_for_stock(slug)
    target_sym = STOCK_REGISTRY[slug]["symbol"]
    if dbp.is_file():
        _, _, _, bundle_sig = _load_stock_rows_batch(root, syms, target_sym)
        if bundle_sig and all(s_sig is not None for _, s_sig in bundle_sig):
            cache_key = f"stock_json|{dbp.resolve()}|{slug}"
            raw = get_or_encode_json_bytes(
                cache_key,
                bundle_sig,
                lambda: compute_stock_forecast(root, slug, auto_fetch=auto_fetch, force_refresh=False),
            )
            if raw is not None:
                return raw

    doc = compute_stock_forecast(root, slug, auto_fetch=auto_fetch, force_refresh=False)
    return encode_json_bytes(doc)
