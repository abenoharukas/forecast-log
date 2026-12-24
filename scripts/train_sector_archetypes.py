#!/usr/bin/env python3
"""Train & Purged-CV Audit Sector Archetype Models for 17 Single-Stock Desks.

Implements TODO.md Phase 1.2 + Phase 1.4 + Phase 2 + Phase 3.1:
  - Strictly pre-open (`<= T-1` local closed bars & `< T` US closed bars) 32-D stationary
    feature tensor with ZERO `Open[T]` peeking (`gap_z` excluded from scoring).
  - Entry benchmark: `Open[T]`.
  - Unified super-short range targets:
      * `hit_1_3`:      max(Close[T..T+2]) > Open[T]
      * `hit_1_5`:      max(Close[T..T+4]) > Open[T]
      * `sell_hit_1_3`: min(Close[T..T+2]) < Open[T]
      * `sell_hit_1_5`: min(Close[T..T+4]) < Open[T]
  - Pooled Panel Training across 4 Economic Sector Archetypes (target stocks + same-sector
    peers already stored in `data/forecast.db`, zero extra DB tables):
      A. `tech_high_beta`              (13 targets + 15 same-sector A-share peers)
      B. `dividend_bond_proxy`         (`changjiang` + 2 hydropower peers)
      C. `cyclical_shipping_materials` (`zhaoshang`, `jushi` + 5 shipping/fiberglass peers)
      D. `cash_defensive_medical`      (`jiuan` + 2 medical device peers)
  - Purged & Embargoed Expanding Walk-Forward CV (5-trading-day embargo `target_date < val_start`,
    yearly folds 2022..2026) with effective-sample t-stat / p-value (`N_eff = N / 5`).
  - Trains on GPU (PyTorch CUDA on Google Colab A100/L4) or CPU:
      1) Multi-Task L2 Ridge / Logistic Linear Model
      2) 5-Seed Bagged Multi-Task Residual SiLU MLP (Asymmetric FP/Drawdown Penalty + Tail Ranking)
      3) Hybrid Ensemble (`alpha * Linear + (1 - alpha) * MLP_mean - lcb * MLP_std`)
    Automatically selects best OOS generalization per archetype and exports pure-portable
    JSON weights (`src/forecast_log/models/sector_archetypes.json`) executable 1:1 in
    Python (`stock_signals.py`) and Cloudflare Worker JS (`deploy/stock_signals.mjs`).

Usage:
  1. Export compact feature dataset locally from `data/forecast.db`:
       python3 scripts/train_sector_archetypes.py --export-dataset /tmp/sector_dataset.npz
  2. Train & audit on Google Colab GPU (A100/L4):
       python3 scripts/train_sector_archetypes.py --train-dataset sector_dataset.npz \\
           --out-model sector_archetypes.json --out-report sector_archetypes_report.json
  3. Or run end-to-end locally:
       python3 scripts/train_sector_archetypes.py --local
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from datetime import date, datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_THIS_FILE = Path(__file__).resolve()
ROOT = _THIS_FILE.parents[1] if len(_THIS_FILE.parents) > 1 else _THIS_FILE.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

HORIZON = 5
MAX_STALENESS_DAYS = 14
EMBARGO_DAYS = 5

FEATURE_NAMES: tuple[str, ...] = (
    "us_comp",
    "tnx_d5_z",
    "tnx_d20_z",
    "dxy_r20_z",
    "hyg_tlt_r20_z",
    "tlt_r20_z",
    "uso_r20_z",
    "cny_r20_z",
    "qqq_spy_r20_z",
    "us_lead_r3_z",
    "us_lead_r20_z",
    "us_short_z20",
    "bench_r5_z",
    "bench_r20_z",
    "div_vs_semi_r5_z",
    "div_vs_semi_r20_z",
    "broad_r5_z",
    "broad_r20_z",
    "broad_vol20_z",
    "huijin_z20",
    "peer_r5_z",
    "peer_lag_5d_z",
    "alpha_sec_20d_z",
    "self_s5",
    "self_s20",
    "self_r60_z",
    "rsi_centered",
    "vol_z20",
    "clv_wick",
    "vwap5_z",
    "tom_flag",
    "div_r20_z",
)

FEATURE_IDX: dict[str, int] = {k: i for i, k in enumerate(FEATURE_NAMES)}

# Mapping from all 17 target slugs to their 6 independent economic sector archetypes
STOCK_ARCHETYPE: dict[str, str] = {
    "haiguang": "tech_high_beta",
    "shuguang": "tech_high_beta",
    "xiangnong": "tech_high_beta",
    "baiwei": "tech_high_beta",
    "zhaoyi": "tech_high_beta",
    "changxin": "tech_high_beta",
    "tongfu": "tech_high_beta",
    "changdian": "tech_high_beta",
    "jingce": "tech_high_beta",
    "hudian": "tech_high_beta",
    "shenghong": "tech_high_beta",
    "dongshan": "apple_consumer_electronics",
    "lixun": "apple_consumer_electronics",
    "pengding": "apple_consumer_electronics",
    "minimax": "hk_ai_tech",
    "changjiang": "dividend_bond_proxy",
    "zhaoshang": "shipping_tanker_dividend",
    "jushi": "fiberglass_new_materials",
    "guojifucai": "fiberglass_new_materials",
    "jiuan": "cash_defensive_medical",
    "saiwei": "tech_high_beta",
    "changshan": "cn_ai_software_cloud",
    "wangsu": "cn_ai_software_cloud",
    "sanhua": "apple_consumer_electronics",
    "fenghua": "passive_components",
}

ARCHETYPE_ORDER: tuple[str, ...] = (
    "tech_high_beta",
    "hk_ai_tech",
    "dividend_bond_proxy",
    "shipping_tanker_dividend",
    "fiberglass_new_materials",
    "cash_defensive_medical",
    "apple_consumer_electronics",
    "cn_ai_software_cloud",
    "passive_components",
)

ARCHETYPE_META: dict[str, dict[str, Any]] = {
    "tech_high_beta": {
        "label": "原型 A · A 股高弹性 AI 算力 / 存储 / 半导体 / 高速 PCB",
        "short_label": "A股AI科技高弹性族",
        "curated_features": [
            "us_comp", "tnx_d5_z", "tnx_d20_z", "dxy_r20_z", "hyg_tlt_r20_z",
            "qqq_spy_r20_z", "us_lead_r3_z", "us_lead_r20_z", "us_short_z20",
            "bench_r5_z", "bench_r20_z", "div_vs_semi_r5_z", "div_vs_semi_r20_z",
            "broad_r5_z", "broad_r20_z", "huijin_z20",
            "peer_r5_z", "peer_lag_5d_z", "alpha_sec_20d_z",
            "self_s5", "self_s20", "self_r60_z", "rsi_centered",
            "vol_z20", "clv_wick", "vwap5_z", "tom_flag",
        ],
        "extra_panel_specs": [
            {"slug": "_peer_688008", "symbol": "688008.SS", "bench": "512480.SS", "broad": "000001.SS", "us_lead": "MU", "peers": ("300475.SZ", "603986.SS", "688525.SS")},
            {"slug": "_peer_688256", "symbol": "688256.SS", "bench": "512480.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("688041.SS", "603019.SS", "688008.SS")},
            {"slug": "_peer_000977", "symbol": "000977.SZ", "bench": "512480.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("603019.SS", "000938.SZ", "688041.SS")},
            {"slug": "_peer_000938", "symbol": "000938.SZ", "bench": "512480.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("603019.SS", "000977.SZ", "688041.SS")},
            {"slug": "_peer_002916", "symbol": "002916.SZ", "bench": "515880.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("002463.SZ", "300476.SZ", "600183.SS")},
            {"slug": "_peer_600183", "symbol": "600183.SS", "bench": "515880.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("002463.SZ", "002916.SZ", "300476.SZ")},
            {"slug": "_peer_002185", "symbol": "002185.SZ", "bench": "512480.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("002156.SZ", "600584.SS", "688525.SS")},
            {"slug": "_peer_001309", "symbol": "001309.SZ", "bench": "512480.SS", "broad": "000001.SS", "us_lead": "MU", "peers": ("300475.SZ", "688525.SS", "603986.SS")},
            {"slug": "_peer_300223", "symbol": "300223.SZ", "bench": "512480.SS", "broad": "000001.SS", "us_lead": "MU", "peers": ("603986.SS", "688008.SS", "688525.SS")},
            {"slug": "_peer_603228", "symbol": "603228.SS", "bench": "515880.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("300476.SZ", "002463.SZ", "002916.SZ")},
            {"slug": "_peer_688361", "symbol": "688361.SS", "bench": "512480.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("300567.SZ", "300604.SZ", "002371.SZ")},
            {"slug": "_peer_300604", "symbol": "300604.SZ", "bench": "512480.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("300567.SZ", "688361.SS", "002371.SZ")},
            {"slug": "_peer_002371", "symbol": "002371.SZ", "bench": "512480.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("300567.SZ", "688361.SS", "300604.SZ")},
        ],
    },
    "hk_ai_tech": {
        "label": "原型 B · 港股 AI 大模型与港科独立族（MiniMax / 智谱 / 恒科）",
        "short_label": "港股AI大模型族",
        "is_hk": True,
        "curated_features": [
            "us_comp", "tnx_d5_z", "tnx_d20_z", "dxy_r20_z", "hyg_tlt_r20_z",
            "tlt_r20_z", "qqq_spy_r20_z", "us_lead_r3_z", "us_lead_r20_z", "us_short_z20",
            "bench_r5_z", "bench_r20_z", "broad_r5_z", "broad_r20_z", "broad_vol20_z",
            "huijin_z20", "peer_r5_z", "peer_lag_5d_z", "alpha_sec_20d_z",
            "self_s5", "self_s20", "self_r60_z", "rsi_centered",
            "vol_z20", "clv_wick", "vwap5_z", "tom_flag",
        ],
        "extra_panel_specs": [
            {"slug": "_peer_2513hk", "symbol": "2513.HK", "bench": "3033.HK", "broad": "^HSI", "us_lead": "QQQ", "peers": ("0100.HK", "3086.HK"), "is_hk": True},
            {"slug": "_peer_3033hk", "symbol": "3033.HK", "bench": "3033.HK", "broad": "^HSI", "us_lead": "QQQ", "peers": ("3086.HK", "FXI"), "is_hk": True},
            {"slug": "_peer_3086hk", "symbol": "3086.HK", "bench": "3033.HK", "broad": "^HSI", "us_lead": "QQQ", "peers": ("3033.HK", "FXI"), "is_hk": True},
            {"slug": "_peer_fxi", "symbol": "FXI", "bench": "FXI", "broad": "FXI", "us_lead": "QQQ", "peers": ("QQQ", "SPY"), "is_hk": True, "min_date": "2018-01-01"},
        ],
    },
    "dividend_bond_proxy": {
        "label": "原型 C · 红利久期防御锚（大型水电高股息：长江电力）",
        "short_label": "水电红利防御族",
        "curated_features": [
            "div_vs_semi_r5_z", "div_vs_semi_r20_z",
            "broad_vol20_z", "broad_r20_z", "broad_r5_z",
            "tlt_r20_z", "uso_r20_z", "tnx_d20_z", "cny_r20_z",
            "bench_r5_z", "bench_r20_z", "div_r20_z",
            "peer_r5_z", "peer_lag_5d_z",
            "self_s20", "self_s5", "self_r60_z", "rsi_centered",
            "vol_z20", "clv_wick", "vwap5_z", "tom_flag",
        ],
        "extra_panel_specs": [
            {"slug": "_peer_600025", "symbol": "600025.SS", "bench": "510880.SS", "broad": "000001.SS", "us_lead": "TLT", "peers": ("600900.SS", "600886.SS")},
            {"slug": "_peer_600886", "symbol": "600886.SS", "bench": "510880.SS", "broad": "000001.SS", "us_lead": "TLT", "peers": ("600900.SS", "600025.SS")},
        ],
    },
    "shipping_tanker_dividend": {
        "label": "原型 D · 远洋油运与航运周期独立族（招商轮船）",
        "short_label": "油运航运周期族",
        "curated_features": [
            "uso_r20_z", "dxy_r20_z", "cny_r20_z", "us_comp", "hyg_tlt_r20_z",
            "us_lead_r3_z", "us_lead_r20_z", "tnx_d20_z",
            "div_r20_z", "bench_r5_z", "bench_r20_z", "broad_r5_z", "broad_r20_z",
            "div_vs_semi_r5_z", "div_vs_semi_r20_z", "broad_vol20_z", "huijin_z20",
            "peer_r5_z", "peer_lag_5d_z", "alpha_sec_20d_z",
            "self_s20", "self_s5", "self_r60_z", "rsi_centered",
            "vol_z20", "clv_wick", "vwap5_z", "tom_flag",
        ],
        "extra_panel_specs": [
            {"slug": "_peer_600026", "symbol": "600026.SS", "bench": "510880.SS", "broad": "000001.SS", "us_lead": "USO", "peers": ("601872.SS", "601975.SS", "601919.SS")},
            {"slug": "_peer_601975", "symbol": "601975.SS", "bench": "510880.SS", "broad": "000001.SS", "us_lead": "USO", "peers": ("601872.SS", "600026.SS", "601919.SS")},
            {"slug": "_peer_601919", "symbol": "601919.SS", "bench": "510880.SS", "broad": "000001.SS", "us_lead": "USO", "peers": ("601872.SS", "600026.SS", "601975.SS")},
        ],
    },
    "fiberglass_new_materials": {
        "label": "原型 E · 玻纤新材料与 AI 电子布独立族（中国巨石）",
        "short_label": "玻纤新材料族",
        "curated_features": [
            "uso_r20_z", "dxy_r20_z", "cny_r20_z", "us_comp", "hyg_tlt_r20_z",
            "us_lead_r3_z", "us_lead_r20_z",
            "bench_r5_z", "bench_r20_z", "broad_r5_z", "broad_r20_z",
            "div_r20_z", "div_vs_semi_r5_z", "div_vs_semi_r20_z", "huijin_z20",
            "peer_r5_z", "peer_lag_5d_z", "alpha_sec_20d_z",
            "self_s20", "self_s5", "self_r60_z", "rsi_centered",
            "vol_z20", "clv_wick", "vwap5_z", "tom_flag",
        ],
        "extra_panel_specs": [
            {"slug": "_peer_002080", "symbol": "002080.SZ", "bench": "510300.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("600176.SS", "301526.SZ")},
        ],
    },
    "cash_defensive_medical": {
        "label": "原型 F · 高现金储备医疗出海（家用医疗器械：九安医疗）",
        "short_label": "高现金医疗防御族",
        "curated_features": [
            "self_s5", "self_s20", "self_r60_z", "rsi_centered",
            "vol_z20", "clv_wick", "vwap5_z", "tom_flag",
            "bench_r5_z", "bench_r20_z", "alpha_sec_20d_z",
            "peer_r5_z", "peer_lag_5d_z",
            "tlt_r20_z", "cny_r20_z", "tnx_d5_z", "tnx_d20_z", "us_comp",
            "broad_r5_z", "broad_vol20_z", "div_r20_z", "huijin_z20",
        ],
        "extra_panel_specs": [
            {"slug": "_peer_002223", "symbol": "002223.SZ", "bench": "512170.SS", "broad": "000001.SS", "us_lead": "TLT", "peers": ("002432.SZ", "300760.SZ")},
            {"slug": "_peer_300760", "symbol": "300760.SZ", "bench": "512170.SS", "broad": "000001.SS", "us_lead": "TLT", "peers": ("002432.SZ", "002223.SZ")},
        ],
    },
    "apple_consumer_electronics": {
        "label": "原型 G · 消费电子果链精密制造族（东山精密 / 立讯精密 / 鹏鼎控股）",
        "short_label": "果链消费电子族",
        "curated_features": [
            "us_comp", "tnx_d5_z", "tnx_d20_z", "dxy_r20_z", "hyg_tlt_r20_z",
            "cny_r20_z", "qqq_spy_r20_z", "us_lead_r3_z", "us_lead_r20_z", "us_short_z20",
            "bench_r5_z", "bench_r20_z", "div_vs_semi_r5_z", "div_vs_semi_r20_z",
            "broad_r5_z", "broad_r20_z", "broad_vol20_z", "huijin_z20",
            "peer_r5_z", "peer_lag_5d_z", "alpha_sec_20d_z",
            "self_s5", "self_s20", "self_r60_z", "rsi_centered",
            "vol_z20", "clv_wick", "vwap5_z", "tom_flag",
        ],
        "extra_panel_specs": [
            {"slug": "_peer_002241", "symbol": "002241.SZ", "bench": "515880.SS", "broad": "000001.SS", "us_lead": "AAPL", "peers": ("002475.SZ", "002938.SZ", "002384.SZ", "300433.SZ")},
            {"slug": "_peer_300433", "symbol": "300433.SZ", "bench": "515880.SS", "broad": "000001.SS", "us_lead": "AAPL", "peers": ("002475.SZ", "002938.SZ", "002384.SZ", "002241.SZ")},
            {"slug": "_peer_002600", "symbol": "002600.SZ", "bench": "515880.SS", "broad": "000001.SS", "us_lead": "AAPL", "peers": ("002475.SZ", "002938.SZ", "002384.SZ", "002241.SZ")},
        ],
    },
    "cn_ai_software_cloud": {
        "label": "原型 H · A 股国产信创软件、华为鸿蒙昇腾生态与边缘云计算族（常山北明 / 网宿科技）",
        "short_label": "信创软件云计算族",
        "curated_features": [
            "us_comp", "tnx_d5_z", "tnx_d20_z", "dxy_r20_z", "hyg_tlt_r20_z",
            "cny_r20_z", "qqq_spy_r20_z", "us_lead_r3_z", "us_lead_r20_z", "us_short_z20",
            "bench_r5_z", "bench_r20_z", "div_vs_semi_r5_z", "div_vs_semi_r20_z",
            "broad_r5_z", "broad_r20_z", "broad_vol20_z", "huijin_z20",
            "peer_r5_z", "peer_lag_5d_z", "alpha_sec_20d_z",
            "self_s5", "self_s20", "self_r60_z", "rsi_centered",
            "vol_z20", "clv_wick", "vwap5_z", "tom_flag",
        ],
        "extra_panel_specs": [
            {"slug": "_peer_300339", "symbol": "300339.SZ", "bench": "512720.SS", "broad": "000001.SS", "us_lead": "IGV", "peers": ("000158.SZ", "002261.SZ", "301236.SZ")},
            {"slug": "_peer_002261", "symbol": "002261.SZ", "bench": "512720.SS", "broad": "000001.SS", "us_lead": "IGV", "peers": ("000158.SZ", "300339.SZ", "301236.SZ")},
            {"slug": "_peer_301236", "symbol": "301236.SZ", "bench": "512720.SS", "broad": "000001.SS", "us_lead": "IGV", "peers": ("000158.SZ", "300339.SZ", "002261.SZ")},
            {"slug": "_peer_600536", "symbol": "600536.SS", "bench": "512720.SS", "broad": "000001.SS", "us_lead": "IGV", "peers": ("000158.SZ", "300339.SZ", "688111.SS")},
            {"slug": "_peer_688111", "symbol": "688111.SS", "bench": "512720.SS", "broad": "000001.SS", "us_lead": "IGV", "peers": ("600536.SS", "000158.SZ", "300339.SZ")},
            {"slug": "_peer_300383", "symbol": "300383.SZ", "bench": "512720.SS", "broad": "000001.SS", "us_lead": "IGV", "peers": ("300017.SZ", "300738.SZ", "300442.SZ")},
            {"slug": "_peer_300738", "symbol": "300738.SZ", "bench": "512720.SS", "broad": "000001.SS", "us_lead": "IGV", "peers": ("300017.SZ", "300383.SZ", "300442.SZ")},
            {"slug": "_peer_300442", "symbol": "300442.SZ", "bench": "512720.SS", "broad": "000001.SS", "us_lead": "IGV", "peers": ("300017.SZ", "300383.SZ", "300738.SZ")},
        ],
    },
    "passive_components": {
        "label": "原型 J · 高端被动元器件与 MLCC 涨价景气周期族（风华高科）",
        "short_label": "被动元件MLCC族",
        "curated_features": [
            "us_comp", "tnx_d5_z", "tnx_d20_z", "dxy_r20_z", "hyg_tlt_r20_z",
            "cny_r20_z", "qqq_spy_r20_z", "us_lead_r3_z", "us_lead_r20_z", "us_short_z20",
            "bench_r5_z", "bench_r20_z", "div_vs_semi_r5_z", "div_vs_semi_r20_z",
            "broad_r5_z", "broad_r20_z", "huijin_z20",
            "peer_r5_z", "peer_lag_5d_z", "alpha_sec_20d_z",
            "self_s5", "self_s20", "self_r60_z", "rsi_centered",
            "vol_z20", "clv_wick", "vwap5_z", "tom_flag",
        ],
        "extra_panel_specs": [
            {"slug": "_peer_300408", "symbol": "300408.SZ", "bench": "512480.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("000636.SZ", "002138.SZ", "002859.SZ")},
            {"slug": "_peer_002138", "symbol": "002138.SZ", "bench": "512480.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("000636.SZ", "300408.SZ", "600563.SS")},
            {"slug": "_peer_600563", "symbol": "600563.SS", "bench": "512480.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("000636.SZ", "002138.SZ", "300408.SZ")},
            {"slug": "_peer_002859", "symbol": "002859.SZ", "bench": "512480.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("000636.SZ", "300408.SZ", "002138.SZ")},
        ],
    },
}


# ------------------------------------------------------------------
# Pure closed-form feature builder (1:1 identical to stock_signals.py & JS)
# ------------------------------------------------------------------

def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else float("nan")


def _std_pop(vals: list[float]) -> float:
    if not vals:
        return 0.0
    m = sum(vals) / len(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))


def _log_ret(arr: list[float], k: int) -> list[float]:
    n = len(arr)
    out = [float("nan")] * n
    for i in range(k, n):
        a, b = arr[i], arr[i - k]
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


def _roll_z(arr: list[float], window: int, min_p: int) -> list[float]:
    n = len(arr)
    out = [float("nan")] * n
    for i, v in enumerate(arr):
        if not math.isfinite(v):
            continue
        wf = [arr[j] for j in range(max(0, i - window + 1), i + 1) if math.isfinite(arr[j])]
        if len(wf) < min_p:
            continue
        mu = _mean(wf)
        sd = _std_pop(wf)
        out[i] = 0.0 if sd < 1e-9 else _clip((v - mu) / sd, -3.2, 3.2)
    return out


def _calc_rsi_wilder(closes: list[float], period: int) -> list[float]:
    n = len(closes)
    out = [float("nan")] * n
    avg_g = float("nan")
    avg_l = float("nan")
    g_buf: list[float] = []
    l_buf: list[float] = []
    for i in range(1, n):
        c0, c1 = closes[i - 1], closes[i]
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


def build_symbol_feature_panel(
    rows_by_sym: dict[str, list[dict[str, Any]]],
    *,
    slug: str,
    symbol: str,
    bench_symbol: str,
    broad_symbol: str,
    us_lead_symbol: str,
    peers: tuple[str, ...],
    is_hk: bool = False,
) -> dict[str, Any]:
    """Compute strictly pre-open (`< T` closed bars) 32-D feature matrix and range labels."""
    from forecast_log.stock_signals import (
        _align_closed_rows,
        _build_huijin_table,
        _build_us_macro_table,
    )

    closed = rows_by_sym.get(symbol) or []
    n = len(closed)
    if n < 30:
        return {"n": 0}

    dates = [r["date"] for r in closed]
    ords = [int(r["ord"]) for r in closed]
    opens = [float(r["open"]) for r in closed]
    highs = [float(r["high"]) for r in closed]
    lows = [float(r["low"]) for r in closed]
    closes = [float(r["close"]) for r in closed]
    volumes = [float(r["volume"]) for r in closed]

    is_short = n < 150
    rsi_period = 7 if is_short else 14

    # Strictly T-1 shifted OHLCV arrays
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
        v_prev[i] = volumes[i - 1]

    r1_p = _log_ret(c_prev, 1)
    r5_p = _log_ret(c_prev, 5)
    r20_p = _log_ret(c_prev, 20)
    r60_p = _log_ret(c_prev, 60)

    sig20 = [float("nan")] * n
    for i in range(7, n):
        rw = [r1_p[j] for j in range(max(2, i - 19), i + 1) if math.isfinite(r1_p[j])]
        if len(rw) >= 5:
            sig20[i] = max(_std_pop(rw), 0.005)

    rsi_p = _calc_rsi_wilder(c_prev, rsi_period)
    log_vp = [math.log(v_prev[i]) if (math.isfinite(v_prev[i]) and v_prev[i] > 0.0) else float("nan") for i in range(n)]
    vol_z20 = _roll_z(log_vp, 20 if not is_short else 12, 8 if not is_short else 6)

    clv_wick = [0.0] * n
    vwap5_z = [0.0] * n
    for i in range(1, n):
        if math.isfinite(h_prev[i]) and math.isfinite(l_prev[i]) and math.isfinite(c_prev[i]) and math.isfinite(o_prev[i]):
            rng = max(h_prev[i] - l_prev[i], 1e-6)
            clv = ((c_prev[i] - l_prev[i]) - (h_prev[i] - c_prev[i])) / rng
            lwick = (min(o_prev[i], c_prev[i]) - l_prev[i]) / rng
            uwick = (h_prev[i] - max(o_prev[i], c_prev[i])) / rng
            clv_wick[i] = _clip(0.50 * clv + 0.50 * (lwick - uwick), -2.0, 2.0)
        if i >= 6 and math.isfinite(sig20[i]) and sig20[i] > 0 and math.isfinite(c_prev[i]) and c_prev[i] > 0:
            num = 0.0
            den = 0.0
            for j in range(i - 4, i + 1):
                if math.isfinite(c_prev[j]) and math.isfinite(h_prev[j]) and math.isfinite(l_prev[j]) and math.isfinite(v_prev[j]) and v_prev[j] > 0:
                    tp = (h_prev[j] + l_prev[j] + 2.0 * c_prev[j]) / 4.0
                    num += tp * v_prev[j]
                    den += v_prev[j]
            if den > 0 and num > 0:
                vw5 = num / den
                vwap5_z[i] = _clip(math.log(c_prev[i] / vw5) / (math.sqrt(3.0) * sig20[i]), -3.5, 3.5)

    # Align external closed series strictly `< T`
    bench_c, bench_v, _, _ = _align_closed_rows(dates, ords, rows_by_sym.get(bench_symbol) or [], strict_before=True)
    broad_c, _, _, _ = _align_closed_rows(dates, ords, rows_by_sym.get(broad_symbol) or [], strict_before=True)
    us_lead_c, _, _, _ = _align_closed_rows(dates, ords, rows_by_sym.get(us_lead_symbol) or [], strict_before=True)
    tlt_c, _, _, _ = _align_closed_rows(dates, ords, rows_by_sym.get("TLT") or [], strict_before=True)
    uso_c, _, _, _ = _align_closed_rows(dates, ords, rows_by_sym.get("USO") or [], strict_before=True)
    cny_c, _, _, _ = _align_closed_rows(dates, ords, rows_by_sym.get("CNY=X") or [], strict_before=True)
    div_c, _, _, _ = _align_closed_rows(dates, ords, rows_by_sym.get("510880.SS") or [], strict_before=True)
    semi_c, _, _, _ = _align_closed_rows(dates, ords, rows_by_sym.get("512480.SS") or [], strict_before=True)

    peer_cs = [
        _align_closed_rows(dates, ords, rows_by_sym.get(ps) or [], strict_before=True)[0]
        for ps in peers
    ]
    peer_r5s = [_log_ret(pc, 5) for pc in peer_cs]

    bench_r5 = _log_ret(bench_c, 5)
    bench_r10 = _log_ret(bench_c, 10)
    bench_r20 = _log_ret(bench_c, 20)
    bench_vz = _roll_z([math.log(v) if (math.isfinite(v) and v > 0) else float("nan") for v in bench_v], 20, 8)
    broad_r1 = _log_ret(broad_c, 1)
    broad_r5 = _log_ret(broad_c, 5)
    broad_r20 = _log_ret(broad_c, 20)
    broad_vol20 = [float("nan")] * n
    for i in range(20, n):
        bw = [broad_r1[j] for j in range(i - 19, i + 1) if math.isfinite(broad_r1[j])]
        if len(bw) >= 12:
            broad_vol20[i] = _std_pop(bw)
    broad_vol20_z = _roll_z(broad_vol20, 60, 20)

    us_lead_r3 = _log_ret(us_lead_c, 3)
    us_lead_r20 = _log_ret(us_lead_c, 20)
    tlt_r20 = _log_ret(tlt_c, 20)
    uso_r20 = _log_ret(uso_c, 20)
    cny_r20 = _log_ret(cny_c, 20)
    div_r5 = _log_ret(div_c, 5)
    div_r20 = _log_ret(div_c, 20)
    semi_r5 = _log_ret(semi_c, 5)
    semi_r20 = _log_ret(semi_c, 20)

    us_tbl = _build_us_macro_table(rows_by_sym)
    u_dates = us_tbl["dates"]
    u_ords = us_tbl["ords"]
    nt_tbl = _build_huijin_table(rows_by_sym) if not is_hk else {}
    nt_dates = sorted(nt_tbl.keys())

    # US macro extra: tnx_d20 & dxy_r20 directly from US macro anchor
    tnx_c_us = us_tbl.get("tnx_c") or []
    tnx_d20_us = _diff_k(tnx_c_us, 20) if tnx_c_us else []

    X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    hit_1_3 = np.full(n, np.nan, dtype=np.float32)
    hit_1_5 = np.full(n, np.nan, dtype=np.float32)
    sell_hit_1_3 = np.full(n, np.nan, dtype=np.float32)
    sell_hit_1_5 = np.full(n, np.nan, dtype=np.float32)
    hit_c5 = np.full(n, np.nan, dtype=np.float32)
    max_ret5 = np.full(n, np.nan, dtype=np.float32)
    min_ret5 = np.full(n, np.nan, dtype=np.float32)
    ret_c5 = np.full(n, np.nan, dtype=np.float32)
    ret_max_z = np.full(n, np.nan, dtype=np.float32)
    ret_min_z = np.full(n, np.nan, dtype=np.float32)
    target_dates = np.full(n, "", dtype="U10")
    gap_ret = np.full(n, np.nan, dtype=np.float32)

    warmup = 15 if is_short else 45
    for i in range(n):
        d_iso = dates[i]
        d_ord = ords[i]
        if i >= 1 and opens[i] > 0 and math.isfinite(c_prev[i]) and c_prev[i] > 0:
            gap_ret[i] = float(opens[i] / c_prev[i] - 1.0)

        # US macro strictly < T
        us_comp = 0.0
        tnx_d5_z = 0.0
        tnx_d20_z = 0.0
        dxy_z = 0.0
        hyg_z = 0.0
        qs20_z = 0.0
        short_z = 0.0
        if u_dates:
            uidx = bisect_left(u_dates, d_iso) - 1
            if uidx >= 0 and (d_ord - u_ords[uidx]) <= MAX_STALENESS_DAYS:
                if math.isfinite(us_tbl["comp"][uidx]):
                    us_comp = _clip(us_tbl["comp"][uidx], -3.5, 3.5)
                if math.isfinite(us_tbl["tnx_d5"][uidx]):
                    tnx_d5_z = _clip(-us_tbl["tnx_d5"][uidx] / 0.15, -3.5, 3.5)
                if uidx < len(tnx_d20_us) and math.isfinite(tnx_d20_us[uidx]):
                    tnx_d20_z = _clip(-tnx_d20_us[uidx] / 0.30, -3.5, 3.5)
                if math.isfinite(us_tbl["f3_dxy"][uidx]):
                    dxy_z = _clip(us_tbl["f3_dxy"][uidx], -3.5, 3.5)
                if math.isfinite(us_tbl["f4_hyg"][uidx]):
                    hyg_z = _clip(us_tbl["f4_hyg"][uidx], -3.5, 3.5)
                if math.isfinite(us_tbl["qqq_spy_r20"][uidx]):
                    qs20_z = _clip(us_tbl["qqq_spy_r20"][uidx] / 0.025, -3.5, 3.5)
                if math.isfinite(us_tbl["short_z20"][uidx]):
                    short_z = _clip(us_tbl["short_z20"][uidx], -3.2, 3.2)

        tlt_z = _clip(tlt_r20[i] / 0.04, -3.5, 3.5) if math.isfinite(tlt_r20[i]) else 0.0
        uso_z = _clip(uso_r20[i] / 0.08, -3.5, 3.5) if math.isfinite(uso_r20[i]) else 0.0
        cny_z = _clip(cny_r20[i] / 0.015, -3.5, 3.5) if math.isfinite(cny_r20[i]) else 0.0
        ul3_z = _clip(us_lead_r3[i] / 0.035, -3.5, 3.5) if math.isfinite(us_lead_r3[i]) else 0.0
        ul20_z = _clip(us_lead_r20[i] / 0.08, -3.5, 3.5) if math.isfinite(us_lead_r20[i]) else 0.0

        b_r5_z = _clip(bench_r5[i] / 0.035, -3.5, 3.5) if math.isfinite(bench_r5[i]) else 0.0
        b_r20_z = _clip(bench_r20[i] / 0.075, -3.5, 3.5) if math.isfinite(bench_r20[i]) else 0.0

        if not is_hk and math.isfinite(div_r5[i]) and math.isfinite(semi_r5[i]):
            dvs5_z = _clip((div_r5[i] - semi_r5[i]) / 0.04, -3.5, 3.5)
        else:
            dvs5_z = 0.0
        if not is_hk and math.isfinite(div_r20[i]) and math.isfinite(semi_r20[i]):
            dvs20_z = _clip((div_r20[i] - semi_r20[i]) / 0.08, -3.5, 3.5)
        else:
            dvs20_z = 0.0
        div20_z = _clip(div_r20[i] / 0.04, -3.5, 3.5) if (not is_hk and math.isfinite(div_r20[i])) else 0.0

        brd5_z = _clip(broad_r5[i] / 0.025, -3.5, 3.5) if math.isfinite(broad_r5[i]) else 0.0
        brd20_z = _clip(broad_r20[i] / 0.05, -3.5, 3.5) if math.isfinite(broad_r20[i]) else 0.0
        brdv_z = _clip(broad_vol20_z[i], -3.2, 3.2) if math.isfinite(broad_vol20_z[i]) else 0.0

        hj_z = 0.0
        if is_hk:
            if math.isfinite(bench_r10[i]):
                bv = bench_vz[i] if math.isfinite(bench_vz[i]) else 0.0
                hj_z = _clip(-bench_r10[i] * 8.0 + 0.25 * max(0.0, bv), -3.2, 3.2)
        else:
            nt_idx = bisect_left(nt_dates, d_iso) - 1
            if nt_idx >= 0 and (d_ord - date.fromisoformat(nt_dates[nt_idx]).toordinal()) <= MAX_STALENESS_DAYS:
                mz = nt_tbl[nt_dates[nt_idx]].get("mean_z20")
                if mz is not None and math.isfinite(float(mz)):
                    hj_z = _clip(float(mz), -3.2, 3.2)

        s20_ref = sig20[i] if (math.isfinite(sig20[i]) and sig20[i] > 0.0) else 0.025
        pvals = [pr[i] for pr in peer_r5s if math.isfinite(pr[i])]
        p_mean5 = _mean(pvals) if pvals else float("nan")
        pr5_z = _clip(p_mean5 / 0.05, -3.5, 3.5) if math.isfinite(p_mean5) else 0.0
        plag_z = (
            _clip((p_mean5 - r5_p[i]) / (math.sqrt(5.0) * s20_ref), -3.5, 3.5)
            if (math.isfinite(p_mean5) and math.isfinite(r5_p[i]))
            else 0.0
        )
        asec20_z = (
            _clip((r20_p[i] - bench_r20[i]) / (math.sqrt(20.0) * s20_ref), -3.5, 3.5)
            if (math.isfinite(r20_p[i]) and math.isfinite(bench_r20[i]))
            else 0.0
        )

        ss5 = _clip(r5_p[i] / (math.sqrt(5.0) * s20_ref), -3.5, 3.5) if math.isfinite(r5_p[i]) else 0.0
        ss20 = _clip(r20_p[i] / (math.sqrt(20.0) * s20_ref), -3.5, 3.5) if math.isfinite(r20_p[i]) else 0.0
        sr60 = _clip(r60_p[i] / (math.sqrt(60.0) * s20_ref), -3.5, 3.5) if math.isfinite(r60_p[i]) else 0.0
        rsic = _clip((50.0 - rsi_p[i]) / 15.0, -3.5, 3.5) if math.isfinite(rsi_p[i]) else 0.0
        vz = _clip(vol_z20[i], -3.2, 3.2) if math.isfinite(vol_z20[i]) else 0.0
        day_num = int(d_iso[8:10])
        tom = 1.0 if (day_num <= 4 or day_num >= 27) else 0.0

        X[i] = [
            us_comp, tnx_d5_z, tnx_d20_z, dxy_z, hyg_z, tlt_z, uso_z, cny_z,
            qs20_z, ul3_z, ul20_z, short_z, b_r5_z, b_r20_z, dvs5_z, dvs20_z,
            brd5_z, brd20_z, brdv_z, hj_z, pr5_z, plag_z, asec20_z,
            ss5, ss20, sr60, rsic, vz, clv_wick[i], vwap5_z[i], tom, div20_z,
        ]

        if i >= warmup and i + HORIZON - 1 < n and opens[i] > 0.0 and math.isfinite(sig20[i]):
            b0 = opens[i]
            win_c = closes[i : i + HORIZON]
            max3 = max(win_c[0], win_c[1], win_c[2])
            max5 = max(win_c)
            min3 = min(win_c[0], win_c[1], win_c[2])
            min5 = min(win_c)
            c5 = win_c[HORIZON - 1]
            hit_1_3[i] = 1.0 if max3 > b0 else 0.0
            hit_1_5[i] = 1.0 if max5 > b0 else 0.0
            sell_hit_1_3[i] = 1.0 if min3 < b0 else 0.0
            sell_hit_1_5[i] = 1.0 if min5 < b0 else 0.0
            hit_c5[i] = 1.0 if c5 > b0 else 0.0
            max_ret5[i] = float(max5 / b0 - 1.0)
            min_ret5[i] = float(min5 / b0 - 1.0)
            ret_c5[i] = float(c5 / b0 - 1.0)
            denom_vol = math.sqrt(5.0) * s20_ref
            ret_max_z[i] = float(_clip(math.log(max5 / b0) / denom_vol, -4.0, 4.0))
            ret_min_z[i] = float(_clip(math.log(min5 / b0) / denom_vol, -4.0, 4.0))
            target_dates[i] = dates[i + HORIZON - 1]
            valid[i] = True

    return {
        "n": int(np.sum(valid)),
        "slug": slug,
        "symbol": symbol,
        "dates": np.array(dates, dtype="U10")[valid],
        "target_dates": target_dates[valid],
        "X": X[valid],
        "hit_1_3": hit_1_3[valid],
        "hit_1_5": hit_1_5[valid],
        "sell_hit_1_3": sell_hit_1_3[valid],
        "sell_hit_1_5": sell_hit_1_5[valid],
        "hit_c5": hit_c5[valid],
        "max_ret5": max_ret5[valid],
        "min_ret5": min_ret5[valid],
        "ret_c5": ret_c5[valid],
        "ret_max_z": ret_max_z[valid],
        "ret_min_z": ret_min_z[valid],
        "gap_ret": gap_ret[valid],
    }


def export_dataset(out_path: Path) -> None:
    """Read `data/forecast.db` `bars` table and save compact `.npz` panel for GPU training."""
    from forecast_log.db import get_series
    from forecast_log.stock_signals import (
        STOCK_REGISTRY,
        _closed_rows_from_series,
        all_required_stock_symbols,
    )

    syms = set(all_required_stock_symbols()) | {"USO", "TLT", "CNY=X", "510880.SS", "512480.SS", "515880.SS", "512170.SS", "510300.SS"}
    for am in ARCHETYPE_META.values():
        for ps in am["extra_panel_specs"]:
            syms.add(ps["symbol"])
            syms.add(ps["bench"])
            syms.add(ps["broad"])
            syms.add(ps["us_lead"])
            syms.update(ps["peers"])

    rows_by_sym: dict[str, list[dict[str, Any]]] = {}
    for sym in sorted(syms):
        rows_by_sym[sym] = _closed_rows_from_series(get_series(ROOT, sym))

    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {"feature_names": list(FEATURE_NAMES), "archetypes": {}}

    for arch_name, am in ARCHETYPE_META.items():
        all_X: list[np.ndarray] = []
        all_dates: list[np.ndarray] = []
        all_tdates: list[np.ndarray] = []
        all_slugs: list[np.ndarray] = []
        all_is_target: list[np.ndarray] = []
        all_h13: list[np.ndarray] = []
        all_h15: list[np.ndarray] = []
        all_sh13: list[np.ndarray] = []
        all_sh15: list[np.ndarray] = []
        all_hc5: list[np.ndarray] = []
        all_maxr: list[np.ndarray] = []
        all_minr: list[np.ndarray] = []
        all_rc5: list[np.ndarray] = []
        all_rmaxz: list[np.ndarray] = []
        all_rminz: list[np.ndarray] = []
        all_gap: list[np.ndarray] = []

        target_slugs = [s for s, a in STOCK_ARCHETYPE.items() if a == arch_name]
        items: list[tuple[dict[str, Any], bool]] = []
        for slug in target_slugs:
            cfg = STOCK_REGISTRY[slug]
            items.append(
                (
                    {
                        "slug": slug,
                        "symbol": cfg["symbol"],
                        "bench": cfg["bench_symbol"],
                        "broad": cfg["broad_symbol"],
                        "us_lead": cfg["us_lead_symbol"],
                        "peers": tuple(cfg["peers"]),
                        "is_hk": cfg["market_type"] == "hk",
                    },
                    True,
                )
            )
        for ps in am["extra_panel_specs"]:
            items.append(({**ps, "is_hk": bool(ps.get("is_hk", False))}, False))

        stock_counts: dict[str, int] = {}
        for spec, is_tgt in items:
            panel = build_symbol_feature_panel(
                rows_by_sym,
                slug=spec["slug"],
                symbol=spec["symbol"],
                bench_symbol=spec["bench"],
                broad_symbol=spec["broad"],
                us_lead_symbol=spec["us_lead"],
                peers=spec["peers"],
                is_hk=spec["is_hk"],
            )
            cnt = panel["n"]
            if cnt == 0:
                continue
            min_d = spec.get("min_date")
            if min_d:
                keep = panel["dates"] >= min_d
                cnt = int(np.sum(keep))
                if cnt == 0:
                    continue
                for k_f in ("dates", "target_dates", "X", "hit_1_3", "hit_1_5", "sell_hit_1_3", "sell_hit_1_5", "hit_c5", "max_ret5", "min_ret5", "ret_c5", "ret_max_z", "ret_min_z", "gap_ret"):
                    panel[k_f] = panel[k_f][keep]
            stock_counts[spec["slug"]] = cnt
            all_X.append(panel["X"])
            all_dates.append(panel["dates"])
            all_tdates.append(panel["target_dates"])
            all_slugs.append(np.full(cnt, spec["slug"], dtype="U24"))
            all_is_target.append(np.full(cnt, 1 if is_tgt else 0, dtype=np.int8))
            all_h13.append(panel["hit_1_3"])
            all_h15.append(panel["hit_1_5"])
            all_sh13.append(panel["sell_hit_1_3"])
            all_sh15.append(panel["sell_hit_1_5"])
            all_hc5.append(panel["hit_c5"])
            all_maxr.append(panel["max_ret5"])
            all_minr.append(panel["min_ret5"])
            all_rc5.append(panel["ret_c5"])
            all_rmaxz.append(panel["ret_max_z"])
            all_rminz.append(panel["ret_min_z"])
            all_gap.append(panel["gap_ret"])

        arrays[f"{arch_name}__X"] = np.concatenate(all_X, axis=0)
        arrays[f"{arch_name}__dates"] = np.concatenate(all_dates, axis=0)
        arrays[f"{arch_name}__tdates"] = np.concatenate(all_tdates, axis=0)
        arrays[f"{arch_name}__slugs"] = np.concatenate(all_slugs, axis=0)
        arrays[f"{arch_name}__is_target"] = np.concatenate(all_is_target, axis=0)
        arrays[f"{arch_name}__hit_1_3"] = np.concatenate(all_h13, axis=0)
        arrays[f"{arch_name}__hit_1_5"] = np.concatenate(all_h15, axis=0)
        arrays[f"{arch_name}__sell_hit_1_3"] = np.concatenate(all_sh13, axis=0)
        arrays[f"{arch_name}__sell_hit_1_5"] = np.concatenate(all_sh15, axis=0)
        arrays[f"{arch_name}__hit_c5"] = np.concatenate(all_hc5, axis=0)
        arrays[f"{arch_name}__max_ret5"] = np.concatenate(all_maxr, axis=0)
        arrays[f"{arch_name}__min_ret5"] = np.concatenate(all_minr, axis=0)
        arrays[f"{arch_name}__ret_c5"] = np.concatenate(all_rc5, axis=0)
        arrays[f"{arch_name}__ret_max_z"] = np.concatenate(all_rmaxz, axis=0)
        arrays[f"{arch_name}__ret_min_z"] = np.concatenate(all_rminz, axis=0)
        arrays[f"{arch_name}__gap_ret"] = np.concatenate(all_gap, axis=0)
        meta["archetypes"][arch_name] = {
            "label": am["label"],
            "short_label": am["short_label"],
            "curated_features": am["curated_features"],
            "target_slugs": target_slugs,
            "stock_counts": stock_counts,
            "total_rows": int(arrays[f"{arch_name}__X"].shape[0]),
        }
        print(f"[export] {arch_name:28s}: {arrays[f'{arch_name}__X'].shape[0]:6d} rows ({len(target_slugs)} targets + {len(am['extra_panel_specs'])} peers)")

    arrays["meta_json"] = np.array(json.dumps(meta, ensure_ascii=False))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    print(f"[export] saved dataset -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


# ------------------------------------------------------------------
# Statistical significance helpers (N_eff = N / 5 overlapping adjustment)
# ------------------------------------------------------------------

def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _effective_lift_stats(hits: np.ndarray, base_rate: float) -> dict[str, Any]:
    n = int(len(hits))
    if n == 0:
        return {
            "signals": 0, "hits": 0, "rate": None, "base_rate": round(base_rate, 4),
            "lift": None, "n_eff": 0.0, "t_stat": None, "p_value": None, "significant": False,
        }
    p_hat = float(np.mean(hits))
    lift = p_hat - base_rate
    n_eff = max(1.0, n / float(HORIZON))
    se = math.sqrt(max(base_rate * (1.0 - base_rate), 1e-4) / n_eff)
    t_stat = lift / se if se > 1e-9 else 0.0
    p_val = 1.0 - _norm_cdf(t_stat)  # one-sided H1: p_hat > base_rate
    return {
        "signals": n,
        "hits": int(np.sum(hits)),
        "rate": round(p_hat, 4),
        "base_rate": round(base_rate, 4),
        "lift": round(lift, 4),
        "n_eff": round(n_eff, 1),
        "t_stat": round(t_stat, 2),
        "p_value": round(p_val, 4),
        "significant": bool(n_eff >= 6.0 and t_stat >= 1.28),  # p <= 0.10 one-sided at N_eff >= 6
    }


# ------------------------------------------------------------------
# Pure-NumPy Ridge Multi-Task Linear + PyTorch GPU Bagged Residual SiLU MLP
# ------------------------------------------------------------------

def _standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-5, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32)


def _fit_ridge_multitask(
    Xs: np.ndarray,
    y_h15: np.ndarray,
    y_h13: np.ndarray,
    y_c5: np.ndarray,
    y_maxz: np.ndarray,
    y_minz: np.ndarray,
    sample_w: np.ndarray,
    l2_alpha: float = 80.0,
) -> tuple[np.ndarray, float]:
    """Closed-form weighted multi-task Ridge targeting combined 1~5d / 1~3d / drawdown-aware utility."""
    # Composite utility target: rewards 1~5d hit + 1~3d fast hit + 5d close up + upside, penalizes deep drawdown
    y_util = (
        1.10 * (y_h15 - np.mean(y_h15))
        + 0.70 * (y_h13 - np.mean(y_h13))
        + 0.50 * (y_c5 - np.mean(y_c5))
        + 0.25 * np.clip(y_maxz, -2.5, 2.5)
        + 0.20 * np.clip(y_minz, -2.5, 2.5)
    ).astype(np.float64)
    w = sample_w.astype(np.float64)
    Xw = Xs.astype(np.float64) * w[:, None]
    d = Xs.shape[1]
    A = Xw.T @ Xs.astype(np.float64) + float(l2_alpha) * np.eye(d, dtype=np.float64)
    b = Xw.T @ y_util
    coef = np.linalg.solve(A, b)
    # Normalize L2 norm of linear score on training set so scores are O(1)
    pred = Xs.astype(np.float64) @ coef
    p_std = max(float(np.std(pred)), 1e-6)
    coef = (coef / p_std).astype(np.float32)
    bias = float(-np.mean(Xs.astype(np.float64) @ coef))
    return coef, bias


def _fit_ridge_sell(
    Xs: np.ndarray,
    y_sh15: np.ndarray,
    y_sh13: np.ndarray,
    y_c5: np.ndarray,
    y_minz: np.ndarray,
    sample_w: np.ndarray,
    l2_alpha: float = 80.0,
) -> tuple[np.ndarray, float]:
    y_util = (
        1.10 * (y_sh15 - np.mean(y_sh15))
        + 0.70 * (y_sh13 - np.mean(y_sh13))
        + 0.50 * ((1.0 - y_c5) - np.mean(1.0 - y_c5))
        - 0.25 * np.clip(y_minz, -2.5, 2.5)
    ).astype(np.float64)
    w = sample_w.astype(np.float64)
    Xw = Xs.astype(np.float64) * w[:, None]
    d = Xs.shape[1]
    A = Xw.T @ Xs.astype(np.float64) + float(l2_alpha) * np.eye(d, dtype=np.float64)
    b = Xw.T @ y_util
    coef = np.linalg.solve(A, b)
    pred = Xs.astype(np.float64) @ coef
    p_std = max(float(np.std(pred)), 1e-6)
    coef = (coef / p_std).astype(np.float32)
    bias = float(-np.mean(Xs.astype(np.float64) @ coef))
    return coef, bias


def _fit_bagged_mlp_gpu(
    Xs_tr: np.ndarray,
    y_h15: np.ndarray,
    y_h13: np.ndarray,
    y_c5: np.ndarray,
    y_maxz: np.ndarray,
    y_minz: np.ndarray,
    y_sh15: np.ndarray,
    sample_w: np.ndarray,
    *,
    n_seeds: int = 5,
    hidden1: int = 24,
    hidden2: int = 12,
    epochs: int = 75,
    lr: float = 2.5e-3,
    weight_decay: float = 2.5e-2,
    dropout: float = 0.28,
    fp_weight: float = 2.4,
    device_str: str = "auto",
) -> list[dict[str, np.ndarray]]:
    """Train 5-seed Bagged Multi-Task SiLU MLP on CUDA GPU (or CPU) & return pure float32 arrays.

    Architecture per seed:
      h1 = SiLU(x @ W1 + b1)     [d_in -> hidden1]
      h2 = SiLU(h1 @ W2 + b2)    [hidden1 -> hidden2]
      out = h2 @ W3 + b3         [hidden2 -> 4]: [logit_h15, logit_h13, logit_c5, logit_sh15]
    Zero BatchNorm/LayerNorm runtime overhead; input is pre-standardized and clipped `[-4, 4]`.
    Inference is 100% identical in NumPy, pure Python, and JavaScript!
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    n_tr, d_in = Xs_tr.shape
    X_t = torch.tensor(np.clip(Xs_tr, -4.0, 4.0), dtype=torch.float32, device=device)
    yh15_t = torch.tensor(y_h15, dtype=torch.float32, device=device)
    yh13_t = torch.tensor(y_h13, dtype=torch.float32, device=device)
    yc5_t = torch.tensor(y_c5, dtype=torch.float32, device=device)
    ysh15_t = torch.tensor(y_sh15, dtype=torch.float32, device=device)
    ymaxz_t = torch.tensor(np.clip(y_maxz, -3.0, 3.0), dtype=torch.float32, device=device)
    yminz_t = torch.tensor(np.clip(y_minz, -3.0, 3.0), dtype=torch.float32, device=device)
    sw_t = torch.tensor(sample_w, dtype=torch.float32, device=device)

    # Asymmetric false-positive & drawdown weighting: heavily penalize buying into losers (`hit_1_5 == 0`)
    asym_buy_w = torch.where(
        yh15_t < 0.5,
        fp_weight * (1.0 + 0.35 * torch.clamp(-yminz_t, 0.0, 2.5)),
        1.0 + 0.15 * torch.clamp(ymaxz_t, 0.0, 2.0),
    )
    asym_sell_w = torch.where(
        ysh15_t < 0.5,
        fp_weight * (1.0 + 0.25 * torch.clamp(ymaxz_t, 0.0, 2.5)),
        1.0,
    )

    class CompactMultiTaskMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(d_in, hidden1)
            self.drop1 = nn.Dropout(dropout)
            self.fc2 = nn.Linear(hidden1, hidden2)
            self.drop2 = nn.Dropout(dropout * 0.7)
            self.fc3 = nn.Linear(hidden2, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.fc1(x))
            h = self.drop1(h)
            h = F.silu(self.fc2(h))
            h = self.drop2(h)
            return self.fc3(h)

    batch_size = min(4096, max(256, n_tr // 6))
    nets_out: list[dict[str, np.ndarray]] = []

    for seed_idx in range(n_seeds):
        seed = 202612 + seed_idx * 97
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        model = CompactMultiTaskMLP().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr * 1.5, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

        model.train()
        for ep in range(epochs):
            perm = torch.randperm(n_tr, device=device)
            for start in range(0, n_tr, batch_size):
                idx = perm[start : start + batch_size]
                if idx.numel() < 16:
                    continue
                xb = X_t[idx]
                if ep < int(epochs * 0.85):
                    xb = xb + 0.06 * torch.randn_like(xb)
                logits = model(xb)
                l_h15 = F.binary_cross_entropy_with_logits(logits[:, 0], yh15_t[idx], reduction="none")
                l_h13 = F.binary_cross_entropy_with_logits(logits[:, 1], yh13_t[idx], reduction="none")
                l_c5 = F.binary_cross_entropy_with_logits(logits[:, 2], yc5_t[idx], reduction="none")
                l_sh15 = F.binary_cross_entropy_with_logits(logits[:, 3], ysh15_t[idx], reduction="none")

                w_b = sw_t[idx]
                loss_cls = (
                    (l_h15 * asym_buy_w[idx] * w_b).mean()
                    + 0.55 * (l_h13 * w_b).mean()
                    + 0.35 * (l_c5 * w_b).mean()
                    + 0.45 * (l_sh15 * asym_sell_w[idx] * w_b).mean()
                )

                # Subsampled pairwise tail ranking loss (fast O(128x128) on GPU)
                buy_sc = 0.55 * logits[:, 0] + 0.30 * logits[:, 1] + 0.15 * logits[:, 2]
                pos_mask = yh15_t[idx] > 0.5
                neg_mask = ~pos_mask
                if pos_mask.any() and neg_mask.any():
                    p_sc = buy_sc[pos_mask]
                    n_sc = buy_sc[neg_mask]
                    if p_sc.numel() > 192:
                        p_sc = p_sc[:192]
                    k_neg = min(96, max(1, n_sc.numel() // 2))
                    hard_neg = torch.topk(n_sc, k_neg).values
                    diff = p_sc.unsqueeze(1) - hard_neg.unsqueeze(0)
                    rank_loss = F.softplus(0.35 - diff).mean()
                else:
                    rank_loss = torch.tensor(0.0, device=device)

                loss = loss_cls + 0.35 * rank_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            tr_logits = model(X_t).cpu().numpy()
        tr_buy = 0.55 * tr_logits[:, 0] + 0.30 * tr_logits[:, 1] + 0.15 * tr_logits[:, 2]
        tr_sell = tr_logits[:, 3]
        buy_mu, buy_sd = float(np.mean(tr_buy)), max(float(np.std(tr_buy)), 1e-5)
        sell_mu, sell_sd = float(np.mean(tr_sell)), max(float(np.std(tr_sell)), 1e-5)

        sd_dict = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
        nets_out.append(
            {
                "W1": sd_dict["fc1.weight"].T,   # (d_in, h1)
                "b1": sd_dict["fc1.bias"],        # (h1,)
                "W2": sd_dict["fc2.weight"].T,   # (h1, h2)
                "b2": sd_dict["fc2.bias"],        # (h2,)
                "W3": sd_dict["fc3.weight"].T,   # (h2, 4)
                "b3": sd_dict["fc3.bias"],        # (4,)
                "buy_mu": np.float32(buy_mu),
                "buy_sd": np.float32(buy_sd),
                "sell_mu": np.float32(sell_mu),
                "sell_sd": np.float32(sell_sd),
            }
        )
    return nets_out


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _eval_mlp_bag(Xs: np.ndarray, nets: list[dict[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure NumPy inference matching JS line-for-line."""
    Xc = np.clip(Xs, -4.0, 4.0)
    b_preds = []
    s_preds = []
    for net in nets:
        h1 = _silu(Xc @ net["W1"] + net["b1"])
        h2 = _silu(h1 @ net["W2"] + net["b2"])
        out = h2 @ net["W3"] + net["b3"]
        b_raw = 0.55 * out[:, 0] + 0.30 * out[:, 1] + 0.15 * out[:, 2]
        s_raw = out[:, 3]
        b_preds.append((b_raw - float(net["buy_mu"])) / float(net["buy_sd"]))
        s_preds.append((s_raw - float(net["sell_mu"])) / float(net["sell_sd"]))
    B = np.stack(b_preds, axis=0)
    S = np.stack(s_preds, axis=0)
    return np.mean(B, axis=0), np.std(B, axis=0), np.mean(S, axis=0), np.std(S, axis=0)


# ------------------------------------------------------------------
# Purged & Embargoed Expanding Walk-Forward CV per Archetype
# ------------------------------------------------------------------

def _eval_oos_selection(
    scores: np.ndarray,
    sell_scores: np.ndarray,
    dates: np.ndarray,
    slugs: np.ndarray,
    is_target: np.ndarray,
    h13: np.ndarray,
    h15: np.ndarray,
    sh13: np.ndarray,
    sh15: np.ndarray,
    rc5: np.ndarray,
    maxr5: np.ndarray,
    *,
    buy_q: float = 0.85,
    sell_q: float = 0.88,
    min_hist: int = 40,
) -> dict[str, Any]:
    """Causal per-stock expanding quantile triggering (zero future threshold peeking)."""
    n = len(scores)
    buy_flag = np.zeros(n, dtype=np.int8)
    sell_flag = np.zeros(n, dtype=np.int8)

    # Group by slug and apply strictly causal expanding quantile per stock
    unique_slugs = np.unique(slugs)
    for sl in unique_slugs:
        idxs = np.where(slugs == sl)[0]
        # Sort by date
        order = np.argsort(dates[idxs])
        idxs = idxs[order]
        b_hist: list[float] = []
        s_hist: list[float] = []
        for idx in idxs:
            bv = float(scores[idx])
            sv = float(sell_scores[idx])
            if not (math.isfinite(bv) and math.isfinite(sv)):
                continue
            b_hist.append(bv)
            s_hist.append(sv)
            if len(b_hist) >= min_hist:
                th_b = float(np.quantile(b_hist, buy_q))
                th_s = float(np.quantile(s_hist, sell_q))
                if bv >= th_b:
                    buy_flag[idx] = 1
                elif sv >= th_s:
                    sell_flag[idx] = 1

    # Evaluate strictly on target stocks in OOS mask (where score is finite)
    oos_tgt = (is_target == 1) & np.isfinite(scores)
    if not np.any(oos_tgt):
        return {"n_obs": 0}

    base_13 = float(np.mean(h13[oos_tgt]))
    base_15 = float(np.mean(h15[oos_tgt]))
    s_base_13 = float(np.mean(sh13[oos_tgt]))
    s_base_15 = float(np.mean(sh15[oos_tgt]))

    bm = oos_tgt & (buy_flag == 1)
    sm = oos_tgt & (sell_flag == 1)
    buy_13 = _effective_lift_stats(h13[bm], base_13)
    buy_15 = _effective_lift_stats(h15[bm], base_15)
    sell_13 = _effective_lift_stats(sh13[sm], s_base_13)
    sell_15 = _effective_lift_stats(sh15[sm], s_base_15)

    # Information Coefficient (Pearson corr between buy score and 5d return / hit_1_5)
    sc_t = scores[oos_tgt]
    ic_rc5 = float(np.corrcoef(sc_t, rc5[oos_tgt])[0, 1]) if np.std(sc_t) > 1e-8 else 0.0
    ic_h15 = float(np.corrcoef(sc_t, h15[oos_tgt])[0, 1]) if np.std(sc_t) > 1e-8 else 0.0
    ic_h13 = float(np.corrcoef(sc_t, h13[oos_tgt])[0, 1]) if np.std(sc_t) > 1e-8 else 0.0

    # Per-target stock breakdown
    per_stock: dict[str, Any] = {}
    for sl in sorted(set(slugs[oos_tgt].tolist())):
        m_sl = oos_tgt & (slugs == sl)
        mb = m_sl & (buy_flag == 1)
        ms = m_sl & (sell_flag == 1)
        b13_s = float(np.mean(h13[m_sl]))
        b15_s = float(np.mean(h15[m_sl]))
        sb15_s = float(np.mean(sh15[m_sl]))
        per_stock[sl] = {
            "sessions": int(np.sum(m_sl)),
            "buy_1_3": _effective_lift_stats(h13[mb], b13_s),
            "buy_1_5": _effective_lift_stats(h15[mb], b15_s),
            "buy_mean_ret5_pct": round(float(np.mean(rc5[mb]) * 100.0), 2) if np.any(mb) else None,
            "buy_mean_max5_pct": round(float(np.mean(maxr5[mb]) * 100.0), 2) if np.any(mb) else None,
            "sell_1_5": _effective_lift_stats(sh15[ms], sb15_s),
        }

    return {
        "n_obs": int(np.sum(oos_tgt)),
        "ic_ret_c5": round(ic_rc5, 4),
        "ic_hit_1_5": round(ic_h15, 4),
        "ic_hit_1_3": round(ic_h13, 4),
        "buy_1_3": buy_13,
        "buy_1_5": buy_15,
        "buy_mean_ret5_pct": round(float(np.mean(rc5[bm]) * 100.0), 2) if np.any(bm) else None,
        "buy_mean_max5_pct": round(float(np.mean(maxr5[bm]) * 100.0), 2) if np.any(bm) else None,
        "sell_1_3": sell_13,
        "sell_1_5": sell_15,
        "per_stock": per_stock,
    }


def train_archetype(
    arch_name: str,
    data: dict[str, np.ndarray],
    arch_meta: dict[str, Any],
    *,
    device_str: str = "auto",
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.time()
    X_full = data[f"{arch_name}__X"]
    dates = data[f"{arch_name}__dates"]
    tdates = data[f"{arch_name}__tdates"]
    slugs = data[f"{arch_name}__slugs"]
    is_target = data[f"{arch_name}__is_target"]
    h13 = data[f"{arch_name}__hit_1_3"]
    h15 = data[f"{arch_name}__hit_1_5"]
    sh13 = data[f"{arch_name}__sell_hit_1_3"]
    sh15 = data[f"{arch_name}__sell_hit_1_5"]
    hc5 = data[f"{arch_name}__hit_c5"]
    maxr5 = data[f"{arch_name}__max_ret5"]
    minr5 = data[f"{arch_name}__min_ret5"]
    rc5 = data[f"{arch_name}__ret_c5"]
    rmaxz = data[f"{arch_name}__ret_max_z"]
    rminz = data[f"{arch_name}__ret_min_z"]

    curated_cols = arch_meta["curated_features"]
    col_indices = [FEATURE_IDX[c] for c in curated_cols]
    X_cur = X_full[:, col_indices]

    # Sample weights: target stocks slightly upweighted (1.25x) vs same-sector peers (1.0x),
    # normalized so panel diversity still dominates and single-stock overfit is prevented.
    sw_all = np.where(is_target == 1, 1.25, 1.0).astype(np.float32)

    n = len(dates)
    test_years = [2022, 2023, 2024, 2025, 2026]

    # Candidate configurations to compare strictly on Purged Walk-Forward OOS (2022..2026)
    ridge_l2 = 120.0 if n > 8000 else 90.0
    mlp_wd = 3.0e-2 if n > 8000 else 4.5e-2
    mlp_drop = 0.25 if n > 8000 else 0.32
    mlp_h1, mlp_h2 = (24, 12) if n > 8000 else (16, 8)

    oos_lin_b = np.full(n, np.nan, dtype=np.float64)
    oos_lin_s = np.full(n, np.nan, dtype=np.float64)
    oos_mlp_b = np.full(n, np.nan, dtype=np.float64)
    oos_mlp_b_std = np.full(n, np.nan, dtype=np.float64)
    oos_mlp_s = np.full(n, np.nan, dtype=np.float64)
    oos_mlp_s_std = np.full(n, np.nan, dtype=np.float64)

    # Purged & Embargoed Walk-Forward splits (yearly 2022..2026; plus 2026H1/2026H2 split for HK 2026 IPOs)
    if arch_name == "hk_ai_tech":
        fold_specs = [
            ("2026", "2026-01-01", "2026-07-01"),
            ("2026H2", "2026-07-01", "2027-01-01"),
        ]
    else:
        fold_specs = [(str(yr), f"{yr}-01-01", f"{yr + 1}-01-01") for yr in test_years]

    folds_meta: list[dict[str, Any]] = []
    fold_models_raw: dict[str, dict[str, Any]] = {}
    for fold_key, val_start, val_end in fold_specs:
        # Strict Purged & Embargoed split: BOTH entry date AND target_date (T+4) < val_start!
        tr_mask = (dates < val_start) & (tdates < val_start)
        va_mask = (dates >= val_start) & (dates < val_end)
        if np.sum(tr_mask) < 200 or np.sum(va_mask) == 0:
            continue

        mu, sd = _standardize_fit(X_cur[tr_mask])
        Xs_tr = (X_cur[tr_mask] - mu) / sd
        Xs_va = (X_cur[va_mask] - mu) / sd

        w_b, b_b = _fit_ridge_multitask(
            Xs_tr, h15[tr_mask], h13[tr_mask], hc5[tr_mask], rmaxz[tr_mask], rminz[tr_mask],
            sw_all[tr_mask], l2_alpha=ridge_l2,
        )
        w_s, b_s = _fit_ridge_sell(
            Xs_tr, sh15[tr_mask], sh13[tr_mask], hc5[tr_mask], rminz[tr_mask],
            sw_all[tr_mask], l2_alpha=ridge_l2,
        )
        oos_lin_b[va_mask] = Xs_va @ w_b + b_b
        oos_lin_s[va_mask] = Xs_va @ w_s + b_s

        nets = _fit_bagged_mlp_gpu(
            Xs_tr, h15[tr_mask], h13[tr_mask], hc5[tr_mask], rmaxz[tr_mask], rminz[tr_mask], sh15[tr_mask],
            sw_all[tr_mask], n_seeds=5, hidden1=mlp_h1, hidden2=mlp_h2,
            epochs=70, lr=2.5e-3, weight_decay=mlp_wd, dropout=mlp_drop, fp_weight=2.4,
            device_str=device_str,
        )
        mb, mb_sd, ms, ms_sd = _eval_mlp_bag(Xs_va, nets)
        oos_mlp_b[va_mask] = mb
        oos_mlp_b_std[va_mask] = mb_sd
        oos_mlp_s[va_mask] = ms
        oos_mlp_s_std[va_mask] = ms_sd

        fold_models_raw[fold_key] = {
            "train_before": val_start,
            "mu": mu,
            "sd": sd,
            "w_b": w_b,
            "b_b": b_b,
            "w_s": w_s,
            "b_s": b_s,
            "nets": nets,
        }
        folds_meta.append({
            "fold": fold_key,
            "train_rows": int(np.sum(tr_mask)),
            "val_rows": int(np.sum(va_mask)),
            "val_target_rows": int(np.sum(va_mask & (is_target == 1))),
        })
        print(f"  [fold] {arch_name} {fold_key} done (tr={int(np.sum(tr_mask))}, va={int(np.sum(va_mask))})", flush=True)

    # Grid search blend (alpha_lin, lcb_lambda) on Purged OOS target stocks
    blend_candidates = [
        ("ridge_only", 1.0, 0.0),
        ("hybrid_70_30", 0.70, 0.15),
        ("hybrid_50_50", 0.50, 0.20),
        ("hybrid_30_70", 0.30, 0.25),
        ("mlp_lcb_only", 0.0, 0.25),
    ]
    eval_table: dict[str, Any] = {}
    best_name = "ridge_only"
    best_obj = -1e9
    best_cfg = (1.0, 0.0)

    for cand_name, a_lin, lcb in blend_candidates:
        b_sc = a_lin * oos_lin_b + (1.0 - a_lin) * (oos_mlp_b - lcb * oos_mlp_b_std)
        s_sc = a_lin * oos_lin_s + (1.0 - a_lin) * (oos_mlp_s - lcb * oos_mlp_s_std)
        res = _eval_oos_selection(
            b_sc, s_sc, dates, slugs, is_target, h13, h15, sh13, sh15, rc5, maxr5,
            buy_q=0.85, sell_q=0.88, min_hist=30,
        )
        eval_table[cand_name] = res
        lift15 = res["buy_1_5"]["lift"] or 0.0
        lift13 = res["buy_1_3"]["lift"] or 0.0
        t15 = res["buy_1_5"]["t_stat"] or 0.0
        ic = res["ic_hit_1_5"] or 0.0
        slift15 = res["sell_1_5"]["lift"] or 0.0
        # Composite OOS selection objective: prioritize 1~5d Lift + 1~3d Lift + IC + sell Lift + statistical robustness
        obj = 100.0 * lift15 + 60.0 * lift13 + 30.0 * ic + 25.0 * slift15 + 0.5 * min(t15, 4.0)
        if obj > best_obj:
            best_obj = obj
            best_name = cand_name
            best_cfg = (a_lin, lcb)

    sel_alpha, sel_lcb = best_cfg
    best_oos = eval_table[best_name]

    # Refit final production weights on ALL resolved rows (strictly closed up to latest T-5)
    mu_fin, sd_fin = _standardize_fit(X_cur)
    Xs_fin = (X_cur - mu_fin) / sd_fin
    w_b_fin, b_b_fin = _fit_ridge_multitask(
        Xs_fin, h15, h13, hc5, rmaxz, rminz, sw_all, l2_alpha=ridge_l2,
    )
    w_s_fin, b_s_fin = _fit_ridge_sell(
        Xs_fin, sh15, sh13, hc5, rminz, sw_all, l2_alpha=ridge_l2,
    )
    nets_fin = (
        _fit_bagged_mlp_gpu(
            Xs_fin, h15, h13, hc5, rmaxz, rminz, sh15, sw_all,
            n_seeds=5, hidden1=mlp_h1, hidden2=mlp_h2,
            epochs=70, lr=2.5e-3, weight_decay=mlp_wd, dropout=mlp_drop, fp_weight=2.4,
            device_str=device_str,
        )
        if sel_alpha < 0.999
        else []
    )

    # Also compute univariate OOS factor IC audit on target stocks (2022+)
    oos_mask_tgt = (is_target == 1) & (dates >= "2022-01-01")
    factor_ic_audit: list[dict[str, Any]] = []
    for k_i, fname in enumerate(curated_cols):
        fv = X_cur[oos_mask_tgt, k_i]
        ic15 = float(np.corrcoef(fv, h15[oos_mask_tgt])[0, 1]) if np.std(fv) > 1e-8 else 0.0
        ic5 = float(np.corrcoef(fv, rc5[oos_mask_tgt])[0, 1]) if np.std(fv) > 1e-8 else 0.0
        factor_ic_audit.append({
            "feature": fname,
            "ridge_buy_w": round(float(w_b_fin[k_i]), 4),
            "ridge_sell_w": round(float(w_s_fin[k_i]), 4),
            "oos_ic_hit15": round(ic15, 4),
            "oos_ic_ret5": round(ic5, 4),
        })
    factor_ic_audit.sort(key=lambda x: abs(x["ridge_buy_w"]), reverse=True)

    # Compact portable model payload (rounded to 4 decimals for compact JSON & exact Python/JS parity)
    def _rlist(arr: np.ndarray) -> Any:
        return np.round(arr.astype(np.float64), 4).tolist()

    def _pack_fold(
        mu_f: np.ndarray,
        sd_f: np.ndarray,
        wb_f: np.ndarray,
        bb_f: float,
        ws_f: np.ndarray,
        bs_f: float,
        nets_f: list[dict[str, np.ndarray]],
        train_before: str,
    ) -> dict[str, Any]:
        return {
            "train_before": train_before,
            "scaler_mean": _rlist(mu_f),
            "scaler_std": _rlist(sd_f),
            "ridge_buy_w": _rlist(wb_f),
            "ridge_buy_b": round(float(bb_f), 4),
            "ridge_sell_w": _rlist(ws_f),
            "ridge_sell_b": round(float(bs_f), 4),
            "mlp_nets": [
                {
                    "W1": _rlist(net["W1"]),
                    "b1": _rlist(net["b1"]),
                    "W2": _rlist(net["W2"]),
                    "b2": _rlist(net["b2"]),
                    "W3": _rlist(net["W3"]),
                    "b3": _rlist(net["b3"]),
                    "buy_mu": round(float(net["buy_mu"]), 4),
                    "buy_sd": round(float(net["buy_sd"]), 4),
                    "sell_mu": round(float(net["sell_mu"]), 4),
                    "sell_sd": round(float(net["sell_sd"]), 4),
                }
                for net in (nets_f if sel_alpha < 0.999 else [])
            ],
        }

    max_train_date = max(tdates.tolist()) if len(tdates) else "2026-12-21"
    packed_folds: dict[str, Any] = {
        yr_k: _pack_fold(
            fm["mu"], fm["sd"], fm["w_b"], fm["b_b"], fm["w_s"], fm["b_s"],
            fm["nets"], fm["train_before"],
        )
        for yr_k, fm in fold_models_raw.items()
    }
    packed_folds["live"] = _pack_fold(
        mu_fin, sd_fin, w_b_fin, b_b_fin, w_s_fin, b_s_fin, nets_fin, max_train_date
    )

    portable_model = {
        "archetype": arch_name,
        "label": arch_meta["label"],
        "short_label": arch_meta["short_label"],
        "selected_family": best_name,
        "alpha_linear": round(sel_alpha, 3),
        "lcb_lambda": round(sel_lcb, 3),
        "live_after": max_train_date,
        "feature_names": curated_cols,
        "feature_indices": col_indices,
        "folds": packed_folds,
        "oos_summary": {
            "n_obs": best_oos["n_obs"],
            "ic_hit_1_5": best_oos["ic_hit_1_5"],
            "ic_hit_1_3": best_oos["ic_hit_1_3"],
            "ic_ret_c5": best_oos["ic_ret_c5"],
            "buy_1_3": best_oos["buy_1_3"],
            "buy_1_5": best_oos["buy_1_5"],
            "buy_mean_ret5_pct": best_oos["buy_mean_ret5_pct"],
            "buy_mean_max5_pct": best_oos["buy_mean_max5_pct"],
            "sell_1_3": best_oos["sell_1_3"],
            "sell_1_5": best_oos["sell_1_5"],
        },
        "top_factors": factor_ic_audit[:10],
    }

    audit_report = {
        "archetype": arch_name,
        "label": arch_meta["label"],
        "total_panel_rows": n,
        "target_slugs": arch_meta["target_slugs"],
        "folds": folds_meta,
        "selected_family": best_name,
        "alpha_linear": sel_alpha,
        "lcb_lambda": sel_lcb,
        "candidates": {
            k: {kk: vv for kk, vv in v.items() if kk != "per_stock"}
            for k, v in eval_table.items()
        },
        "best_oos": best_oos,
        "factor_ic_audit": factor_ic_audit,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    b15 = best_oos["buy_1_5"]
    b13 = best_oos["buy_1_3"]
    s15 = best_oos["sell_1_5"]
    print(
        f"[train] {arch_name:28s} | best={best_name:12s} | "
        f"1~3d={b13['rate']*100 if b13['rate'] else 0:5.1f}% (base {b13['base_rate']*100:4.1f}%, lift {b13['lift']*100 if b13['lift'] else 0:+5.2f}pp) | "
        f"1~5d={b15['rate']*100 if b15['rate'] else 0:5.1f}% (base {b15['base_rate']*100:4.1f}%, lift {b15['lift']*100 if b15['lift'] else 0:+5.2f}pp, t={b15['t_stat']}) | "
        f"sell 1~5d={s15['rate']*100 if s15['rate'] else 0:5.1f}% (lift {s15['lift']*100 if s15['lift'] else 0:+5.2f}pp) | "
        f"{audit_report['elapsed_sec']}s",
        flush=True,
    )
    return portable_model, audit_report


def train_from_dataset(
    dataset_path: Path,
    out_model_path: Path,
    out_report_path: Path,
    *,
    device_str: str = "auto",
) -> None:
    import torch

    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[gpu] PyTorch {torch.__version__} | device={dev_name} | cuda={torch.cuda.is_available()}", flush=True)

    npz = np.load(dataset_path, allow_pickle=False)
    meta = json.loads(str(npz["meta_json"]))
    data = {k: npz[k] for k in npz.files if k != "meta_json"}

    models_out: dict[str, Any] = {}
    reports_out: dict[str, Any] = {}
    for arch_name in ARCHETYPE_ORDER:
        m_obj, r_obj = train_archetype(arch_name, data, meta["archetypes"][arch_name], device_str=device_str)
        models_out[arch_name] = m_obj
        reports_out[arch_name] = r_obj

    final_model_doc = {
        "version": "sector-archetypes-v1.1-6sectors",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trained_on": dev_name,
        "feature_names": list(FEATURE_NAMES),
        "stock_archetype": STOCK_ARCHETYPE,
        "archetypes": models_out,
    }
    final_report_doc = {
        "version": "sector-archetypes-v1.1-6sectors",
        "trained_at": final_model_doc["trained_at"],
        "trained_on": dev_name,
        "archetypes": reports_out,
    }

    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    out_model_path.write_text(json.dumps(final_model_doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    out_report_path.parent.mkdir(parents=True, exist_ok=True)
    out_report_path.write_text(json.dumps(final_report_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] model -> {out_model_path} ({out_model_path.stat().st_size / 1024:.1f} KB)")
    print(f"[done] report -> {out_report_path} ({out_report_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Sector Archetype Models for 17 Single Stocks")
    parser.add_argument("--export-dataset", type=Path, default=None, help="Export compact .npz dataset from forecast.db")
    parser.add_argument("--train-dataset", type=Path, default=None, help="Train from pre-exported .npz dataset (Colab GPU)")
    parser.add_argument("--local", action="store_true", help="Export and train end-to-end locally")
    parser.add_argument("--out-model", type=Path, default=ROOT / "src" / "forecast_log" / "models" / "sector_archetypes.json")
    parser.add_argument("--out-report", type=Path, default=ROOT / "artifacts" / "ml_champion" / "sector_archetypes_report.json")
    parser.add_argument("--device", type=str, default="auto")
    args, _ = parser.parse_known_args()

    if args.export_dataset is not None:
        export_dataset(args.export_dataset)
    if args.train_dataset is not None:
        train_from_dataset(args.train_dataset, args.out_model, args.out_report, device_str=args.device)
    if args.local:
        tmp_ds = ROOT / "artifacts" / "ml_champion" / "sector_dataset_tmp.npz"
        export_dataset(tmp_ds)
        train_from_dataset(tmp_ds, args.out_model, args.out_report, device_str=args.device)
        tmp_ds.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
