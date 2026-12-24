#!/usr/bin/env python3
"""Strict 2022-2024 DEV vs 2025-2026 Blind OOS Colab GPU Arena for 6 New Stocks & New Sector Archetypes.

Evaluates whether new economic sectors (`cn_ai_software_cloud`, `ev_robotics_auto`, `passive_components`)
genuinely beat existing frozen archetypes (`tech_high_beta`, `apple_consumer_electronics`) on 2022-2024 DEV,
freezes all choices on DEV, and audits once on 2025-2026 Locked Blind OOS.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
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
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

FEE_RT = 0.0020
FEE_ONE_WAY = 0.0010
HORIZON = 5

FEATURE_NAMES: tuple[str, ...] = (
    "us_comp", "tnx_d5_z", "tnx_d20_z", "dxy_r20_z", "hyg_tlt_r20_z",
    "tlt_r20_z", "uso_r20_z", "cny_r20_z", "qqq_spy_r20_z", "us_lead_r3_z",
    "us_lead_r20_z", "us_short_z20", "bench_r5_z", "bench_r20_z",
    "div_vs_semi_r5_z", "div_vs_semi_r20_z", "broad_r5_z", "broad_r20_z",
    "broad_vol20_z", "huijin_z20", "peer_r5_z", "peer_lag_5d_z",
    "alpha_sec_20d_z", "self_s5", "self_s20", "self_r60_z", "rsi_centered",
    "vol_z20", "clv_wick", "vwap5_z", "tom_flag", "div_r20_z",
)
FEATURE_IDX: dict[str, int] = {k: i for i, k in enumerate(FEATURE_NAMES)}

CURATED_SOFTWARE_CLOUD: list[str] = [
    "us_comp", "tnx_d5_z", "tnx_d20_z", "dxy_r20_z", "hyg_tlt_r20_z",
    "cny_r20_z", "qqq_spy_r20_z", "us_lead_r3_z", "us_lead_r20_z", "us_short_z20",
    "bench_r5_z", "bench_r20_z", "div_vs_semi_r5_z", "div_vs_semi_r20_z",
    "broad_r5_z", "broad_r20_z", "broad_vol20_z", "huijin_z20",
    "peer_r5_z", "peer_lag_5d_z", "alpha_sec_20d_z",
    "self_s5", "self_s20", "self_r60_z", "rsi_centered",
    "vol_z20", "clv_wick", "vwap5_z", "tom_flag",
]

CURATED_EV_ROBOTICS: list[str] = [
    "us_comp", "tnx_d5_z", "tnx_d20_z", "dxy_r20_z", "hyg_tlt_r20_z",
    "uso_r20_z", "cny_r20_z", "qqq_spy_r20_z", "us_lead_r3_z", "us_lead_r20_z", "us_short_z20",
    "bench_r5_z", "bench_r20_z", "div_vs_semi_r5_z", "div_vs_semi_r20_z",
    "broad_r5_z", "broad_r20_z", "broad_vol20_z", "huijin_z20",
    "peer_r5_z", "peer_lag_5d_z", "alpha_sec_20d_z",
    "self_s5", "self_s20", "self_r60_z", "rsi_centered",
    "vol_z20", "clv_wick", "vwap5_z", "tom_flag",
]

CURATED_PASSIVE_MLCC: list[str] = [
    "us_comp", "tnx_d5_z", "tnx_d20_z", "dxy_r20_z", "hyg_tlt_r20_z",
    "cny_r20_z", "qqq_spy_r20_z", "us_lead_r3_z", "us_lead_r20_z", "us_short_z20",
    "bench_r5_z", "bench_r20_z", "div_vs_semi_r5_z", "div_vs_semi_r20_z",
    "broad_r5_z", "broad_r20_z", "huijin_z20",
    "peer_r5_z", "peer_lag_5d_z", "alpha_sec_20d_z",
    "self_s5", "self_s20", "self_r60_z", "rsi_centered",
    "vol_z20", "clv_wick", "vwap5_z", "tom_flag",
]

CANDIDATE_PANELS: dict[str, dict[str, Any]] = {
    "cn_sw_qqq": {
        "archetype_out": "cn_ai_software_cloud",
        "label": "原型 H · A 股国产信创软件、华为鸿蒙昇腾生态与边缘云计算族（常山北明 / 网宿科技）",
        "short_label": "信创软件云计算族",
        "curated_features": CURATED_SOFTWARE_CLOUD,
        "targets": [
            {"slug": "changshan", "symbol": "000158.SZ", "bench": "512720.SS", "broad": "000001.SS", "us_lead": "QQQ", "peers": ("300339.SZ", "002261.SZ", "301236.SZ", "600536.SS")},
            {"slug": "wangsu", "symbol": "300017.SZ", "bench": "512720.SS", "broad": "000001.SS", "us_lead": "QQQ", "peers": ("300383.SZ", "300738.SZ", "300442.SZ", "000158.SZ")},
        ],
        "extra_peers": [
            {"slug": "_peer_300339", "symbol": "300339.SZ", "bench": "512720.SS", "broad": "000001.SS", "us_lead": "QQQ", "peers": ("000158.SZ", "002261.SZ", "301236.SZ")},
            {"slug": "_peer_002261", "symbol": "002261.SZ", "bench": "512720.SS", "broad": "000001.SS", "us_lead": "QQQ", "peers": ("000158.SZ", "300339.SZ", "301236.SZ")},
            {"slug": "_peer_301236", "symbol": "301236.SZ", "bench": "512720.SS", "broad": "000001.SS", "us_lead": "QQQ", "peers": ("000158.SZ", "300339.SZ", "002261.SZ")},
            {"slug": "_peer_600536", "symbol": "600536.SS", "bench": "512720.SS", "broad": "000001.SS", "us_lead": "QQQ", "peers": ("000158.SZ", "300339.SZ", "688111.SS")},
            {"slug": "_peer_688111", "symbol": "688111.SS", "bench": "512720.SS", "broad": "000001.SS", "us_lead": "QQQ", "peers": ("600536.SS", "000158.SZ", "300339.SZ")},
            {"slug": "_peer_300383", "symbol": "300383.SZ", "bench": "512720.SS", "broad": "000001.SS", "us_lead": "QQQ", "peers": ("300017.SZ", "300738.SZ", "300442.SZ")},
            {"slug": "_peer_300738", "symbol": "300738.SZ", "bench": "512720.SS", "broad": "000001.SS", "us_lead": "QQQ", "peers": ("300017.SZ", "300383.SZ", "300442.SZ")},
            {"slug": "_peer_300442", "symbol": "300442.SZ", "bench": "512720.SS", "broad": "000001.SS", "us_lead": "QQQ", "peers": ("300017.SZ", "300383.SZ", "300738.SZ")},
        ],
    },
    "cn_sw_igv": {
        "archetype_out": "cn_ai_software_cloud",
        "label": "原型 H · A 股国产信创软件、华为鸿蒙昇腾生态与边缘云计算族（常山北明 / 网宿科技）",
        "short_label": "信创软件云计算族",
        "curated_features": CURATED_SOFTWARE_CLOUD,
        "targets": [
            {"slug": "changshan", "symbol": "000158.SZ", "bench": "512720.SS", "broad": "000001.SS", "us_lead": "IGV", "peers": ("300339.SZ", "002261.SZ", "301236.SZ", "600536.SS")},
            {"slug": "wangsu", "symbol": "300017.SZ", "bench": "512720.SS", "broad": "000001.SS", "us_lead": "IGV", "peers": ("300383.SZ", "300738.SZ", "300442.SZ", "000158.SZ")},
        ],
        "extra_peers": [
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
    "ev_robo_tsla": {
        "archetype_out": "ev_robotics_auto",
        "label": "原型 I · 特斯拉链 · 新能源汽车热管理与人形机器人机电执行器族（三花智控）",
        "short_label": "特斯拉链汽零机器人族",
        "curated_features": CURATED_EV_ROBOTICS,
        "targets": [
            {"slug": "sanhua", "symbol": "002050.SZ", "bench": "515700.SS", "broad": "000001.SS", "us_lead": "TSLA", "peers": ("601689.SS", "002126.SZ", "300124.SZ", "603728.SS")},
        ],
        "extra_peers": [
            {"slug": "_peer_601689", "symbol": "601689.SS", "bench": "515700.SS", "broad": "000001.SS", "us_lead": "TSLA", "peers": ("002050.SZ", "002126.SZ", "603305.SS")},
            {"slug": "_peer_002126", "symbol": "002126.SZ", "bench": "515700.SS", "broad": "000001.SS", "us_lead": "TSLA", "peers": ("002050.SZ", "601689.SS", "603305.SS")},
            {"slug": "_peer_300124", "symbol": "300124.SZ", "bench": "515700.SS", "broad": "000001.SS", "us_lead": "TSLA", "peers": ("002050.SZ", "601689.SS", "603728.SS")},
            {"slug": "_peer_603728", "symbol": "603728.SS", "bench": "515700.SS", "broad": "000001.SS", "us_lead": "TSLA", "peers": ("002050.SZ", "688017.SS", "002472.SZ")},
            {"slug": "_peer_002472", "symbol": "002472.SZ", "bench": "515700.SS", "broad": "000001.SS", "us_lead": "TSLA", "peers": ("002050.SZ", "601689.SS", "688017.SS")},
            {"slug": "_peer_688017", "symbol": "688017.SS", "bench": "515700.SS", "broad": "000001.SS", "us_lead": "TSLA", "peers": ("002050.SZ", "603728.SS", "002472.SZ")},
            {"slug": "_peer_603305", "symbol": "603305.SS", "bench": "515700.SS", "broad": "000001.SS", "us_lead": "TSLA", "peers": ("601689.SS", "002050.SZ", "002126.SZ")},
        ],
    },
    "passive_mlcc": {
        "archetype_out": "passive_components",
        "label": "原型 J · 高端被动元器件与 MLCC 涨价景气周期族（风华高科）",
        "short_label": "被动元件MLCC族",
        "curated_features": CURATED_PASSIVE_MLCC,
        "targets": [
            {"slug": "fenghua", "symbol": "000636.SZ", "bench": "512480.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("300408.SZ", "002138.SZ", "600563.SS", "002859.SZ")},
        ],
        "extra_peers": [
            {"slug": "_peer_300408", "symbol": "300408.SZ", "bench": "512480.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("000636.SZ", "002138.SZ", "002859.SZ")},
            {"slug": "_peer_002138", "symbol": "002138.SZ", "bench": "512480.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("000636.SZ", "300408.SZ", "600563.SS")},
            {"slug": "_peer_600563", "symbol": "600563.SS", "bench": "512480.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("000636.SZ", "002138.SZ", "300408.SZ")},
            {"slug": "_peer_002859", "symbol": "002859.SZ", "bench": "512480.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("000636.SZ", "300408.SZ", "002138.SZ")},
        ],
    },
    "fenghua_apple_panel": {
        "archetype_out": "apple_consumer_electronics",
        "label": "风华高科 · 果链消费电子基准对照",
        "short_label": "果链基准对照",
        "curated_features": CURATED_PASSIVE_MLCC,
        "targets": [
            {"slug": "fenghua", "symbol": "000636.SZ", "bench": "515880.SS", "broad": "000001.SS", "us_lead": "AAPL", "peers": ("300408.SZ", "002138.SZ", "002384.SZ", "002475.SZ")},
        ],
        "extra_peers": [],
    },
    "reuse_audit_panel": {
        "archetype_out": "reuse_audit",
        "label": "复用现有原型审计（赛微电子 -> tech_high_beta / 国际复材 -> fiberglass_new_materials）",
        "short_label": "复用审计",
        "curated_features": CURATED_PASSIVE_MLCC,
        "targets": [
            {"slug": "saiwei", "symbol": "300456.SZ", "bench": "512480.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("688981.SS", "688396.SS", "002156.SZ", "600584.SS")},
            {"slug": "guojifucai", "symbol": "301526.SZ", "bench": "510300.SS", "broad": "000001.SS", "us_lead": "SOXX", "peers": ("600176.SS", "002080.SZ", "600183.SS")},
        ],
        "extra_peers": [],
    },
}

LOSS_PROFILES: dict[str, dict[str, Any]] = {
    "dual_swing_5d": {
        "style": "dual_swing_5d",
        "w_r5": 0.50, "w_r10": 0.30, "w_r20": 0.20,
        "w_rank": 0.45, "rank_horizon": 5, "rank_thr": 0.015,
        "w_swing": 0.50, "w_pnl": 0.60, "turn_pen": 0.11,
    },
    "balanced_swing_trend": {
        "style": "balanced_swing_trend",
        "w_r5": 0.40, "w_r10": 0.35, "w_r20": 0.25,
        "w_rank": 0.40, "rank_horizon": 5, "rank_thr": 0.015,
        "w_swing": 0.45, "w_pnl": 0.75, "turn_pen": 0.16,
    },
    "cyclical_trend_20d": {
        "style": "cyclical_trend_20d",
        "w_r5": 0.28, "w_r10": 0.37, "w_r20": 0.35,
        "w_rank": 0.35, "rank_horizon": 10, "rank_thr": 0.018,
        "w_swing": 0.38, "w_pnl": 0.85, "turn_pen": 0.20,
    },
}

THRESHOLDS: list[tuple[str, float, float]] = [
    ("q82_90", 0.82, 0.90),
    ("q85_88", 0.85, 0.88),
    ("q85_93", 0.85, 0.93),
    ("q78_95", 0.78, 0.95),
]


def export_arena_dataset(out_path: Path) -> None:
    from forecast_log.db import get_series
    from forecast_log.stock_signals import (
        _closed_rows_from_series,
        all_required_stock_symbols,
    )
    from train_sector_archetypes import (
        _log_ret,
        _std_pop,
        build_symbol_feature_panel,
    )

    syms = set(all_required_stock_symbols()) | {
        "USO", "TLT", "CNY=X", "510880.SS", "512480.SS", "515880.SS",
        "512170.SS", "510300.SS", "512720.SS", "515700.SS", "TSLA", "IGV",
        "AAPL", "QQQ", "SPY", "SOXX", "MU",
    }
    for pdef in CANDIDATE_PANELS.values():
        for item in pdef["targets"] + pdef["extra_peers"]:
            syms.add(item["symbol"])
            syms.add(item["bench"])
            syms.add(item["broad"])
            syms.add(item["us_lead"])
            syms.update(item["peers"])

    rows_by_sym: dict[str, list[dict[str, Any]]] = {}
    for sym in sorted(syms):
        ser = get_series(ROOT, sym)
        rows = _closed_rows_from_series(ser) if ser else []
        if rows:
            rows_by_sym[sym] = rows

    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {
        "feature_names": list(FEATURE_NAMES),
        "panels": {},
    }

    for pname, pdef in CANDIDATE_PANELS.items():
        buckets: dict[str, list[np.ndarray]] = {
            k: []
            for k in (
                "X", "dates", "tdates5", "tdates10", "tdates20", "slugs", "is_target",
                "closes", "sig20",
                "ret_1d_c", "ret_5d_c", "ret_10d_c", "ret_20d_c", "min_dd_5d_c", "min_dd_10d_c",
            )
        }
        items = [(t, True) for t in pdef["targets"]] + [(p, False) for p in pdef["extra_peers"]]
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
                is_hk=False,
            )
            if not panel or panel.get("n", 0) == 0:
                continue

            closed = rows_by_sym.get(spec["symbol"]) or []
            c_dates = [r["date"] for r in closed]
            c_closes = [float(r["close"]) for r in closed]
            date_to_idx = {d: i for i, d in enumerate(c_dates)}
            n_c = len(c_dates)

            c_prev = [float("nan")] + c_closes[:-1]
            r1_p = _log_ret(c_prev, 1)
            sig20_full = [0.025] * n_c
            for i in range(7, n_c):
                rw = [r1_p[j] for j in range(max(2, i - 19), i + 1) if math.isfinite(r1_p[j])]
                if len(rw) >= 5:
                    sig20_full[i] = max(_std_pop(rw), 0.005)

            p_dates = panel["dates"]
            p_X = panel["X"]
            keep_rows: list[int] = []
            td5, td10, td20 = [], [], []
            cl_l, s20_l, r1_l, r5_l, r10_l, r20_l, dd5_l, dd10_l = [], [], [], [], [], [], [], []

            for k_row in range(len(p_dates)):
                d_iso = str(p_dates[k_row])
                idx = date_to_idx.get(d_iso)
                if idx is None or idx + 5 >= n_c:
                    continue
                b0 = c_closes[idx]
                if not (math.isfinite(b0) and b0 > 0.0):
                    continue
                win5 = c_closes[idx + 1 : idx + 6]
                if any((not math.isfinite(v) or v <= 0.0) for v in win5):
                    continue

                r1 = c_closes[idx + 1] / b0 - 1.0
                r5 = c_closes[idx + 5] / b0 - 1.0
                if idx + 10 < n_c and math.isfinite(c_closes[idx + 10]) and c_closes[idx + 10] > 0.0:
                    r10 = c_closes[idx + 10] / b0 - 1.0
                    t10 = c_dates[idx + 10]
                    win10 = [v for v in c_closes[idx + 1 : idx + 11] if math.isfinite(v) and v > 0]
                    dd10 = min(win10) / b0 - 1.0
                else:
                    r10, t10, dd10 = r5, c_dates[idx + 5], min(win5) / b0 - 1.0

                if idx + 20 < n_c and math.isfinite(c_closes[idx + 20]) and c_closes[idx + 20] > 0.0:
                    r20 = c_closes[idx + 20] / b0 - 1.0
                    t20 = c_dates[idx + 20]
                else:
                    r20, t20 = r10, t10

                keep_rows.append(k_row)
                td5.append(c_dates[idx + 5])
                td10.append(t10)
                td20.append(t20)
                cl_l.append(b0)
                s20_l.append(sig20_full[idx])
                r1_l.append(r1)
                r5_l.append(r5)
                r10_l.append(r10)
                r20_l.append(r20)
                dd5_l.append(min(win5) / b0 - 1.0)
                dd10_l.append(dd10)

            cnt = len(keep_rows)
            if cnt == 0:
                continue
            kr = np.array(keep_rows, dtype=np.int64)
            stock_counts[spec["slug"]] = cnt
            buckets["X"].append(p_X[kr])
            buckets["dates"].append(p_dates[kr])
            buckets["tdates5"].append(np.array(td5, dtype="U10"))
            buckets["tdates10"].append(np.array(td10, dtype="U10"))
            buckets["tdates20"].append(np.array(td20, dtype="U10"))
            buckets["slugs"].append(np.full(cnt, spec["slug"], dtype="U24"))
            buckets["is_target"].append(np.full(cnt, 1 if is_tgt else 0, dtype=np.int8))
            buckets["closes"].append(np.array(cl_l, dtype=np.float32))
            buckets["sig20"].append(np.array(s20_l, dtype=np.float32))
            buckets["ret_1d_c"].append(np.array(r1_l, dtype=np.float32))
            buckets["ret_5d_c"].append(np.array(r5_l, dtype=np.float32))
            buckets["ret_10d_c"].append(np.array(r10_l, dtype=np.float32))
            buckets["ret_20d_c"].append(np.array(r20_l, dtype=np.float32))
            buckets["min_dd_5d_c"].append(np.array(dd5_l, dtype=np.float32))
            buckets["min_dd_10d_c"].append(np.array(dd10_l, dtype=np.float32))

        for k, vlist in buckets.items():
            arrays[f"{pname}__{k}"] = np.concatenate(vlist, axis=0)
        meta["panels"][pname] = {
            "archetype_out": pdef["archetype_out"],
            "label": pdef["label"],
            "short_label": pdef["short_label"],
            "curated_features": pdef["curated_features"],
            "target_slugs": [t["slug"] for t in pdef["targets"]],
            "stock_counts": stock_counts,
            "total_rows": int(arrays[f"{pname}__X"].shape[0]),
        }
        print(f"[export-arena] {pname:22s}: {arrays[f'{pname}__X'].shape[0]:6d} rows | targets={stock_counts}", flush=True)

    # Embed existing frozen sector_archetypes.json so Colab GPU needs only 1 npz upload!
    existing_model_path = ROOT / "src" / "forecast_log" / "models" / "sector_archetypes.json"
    meta["existing_sector_archetypes"] = json.loads(existing_model_path.read_text(encoding="utf-8"))
    arrays["meta_json"] = np.array(json.dumps(meta, ensure_ascii=False))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    print(f"[export-arena] saved -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)", flush=True)


# ------------------------------------------------------------------
# Portable Training & Windowed Evaluation (Self-Contained for Colab)
# ------------------------------------------------------------------

def _standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-5, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32)


def _multi_horizon_targets(
    ret5: np.ndarray, ret10: np.ndarray, ret20: np.ndarray,
    dd5: np.ndarray, dd10: np.ndarray, sig20: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s20 = np.maximum(sig20.astype(np.float64), 0.006)
    d5 = math.sqrt(5.0) * s20
    d10 = math.sqrt(10.0) * s20
    d20 = math.sqrt(20.0) * s20
    r5z = np.clip((ret5.astype(np.float64) - FEE_RT) / d5, -3.2, 3.2).astype(np.float32)
    r10z = np.clip((ret10.astype(np.float64) - FEE_RT) / d10, -3.2, 3.2).astype(np.float32)
    r20z = np.clip((ret20.astype(np.float64) - FEE_RT) / d20, -3.2, 3.2).astype(np.float32)
    dd5z = np.clip(dd5.astype(np.float64) / d5, -3.2, 0.5).astype(np.float32)
    dd10z = np.clip(dd10.astype(np.float64) / d10, -3.2, 0.5).astype(np.float32)
    return r5z, r10z, r20z, dd5z, dd10z


def _fit_v21_ridge(
    Xs: np.ndarray,
    r5z: np.ndarray, r10z: np.ndarray, r20z: np.ndarray,
    dd5z: np.ndarray, dd10z: np.ndarray,
    sample_w: np.ndarray,
    prof: dict[str, Any],
    l2_alpha: float = 180.0,
) -> tuple[np.ndarray, float, np.ndarray, float]:
    r5a = np.where(r5z < 0.0, 1.45 * r5z, r5z)
    r10a = np.where(r10z < 0.0, 1.35 * r10z, r10z)
    r20a = np.where(r20z < 0.0, 1.25 * r20z, r20z)

    y_buy = (prof["w_r5"] * r5a + prof["w_r10"] * r10a + prof["w_r20"] * r20a + 0.15 * dd5z).astype(np.float64)
    y_buy -= np.average(y_buy, weights=sample_w)
    y_sell = -(0.25 * r5z + 0.35 * r10z + 0.40 * r20z + 0.15 * dd10z).astype(np.float64)
    y_sell -= np.average(y_sell, weights=sample_w)

    w = sample_w.astype(np.float64)
    Xd = Xs.astype(np.float64)
    Xw = Xd * w[:, None]
    A = Xw.T @ Xd + float(l2_alpha) * np.eye(Xs.shape[1], dtype=np.float64)

    cb = np.linalg.solve(A, Xw.T @ y_buy)
    cb = (cb / max(float(np.std(Xd @ cb)), 1e-6)).astype(np.float32)
    bb = float(-np.mean(Xd @ cb))

    cs = np.linalg.solve(A, Xw.T @ y_sell)
    cs = (cs / max(float(np.std(Xd @ cs)), 1e-6)).astype(np.float32)
    bs = float(-np.mean(Xd @ cs))
    return cb, bb, cs, bs


def _fit_v21_mlp_gpu(
    Xs_tr: np.ndarray, dates_tr: np.ndarray, slugs_tr: np.ndarray,
    ret1_tr: np.ndarray, ret5_tr: np.ndarray, ret10_tr: np.ndarray, ret20_tr: np.ndarray,
    r5z: np.ndarray, r10z: np.ndarray, r20z: np.ndarray,
    dd5z: np.ndarray, dd10z: np.ndarray, sample_w: np.ndarray,
    prof: dict[str, Any], *,
    n_seeds: int = 5, hidden1: int = 24, hidden2: int = 12,
    epochs: int = 100, lr: float = 2.2e-3, weight_decay: float = 3.5e-2,
    dropout: float = 0.25, device_str: str = "auto",
) -> list[dict[str, np.ndarray]]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str)
    _, d_in = Xs_tr.shape
    X_t = torch.tensor(np.clip(Xs_tr, -4.0, 4.0), dtype=torch.float32, device=device)

    t0_t = torch.tensor(prof["w_r5"] * r5z + prof["w_r10"] * r10z + prof["w_r20"] * r20z, dtype=torch.float32, device=device)
    t1_t = torch.tensor(0.55 * r10z + 0.45 * r20z, dtype=torch.float32, device=device)
    t2_t = torch.tensor(0.60 * r5z + 0.40 * dd5z, dtype=torch.float32, device=device)
    t3_t = torch.tensor(-(0.25 * r5z + 0.35 * r10z + 0.40 * r20z + 0.15 * dd10z), dtype=torch.float32, device=device)
    r20z_t = torch.tensor(r20z, dtype=torch.float32, device=device)

    net5_t = torch.tensor(np.clip(ret5_tr - FEE_RT, -0.25, 0.25), dtype=torch.float32, device=device)
    ret1_t = torch.tensor(np.clip(ret1_tr, -0.12, 0.12), dtype=torch.float32, device=device)
    sw_t = torch.tensor(sample_w, dtype=torch.float32, device=device)

    rh = prof["rank_horizon"]
    rank_ret_np = ret5_tr if rh == 5 else (ret10_tr if rh == 10 else ret20_tr)
    rank_net_t = torch.tensor(rank_ret_np - FEE_RT, dtype=torch.float32, device=device)
    rank_thr = float(prof["rank_thr"])
    pos_idx_all = torch.where(rank_net_t > rank_thr)[0]
    neg_idx_all = torch.where(rank_net_t < -rank_thr)[0]

    stock_seqs: list[torch.Tensor] = []
    stock_weights: list[float] = []
    for sl in np.unique(slugs_tr):
        idxs = np.where(slugs_tr == sl)[0]
        if len(idxs) < 40:
            continue
        idxs_sorted = idxs[np.argsort(dates_tr[idxs])]
        stock_seqs.append(torch.tensor(idxs_sorted, dtype=torch.long, device=device))
        stock_weights.append(float(np.mean(sample_w[idxs_sorted])))
    sw_seq_sum = max(sum(stock_weights), 1e-6)

    class CompactEVMLP(nn.Module):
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

    nets_out: list[dict[str, np.ndarray]] = []
    for seed_idx in range(n_seeds):
        seed = 20261224 + seed_idx * 173
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        model = CompactEVMLP().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr * 1.4, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

        model.train()
        for ep in range(epochs):
            xb = X_t + (0.06 * torch.randn_like(X_t) if ep < int(epochs * 0.85) else 0.0)
            out = model(xb)

            e0 = F.smooth_l1_loss(out[:, 0], t0_t, reduction="none", beta=0.75)
            w0 = torch.where((t0_t < 0.0) & (out[:, 0] > 0.0), 2.3, 1.0)
            e1 = F.smooth_l1_loss(out[:, 1], t1_t, reduction="none", beta=0.75)
            w1 = torch.where((t1_t < 0.0) & (out[:, 1] > 0.0), 1.9, 1.0)
            e2 = F.smooth_l1_loss(out[:, 2], t2_t, reduction="none", beta=0.75)
            e3 = F.smooth_l1_loss(out[:, 3], t3_t, reduction="none", beta=0.75)
            w3 = torch.where((r20z_t > 0.15) & (out[:, 3] > 0.0), 2.2, 1.0)

            loss_reg = (
                (e0 * w0 * sw_t).mean()
                + 0.65 * (e1 * w1 * sw_t).mean()
                + 0.45 * (e2 * sw_t).mean()
                + 0.65 * (e3 * w3 * sw_t).mean()
            )

            buy_sc = 0.55 * out[:, 0] + 0.30 * out[:, 1] + 0.15 * out[:, 2]
            sell_sc = out[:, 3]
            b_norm = (buy_sc - buy_sc.mean()) / buy_sc.std().clamp_min(0.25)
            s_norm = (sell_sc - sell_sc.mean()) / sell_sc.std().clamp_min(0.25)

            loss_rank = torch.tensor(0.0, device=device)
            if prof["w_rank"] > 0 and pos_idx_all.numel() >= 16 and neg_idx_all.numel() >= 16:
                p_sub = pos_idx_all[torch.randperm(pos_idx_all.numel(), device=device)[:256]]
                n_sub = neg_idx_all[torch.randperm(neg_idx_all.numel(), device=device)[:256]]
                p_sc = b_norm[p_sub]
                n_sc = b_norm[n_sub]
                k_hard = min(96, max(16, n_sc.numel() // 2))
                hard_neg = torch.topk(n_sc, k_hard).values
                loss_rank = F.softplus(0.40 - (p_sc.unsqueeze(1) - hard_neg.unsqueeze(0))).mean()

            g_entry = torch.sigmoid(2.2 * (b_norm - 0.85))
            gw = g_entry * sw_t
            gw_sum = gw.sum() + 1.0
            ev_sel = (gw * net5_t).sum() / gw_sum
            down_sel = torch.sqrt((gw * F.relu(-net5_t).pow(2)).sum() / gw_sum + 1e-5)
            loss_swing = -(ev_sel / (down_sel + 0.012)) + 0.25 * (g_entry.mean() - 0.16).pow(2)

            loss_pnl = torch.tensor(0.0, device=device)
            if stock_seqs and prof["w_pnl"] > 0.0:
                net_edge = b_norm - s_norm
                pnl_acc = torch.tensor(0.0, device=device)
                t_pen = float(prof["turn_pen"])
                for seq_idx, seq_w in zip(stock_seqs, stock_weights):
                    edge_s = net_edge[seq_idx]
                    r1_s = ret1_t[seq_idx]
                    pos_s = torch.sigmoid(2.2 * edge_s)
                    turn_s = torch.abs(pos_s[1:] - pos_s[:-1])
                    strat_r = pos_s[:-1] * r1_s[:-1] - FEE_ONE_WAY * turn_s
                    pos_cent = pos_s[:-1] - pos_s[:-1].mean().detach()
                    alpha_r = pos_cent * r1_s[:-1] - FEE_ONE_WAY * turn_s
                    sh_tot = strat_r.mean() / (strat_r.std() + 1e-4)
                    sh_alp = alpha_r.mean() / (alpha_r.std() + 1e-4)
                    pnl_acc = pnl_acc + (seq_w / sw_seq_sum) * (-(0.55 * sh_tot + 0.45 * sh_alp) + t_pen * turn_s.mean())
                loss_pnl = pnl_acc

            loss = loss_reg + prof["w_rank"] * loss_rank + prof["w_swing"] * loss_swing + prof["w_pnl"] * loss_pnl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            tr_out = model(X_t).cpu().numpy()
        tr_buy = 0.55 * tr_out[:, 0] + 0.30 * tr_out[:, 1] + 0.15 * tr_out[:, 2]
        tr_sell = tr_out[:, 3]
        buy_mu, buy_sd = float(np.mean(tr_buy)), max(float(np.std(tr_buy)), 1e-5)
        sell_mu, sell_sd = float(np.mean(tr_sell)), max(float(np.std(tr_sell)), 1e-5)

        sd_dict = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
        nets_out.append({
            "W1": sd_dict["fc1.weight"].T, "b1": sd_dict["fc1.bias"],
            "W2": sd_dict["fc2.weight"].T, "b2": sd_dict["fc2.bias"],
            "W3": sd_dict["fc3.weight"].T, "b3": sd_dict["fc3.bias"],
            "buy_mu": np.float32(buy_mu), "buy_sd": np.float32(buy_sd),
            "sell_mu": np.float32(sell_mu), "sell_sd": np.float32(sell_sd),
        })
    return nets_out


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _eval_mlp_bag(Xs: np.ndarray, nets: list[dict[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    Xc = np.clip(Xs, -4.0, 4.0)
    b_preds, s_preds = [], []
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


def _infer_saved_model_oos(arch_obj: dict[str, Any], X_full: np.ndarray, dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(dates)
    b_sc = np.full(n, np.nan, dtype=np.float64)
    s_sc = np.full(n, np.nan, dtype=np.float64)
    X_sub = X_full[:, arch_obj["feature_indices"]]
    folds = arch_obj["folds"]
    alpha = float(arch_obj.get("alpha_linear", 1.0))
    lcb = float(arch_obj.get("lcb_lambda", 0.0))

    for fk in sorted(k for k in folds.keys() if k != "live"):
        yr = int(fk)
        m = (dates >= f"{yr}-01-01") & (dates < f"{yr + 1}-01-01")
        if not np.any(m):
            continue
        fobj = folds[fk]
        mu = np.array(fobj["scaler_mean"], dtype=np.float64)
        sd = np.array(fobj["scaler_std"], dtype=np.float64)
        Xs = (X_sub[m].astype(np.float64) - mu) / sd
        lin_b = Xs @ np.array(fobj["ridge_buy_w"], dtype=np.float64) + float(fobj["ridge_buy_b"])
        lin_s = Xs @ np.array(fobj["ridge_sell_w"], dtype=np.float64) + float(fobj["ridge_sell_b"])
        nets_raw = fobj.get("mlp_nets") or []
        if nets_raw and alpha < 0.999:
            nets_np = [{
                "W1": np.array(nt["W1"], dtype=np.float64), "b1": np.array(nt["b1"], dtype=np.float64),
                "W2": np.array(nt["W2"], dtype=np.float64), "b2": np.array(nt["b2"], dtype=np.float64),
                "W3": np.array(nt["W3"], dtype=np.float64), "b3": np.array(nt["b3"], dtype=np.float64),
                "buy_mu": float(nt["buy_mu"]), "buy_sd": float(nt["buy_sd"]),
                "sell_mu": float(nt["sell_mu"]), "sell_sd": float(nt["sell_sd"]),
            } for nt in nets_raw]
            mb, mbsd, ms, mssd = _eval_mlp_bag(Xs, nets_np)
            b_sc[m] = alpha * lin_b + (1.0 - alpha) * (mb - lcb * mbsd)
            s_sc[m] = alpha * lin_s + (1.0 - alpha) * (ms - lcb * mssd)
        else:
            b_sc[m] = lin_b
            s_sc[m] = lin_s
    return b_sc, s_sc


def _eval_stock_window(
    dates_s: np.ndarray, closes_s: np.ndarray, ret5_s: np.ndarray,
    buy_flags: np.ndarray, sell_flags: np.ndarray, win_mask: np.ndarray,
) -> dict[str, Any]:
    idx_oos = np.where(win_mask)[0]
    if len(idx_oos) < 5:
        return {"n_obs": int(len(idx_oos)), "swing": None, "b2s": None, "bh": None}

    swing_nets: list[float] = []
    last_i = -999
    for idx in idx_oos:
        if buy_flags[idx] == 1 and (idx - last_i) >= HORIZON:
            r5 = float(ret5_s[idx])
            if math.isfinite(r5):
                swing_nets.append(r5 - FEE_RT)
                last_i = int(idx)

    r5_all = ret5_s[idx_oos]
    r5_all = r5_all[np.isfinite(r5_all)]
    rand_net = float(np.mean(r5_all) - FEE_RT) if len(r5_all) else 0.0

    d0, d1 = str(dates_s[idx_oos[0]]), str(dates_s[idx_oos[-1]])
    yr_span = max(0.25, (datetime.fromisoformat(d1) - datetime.fromisoformat(d0)).days / 365.25)
    bh_mult = float(closes_s[idx_oos[-1]] / closes_s[idx_oos[0]]) if closes_s[idx_oos[0]] > 0 else 1.0
    bh_cagr = (bh_mult ** (1.0 / yr_span) - 1.0) * 100.0 if bh_mult > 0 else -100.0

    n_sw = len(swing_nets)
    if n_sw > 0:
        arr = np.array(swing_nets, dtype=np.float64)
        ev_pct = float(np.mean(arr) * 100.0)
        alpha_pct = float((np.mean(arr) - rand_net) * 100.0)
        sd_sw = float(np.std(arr, ddof=1)) if n_sw > 1 else 0.0
        tr = float((np.mean(arr) - rand_net) / (sd_sw / math.sqrt(n_sw))) if sd_sw > 1e-9 else 0.0
        sum_w = float(np.sum(arr[arr > 0.0]))
        sum_l = float(-np.sum(arr[arr <= 0.0]))
        pf = (sum_w / sum_l) if sum_l > 1e-9 else (9.99 if sum_w > 0 else 0.0)
        eq = 1.0
        for r in arr:
            eq *= max(0.05, 1.0 + float(r))
        sw_end_wan = 10.0 * eq
        sw_cagr = (eq ** (1.0 / yr_span) - 1.0) * 100.0 if eq > 0 else -100.0
        c5_wr = float(np.mean(arr > 0.0) * 100.0)
    else:
        ev_pct, alpha_pct, tr, pf, sw_end_wan, sw_cagr, c5_wr = 0.0, -rand_net * 100.0, 0.0, 0.0, 10.0, 0.0, 0.0

    in_pos = False
    entry_px = 0.0
    b2s_eq = 1.0
    b2s_trades: list[float] = []
    daily_eq = [1.0]
    hold_days = 0
    prev_c = float(closes_s[idx_oos[0]])

    for idx in idx_oos:
        cur_c = float(closes_s[idx])
        if in_pos and prev_c > 0 and cur_c > 0:
            daily_eq.append(daily_eq[-1] * (cur_c / prev_c))
            hold_days += 1
        else:
            daily_eq.append(daily_eq[-1])
        if not in_pos and buy_flags[idx] == 1 and cur_c > 0:
            in_pos = True
            entry_px = cur_c
            daily_eq[-1] *= (1.0 - FEE_ONE_WAY)
        elif in_pos and sell_flags[idx] == 1 and cur_c > 0:
            net_tr = (cur_c / entry_px) * (1.0 - FEE_RT) - 1.0
            b2s_trades.append(net_tr)
            b2s_eq *= max(0.05, 1.0 + net_tr)
            daily_eq[-1] *= (1.0 - FEE_ONE_WAY)
            in_pos = False
            entry_px = 0.0
        prev_c = cur_c

    if in_pos and entry_px > 0 and prev_c > 0:
        net_tr = (prev_c / entry_px) * (1.0 - FEE_RT) - 1.0
        b2s_trades.append(net_tr)
        b2s_eq *= max(0.05, 1.0 + net_tr)
        daily_eq[-1] *= (1.0 - FEE_ONE_WAY)

    eq_arr = np.array(daily_eq, dtype=np.float64)
    peaks = np.maximum.accumulate(eq_arr)
    mdd_pct = float(np.min(eq_arr / np.maximum(peaks, 1e-9) - 1.0) * 100.0)
    dr = eq_arr[1:] / np.maximum(eq_arr[:-1], 1e-9) - 1.0
    b2s_sharpe = float((np.mean(dr) / np.std(dr)) * math.sqrt(252.0)) if np.std(dr) > 1e-9 else 0.0
    b2s_end_wan = 10.0 * b2s_eq
    b2s_cagr = (b2s_eq ** (1.0 / yr_span) - 1.0) * 100.0 if b2s_eq > 0 else -100.0
    b2s_wr = float(np.mean(np.array(b2s_trades) > 0.0) * 100.0) if b2s_trades else 0.0

    return {
        "n_obs": int(len(idx_oos)),
        "yr_span": round(yr_span, 2),
        "bh": {"end_wan": round(10.0 * bh_mult, 2), "cagr_pct": round(bh_cagr, 2)},
        "swing": {
            "trades": n_sw, "ev_pct": round(ev_pct, 3), "rand_ev_pct": round(rand_net * 100.0, 3),
            "alpha_pct": round(alpha_pct, 3), "t_vs_rand": round(tr, 2),
            "c5_wr_pct": round(c5_wr, 1), "pf": round(min(pf, 9.99), 2),
            "end_wan": round(sw_end_wan, 2), "cagr_pct": round(sw_cagr, 2),
            "raw_nets": swing_nets,
        },
        "b2s": {
            "trades": len(b2s_trades), "win_rate_pct": round(b2s_wr, 1),
            "end_wan": round(b2s_end_wan, 2), "cagr_pct": round(b2s_cagr, 2),
            "excess_vs_bh_cagr": round(b2s_cagr - bh_cagr, 2),
            "sharpe": round(b2s_sharpe, 2), "mdd_pct": round(mdd_pct, 1),
            "hold_ratio_pct": round(100.0 * hold_days / max(1, len(idx_oos)), 1),
        },
    }


def _eval_scores_window(
    b_scores: np.ndarray, s_scores: np.ndarray,
    dates: np.ndarray, slugs: np.ndarray, is_target: np.ndarray,
    closes: np.ndarray, ret5: np.ndarray,
    *, buy_q: float, sell_q: float,
    win_start: str = "2022-01-01", win_end: str = "2099-12-31",
    target_filter: set[str] | None = None, min_hist: int = 30,
) -> dict[str, Any]:
    """Causal expanding quantile history from 2022-01-01, evaluated strictly inside [win_start, win_end)."""
    n = len(b_scores)
    buy_flag = np.zeros(n, dtype=np.int8)
    sell_flag = np.zeros(n, dtype=np.int8)

    per_stock: dict[str, Any] = {}
    pooled_sw, pooled_rand, b2s_cagrs, b2s_sh, b2s_ex, bh_cagrs, sw_cagrs, b2s_wans = (
        [], [], [], [], [], [], [], []
    )

    tgt_slugs = sorted(set(slugs[(is_target == 1) & np.isfinite(b_scores)].tolist()))
    if target_filter is not None:
        tgt_slugs = [s for s in tgt_slugs if s in target_filter]

    for sl in tgt_slugs:
        idxs = np.where(slugs == sl)[0]
        idxs = idxs[np.argsort(dates[idxs])]
        b_hist, s_hist = [], []
        for idx in idxs:
            bv, sv = float(b_scores[idx]), float(s_scores[idx])
            if not (math.isfinite(bv) and math.isfinite(sv)):
                continue
            b_hist.append(bv)
            s_hist.append(sv)
            if len(b_hist) >= min_hist:
                if bv >= float(np.quantile(b_hist, buy_q)):
                    buy_flag[idx] = 1
                elif sv >= float(np.quantile(s_hist, sell_q)):
                    sell_flag[idx] = 1

        win_m = np.isfinite(b_scores[idxs]) & (dates[idxs] >= win_start) & (dates[idxs] < win_end)
        res = _eval_stock_window(dates[idxs], closes[idxs], ret5[idxs], buy_flag[idxs], sell_flag[idxs], win_m)
        if res["swing"] is not None:
            pooled_sw.extend(res["swing"]["raw_nets"])
            pooled_rand.extend(ret5[idxs][win_m & np.isfinite(ret5[idxs])].tolist())
            b2s_cagrs.append(res["b2s"]["cagr_pct"])
            b2s_sh.append(res["b2s"]["sharpe"])
            b2s_ex.append(res["b2s"]["excess_vs_bh_cagr"])
            b2s_wans.append(res["b2s"]["end_wan"])
            bh_cagrs.append(res["bh"]["cagr_pct"])
            sw_cagrs.append(res["swing"]["cagr_pct"])
            per_stock[sl] = {**res, "swing": {k: v for k, v in res["swing"].items() if k != "raw_nets"}}

    n_sw = len(pooled_sw)
    rand_ev = (float(np.mean(pooled_rand)) - FEE_RT) if pooled_rand else 0.0
    if n_sw > 0:
        arr = np.array(pooled_sw, dtype=np.float64)
        ev_pct = float(np.mean(arr) * 100.0)
        alpha_pct = float((np.mean(arr) - rand_ev) * 100.0)
        sd_a = float(np.std(arr, ddof=1)) if n_sw > 1 else 0.0
        tr = float((np.mean(arr) - rand_ev) / (sd_a / math.sqrt(n_sw))) if sd_a > 1e-9 else 0.0
        sw_w, sw_l = float(np.sum(arr[arr > 0.0])), float(-np.sum(arr[arr <= 0.0]))
        pf = (sw_w / sw_l) if sw_l > 1e-9 else (9.99 if sw_w > 0 else 0.0)
        c5_wr = float(np.mean(arr > 0.0) * 100.0)
    else:
        ev_pct, alpha_pct, tr, pf, c5_wr = 0.0, -rand_ev * 100.0, 0.0, 0.0, 0.0

    tgt_mask = (is_target == 1) & np.isfinite(b_scores) & (dates >= win_start) & (dates < win_end)
    if target_filter is not None:
        tgt_mask = tgt_mask & np.isin(slugs, list(target_filter))
    ic_r5 = (
        float(np.corrcoef(b_scores[tgt_mask], ret5[tgt_mask])[0, 1])
        if (np.sum(tgt_mask) > 10 and np.std(b_scores[tgt_mask]) > 1e-8)
        else 0.0
    )

    sw_out = {
        "trades": n_sw, "ev_pct": round(ev_pct, 3), "rand_ev_pct": round(rand_ev * 100.0, 3),
        "alpha_pct": round(alpha_pct, 3), "t_vs_rand": round(tr, 2),
        "c5_wr_pct": round(c5_wr, 1), "pf": round(min(pf, 9.99), 2),
        "mean_stock_cagr_pct": round(float(np.mean(sw_cagrs)), 2) if sw_cagrs else 0.0,
    }
    b2s_out = {
        "mean_end_wan": round(float(np.mean(b2s_wans)), 2) if b2s_wans else 10.0,
        "mean_cagr_pct": round(float(np.mean(b2s_cagrs)), 2) if b2s_cagrs else 0.0,
        "mean_bh_cagr_pct": round(float(np.mean(bh_cagrs)), 2) if bh_cagrs else 0.0,
        "mean_excess_vs_bh_pct": round(float(np.mean(b2s_ex)), 2) if b2s_ex else 0.0,
        "mean_sharpe": round(float(np.mean(b2s_sh)), 2) if b2s_sh else 0.0,
    }
    pf_cap = min(sw_out["pf"], 3.5)
    score = (
        16.0 * sw_out["ev_pct"]
        + 20.0 * sw_out["alpha_pct"]
        + 3.5 * min(max(sw_out["t_vs_rand"], -3.0), 4.0)
        + 6.0 * (pf_cap - 1.0)
        + 16.0 * b2s_out["mean_sharpe"]
        + 0.60 * b2s_out["mean_cagr_pct"]
        + 25.0 * ic_r5
    )
    return {
        "n_obs": int(np.sum(tgt_mask)),
        "buy_q": buy_q, "sell_q": sell_q,
        "ic_ret5_close": round(ic_r5, 4),
        "money_score": round(score, 2),
        "swing_pooled": sw_out,
        "b2s_mean": b2s_out,
        "per_stock": per_stock,
    }


def _train_panel_candidates(
    pname: str,
    data: dict[str, np.ndarray],
    pmeta: dict[str, Any],
    device_str: str = "auto",
) -> list[dict[str, Any]]:
    X_full = data[f"{pname}__X"]
    dates = data[f"{pname}__dates"]
    tdates5 = data[f"{pname}__tdates5"]
    tdates10 = data[f"{pname}__tdates10"]
    tdates20 = data[f"{pname}__tdates20"]
    slugs = data[f"{pname}__slugs"]
    is_target = data[f"{pname}__is_target"]
    closes = data[f"{pname}__closes"]
    sig20 = data[f"{pname}__sig20"]
    ret1 = data[f"{pname}__ret_1d_c"]
    ret5 = data[f"{pname}__ret_5d_c"]
    ret10 = data[f"{pname}__ret_10d_c"]
    ret20 = data[f"{pname}__ret_20d_c"]
    dd5 = data[f"{pname}__min_dd_5d_c"]
    dd10 = data[f"{pname}__min_dd_10d_c"]

    curated_cols = pmeta["curated_features"]
    col_indices = [FEATURE_IDX[c] for c in curated_cols]
    X_cur = X_full[:, col_indices]
    r5z, r10z, r20z, dd5z, dd10z = _multi_horizon_targets(ret5, ret10, ret20, dd5, dd10, sig20)
    sw_all = np.where(is_target == 1, 1.35, 1.0).astype(np.float32)

    n = len(dates)
    ridge_l2 = 180.0 if n > 8000 else 150.0
    mlp_wd = 3.5e-2 if n > 8000 else 5.0e-2
    mlp_drop = 0.25 if n > 8000 else 0.34
    mlp_h1, mlp_h2 = (24, 12) if n > 8000 else (16, 8)
    fold_specs = [(str(yr), f"{yr}-01-01", f"{yr + 1}-01-01") for yr in (2022, 2023, 2024, 2025, 2026)]

    blends = [
        ("v21_ridge", 1.0, 0.0),
        ("v21_hybrid_70_30", 0.70, 0.15),
        ("v21_hybrid_50_50", 0.50, 0.20),
        ("v21_hybrid_30_70", 0.30, 0.25),
        ("v21_mlp_pnl", 0.0, 0.25),
    ]

    candidates: list[dict[str, Any]] = []
    for prof_name, prof in LOSS_PROFILES.items():
        t0 = time.time()
        oos_lin_b = np.full(n, np.nan, dtype=np.float64)
        oos_lin_s = np.full(n, np.nan, dtype=np.float64)
        oos_mlp_b = np.full(n, np.nan, dtype=np.float64)
        oos_mlp_b_sd = np.full(n, np.nan, dtype=np.float64)
        oos_mlp_s = np.full(n, np.nan, dtype=np.float64)
        oos_mlp_s_sd = np.full(n, np.nan, dtype=np.float64)
        fold_models_raw: dict[str, dict[str, Any]] = {}

        for fk, val_start, val_end in fold_specs:
            tr_mask = (dates < val_start) & (tdates5 < val_start) & (tdates10 < val_start) & (tdates20 < val_start)
            va_mask = (dates >= val_start) & (dates < val_end)
            if np.sum(tr_mask) < 200 or np.sum(va_mask) == 0:
                continue
            mu, sd = _standardize_fit(X_cur[tr_mask])
            Xs_tr = (X_cur[tr_mask] - mu) / sd
            Xs_va = (X_cur[va_mask] - mu) / sd

            wb, bb, ws, bs = _fit_v21_ridge(
                Xs_tr, r5z[tr_mask], r10z[tr_mask], r20z[tr_mask], dd5z[tr_mask], dd10z[tr_mask],
                sw_all[tr_mask], prof, l2_alpha=ridge_l2,
            )
            oos_lin_b[va_mask] = Xs_va @ wb + bb
            oos_lin_s[va_mask] = Xs_va @ ws + bs

            nets = _fit_v21_mlp_gpu(
                Xs_tr, dates[tr_mask], slugs[tr_mask],
                ret1[tr_mask], ret5[tr_mask], ret10[tr_mask], ret20[tr_mask],
                r5z[tr_mask], r10z[tr_mask], r20z[tr_mask], dd5z[tr_mask], dd10z[tr_mask],
                sw_all[tr_mask], prof,
                n_seeds=5, hidden1=mlp_h1, hidden2=mlp_h2,
                epochs=100, lr=2.2e-3, weight_decay=mlp_wd, dropout=mlp_drop, device_str=device_str,
            )
            mb, mbsd, ms, mssd = _eval_mlp_bag(Xs_va, nets)
            oos_mlp_b[va_mask], oos_mlp_b_sd[va_mask] = mb, mbsd
            oos_mlp_s[va_mask], oos_mlp_s_sd[va_mask] = ms, mssd
            fold_models_raw[fk] = {
                "train_before": val_start, "mu": mu, "sd": sd,
                "w_b": wb, "b_b": bb, "w_s": ws, "b_s": bs, "nets": nets,
            }

        print(f"  [trained] {pname:16s} | {prof_name:22s} in {time.time() - t0:.1f}s", flush=True)

        for fam, a_lin, lcb in blends:
            b_sc = a_lin * oos_lin_b + (1.0 - a_lin) * (oos_mlp_b - lcb * oos_mlp_b_sd)
            s_sc = a_lin * oos_lin_s + (1.0 - a_lin) * (oos_mlp_s - lcb * oos_mlp_s_sd)
            for th_tag, bq, sq in THRESHOLDS:
                dev_ev = _eval_scores_window(
                    b_sc, s_sc, dates, slugs, is_target, closes, ret5,
                    buy_q=bq, sell_q=sq, win_start="2022-01-01", win_end="2025-01-01",
                )
                oos_ev = _eval_scores_window(
                    b_sc, s_sc, dates, slugs, is_target, closes, ret5,
                    buy_q=bq, sell_q=sq, win_start="2025-01-01", win_end="2027-01-01",
                )
                full_ev = _eval_scores_window(
                    b_sc, s_sc, dates, slugs, is_target, closes, ret5,
                    buy_q=bq, sell_q=sq, win_start="2022-01-01", win_end="2027-01-01",
                )
                candidates.append({
                    "panel": pname,
                    "prof_name": prof_name,
                    "prof": prof,
                    "family": fam,
                    "alpha": a_lin,
                    "lcb": lcb,
                    "th_tag": th_tag,
                    "buy_q": bq,
                    "sell_q": sq,
                    "dev": dev_ev,
                    "blind_oos": oos_ev,
                    "full_oos": full_ev,
                    "fold_models_raw": fold_models_raw,
                    "pmeta": pmeta,
                    "ridge_l2": ridge_l2,
                    "mlp_cfg": (mlp_h1, mlp_h2, mlp_wd, mlp_drop),
                })
    return candidates


def _pack_portable_champion(
    winner: dict[str, Any],
    data: dict[str, np.ndarray],
    device_str: str = "auto",
) -> dict[str, Any]:
    pname = winner["panel"]
    pmeta = winner["pmeta"]
    prof = winner["prof"]
    sel_alpha = float(winner["alpha"])
    sel_lcb = float(winner["lcb"])
    curated_cols = pmeta["curated_features"]
    col_indices = [FEATURE_IDX[c] for c in curated_cols]

    X_cur = data[f"{pname}__X"][:, col_indices]
    dates = data[f"{pname}__dates"]
    tdates5 = data[f"{pname}__tdates5"]
    slugs = data[f"{pname}__slugs"]
    is_target = data[f"{pname}__is_target"]
    sig20 = data[f"{pname}__sig20"]
    ret1 = data[f"{pname}__ret_1d_c"]
    ret5 = data[f"{pname}__ret_5d_c"]
    ret10 = data[f"{pname}__ret_10d_c"]
    ret20 = data[f"{pname}__ret_20d_c"]
    dd5 = data[f"{pname}__min_dd_5d_c"]
    dd10 = data[f"{pname}__min_dd_10d_c"]

    r5z, r10z, r20z, dd5z, dd10z = _multi_horizon_targets(ret5, ret10, ret20, dd5, dd10, sig20)
    sw_all = np.where(is_target == 1, 1.35, 1.0).astype(np.float32)

    mu_fin, sd_fin = _standardize_fit(X_cur)
    Xs_fin = (X_cur - mu_fin) / sd_fin
    wb_fin, bb_fin, ws_fin, bs_fin = _fit_v21_ridge(
        Xs_fin, r5z, r10z, r20z, dd5z, dd10z, sw_all, prof, l2_alpha=winner["ridge_l2"],
    )
    mlp_h1, mlp_h2, mlp_wd, mlp_drop = winner["mlp_cfg"]
    nets_fin = (
        _fit_v21_mlp_gpu(
            Xs_fin, dates, slugs, ret1, ret5, ret10, ret20,
            r5z, r10z, r20z, dd5z, dd10z, sw_all, prof,
            n_seeds=5, hidden1=mlp_h1, hidden2=mlp_h2,
            epochs=100, lr=2.2e-3, weight_decay=mlp_wd, dropout=mlp_drop, device_str=device_str,
        )
        if sel_alpha < 0.999
        else []
    )

    def _rlist(arr: np.ndarray) -> Any:
        return np.round(arr.astype(np.float64), 4).tolist()

    def _pack(mu_f, sd_f, wb_f, bb_f, ws_f, bs_f, nets_f, tb):
        return {
            "train_before": tb,
            "scaler_mean": _rlist(mu_f), "scaler_std": _rlist(sd_f),
            "ridge_buy_w": _rlist(wb_f), "ridge_buy_b": round(float(bb_f), 4),
            "ridge_sell_w": _rlist(ws_f), "ridge_sell_b": round(float(bs_f), 4),
            "mlp_nets": [{
                "W1": _rlist(nt["W1"]), "b1": _rlist(nt["b1"]),
                "W2": _rlist(nt["W2"]), "b2": _rlist(nt["b2"]),
                "W3": _rlist(nt["W3"]), "b3": _rlist(nt["b3"]),
                "buy_mu": round(float(nt["buy_mu"]), 4), "buy_sd": round(float(nt["buy_sd"]), 4),
                "sell_mu": round(float(nt["sell_mu"]), 4), "sell_sd": round(float(nt["sell_sd"]), 4),
            } for nt in (nets_f if sel_alpha < 0.999 else [])],
        }

    max_td = max(tdates5.tolist()) if len(tdates5) else "2026-12-21"
    pf_dict = {
        fk: _pack(fm["mu"], fm["sd"], fm["w_b"], fm["b_b"], fm["w_s"], fm["b_s"], fm["nets"], fm["train_before"])
        for fk, fm in winner["fold_models_raw"].items()
    }
    pf_dict["live"] = _pack(mu_fin, sd_fin, wb_fin, bb_fin, ws_fin, bs_fin, nets_fin, max_td)

    arch_out = pmeta["archetype_out"]
    fev = winner["full_oos"]
    return {
        "archetype": arch_out,
        "label": pmeta["label"],
        "short_label": pmeta["short_label"],
        "selected_family": winner["family"],
        "loss_version": f"v2.1_{prof['style']}",
        "alpha_linear": round(sel_alpha, 3),
        "lcb_lambda": round(sel_lcb, 3),
        "live_after": max_td,
        "feature_names": curated_cols,
        "feature_indices": col_indices,
        "folds": pf_dict,
        "hf_buy_q": float(winner["buy_q"]),
        "hf_sell_q": float(winner["sell_q"]),
        "lf_buy_q": round(min(0.95, float(winner["buy_q"]) + 0.08), 2),
        "lf_sell_q": round(min(0.97, float(winner["sell_q"]) + 0.04), 2),
        "champion_source": "v2.1",
        "selected_panel": pname,
        "oos_ev_summary": {
            "n_obs": fev["n_obs"],
            "ic_ret5_close": fev["ic_ret5_close"],
            "money_score": fev["money_score"],
            "swing_pooled": fev["swing_pooled"],
            "b2s_mean": fev["b2s_mean"],
        },
    }


def _eval_existing_baseline(
    existing_arch: dict[str, Any],
    pname: str,
    data: dict[str, np.ndarray],
    target_filter: set[str] | None = None,
) -> dict[str, Any]:
    X_full = data[f"{pname}__X"]
    dates = data[f"{pname}__dates"]
    slugs = data[f"{pname}__slugs"]
    is_target = data[f"{pname}__is_target"]
    closes = data[f"{pname}__closes"]
    ret5 = data[f"{pname}__ret_5d_c"]
    b_sc, s_sc = _infer_saved_model_oos(existing_arch, X_full, dates)
    bq = float(existing_arch.get("hf_buy_q", 0.85))
    sq = float(existing_arch.get("hf_sell_q", 0.90))
    return {
        "archetype": existing_arch["archetype"],
        "buy_q": bq, "sell_q": sq,
        "dev": _eval_scores_window(b_sc, s_sc, dates, slugs, is_target, closes, ret5, buy_q=bq, sell_q=sq, win_start="2022-01-01", win_end="2025-01-01", target_filter=target_filter),
        "blind_oos": _eval_scores_window(b_sc, s_sc, dates, slugs, is_target, closes, ret5, buy_q=bq, sell_q=sq, win_start="2025-01-01", win_end="2027-01-01", target_filter=target_filter),
        "full_oos": _eval_scores_window(b_sc, s_sc, dates, slugs, is_target, closes, ret5, buy_q=bq, sell_q=sq, win_start="2022-01-01", win_end="2027-01-01", target_filter=target_filter),
    }


def _slim_cand(c: dict[str, Any]) -> dict[str, Any]:
    return {
        "panel": c["panel"], "prof_name": c["prof_name"], "family": c["family"],
        "th_tag": c["th_tag"], "buy_q": c["buy_q"], "sell_q": c["sell_q"],
        "dev": c["dev"], "blind_oos": c["blind_oos"], "full_oos": c["full_oos"],
    }


def run_arena_training(dataset_path: Path, out_models_path: Path, out_report_path: Path, device_str: str = "auto") -> None:
    import torch

    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[arena-gpu] PyTorch {torch.__version__} | device={dev_name} | cuda={torch.cuda.is_available()}", flush=True)

    npz = np.load(dataset_path, allow_pickle=False)
    meta = json.loads(str(npz["meta_json"]))
    data = {k: npz[k] for k in npz.files if k != "meta_json"}
    existing_bundle = meta["existing_sector_archetypes"]
    ex_archs = existing_bundle["archetypes"]

    # 1) Reuse audit for saiwei (tech_high_beta) & guojifucai (fiberglass_new_materials)
    saiwei_base = _eval_existing_baseline(ex_archs["tech_high_beta"], "reuse_audit_panel", data, target_filter={"saiwei"})
    guoji_base = _eval_existing_baseline(ex_archs["fiberglass_new_materials"], "reuse_audit_panel", data, target_filter={"guojifucai"})
    print(f"[reuse] saiwei (tech_high_beta): DEV 5d={saiwei_base['dev']['swing_pooled']['ev_pct']:+.2f}% | OOS25-26 5d={saiwei_base['blind_oos']['swing_pooled']['ev_pct']:+.2f}% B2S={saiwei_base['blind_oos']['b2s_mean']['mean_end_wan']:.1f}w", flush=True)
    print(f"[reuse] guojifucai (fiberglass): DEV 5d={guoji_base['dev']['swing_pooled']['ev_pct']:+.2f}% | OOS25-26 5d={guoji_base['blind_oos']['swing_pooled']['ev_pct']:+.2f}% B2S={guoji_base['blind_oos']['b2s_mean']['mean_end_wan']:.1f}w", flush=True)

    # 2) Arena H: cn_ai_software_cloud (changshan + wangsu: QQQ vs IGV vs baseline tech_high_beta)
    sw_base_tech = _eval_existing_baseline(ex_archs["tech_high_beta"], "cn_sw_qqq", data)
    sw_cands = (
        _train_panel_candidates("cn_sw_qqq", data, meta["panels"]["cn_sw_qqq"], device_str=device_str)
        + _train_panel_candidates("cn_sw_igv", data, meta["panels"]["cn_sw_igv"], device_str=device_str)
    )
    # STRICT DEV-ONLY SELECTION (2022-2024): require positive DEV swing EV and maximize DEV money_score!
    sw_cands.sort(key=lambda x: (x["dev"]["swing_pooled"]["ev_pct"] > 0.0, x["dev"]["money_score"]), reverse=True)
    sw_win = sw_cands[0]
    sw_beats_base = sw_win["dev"]["money_score"] > sw_base_tech["dev"]["money_score"]
    print(
        f"[ARENA-H] Software/Cloud DEV: new={sw_win['dev']['money_score']:+.1f} ({sw_win['panel']}/{sw_win['prof_name']}/{sw_win['family']}/{sw_win['th_tag']}, "
        f"5d={sw_win['dev']['swing_pooled']['ev_pct']:+.2f}%) vs tech_base={sw_base_tech['dev']['money_score']:+.1f} "
        f"(5d={sw_base_tech['dev']['swing_pooled']['ev_pct']:+.2f}%) -> ADOPT_NEW={sw_beats_base} | "
        f"LOCKED OOS25-26: new 5d={sw_win['blind_oos']['swing_pooled']['ev_pct']:+.2f}% B2S={sw_win['blind_oos']['b2s_mean']['mean_end_wan']:.1f}w "
        f"vs base 5d={sw_base_tech['blind_oos']['swing_pooled']['ev_pct']:+.2f}% B2S={sw_base_tech['blind_oos']['b2s_mean']['mean_end_wan']:.1f}w",
        flush=True,
    )

    # 3) Arena I: ev_robotics_auto (sanhua: TSLA vs baseline tech_high_beta & apple_consumer_electronics)
    ev_base_tech = _eval_existing_baseline(ex_archs["tech_high_beta"], "ev_robo_tsla", data)
    ev_base_apple = _eval_existing_baseline(ex_archs["apple_consumer_electronics"], "ev_robo_tsla", data)
    ev_cands = _train_panel_candidates("ev_robo_tsla", data, meta["panels"]["ev_robo_tsla"], device_str=device_str)
    ev_cands.sort(key=lambda x: (x["dev"]["swing_pooled"]["ev_pct"] > 0.0, x["dev"]["money_score"]), reverse=True)
    ev_win = ev_cands[0]
    ev_best_base = ev_base_tech if ev_base_tech["dev"]["money_score"] >= ev_base_apple["dev"]["money_score"] else ev_base_apple
    ev_beats_base = ev_win["dev"]["money_score"] > ev_best_base["dev"]["money_score"]
    print(
        f"[ARENA-I] EV/Robotics DEV: new={ev_win['dev']['money_score']:+.1f} ({ev_win['prof_name']}/{ev_win['family']}/{ev_win['th_tag']}, "
        f"5d={ev_win['dev']['swing_pooled']['ev_pct']:+.2f}%) vs best_base({ev_best_base['archetype']})={ev_best_base['dev']['money_score']:+.1f} "
        f"(5d={ev_best_base['dev']['swing_pooled']['ev_pct']:+.2f}%) -> ADOPT_NEW={ev_beats_base} | "
        f"LOCKED OOS25-26: new 5d={ev_win['blind_oos']['swing_pooled']['ev_pct']:+.2f}% B2S={ev_win['blind_oos']['b2s_mean']['mean_end_wan']:.1f}w "
        f"vs base 5d={ev_best_base['blind_oos']['swing_pooled']['ev_pct']:+.2f}% B2S={ev_best_base['blind_oos']['b2s_mean']['mean_end_wan']:.1f}w",
        flush=True,
    )

    # 4) Arena J: passive_components (fenghua: dedicated MLCC vs tech_high_beta vs apple_consumer_electronics)
    fh_base_tech = _eval_existing_baseline(ex_archs["tech_high_beta"], "passive_mlcc", data)
    fh_base_apple = _eval_existing_baseline(ex_archs["apple_consumer_electronics"], "fenghua_apple_panel", data)
    fh_cands = _train_panel_candidates("passive_mlcc", data, meta["panels"]["passive_mlcc"], device_str=device_str)
    fh_cands.sort(key=lambda x: (x["dev"]["swing_pooled"]["ev_pct"] > 0.0, x["dev"]["money_score"]), reverse=True)
    fh_win = fh_cands[0]
    fh_best_base = fh_base_tech if fh_base_tech["dev"]["money_score"] >= fh_base_apple["dev"]["money_score"] else fh_base_apple
    fh_beats_base = fh_win["dev"]["money_score"] > fh_best_base["dev"]["money_score"]
    print(
        f"[ARENA-J] Passive/MLCC DEV: new={fh_win['dev']['money_score']:+.1f} ({fh_win['prof_name']}/{fh_win['family']}/{fh_win['th_tag']}, "
        f"5d={fh_win['dev']['swing_pooled']['ev_pct']:+.2f}%) vs best_base({fh_best_base['archetype']})={fh_best_base['dev']['money_score']:+.1f} "
        f"(5d={fh_best_base['dev']['swing_pooled']['ev_pct']:+.2f}%) -> ADOPT_NEW={fh_beats_base} | "
        f"LOCKED OOS25-26: new 5d={fh_win['blind_oos']['swing_pooled']['ev_pct']:+.2f}% B2S={fh_win['blind_oos']['b2s_mean']['mean_end_wan']:.1f}w "
        f"vs base 5d={fh_best_base['blind_oos']['swing_pooled']['ev_pct']:+.2f}% B2S={fh_best_base['blind_oos']['b2s_mean']['mean_end_wan']:.1f}w",
        flush=True,
    )

    new_models: dict[str, Any] = {}
    decisions: dict[str, Any] = {
        "saiwei": {"assigned_archetype": "tech_high_beta", "mode": "reuse_existing"},
        "guojifucai": {"assigned_archetype": "fiberglass_new_materials", "mode": "reuse_existing"},
    }

    if sw_beats_base:
        new_models["cn_ai_software_cloud"] = _pack_portable_champion(sw_win, data, device_str=device_str)
        us_lead_sw = "QQQ" if sw_win["panel"] == "cn_sw_qqq" else "IGV"
        decisions["changshan"] = {"assigned_archetype": "cn_ai_software_cloud", "mode": "new_archetype", "us_lead": us_lead_sw, "bench": "512720.SS"}
        decisions["wangsu"] = {"assigned_archetype": "cn_ai_software_cloud", "mode": "new_archetype", "us_lead": us_lead_sw, "bench": "512720.SS"}
    else:
        decisions["changshan"] = {"assigned_archetype": "tech_high_beta", "mode": "fallback_existing", "us_lead": "QQQ", "bench": "512720.SS"}
        decisions["wangsu"] = {"assigned_archetype": "tech_high_beta", "mode": "fallback_existing", "us_lead": "QQQ", "bench": "512720.SS"}

    if ev_beats_base:
        new_models["ev_robotics_auto"] = _pack_portable_champion(ev_win, data, device_str=device_str)
        decisions["sanhua"] = {"assigned_archetype": "ev_robotics_auto", "mode": "new_archetype", "us_lead": "TSLA", "bench": "515700.SS"}
    else:
        fb_arch = ev_best_base["archetype"]
        decisions["sanhua"] = {"assigned_archetype": fb_arch, "mode": "fallback_existing", "us_lead": "TSLA", "bench": "515700.SS"}

    if fh_beats_base:
        new_models["passive_components"] = _pack_portable_champion(fh_win, data, device_str=device_str)
        decisions["fenghua"] = {"assigned_archetype": "passive_components", "mode": "new_archetype", "us_lead": "SOXX", "bench": "512480.SS"}
    else:
        fb_arch = fh_best_base["archetype"]
        us_l = "AAPL" if fb_arch == "apple_consumer_electronics" else "SOXX"
        bn_s = "515880.SS" if fb_arch == "apple_consumer_electronics" else "512480.SS"
        decisions["fenghua"] = {"assigned_archetype": fb_arch, "mode": "reuse_existing_dev_winner", "us_lead": us_l, "bench": bn_s}

    out_models_doc = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trained_on": dev_name,
        "decisions": decisions,
        "new_archetypes": new_models,
    }
    out_report_doc = {
        "trained_at": out_models_doc["trained_at"],
        "trained_on": dev_name,
        "decisions": decisions,
        "reuse_audit": {"saiwei": saiwei_base, "guojifucai": guoji_base},
        "arena_H_software_cloud": {
            "adopted_new": sw_beats_base,
            "baseline_tech": sw_base_tech,
            "winner": _slim_cand(sw_win),
            "top_5_dev": [_slim_cand(x) for x in sw_cands[:5]],
        },
        "arena_I_ev_robotics": {
            "adopted_new": ev_beats_base,
            "baseline_tech": ev_base_tech,
            "baseline_apple": ev_base_apple,
            "winner": _slim_cand(ev_win),
            "top_5_dev": [_slim_cand(x) for x in ev_cands[:5]],
        },
        "arena_J_passive_mlcc": {
            "adopted_new": fh_beats_base,
            "baseline_tech": fh_base_tech,
            "baseline_apple": fh_base_apple,
            "winner": _slim_cand(fh_win),
            "top_5_dev": [_slim_cand(x) for x in fh_cands[:5]],
        },
    }

    out_models_path.parent.mkdir(parents=True, exist_ok=True)
    out_models_path.write_text(json.dumps(out_models_doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    out_report_path.parent.mkdir(parents=True, exist_ok=True)
    out_report_path.write_text(json.dumps(out_report_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] models -> {out_models_path} ({out_models_path.stat().st_size / 1024:.1f} KB)", flush=True)
    print(f"[done] report -> {out_report_path} ({out_report_path.stat().st_size / 1024:.1f} KB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="New Sector Archetypes DEV vs Blind OOS Colab GPU Arena")
    parser.add_argument("--export-dataset", type=Path, default=None)
    parser.add_argument("--train-dataset", type=Path, default=None)
    parser.add_argument("--out-models", type=Path, default=Path("new_sectors_arena_models.json"))
    parser.add_argument("--out-report", type=Path, default=Path("new_sectors_arena_report.json"))
    parser.add_argument("--device", type=str, default="auto")
    args, _ = parser.parse_known_args()

    if args.export_dataset is not None:
        export_arena_dataset(args.export_dataset)
    if args.train_dataset is not None:
        run_arena_training(args.train_dataset, args.out_models, args.out_report, device_str=args.device)


if __name__ == "__main__":
    main()
