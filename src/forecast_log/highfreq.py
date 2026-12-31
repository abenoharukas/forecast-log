"""Pure-NumPy runtime loader & live inference engine for the V6.0 Kronos-Inspired High-Frequency Meta-Ensemble.

Zero PyTorch / LightGBM / XGBoost / Pandas dependencies at runtime:
  - Evaluates the V6.0 Kronos-Inspired Two-Stage Meta-Ensemble (Hierarchical BSQ Candlestick Tokenizer
    + VWAP/Turnover Microstructure + L2 Penalized Logistic + Packed Depth-2 Histogram GBDT
    + 5-Path Bagged Asymmetric Multi-Task SiLU MLP + Multi-Path Uncertainty LCB) fused causally with
    V4 Sniper and V3 Champion probabilities.
  - Serves strictly out-of-sample Purged Walk-Forward predictions and Buy/Sell flags on 2015-2026
    historical sessions (`source="oos_walk_forward"`), while running live pure-NumPy inference on
    recent & newly refreshed bars (`is_closed = 1` + `next_open`).
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from datetime import date
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from forecast_log.champion import (
    _expanding_z,
    _norm_ssec_vol,
    _roll_z,
    _unpack_slot,
    load_weights as load_v3_weights,
)
from forecast_log.db import connect, db_path
from forecast_log.sniper import _calc_rsi, get_sniper_live_map, load_sniper_weights

HIGHFREQ_REL_PATH = Path(__file__).resolve().parent / "models" / "highfreq_v6.npz"

_HIGHFREQ_CACHE: dict[str, Any] | None = None
_HIGHFREQ_LIVE_CACHE: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]] = {}
_HIGHFREQ_GATE_CACHE: dict[tuple[str, str], dict[str, dict[str, int]]] = {}

ALL_V5_COLS = [
    "ret1_z", "s2", "s3", "s5", "s10", "s20", "r60", "vol_z20",
    "rsi2", "rsi3", "rsi5", "rsi14", "bb_z20", "dist50_z", "dist200_z",
    "down_streak", "up_streak", "clv", "ibs3", "lower_wick", "upper_wick", "rng_z20",
    "dd20", "dd60", "panic_vol", "euphoria_weak_vol", "quiet_pullback", "vol_reg_z252",
    "comp5", "comp5_pct", "f1_tnx20", "f2_tnx5", "f3_dxy20", "f4_hygtlt20", "f5_vix_off",
    "tnx_d5", "curve_z252", "vix_z20", "vix_term", "vix_short", "vix_revert1",
    "vxn_vix", "vvix_z20", "skew_z252", "skew_high",
    "hyg_tlt_r5", "rsp_spy_r20", "qqq_spy_r20", "uso_r20", "gold_r20",
    "fxi_r1", "fxi_r5", "ashr_r1", "cny_r20",
    "short_z20_us", "huijin_mean_z20", "huijin_trig",
    "cpi_win", "nfp_win", "fomc_eve", "to_fomc",
    "div_growth_r20", "sh_sz_r20", "sz_vol_z20",
    "gap_ret", "gap_z", "tom_flag", "dow_mon", "dow_fri",
]

ALL_V6_COLS = ALL_V5_COLS + ["vwap5_z", "vwap20_z", "vol_wick_diff", "range_comp5", "rz_chg5_z", "rz_chg20_z"]

US_REGIME_BASKET: tuple[str, ...] = ("SPY", "QQQ", "RSP", "HYG", "TLT", "DX-Y.NYB", "GC=F", "USO")
CN_REGIME_BASKET: tuple[str, ...] = ("000001.SS", "399001.SZ", "510300.SS", "510880.SS", "159915.SZ", "FXI", "CNY=X", "GC=F")
MAX_STALENESS_DAYS = 14
MAX_RZRQ_STALENESS_DAYS = 19  # T-2 次晨披露 + 长假缓冲


def _bounded_ffill_on_dates(
    raw_arr: np.ndarray,
    date_ords: list[int],
    max_staleness_days: int = MAX_STALENESS_DAYS,
) -> np.ndarray:
    """在统一日期轴上做带保鲜上限的前向填充：超过 `max_staleness_days` 自然日无新值即置 `NaN`。"""
    out = raw_arr.copy()
    last = math.nan
    last_ord = -10**9
    for i in range(len(out)):
        if math.isfinite(out[i]):
            last = float(out[i])
            last_ord = date_ords[i]
        elif math.isfinite(last) and (date_ords[i] - last_ord) <= max_staleness_days:
            out[i] = last
        else:
            out[i] = math.nan
    return out


def _post_warmup_comp5(st: np.ndarray, min_active: int = 4) -> np.ndarray:
    """5 因子全量预热后，若仅 1 个辅助因子缺失则对剩余 `>=4` 个有效因子等权平均（重归一化）；缺 `>=2` 个置 `NaN`。"""
    n_rows, k = st.shape
    out = np.full(n_rows, np.nan, dtype=np.float64)
    fin = np.isfinite(st)
    cnt = fin.sum(axis=1)
    warm_idx = np.flatnonzero(cnt == k)
    if len(warm_idx):
        first_warm = int(warm_idx[0])
        row_sum = np.where(fin, st, 0.0).sum(axis=1)
        ok = (np.arange(n_rows) >= first_warm) & (cnt >= min_active)
        out[ok] = row_sum[ok] / cnt[ok]
    return out


def compute_qlib_vsumd5(
    sym_dates: list[str],
    sym_vol: np.ndarray,
    eval_dates: list[str] | np.ndarray,
    *,
    max_staleness_days: int = MAX_STALENESS_DAYS,
) -> np.ndarray:
    """Strictly `< T` (`T-1` closed bars) Qlib158 `VSUMD5` 5-day volume-expansion imbalance in `[-1, 1]`.
    `VSUMD5 = sum(V_t - V_{t-1}, 5) / sum(|V_t - V_{t-1}|, 5)`. Negative values during a selloff indicate
    shrinking-volume apathy / absence of institutional dip-buying turnover.
    Missing or stale volume returns `NaN` (`BLIND`), never fake `0.0`.
    """
    n_s = len(sym_dates)
    n_ev = len(eval_dates)
    out = np.full(n_ev, np.nan, dtype=np.float64)
    if n_s < 7:
        return out
    vs_closed = np.full(n_s, np.nan, dtype=np.float64)
    for i in range(5, n_s):
        dv5 = sym_vol[i - 4 : i + 1] - sym_vol[i - 5 : i]
        if np.all(np.isfinite(dv5)):
            den = float(np.sum(np.abs(dv5)))
            if den > 1e-9:
                vs_closed[i] = float(np.sum(dv5)) / den
            elif np.all(sym_vol[i - 5 : i + 1] > 0):
                vs_closed[i] = 0.0
    sym_ords = [date.fromisoformat(d).toordinal() for d in sym_dates]
    for k, d_raw in enumerate(eval_dates):
        d_s = str(d_raw)
        is_open_slot = d_s in ("next_open", "9999-12-31")
        q_d = "9999-12-31" if is_open_slot else d_s
        idx_prev = bisect_left(sym_dates, q_d) - 1
        if idx_prev >= 0:
            if is_open_slot or (date.fromisoformat(d_s).toordinal() - sym_ords[idx_prev]) <= max_staleness_days:
                out[k] = vs_closed[idx_prev]
    return out


def compute_vibe_fused_regime(
    eval_dates: list[str] | np.ndarray,
    basket_series: dict[str, tuple[list[str], np.ndarray]],
    basket_order: tuple[str, ...],
    *,
    corr_window: int = 20,
    edge_threshold: float = 0.50,
    smooth_window: int = 5,
    enter_threshold: float = 0.65,
    exit_threshold: float = 0.45,
    max_staleness_days: int = MAX_STALENESS_DAYS,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy causal implementation of Cross-Asset Correlation Edge-Density + Schmitt-Trigger Hysteresis
    (`FUSED` systemic lockup regime), adapted zero-leakage (`< T` closed bars) from `HKUDS/Vibe-Trading`:
      - `edge_density`: fraction of active cross-asset pairs with 20-bar `|corr| >= 0.50`, causally smoothed over 5 bars.
        When 1-3 optional assets are missing, renormalizes over active pairs (`>= 60%` basket coverage, min 4 assets);
        below minimum coverage or when stale (`> max_staleness_days`), returns `NaN` (`BLIND`, never fake `0.25`).
      - `fused_regime`: `1.0` once smoothed density `>= 0.65`, staying `1.0` until falling `<= 0.45`.
    """
    n_ev = len(eval_dates)
    out_dens = np.full(n_ev, np.nan, dtype=np.float64)
    out_fused = np.zeros(n_ev, dtype=np.float64)

    all_d_set: set[str] = set()
    for sym in basket_order:
        pair = basket_series.get(sym)
        if pair and pair[0]:
            all_d_set.update(pair[0])
    if len(all_d_set) < corr_window + 5:
        return out_dens, out_fused

    all_d = sorted(all_d_set)
    real_eval = [str(d) for d in eval_dates if str(d) not in ("next_open", "9999-12-31")]
    if real_eval:
        first_idx = bisect_left(all_d, min(real_eval))
        trim_start = max(0, first_idx - 320)
    else:
        trim_start = max(0, len(all_d) - 320)
    if trim_start > 0:
        all_d = all_d[trim_start:]
    n_d = len(all_d)
    all_ords = [date.fromisoformat(d).toordinal() for d in all_d]
    d_idx = {d: i for i, d in enumerate(all_d)}
    m = len(basket_order)
    min_assets = max(4, min(m, math.ceil(0.60 * m)))
    mat = np.full((n_d, m), np.nan, dtype=np.float64)
    for j, sym in enumerate(basket_order):
        pair = basket_series.get(sym)
        if not pair:
            continue
        dts_j, cls_j = pair
        start_j = max(0, bisect_left(dts_j, all_d[0]) - 1)
        prev_val = math.nan
        prev_ord = -10**9
        for k_j in range(start_j, len(dts_j)):
            dt_s = dts_j[k_j]
            cl_v = cls_j[k_j]
            if not (math.isfinite(cl_v) and cl_v > 0):
                continue
            if dt_s < all_d[0]:
                prev_val = float(cl_v)
                prev_ord = date.fromisoformat(dt_s).toordinal()
            else:
                pos = d_idx.get(dt_s)
                if pos is not None:
                    mat[pos, j] = float(cl_v)
        last = prev_val
        last_ord = prev_ord
        for i in range(n_d):
            if math.isfinite(mat[i, j]):
                last = mat[i, j]
                last_ord = all_ords[i]
            elif math.isfinite(last) and (all_ords[i] - last_ord) <= max_staleness_days:
                mat[i, j] = last
            else:
                mat[i, j] = math.nan

    lret = np.full_like(mat, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        lret[1:] = np.log(mat[1:] / mat[:-1])

    density = np.full(n_d, np.nan, dtype=np.float64)
    for i in range(max(25, corr_window), n_d):
        win = lret[i - corr_window + 1 : i + 1]
        ok_cols = np.all(np.isfinite(win), axis=0) & (np.std(win, axis=0) > 1e-8)
        k_ok = int(np.sum(ok_cols))
        if k_ok < min_assets:
            continue
        c_mat = np.corrcoef(win[:, ok_cols], rowvar=False)
        up = np.triu(np.ones((k_ok, k_ok), dtype=bool), k=1)
        vals = c_mat[up]
        if np.all(np.isfinite(vals)):
            density[i] = float(np.mean(np.abs(vals) >= edge_threshold))

    smoothed = np.full(n_d, np.nan, dtype=np.float64)
    fused = np.zeros(n_d, dtype=np.float64)
    state = False
    for i in range(n_d):
        if np.isfinite(density[i]):
            w_s = density[max(0, i - smooth_window + 1) : i + 1]
            w_s = w_s[np.isfinite(w_s)]
            smoothed[i] = float(np.mean(w_s))
            if (not state) and smoothed[i] >= enter_threshold:
                state = True
            elif state and smoothed[i] <= exit_threshold:
                state = False
        fused[i] = 1.0 if state else 0.0

    for k, d_raw in enumerate(eval_dates):
        d_s = str(d_raw)
        is_open_slot = d_s in ("next_open", "9999-12-31")
        q_d = "9999-12-31" if is_open_slot else d_s
        idx_prev = bisect_left(all_d, q_d) - 1
        if idx_prev >= 0:
            if is_open_slot or (date.fromisoformat(d_s).toordinal() - all_ords[idx_prev]) <= max_staleness_days:
                out_dens[k] = float(smoothed[idx_prev])
                out_fused[k] = float(fused[idx_prev])
    return out_dens, out_fused


def compute_ssec_rzrq_features(
    eval_dates: list[str] | np.ndarray,
    rz_dates: list[str],
    rz_bal: np.ndarray,
    *,
    max_staleness_days: int = MAX_RZRQ_STALENESS_DAYS,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly `T-2` morning-disclosed A-share margin deleveraging Z-scores (`rz_chg5_z`, `rz_chg20_z`).
    For session `T` (`next_open` mapped to `9999-12-31`), uses `bisect_left(rz_dates, T) - 2` so that
    exchange T-1 margin totals published close to 09:00 on T never risk pre-open lookahead.
    Missing or stale (> `max_staleness_days`) margin history returns `NaN`, never fake `0.0`.
    """
    n_ev = len(eval_dates)
    out5 = np.full(n_ev, np.nan, dtype=np.float64)
    out20 = np.full(n_ev, np.nan, dtype=np.float64)
    n_r = len(rz_dates)
    if n_r < 35:
        return out5, out20

    chg5 = np.full(n_r, np.nan, dtype=np.float64)
    chg20 = np.full(n_r, np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ok5 = (rz_bal[5:] > 0) & (rz_bal[:-5] > 0) & np.isfinite(rz_bal[5:]) & np.isfinite(rz_bal[:-5])
        s5_tmp = np.full(n_r - 5, np.nan)
        s5_tmp[ok5] = np.log(rz_bal[5:][ok5] / rz_bal[:-5][ok5])
        chg5[5:] = s5_tmp

        ok20 = (rz_bal[20:] > 0) & (rz_bal[:-20] > 0) & np.isfinite(rz_bal[20:]) & np.isfinite(rz_bal[:-20])
        s20_tmp = np.full(n_r - 20, np.nan)
        s20_tmp[ok20] = np.log(rz_bal[20:][ok20] / rz_bal[:-20][ok20])
        chg20[20:] = s20_tmp

    z5_arr = _roll_z(chg5, 120, 30)
    z20_arr = _roll_z(chg20, 120, 30)
    rz_ords = [date.fromisoformat(d).toordinal() for d in rz_dates]

    for i, d_raw in enumerate(eval_dates):
        d_s = str(d_raw)
        is_open_slot = d_s in ("next_open", "9999-12-31")
        q_d = "9999-12-31" if is_open_slot else d_s
        ri = bisect_left(rz_dates, q_d) - 2
        if ri >= 0:
            if is_open_slot or (date.fromisoformat(d_s).toordinal() - rz_ords[ri]) <= max_staleness_days:
                out5[i] = float(z5_arr[ri])
                out20[i] = float(z20_arr[ri])
    return out5, out20


def load_highfreq_weights() -> dict[str, Any] | None:
    global _HIGHFREQ_CACHE
    if _HIGHFREQ_CACHE is not None:
        return _HIGHFREQ_CACHE
    if not HIGHFREQ_REL_PATH.is_file():
        return None
    with np.load(HIGHFREQ_REL_PATH, allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}

    oos_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    mkts = raw["oos_market"].tolist()
    dts = raw["oos_date"].tolist()
    p_hf = raw["oos_p_hf"]
    p_v5 = raw["oos_p_v5"]
    p_tp = raw["oos_p_tp"]
    tb = raw["oos_thr_buy"]
    ts = raw["oos_thr_strong"]
    bf = raw["oos_buy_flag"]
    sf = raw["oos_sell_flag"]
    v3w = load_v3_weights()
    sw = load_sniper_weights()
    v3_oos = v3w["oos_lookup"] if v3w is not None else {}
    v4_oos = sw["oos_lookup"] if sw is not None else {}
    for i in range(len(mkts)):
        mkt_s = str(mkts[i])
        dt_s = str(dts[i])
        b_i = int(bf[i])
        s_i = int(sf[i])
        if mkt_s == "qqq" and not b_i and not s_i:
            crec = v3_oos.get(("qqq", dt_s))
            srec = v4_oos.get(("qqq", dt_s))
            if (
                crec is not None
                and not crec.get("blind")
                and crec.get("p_v3", crec["p_up_5d"]) <= crec.get("thr_03", crec["thr_05"])
                and srec is not None
                and not srec.get("blind")
                and srec["p_sniper_sell"] >= srec["sell_q985"]
            ):
                s_i = 1
        oos_lookup[(mkt_s, dt_s)] = {
            "p_hf": float(p_hf[i]),
            "p_v5": float(p_v5[i]),
            "p_tp_hf": float(p_tp[i]),
            "thr_buy": float(tb[i]),
            "thr_strong": float(ts[i]),
            "buy_flag": b_i,
            "sell_flag": s_i,
            "source": "oos_walk_forward",
        }

    mkt_models: dict[str, dict[str, Any]] = {}
    for mkt in ("spy", "qqq", "ssec"):
        pfx = f"mkt_{mkt}"
        mlps = []
        mi = 0
        while f"{pfx}.mlp{mi}.W1" in raw:
            mlps.append({
                wk: raw[f"{pfx}.mlp{mi}.{wk}"]
                for wk in ("W1", "b1", "W2", "b2", "W3", "b3")
            })
            mi += 1
        lthr = raw[f"{pfx}.live_thr"]
        bsq_dict = None
        if f"{pfx}.bsq.mean" in raw:
            bsq_dict = {
                "mean": raw[f"{pfx}.bsq.mean"],
                "proj": raw[f"{pfx}.bsq.proj"],
                "table": raw[f"{pfx}.bsq.table"],
            }
        mkt_models[mkt] = {
            "med": raw[f"{pfx}.med"],
            "center": raw[f"{pfx}.center"],
            "scale": raw[f"{pfx}.scale"],
            "w_lr": raw[f"{pfx}.w_lr"],
            "b_lr": float(raw[f"{pfx}.b_lr"][0]),
            "gb": {
                "base_score": raw[f"{pfx}.gb.base_score"],
                "split_col": raw[f"{pfx}.gb.split_col"],
                "split_thr": raw[f"{pfx}.gb.split_thr"],
                "leaf_val": raw[f"{pfx}.gb.leaf_val"],
            },
            "mlps": mlps,
            "bsq": bsq_dict,
            "live_thr_buy": float(lthr[0]),
            "live_thr_strong": float(lthr[1]),
            "live_exp_base": float(lthr[2]),
            "live_dg_veto": float(lthr[3]) if len(lthr) >= 4 else 999.0,
            "live_bsq_base": float(lthr[4]) if len(lthr) >= 5 else 0.55,
            "live_med_mstd": float(lthr[5]) if len(lthr) >= 6 else 0.02,
            "live_med_hstd": float(lthr[6]) if len(lthr) >= 7 else 0.04,
        }

    _HIGHFREQ_CACHE = {
        "us_meta_cols": [str(x) for x in raw["us_meta_cols"].tolist()],
        "cn_meta_cols": [str(x) for x in raw["cn_meta_cols"].tolist()],
        "mkt_models": mkt_models,
        "oos_lookup": oos_lookup,
        "rzrq_dates": [str(x) for x in raw["rzrq_dates"].tolist()] if "rzrq_dates" in raw else [],
        "rzrq_bal": raw["rzrq_bal"].astype(np.float64) if "rzrq_bal" in raw else np.zeros(0, dtype=np.float64),
    }
    return _HIGHFREQ_CACHE


def _eval_packed_gbdt(X: np.ndarray, gb: dict[str, np.ndarray]) -> np.ndarray:
    n = X.shape[0]
    raw = np.full(n, float(gb["base_score"][0]), dtype=np.float64)
    sc = gb["split_col"]
    st = gb["split_thr"]
    lv = gb["leaf_val"]
    for ti in range(sc.shape[0]):
        g0 = X[:, sc[ti, 0]] <= st[ti, 0]
        g1_l = X[:, sc[ti, 1]] <= st[ti, 1]
        g1_r = X[:, sc[ti, 2]] <= st[ti, 2]
        leaf_idx = np.where(
            g0,
            np.where(g1_l, 0, 1),
            np.where(g1_r, 2, 3),
        )
        raw += lv[ti, leaf_idx]
    return 1.0 / (1.0 + np.exp(-np.clip(raw, -15.0, 15.0)))


def _stationary_prior(mkt: str, X_meta: np.ndarray, col_map: dict[str, int], rb9: np.ndarray, both_us: np.ndarray | None) -> np.ndarray:
    g = lambda nm: np.nan_to_num(X_meta[:, col_map[nm]], nan=0.0)
    if mkt in ("spy", "qqq"):
        bu = both_us.astype(np.float64) if both_us is not None else rb9.astype(np.float64)
        sc = (
            0.45 * bu
            + 0.42 * g("tom_flag")
            + 0.35 * g("nfp_win")
            + 0.30 * np.clip(g("vol_z20"), -1.0, 2.0)
            - 0.35 * np.clip(g("vvix_z20") - 0.3, -0.8, 2.5)
            - 0.30 * (g("quiet_pullback") > 0.25).astype(np.float64)
            + 0.28 * np.clip(-g("s5"), -0.4, 2.5)
            - 0.22 * np.clip(g("s10") - 0.5, -0.5, 2.0)
            + 0.25 * np.clip(g("short_z20_us"), -0.3, 2.5)
            + 0.25 * np.clip(g("dist200_z") + 0.6, -1.2, 1.2)
            + 2.0 * np.where(g("vix_z20") > 0.4, np.clip(g("vix_revert1"), -0.08, 0.12), 0.0)
            + 8.0 * np.clip(g("hyg_tlt_r5"), -0.02, 0.02)
            - 0.20 * np.clip(g("skew_z252") - 0.6, 0.0, 2.0)
            - 0.20 * np.clip(g("upper_wick") - 0.5, 0.0, 1.0)
            - 0.40
        )
    else:
        sc = (
            0.50 * rb9.astype(np.float64)
            - 4.5 * np.clip(g("r60"), -0.18, 0.18)
            - 0.25 * np.clip(g("dist200_z"), -1.5, 2.0)
            - 0.30 * np.clip(g("s5") - 0.5, -1.5, 2.0)
            + 0.55 * g("tom_flag")
            + 5.5 * np.clip(g("qqq_spy_r20"), -0.04, 0.05)
            + 0.35 * np.clip(g("f4_hygtlt20"), -1.5, 2.0)
            + 0.25 * np.clip(g("f3_dxy20"), -1.5, 2.0)
            + 0.40 * np.clip(g("huijin_mean_z20"), 0.0, 3.0)
            + 0.25 * np.clip(g("vol_z20"), -0.5, 2.2)
            - 0.50 * np.clip(g("gap_z") - 0.5, 0.0, 3.0)
            - (5.5 * np.clip(g("div_growth_r20"), -0.14, 0.14) if "div_growth_r20" in col_map else 0.0)
            - (3.0 * np.clip(g("sh_sz_r20"), -0.10, 0.10) if "sh_sz_r20" in col_map else 0.0)
            + (0.20 * np.clip(g("sz_vol_z20"), -1.0, 2.2) if "sz_vol_z20" in col_map else 0.0)
            - (0.20 * np.clip(g("rz_chg20_z"), -2.0, 2.0) if "rz_chg20_z" in col_map else 0.0)
        )
    return 1.0 / (1.0 + np.exp(-np.clip(sc, -10.0, 10.0)))


def _eval_bsq_tokens(K: np.ndarray, bsq: dict[str, np.ndarray] | None, fallback_p: float) -> np.ndarray:
    if bsq is None:
        return np.full(K.shape[0], fallback_p, dtype=np.float64)
    Kc = K - bsq["mean"]
    Ks = Kc / np.maximum(np.linalg.norm(Kc, axis=1, keepdims=True), 1e-6)
    bits = (Ks @ bsq["proj"] >= 0.0).astype(np.int32)
    tok = np.zeros(K.shape[0], dtype=np.int32)
    for b in range(bits.shape[1]):
        tok |= bits[:, b] << b
    return bsq["table"][tok].astype(np.float64)


def _eval_v5_model(mkt: str, X_meta_raw: np.ndarray, prior_b: np.ndarray, mm: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_imp = np.where(np.isfinite(X_meta_raw), X_meta_raw, mm["med"])
    Xn = np.clip((X_imp - mm["center"]) / mm["scale"], -5.0, 5.0).astype(np.float64)
    p_lr = 1.0 / (1.0 + np.exp(-np.clip(Xn @ mm["w_lr"] + mm["b_lr"], -12.0, 12.0)))
    p_gb = _eval_packed_gbdt(Xn, mm["gb"])
    mlp_p5, mlp_ptp = [], []
    for st in mm["mlps"]:
        z1 = Xn @ st["W1"] + st["b1"]
        a1 = z1 / (1.0 + np.exp(-np.clip(z1, -12.0, 12.0)))
        z2 = a1 @ st["W2"] + st["b2"]
        a2 = z2 / (1.0 + np.exp(-np.clip(z2, -12.0, 12.0)))
        out = a2 @ st["W3"] + st["b3"]
        p = 1.0 / (1.0 + np.exp(-np.clip(out, -12.0, 12.0)))
        mlp_p5.append(p[:, 0])
        mlp_ptp.append(p[:, 1])
    p5_mat = np.stack(mlp_p5, axis=0)
    p_mlp = np.mean(p5_mat, axis=0)
    mlp_std = np.std(p5_mat, axis=0)
    p_tp = np.mean(mlp_ptp, axis=0)
    p_ml = 0.35 * p_lr + 0.35 * p_gb + 0.30 * p_mlp
    w_ml = 0.40 if mkt == "ssec" else 0.30
    return w_ml * p_ml + (1.0 - w_ml) * prior_b, p_tp, mlp_std


def _compute_highfreq_live_tail(root: Path, hw: dict[str, Any], tail_k: int = 25) -> dict[str, dict[str, dict[str, Any]]]:
    from forecast_log.champion import _get_live_map as get_v3_live_map

    v3w = load_v3_weights()
    sw = load_sniper_weights()
    path = db_path(root)
    if v3w is None or sw is None or not path.is_file():
        return {}

    v3_live = get_v3_live_map(root)
    v4_live = get_sniper_live_map(root)

    from forecast_log.champion import CORE_INDEX_BAR_SYMBOLS, CORE_INDEX_MARKETS

    hf_bar_syms = tuple(
        dict.fromkeys(
            (
                *CORE_INDEX_BAR_SYMBOLS,
                "CN_RZRQ.EM",
                "510880.SS",
                "159915.SZ",
                "399001.SZ",
                *US_REGIME_BASKET,
                *CN_REGIME_BASKET,
            )
        )
    )
    conn = connect(path)
    try:
        sym_ph = ", ".join("?" for _ in hf_bar_syms)
        mkt_ph = ", ".join("?" for _ in CORE_INDEX_MARKETS)
        b_rows = conn.execute(
            f"SELECT symbol, date, open, high, low, close, volume FROM bars "
            f"WHERE is_closed = 1 AND close > 0 AND symbol IN ({sym_ph}) ORDER BY symbol, date",
            hf_bar_syms,
        ).fetchall()
        s_rows = conn.execute(
            f"SELECT market, date, flag, sell_flag, factors_packed FROM signals "
            f"WHERE market IN ({mkt_ph}) ORDER BY market, date",
            CORE_INDEX_MARKETS,
        ).fetchall()
    finally:
        conn.close()

    bars: dict[str, dict[str, Any]] = {}
    for r in b_rows:
        sym = str(r["symbol"])
        d_s = str(r["date"])
        b = bars.setdefault(sym, {"dates": [], "o": [], "h": [], "l": [], "c": [], "v": []})
        vol_v = _norm_ssec_vol(r["volume"]) if sym == "000001.SS" else (float(r["volume"]) if r["volume"] and float(r["volume"]) > 0 else math.nan)
        if b["dates"] and b["dates"][-1] == d_s:
            b["o"][-1] = float(r["open"]) if r["open"] is not None else math.nan
            b["h"][-1] = float(r["high"]) if r["high"] is not None else math.nan
            b["l"][-1] = float(r["low"]) if r["low"] is not None else math.nan
            b["c"][-1] = float(r["close"])
            b["v"][-1] = vol_v
        else:
            b["dates"].append(d_s)
            b["o"].append(float(r["open"]) if r["open"] is not None else math.nan)
            b["h"].append(float(r["high"]) if r["high"] is not None else math.nan)
            b["l"].append(float(r["low"]) if r["low"] is not None else math.nan)
            b["c"].append(float(r["close"]))
            b["v"].append(vol_v)

    if "SPY" not in bars or "000001.SS" not in bars:
        return {}

    sig_by_mkt: dict[str, dict[str, tuple[int, int, int]]] = {}
    rb_by_mkt_date: dict[str, dict[str, bool]] = {"spy": {}, "qqq": {}, "ssec": {}}
    vok_by_mkt_date: dict[str, dict[str, bool]] = {"spy": {}, "qqq": {}}
    for r in s_rows:
        m = str(r["market"])
        dt = str(r["date"])
        fl, sfl, fp = int(r["flag"] or 0), int(r["sell_flag"] or 0), int(r["factors_packed"] or 0)
        sig_by_mkt.setdefault(m, {})[dt] = (fl, sfl, fp)
        if m in ("spy", "qqq"):
            sl = [_unpack_slot(fp, s) for s in range(9)]
            v_ok = bool(sl[3] == 0 and sl[4] == 0 and sl[5] == 0 and sl[7] == 0 and sl[8] == 0)
            vok_by_mkt_date[m][dt] = v_ok
            rb_by_mkt_date[m][dt] = bool(((sl[0] > 0) or (sl[1] > 0) or (sl[2] > 0)) and v_ok)
        elif m == "ssec":
            rb_by_mkt_date[m][dt] = bool(fl)

    # Merge cached RZRQ fallback with live `CN_RZRQ.EM` bars from SQLite (100% pure numeric, 0 news table reads)
    rz_d_cache = hw.get("rzrq_dates") if hw.get("rzrq_dates") is not None else []
    rz_b_cache = hw.get("rzrq_bal") if hw.get("rzrq_bal") is not None else []
    rz_merged: dict[str, float] = {
        str(d_k): float(v_k)
        for d_k, v_k in zip(rz_d_cache, rz_b_cache)
        if float(v_k) > 0
    }
    if "CN_RZRQ.EM" in bars:
        for d_k, c_k in zip(bars["CN_RZRQ.EM"]["dates"], bars["CN_RZRQ.EM"]["c"]):
            if math.isfinite(c_k) and c_k > 0:
                rz_merged[str(d_k)] = float(c_k)
    rz_dates_sorted = sorted(rz_merged.keys())
    rz_bal_sorted = np.array([rz_merged[k] for k in rz_dates_sorted], dtype=np.float64)

    all_dates = sorted(set(bars["SPY"]["dates"]).union(set(bars["000001.SS"]["dates"])))
    all_ords = [date.fromisoformat(d).toordinal() for d in all_dates]
    n_all = len(all_dates)
    d_idx_map = {d: i for i, d in enumerate(all_dates)}

    def ffill_arr(sym: str, dv: bool = False) -> np.ndarray:
        out = np.full(n_all, np.nan)
        b = bars.get(sym)
        if not b:
            return out
        for d_s, c_v, v_v in zip(b["dates"], b["c"], b["v"]):
            pos = d_idx_map.get(d_s)
            if pos is not None:
                out[pos] = (c_v * v_v) if dv else c_v
        return _bounded_ffill_on_dates(out, all_ords, MAX_STALENESS_DAYS)

    tnx, fvx, dxy = ffill_arr("^TNX"), ffill_arr("^FVX"), ffill_arr("DX-Y.NYB")
    hyg, tlt = ffill_arr("HYG"), ffill_arr("TLT")
    vix, vix3m, vix9d, vvix, vxn, skew = (
        ffill_arr("^VIX"), ffill_arr("^VIX3M"), ffill_arr("^VIX9D"),
        ffill_arr("^VVIX"), ffill_arr("^VXN"), ffill_arr("^SKEW"),
    )
    uso, gold = ffill_arr("USO"), ffill_arr("GC=F")
    rsp, spy, qqq = ffill_arr("RSP"), ffill_arr("SPY"), ffill_arr("QQQ")
    fxi, ashr, cny = ffill_arr("FXI"), ffill_arr("ASHR"), ffill_arr("CNY=X")

    def sdiff(a: np.ndarray, k: int) -> np.ndarray:
        o = np.full(n_all, np.nan)
        o[k:] = a[k:] - a[:-k]
        return o

    def slret(a: np.ndarray, k: int) -> np.ndarray:
        o = np.full(n_all, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            l = np.where(a > 0, np.log(a), np.nan)
        o[k:] = l[k:] - l[:-k]
        return o

    vix_off = np.full(n_all, np.nan)
    for i in range(252, n_all):
        w = vix[i - 251 : i + 1]
        if np.all(np.isfinite(w)) and np.median(w) > 0:
            vix_off[i] = math.log(vix[i] / float(np.median(w)))

    f1 = -_expanding_z(sdiff(tnx, 20), 90)
    f2 = -_expanding_z(sdiff(tnx, 5), 90)
    f3 = -_expanding_z(slret(dxy, 20), 90)
    f4 = _expanding_z(slret(hyg / np.where(tlt > 0, tlt, np.nan), 20), 90)
    f5 = _expanding_z(vix_off, 90)
    st = np.column_stack([f1, f2, f3, f4, f5])
    comp5 = _post_warmup_comp5(st, min_active=4)
    comp5_pct = np.full(n_all, np.nan)
    from bisect import bisect_right, insort
    hc: list[float] = []
    for i, v in enumerate(comp5):
        if np.isfinite(v):
            fv = float(v)
            insort(hc, fv)
            if len(hc) >= 120:
                comp5_pct[i] = bisect_right(hc, fv) / len(hc)

    dv_sh, dv_sds, dv_psq, dv_qid = ffill_arr("SH", True), ffill_arr("SDS", True), ffill_arr("PSQ", True), ffill_arr("QID", True)
    dv_spy, dv_qqq = ffill_arr("SPY", True), ffill_arr("QQQ", True)
    sr_us = (dv_sh + 2.0 * dv_sds + dv_psq + 2.0 * dv_qid) / np.where((dv_spy + dv_qqq) > 0, dv_spy + dv_qqq, np.nan)
    short_z20_us = _roll_z(np.where(sr_us > 0, np.log(sr_us), np.nan), 20, 20)

    ssec_b = bars["000001.SS"]
    ssec_dv_map = {
        d: c_v * v_v
        for d, c_v, v_v in zip(ssec_b["dates"], ssec_b["c"], ssec_b["v"])
        if math.isfinite(c_v) and math.isfinite(v_v) and v_v > 0
    }
    hz_mat = np.full((n_all, 4), np.nan)
    for j, sym in enumerate(("510300.SS", "510050.SS", "510500.SS", "159919.SZ")):
        eb = bars.get(sym)
        if not eb:
            continue
        m_dates, m_ratios = [], []
        for d_s, c_v, v_v in zip(eb["dates"], eb["c"], eb["v"]):
            den = ssec_dv_map.get(d_s)
            if den and den > 0 and math.isfinite(c_v) and math.isfinite(v_v) and v_v > 0:
                m_dates.append(d_s)
                m_ratios.append(math.log((c_v * v_v) / den))
        z_arr = _roll_z(np.array(m_ratios, dtype=np.float64), 20, 20)
        for d_s, z_v in zip(m_dates, z_arr):
            pos = d_idx_map.get(d_s)
            if pos is not None:
                hz_mat[pos, j] = z_v
        hz_mat[:, j] = _bounded_ffill_on_dates(hz_mat[:, j], all_ords, MAX_STALENESS_DAYS)

    h_act = np.sum(np.isfinite(hz_mat), axis=1)
    h_mean = np.zeros(n_all, dtype=np.float64)
    if np.any(h_act > 0):
        h_mean[h_act > 0] = np.nanmean(hz_mat[h_act > 0], axis=1)

    ev_file = root / "data" / "events.json"
    cal = json.loads(ev_file.read_text(encoding="utf-8"))["calendar"] if ev_file.is_file() else {"cpi": [], "nfp": [], "fomc": []}

    def days_to(ev_list: list[str]) -> np.ndarray:
        ords = sorted(date.fromisoformat(d).toordinal() for d in ev_list)
        out = np.full(n_all, 30.0)
        for i, d_s in enumerate(all_dates):
            cur = date.fromisoformat(d_s).toordinal()
            p = bisect_left(ords, cur)
            if p < len(ords):
                out[i] = min(30.0, float(ords[p] - cur))
        return out

    to_cpi, to_nfp, to_fomc = days_to(cal["cpi"]), days_to(cal["nfp"]), days_to(cal["fomc"])

    vix_z20 = _roll_z(np.where(vix > 0, np.log(vix), np.nan), 20, 20)
    vix_term = np.log(np.where((vix > 0) & (vix3m > 0), vix / vix3m, np.nan))
    vix_short = np.log(np.where((vix9d > 0) & (vix > 0), vix9d / vix, np.nan))
    vix_revert1 = -slret(vix, 1)
    hyg_tlt_r5 = slret(hyg / np.where(tlt > 0, tlt, np.nan), 5)

    ss_dates = ssec_b["dates"]
    ss_ords = [date.fromisoformat(d).toordinal() for d in ss_dates]
    n_ss = len(ss_dates)
    ss_close = np.array(ssec_b["c"], dtype=np.float64)

    def _cn_align_on_ssec(sym: str, use_vol: bool = False) -> np.ndarray:
        arr = np.full(n_ss, np.nan)
        eb = bars.get(sym)
        if not eb or not eb["dates"]:
            return arr
        ed = eb["dates"]
        e_ords = [date.fromisoformat(d).toordinal() for d in ed]
        ev = eb["v"] if use_vol else eb["c"]
        for i_s, d_s in enumerate(ss_dates):
            j_e = bisect_right(ed, d_s) - 1
            if (
                j_e >= 0
                and math.isfinite(ev[j_e])
                and ev[j_e] > 0
                and (ss_ords[i_s] - e_ords[j_e]) <= MAX_STALENESS_DAYS
            ):
                arr[i_s] = float(ev[j_e])
        return arr

    def _cn_lret20(a: np.ndarray) -> np.ndarray:
        out_r = np.full(n_ss, np.nan)
        if n_ss <= 20:
            return out_r
        with np.errstate(divide="ignore", invalid="ignore"):
            ok = (a[20:] > 0) & (a[:-20] > 0) & np.isfinite(a[20:]) & np.isfinite(a[:-20])
            sl = np.full(n_ss - 20, np.nan)
            sl[ok] = np.log(a[20:][ok] / a[:-20][ok])
            out_r[20:] = sl
        return out_r

    def _map_ss_to_all(vals_ss: np.ndarray) -> np.ndarray:
        out_a = np.full(n_all, np.nan)
        for d_s, val_v in zip(ss_dates, vals_ss):
            pos = d_idx_map.get(d_s)
            if pos is not None and math.isfinite(val_v):
                out_a[pos] = float(val_v)
        return _bounded_ffill_on_dates(out_a, all_ords, MAX_STALENESS_DAYS)

    div_r20 = _cn_lret20(_cn_align_on_ssec("510880.SS"))
    cyb_r20 = _cn_lret20(_cn_align_on_ssec("159915.SZ"))
    sz_r20 = _cn_lret20(_cn_align_on_ssec("399001.SZ"))
    sz_v_ss = _cn_align_on_ssec("399001.SZ", use_vol=True)
    dg_ss = div_r20 - np.where(np.isfinite(cyb_r20), cyb_r20, sz_r20)
    shsz_ss = _cn_lret20(ss_close) - sz_r20
    with np.errstate(divide="ignore", invalid="ignore"):
        szvol_ss = _roll_z(np.where(sz_v_ss > 0, np.log(sz_v_ss), np.nan), 20, 15)

    div_growth_r20 = _map_ss_to_all(dg_ss)
    sh_sz_r20 = _map_ss_to_all(shsz_ss)
    sz_vol_z20 = _map_ss_to_all(szvol_ss)

    cross_mat = np.column_stack([
        comp5, comp5_pct, f1, f2, f3, f4, f5,
        sdiff(tnx, 5), _roll_z(tnx - fvx, 252, 40),
        vix_z20, vix_term, vix_short, vix_revert1,
        np.log(np.where((vxn > 0) & (vix > 0), vxn / vix, np.nan)),
        _roll_z(np.where(vvix > 0, np.log(vvix), np.nan), 20, 20),
        _roll_z(skew, 252, 40), (skew >= 145.0).astype(np.float64),
        hyg_tlt_r5,
        slret(rsp / np.where(spy > 0, spy, np.nan), 20),
        slret(qqq / np.where(spy > 0, spy, np.nan), 20),
        slret(uso, 20), slret(gold, 20),
        slret(fxi, 1), slret(fxi, 5), slret(ashr, 1), slret(cny, 20),
        short_z20_us, h_mean, ((h_act >= 3) & (h_mean >= 1.5)).astype(np.float64),
        ((to_cpi <= 3.0) & (comp5_pct >= 0.5)).astype(np.float64),
        ((to_nfp >= 3.0) & (to_nfp <= 7.0) & (comp5_pct >= 0.5)).astype(np.float64),
        (to_fomc <= 1.0).astype(np.float64), to_fomc,
        div_growth_r20, sh_sz_r20, sz_vol_z20,
    ]).astype(np.float64)

    idx_all = {c: i for i, c in enumerate(ALL_V6_COLS)}
    basket_series_live: dict[str, tuple[list[str], np.ndarray]] = {
        bsym: (bars[bsym]["dates"], np.array(bars[bsym]["c"], dtype=np.float64))
        for bsym in set(US_REGIME_BASKET).union(CN_REGIME_BASKET)
        if bsym in bars
    }
    out_by_mkt: dict[str, dict[str, dict[str, Any]]] = {}

    for mkt, sym in (("spy", "SPY"), ("qqq", "QQQ"), ("ssec", "000001.SS")):
        if sym not in bars:
            continue
        b = bars[sym]
        msig = sig_by_mkt.get(mkt, {})
        extra_sig_dates = sorted(d for d in msig if d > b["dates"][-1])
        dates = list(b["dates"]) + extra_sig_dates + ["next_open"]
        n_m = len(dates)
        n_b = len(b["dates"])

        c = np.full(n_m, np.nan)
        o = np.full(n_m, np.nan)
        h = np.full(n_m, np.nan)
        l = np.full(n_m, np.nan)
        v = np.full(n_m, np.nan)
        c[:n_b], o[:n_b], h[:n_b], l[:n_b], v[:n_b] = b["c"], b["o"], b["h"], b["l"], b["v"]

        log_c = np.where(c > 0, np.log(c), np.nan)
        ret1 = np.full(n_m, np.nan)
        ret1[1:] = log_c[1:] - log_c[:-1]
        sig20 = np.full(n_m, np.nan)
        sma20 = np.full(n_m, np.nan)
        sd20_c = np.full(n_m, np.nan)
        sma50 = np.full(n_m, np.nan)
        sma200 = np.full(n_m, np.nan)
        for i in range(19, n_m):
            w = ret1[i - 19 : i + 1]
            if np.all(np.isfinite(w)):
                sig20[i] = float(np.std(w))
            wc = log_c[i - 19 : i + 1]
            if np.all(np.isfinite(wc)):
                sma20[i] = float(np.mean(wc))
                sd20_c[i] = float(np.std(wc))
        for i in range(49, n_m):
            wc50 = log_c[i - 49 : i + 1]
            if np.all(np.isfinite(wc50)):
                sma50[i] = float(np.mean(wc50))
        for i in range(199, n_m):
            wc200 = log_c[i - 199 : i + 1]
            if np.all(np.isfinite(wc200)):
                sma200[i] = float(np.mean(wc200))

        def rk(k: int) -> np.ndarray:
            r = np.full(n_m, np.nan)
            r[k:] = log_c[k:] - log_c[:-k]
            return r

        r2, r3, r5, r10, r20, r60 = rk(2), rk(3), rk(5), rk(10), rk(20), rk(60)
        s2 = np.where(sig20 > 1e-8, r2 / (math.sqrt(2.0) * sig20), np.nan)
        s3 = np.where(sig20 > 1e-8, r3 / (math.sqrt(3.0) * sig20), np.nan)
        s5 = np.where(sig20 > 1e-8, r5 / (math.sqrt(5.0) * sig20), np.nan)
        s10 = np.where(sig20 > 1e-8, r10 / (math.sqrt(10.0) * sig20), np.nan)
        s20 = np.where(sig20 > 1e-8, r20 / (math.sqrt(20.0) * sig20), np.nan)
        vol_z20 = _roll_z(np.where(v > 0, np.log(v), np.nan), 20, 20)

        rsi2 = (_calc_rsi(c, 2) - 50.0) / 50.0
        rsi3 = (_calc_rsi(c, 3) - 50.0) / 50.0
        rsi5 = (_calc_rsi(c, 5) - 50.0) / 50.0
        rsi14 = (_calc_rsi(c, 14) - 50.0) / 50.0
        bb_z20 = np.where(sd20_c > 1e-8, (log_c - sma20) / sd20_c, np.nan)
        dist50_z = np.where(sig20 > 1e-8, (log_c - sma50) / (math.sqrt(20.0) * sig20), np.nan)
        dist200_z = np.where(sig20 > 1e-8, (log_c - sma200) / (math.sqrt(60.0) * sig20), np.nan)

        down_streak = np.zeros(n_m, dtype=np.float64)
        up_streak = np.zeros(n_m, dtype=np.float64)
        for i in range(1, n_m):
            if np.isfinite(ret1[i]):
                down_streak[i] = min(8.0, down_streak[i - 1] + 1.0) if ret1[i] < 0 else 0.0
                up_streak[i] = min(8.0, up_streak[i - 1] + 1.0) if ret1[i] > 0 else 0.0

        with np.errstate(divide="ignore", invalid="ignore"):
            rng_hl = np.where(h > l, h - l, 1.0)
            valid_hl = (h > l) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c) & np.isfinite(o)
            clv = np.where(valid_hl, (c - l) / rng_hl * 2.0 - 1.0, 0.0)
            ibs = np.where(valid_hl, (c - l) / rng_hl, 0.5)
            lower_wick = np.where(valid_hl, (np.minimum(o, c) - l) / rng_hl, 0.0)
            upper_wick = np.where(valid_hl, (h - np.maximum(o, c)) / rng_hl, 0.0)
            intraday_rng = np.where((h > 0) & (l > 0), np.log(h / l), np.nan)
        ibs3 = np.full(n_m, 0.5)
        for i in range(2, n_m):
            ibs3[i] = float(np.mean(ibs[i - 2 : i + 1]))
        rng_z20 = _roll_z(intraday_rng, 20, 20)

        dd20 = np.full(n_m, np.nan)
        dd60 = np.full(n_m, np.nan)
        for i in range(59, n_m):
            if np.isfinite(sig20[i]) and sig20[i] > 1e-8:
                if np.all(np.isfinite(log_c[i - 19 : i + 1])):
                    dd20[i] = (log_c[i] - float(np.max(log_c[i - 19 : i + 1]))) / (math.sqrt(10.0) * sig20[i])
                if np.all(np.isfinite(log_c[i - 59 : i + 1])):
                    dd60[i] = (log_c[i] - float(np.max(log_c[i - 59 : i + 1]))) / (math.sqrt(20.0) * sig20[i])

        panic_vol = np.maximum(0.0, -np.nan_to_num(s5, nan=0.0)) * np.maximum(0.0, np.nan_to_num(vol_z20, nan=0.0))
        euphoria_weak_vol = np.maximum(0.0, np.nan_to_num(s5, nan=0.0)) * np.maximum(0.0, 0.8 - np.nan_to_num(vol_z20, nan=0.0))
        quiet_pullback = np.maximum(0.0, -np.nan_to_num(s5, nan=0.0)) * np.maximum(0.0, -np.nan_to_num(vol_z20, nan=0.0))

        # Kronos V6 VWAP center-of-gravity & candlestick anatomy arrays on closed bars
        with np.errstate(divide="ignore", invalid="ignore"):
            log_o = np.where(o > 0, np.log(o), log_c)
            log_h = np.where(h > 0, np.log(h), log_c)
            log_l = np.where(l > 0, np.log(l), log_c)
            tp = np.where(np.isfinite(h) & np.isfinite(l) & np.isfinite(c), (h + l + 2.0 * c) / 4.0, c)
            amt = np.where((tp > 0) & (v > 0), tp * v, np.nan)
            log_amt = np.where(amt > 0, np.log(amt), np.where(v > 0, np.log(v), np.nan))
            body_bar = np.where(valid_hl, (c - o) / rng_hl, 0.0)
        amt_z20 = np.nan_to_num(_roll_z(log_amt, 20, 12), nan=0.0)
        rng_z20_k = np.nan_to_num(_roll_z(intraday_rng, 20, 12), nan=0.0)
        vol_z20_k = np.nan_to_num(_roll_z(np.where(v > 0, np.log(v), np.nan), 20, 15), nan=0.0)
        vol_wick_diff = np.clip((lower_wick - upper_wick) * np.clip(vol_z20_k + 1.0, 0.25, 3.0), -5.0, 5.0)
        ret_z_k = np.where(sig20 > 1e-8, np.clip(ret1 / sig20, -5.0, 5.0), 0.0)

        vwap5_z = np.zeros(n_m, dtype=np.float64)
        vwap20_z = np.zeros(n_m, dtype=np.float64)
        range_comp5 = np.zeros(n_m, dtype=np.float64)
        for i in range(19, n_b):
            s20_i = sig20[i]
            if not (np.isfinite(s20_i) and s20_i > 1e-8 and np.isfinite(c[i]) and c[i] > 0):
                continue
            v5_w = v[i - 4 : i + 1]
            tp5_w = tp[i - 4 : i + 1]
            if np.all(np.isfinite(v5_w)) and np.sum(v5_w) > 0 and np.all(np.isfinite(tp5_w)):
                vw5 = float(np.sum(tp5_w * v5_w) / np.sum(v5_w))
                if vw5 > 0:
                    vwap5_z[i] = float(np.clip(math.log(c[i] / vw5) / (math.sqrt(3.0) * s20_i), -5.0, 5.0))
            v20_w = v[i - 19 : i + 1]
            tp20_w = tp[i - 19 : i + 1]
            if np.all(np.isfinite(v20_w)) and np.sum(v20_w) > 0 and np.all(np.isfinite(tp20_w)):
                vw20 = float(np.sum(tp20_w * v20_w) / np.sum(v20_w))
                if vw20 > 0:
                    vwap20_z[i] = float(np.clip(math.log(c[i] / vw20) / (math.sqrt(10.0) * s20_i), -5.0, 5.0))
            r5_w = intraday_rng[i - 4 : i + 1]
            r20_w = intraday_rng[i - 19 : i + 1]
            if np.all(np.isfinite(r5_w)) and np.all(np.isfinite(r20_w)) and np.mean(r20_w) > 1e-8:
                range_comp5[i] = float(np.clip(math.log(float(np.mean(r5_w)) / float(np.mean(r20_w))), -3.0, 3.0))

        micro_raw = np.column_stack([vwap5_z, vwap20_z, vol_wick_diff, range_comp5])
        micro_t1 = np.zeros_like(micro_raw)
        micro_t1[1 : n_b + 1] = np.nan_to_num(micro_raw[:n_b], nan=0.0)
        for i in range(n_b + 1, n_m):
            micro_t1[i] = np.nan_to_num(micro_raw[n_b - 1], nan=0.0)

        tgt_raw = np.column_stack([
            np.where(sig20 > 1e-8, ret1 / sig20, np.nan),
            s2, s3, s5, s10, s20, r60, vol_z20,
            rsi2, rsi3, rsi5, rsi14, bb_z20, dist50_z, dist200_z,
            down_streak / 4.0, up_streak / 4.0, clv, ibs3 - 0.5, lower_wick, upper_wick, rng_z20,
            dd20, dd60, panic_vol, euphoria_weak_vol, quiet_pullback,
            _roll_z(np.where(sig20 > 0, np.log(sig20), np.nan), 252, 40),
        ])
        tgt_t1 = np.full_like(tgt_raw, np.nan)
        tgt_t1[1:] = tgt_raw[:-1]
        for i in range(n_b + 1, n_m):
            tgt_t1[i] = tgt_raw[n_b - 1]

        gap_ret = np.zeros(n_m, dtype=np.float64)
        gap_z = np.zeros(n_m, dtype=np.float64)
        for i in range(1, n_b):
            if np.isfinite(o[i]) and o[i] > 0 and np.isfinite(c[i - 1]) and c[i - 1] > 0:
                gr = math.log(o[i] / c[i - 1])
                gap_ret[i] = gr
                if np.isfinite(sig20[i - 1]) and sig20[i - 1] > 1e-8:
                    gap_z[i] = float(np.clip(gr / sig20[i - 1], -6.0, 6.0))

        eval_start = max(60, n_m - (tail_k + 3))
        eval_indices = list(range(eval_start, n_m))
        n_ev = len(eval_indices)
        eval_date_strs = [dates[idx] for idx in eval_indices]
        rz5_sub, rz20_sub = compute_ssec_rzrq_features(eval_date_strs, rz_dates_sorted, rz_bal_sorted)
        vsumd5_sub = compute_qlib_vsumd5(b["dates"], np.array(b["v"], dtype=np.float64), eval_date_strs)
        ed_sub, fused_sub = compute_vibe_fused_regime(
            eval_date_strs,
            basket_series_live,
            US_REGIME_BASKET if mkt in ("spy", "qqq") else CN_REGIME_BASKET,
        )
        X_sub = np.full((n_ev, len(ALL_V6_COLS)), np.nan, dtype=np.float64)
        rb_sub = np.zeros(n_ev, dtype=bool)
        vok_sub = np.zeros(n_ev, dtype=bool)
        both_sub = np.zeros(n_ev, dtype=bool)
        K_bsq_sub = np.zeros((n_ev, 26 if mkt in ("spy", "qqq") else 22), dtype=np.float64)

        last_dt_obj = date.fromisoformat(b["dates"][-1])
        for k_i, idx in enumerate(eval_indices):
            d_s = dates[idx]
            q_d = "9999-12-31" if d_s == "next_open" else d_s
            c_idx = bisect_left(all_dates, q_d) - 1
            dt_obj = last_dt_obj if d_s == "next_open" else date.fromisoformat(d_s)
            tom = 1.0 if (dt_obj.day <= 4 or dt_obj.day >= 27) else 0.0
            dow_m = 1.0 if dt_obj.weekday() == 0 else 0.0
            dow_f = 1.0 if dt_obj.weekday() == 4 else 0.0
            if c_idx >= 0:
                X_sub[k_i] = np.concatenate([
                    tgt_t1[idx],
                    cross_mat[c_idx],
                    [gap_ret[idx], gap_z[idx], tom, dow_m, dow_f],
                    micro_t1[idx],
                    [rz5_sub[k_i], rz20_sub[k_i]],
                ])
            ref_sig_dt = b["dates"][-1] if d_s == "next_open" else d_s
            rb_sub[k_i] = rb_by_mkt_date[mkt].get(d_s, rb_by_mkt_date[mkt].get(ref_sig_dt, False))
            if mkt in ("spy", "qqq"):
                vok_sub[k_i] = vok_by_mkt_date[mkt].get(d_s, vok_by_mkt_date[mkt].get(ref_sig_dt, False))
                both_sub[k_i] = bool(rb_by_mkt_date["spy"].get(ref_sig_dt, False) and rb_by_mkt_date["qqq"].get(ref_sig_dt, False))

            # Build BSQ candlestick input strictly from closed bars `< end_closed` + `Open[idx]` gap
            end_closed = min(idx, n_b)
            gz_bsq = float(np.clip(gap_z[idx], -5.0, 5.0)) if idx < n_b else 0.0
            if end_closed >= 21:
                if mkt in ("spy", "qqq"):
                    w_o = log_o[end_closed - 5 : end_closed]
                    w_h = log_h[end_closed - 5 : end_closed]
                    w_l = log_l[end_closed - 5 : end_closed]
                    w_c = log_c[end_closed - 5 : end_closed]
                    if np.all(np.isfinite(w_c)) and np.all(np.isfinite(w_h)) and np.all(np.isfinite(w_l)):
                        p_stack = np.concatenate([w_o, w_h, w_l, w_c])
                        p_mean = float(np.mean(p_stack))
                        s_prev = float(sig20[end_closed - 1]) if np.isfinite(sig20[end_closed - 1]) else 1e-3
                        p_std = max(float(np.std(p_stack)), s_prev, 1e-4)
                        w_a20 = log_amt[end_closed - 20 : end_closed]
                        w_a5 = log_amt[end_closed - 5 : end_closed]
                        if np.all(np.isfinite(w_a5)) and np.sum(np.isfinite(w_a20)) >= 10:
                            na = np.clip((w_a5 - float(np.nanmean(w_a20))) / max(float(np.nanstd(w_a20)), 1e-3), -5.0, 5.0)
                        else:
                            na = np.zeros(5, dtype=np.float64)
                        K_bsq_sub[k_i] = np.concatenate([
                            np.clip((w_o - p_mean) / p_std, -5.0, 5.0),
                            np.clip((w_h - p_mean) / p_std, -5.0, 5.0),
                            np.clip((w_l - p_mean) / p_std, -5.0, 5.0),
                            np.clip((w_c - p_mean) / p_std, -5.0, 5.0),
                            na,
                            [gz_bsq],
                        ])
                else:
                    s_prev = float(sig20[end_closed - 1]) if np.isfinite(sig20[end_closed - 1]) else 0.0
                    if s_prev > 1e-8 and np.all(np.isfinite(log_c[end_closed - 5 : end_closed])):
                        s5_z = float(np.clip((log_c[end_closed - 1] - log_c[end_closed - 6]) / (math.sqrt(5.0) * s_prev), -5.0, 5.0)) if np.isfinite(log_c[end_closed - 6]) else 0.0
                        K_bsq_sub[k_i] = np.concatenate([
                            np.nan_to_num(ret_z_k[end_closed - 3 : end_closed], nan=0.0),
                            body_bar[end_closed - 3 : end_closed] * 2.0,
                            clv[end_closed - 3 : end_closed] * 1.5,
                            (lower_wick[end_closed - 3 : end_closed] - upper_wick[end_closed - 3 : end_closed]) * 2.5,
                            np.clip(rng_z20_k[end_closed - 3 : end_closed], -4.0, 4.0),
                            np.clip(amt_z20[end_closed - 3 : end_closed], -4.0, 4.0),
                            [s5_z, vwap5_z[end_closed - 1], range_comp5[end_closed - 1], gz_bsq],
                        ])

        if mkt in ("spy", "qqq"):
            rsi2_raw = X_sub[:, idx_all["rsi2"]]
            s5_raw = X_sub[:, idx_all["s5"]]
            rescue_ok = (np.isfinite(rsi2_raw) & (rsi2_raw <= -0.85)) | (np.isfinite(s5_raw) & (s5_raw <= -1.40))
            cand_sub = rb_sub | (vok_sub & rescue_ok)
        else:
            cand_sub = rb_sub

        cols = hw["us_meta_cols"] if mkt in ("spy", "qqq") else hw["cn_meta_cols"]
        X_meta = X_sub[:, [idx_all[col] for col in cols]]
        col_map = {col: j for j, col in enumerate(cols)}
        prior_b = _stationary_prior(mkt, X_meta, col_map, cand_sub if mkt == "spy" else rb_sub, both_sub if mkt in ("spy", "qqq") else None)
        mm = hw["mkt_models"][mkt]
        pv6_arr, ptp_arr, mstd_arr = _eval_v5_model(mkt, X_meta, prior_b, mm)
        pbsq_arr = _eval_bsq_tokens(K_bsq_sub, mm.get("bsq"), mm.get("live_bsq_base", 0.55))

        core_target_cols = ("s5", "rsi2", "vol_z20", "dist200_z")
        mkt_map: dict[str, dict[str, Any]] = {}
        for k_i, idx in enumerate(eval_indices):
            d_s = dates[idx]
            dt_obj = last_dt_obj if d_s == "next_open" else date.fromisoformat(d_s)
            q_d = "9999-12-31" if d_s == "next_open" else d_s
            c_idx = bisect_left(all_dates, q_d) - 1

            blind_reasons: list[str] = []
            if c_idx < 0 or (dt_obj - date.fromisoformat(all_dates[c_idx])).days > MAX_STALENESS_DAYS:
                blind_reasons.append("cross_asset_axis_stale")
            if not math.isfinite(float(X_sub[k_i, idx_all["comp5"]])):
                blind_reasons.append("cross_asset_comp5_blind")
            if any(not math.isfinite(float(X_sub[k_i, idx_all[col_k]])) for col_k in core_target_cols):
                blind_reasons.append("target_price_vol_blind")

            missing_cols = [cols[j_c] for j_c in range(len(cols)) if not math.isfinite(float(X_meta[k_i, j_c]))]
            missing_frac = len(missing_cols) / max(1, len(cols))
            if missing_frac > 0.20:
                blind_reasons.append("excess_missing_meta_features")

            crec = v3w["oos_lookup"].get((mkt, d_s)) or v3_live.get(mkt, {}).get(d_s)
            srec = sw["oos_lookup"].get((mkt, d_s)) or v4_live.get(mkt, {}).get(d_s)
            v4_pb = float(srec["p_sniper_buy"]) if (srec is not None and not srec.get("blind")) else None
            v3_p5 = float(crec["p_up_5d"]) if (crec is not None and not crec.get("blind")) else None
            pv6 = float(pv6_arr[k_i])
            pbsq = float(pbsq_arr[k_i])
            mstd = float(mstd_arr[k_i])
            bsq_edge = pbsq - mm.get("live_bsq_base", 0.55)
            mstd_cent = mstd - mm.get("live_med_mstd", 0.02)

            # 子模型融合：辅助子模型缺失时按剩余有效权重重归一化并扣减不确定性惩罚，绝不塞 0.57 / 0.59 假偏多默认值；核心主力子模型缺失直接标 BLIND
            if mkt == "spy":
                p_core = 0.80 * pv6 + 0.20 * pbsq
                if v4_pb is None and v3_p5 is None:
                    blind_reasons.append("submodels_v3_v4_blind")
                    phf = p_core
                else:
                    terms = [(0.35, p_core), (0.40, v4_pb), (0.25, v3_p5)]
                    w_sum = sum(w for w, val in terms if val is not None)
                    base_mix = sum(w * val for w, val in terms if val is not None) / w_sum
                    avail = [x for x in (pv6, pbsq, v4_pb, v3_p5) if x is not None]
                    sub_s = float(np.std(avail)) + 0.50 * mstd
                    miss_pen = 0.015 if w_sum < 0.999 else 0.0
                    phf = base_mix - 0.25 * sub_s - miss_pen
            elif mkt == "qqq":
                if v4_pb is None:
                    blind_reasons.append("primary_submodel_v4_blind")
                    phf = pv6
                elif v3_p5 is not None:
                    phf = 0.65 * v4_pb + 0.35 * v3_p5 + 0.04 * bsq_edge - 0.01 * mstd_cent
                else:
                    phf = 0.65 * v4_pb + 0.35 * pv6 + 0.04 * bsq_edge - 0.01 * mstd_cent - 0.015
            else:
                avail_cn = [x for x in (pv6, v4_pb, v3_p5) if x is not None]
                hstd_cent = (float(np.std(avail_cn)) - mm.get("live_med_hstd", 0.04)) if len(avail_cn) >= 2 else 0.02
                v6_mod = pv6 + 0.15 * bsq_edge - 0.50 * mstd_cent - 0.25 * hstd_cent
                if v4_pb is not None:
                    phf = 0.88 * v6_mod + 0.12 * v4_pb
                else:
                    phf = v6_mod - 0.010

            if 0.0 < missing_frac <= 0.20:
                phf -= 0.02 * missing_frac

            tb = mm["live_thr_buy"]
            ts = mm["live_thr_strong"]
            dg_veto_thr = mm.get("live_dg_veto", 999.0)
            if mkt in ("spy", "qqq") or dg_veto_thr >= 900.0:
                dg_ok = True
            else:
                raw_dg = float(X_sub[k_i, idx_all["div_growth_r20"]]) if "div_growth_r20" in idx_all else math.nan
                # 否决传感器盲态（NaN）绝不当通过（Fail-Closed）
                dg_ok = bool(math.isfinite(raw_dg) and raw_dg <= dg_veto_thr)

            regime_or_vol_blind = (not math.isfinite(float(ed_sub[k_i]))) or (not math.isfinite(float(vsumd5_sub[k_i])))
            if mkt == "spy":
                prev_cand = bool((k_i >= 1 and cand_sub[k_i - 1]) or (k_i >= 2 and cand_sub[k_i - 2]))
                raw_short_z = float(X_sub[k_i, idx_all["short_z20_us"]])
                short_crowded = math.isfinite(raw_short_z) and raw_short_z >= 0.30
                day1_ok = bool(prev_cand or short_crowded or phf >= 0.5 * (tb + ts))
                fused_trip = bool(regime_or_vol_blind or (fused_sub[k_i] > 0.5 and vsumd5_sub[k_i] <= -0.15))
                fused_ok = bool(not (fused_trip and phf < 0.5 * (tb + ts)))
            elif mkt == "qqq":
                day1_ok = True
                fused_trip = bool(regime_or_vol_blind or (fused_sub[k_i] > 0.5 and vsumd5_sub[k_i] <= -0.15))
                fused_ok = bool(not (fused_trip and phf < 0.5 * (tb + ts)))
            else:
                day1_ok = True
                fused_trip = bool(regime_or_vol_blind or (fused_sub[k_i] > 0.5 and vsumd5_sub[k_i] <= -0.15))
                fused_ok = bool(not (fused_trip and phf < ts))

            data_blind = bool(blind_reasons)
            is_b = 1 if ((not data_blind) and cand_sub[k_i] and dg_ok and phf >= tb and day1_ok and fused_ok) else 0

            v3_s_ok = bool(crec is not None and (not crec.get("blind")) and crec.get("p_v3", crec["p_up_5d"]) <= crec.get("thr_03", crec["thr_05"]))
            v4_sm = (srec["p_sniper_sell"] - srec["sell_q985"]) if (srec is not None and not srec.get("blind")) else -1.0
            tom_now = bool(math.isfinite(float(X_sub[k_i, idx_all["tom_flag"]])) and X_sub[k_i, idx_all["tom_flag"]] > 0.5)
            raw_d200 = float(X_sub[k_i, idx_all["dist200_z"]])
            d200_ok = bool(math.isfinite(raw_d200) and raw_d200 <= 0.50)

            if data_blind:
                is_s = 0
            elif mkt == "spy":
                is_s = 1 if (not is_b and v3_s_ok and (not tom_now) and v4_sm >= -0.025) else 0
            elif mkt == "qqq":
                is_s = 1 if (not is_b and v3_s_ok and (d200_ok or v4_sm >= 0.0)) else 0
            else:
                is_s = 1 if (not is_b and (v4_sm >= 0.0 or (v3_s_ok and (not tom_now) and v4_sm >= -0.005))) else 0

            ptp_blend = (
                0.55 * float(ptp_arr[k_i]) + 0.45 * float(srec["p_tp_5d"])
                if (srec is not None and not srec.get("blind"))
                else float(ptp_arr[k_i])
            )
            mkt_map[d_s] = {
                "p_hf": float(phf),
                "p_v5": pv6,
                "p_tp_hf": ptp_blend,
                "thr_buy": tb,
                "thr_strong": ts,
                "buy_flag": is_b,
                "sell_flag": is_s,
                "blind": data_blind,
                "blind_reasons": blind_reasons,
                "degraded_cols": missing_cols,
                "source": "live_numpy_highfreq_v6",
            }
        out_by_mkt[mkt] = mkt_map
    return out_by_mkt


def get_highfreq_live_map(root: Path) -> dict[str, dict[str, dict[str, Any]]]:
    hw = load_highfreq_weights()
    if hw is None:
        return {}
    path = db_path(root)
    if not path.is_file():
        return {}
    from forecast_log.champion import CORE_INDEX_BAR_SYMBOLS, CORE_INDEX_MARKETS

    hf_bar_syms = tuple(
        dict.fromkeys(
            (
                *CORE_INDEX_BAR_SYMBOLS,
                "CN_RZRQ.EM",
                "510880.SS",
                "159915.SZ",
                "399001.SZ",
                *US_REGIME_BASKET,
                *CN_REGIME_BASKET,
            )
        )
    )
    conn = connect(path)
    try:
        sym_ph = ", ".join("?" for _ in hf_bar_syms)
        mkt_ph = ", ".join("?" for _ in CORE_INDEX_MARKETS)
        fp_row = conn.execute(
            f"SELECT MAX(date), COUNT(*), MAX(fetched_at) FROM bars WHERE symbol IN ({sym_ph})",
            hf_bar_syms,
        ).fetchone()
        sig_row = conn.execute(
            f"SELECT MAX(date), COUNT(*) FROM signals WHERE market IN ({mkt_ph})",
            CORE_INDEX_MARKETS,
        ).fetchone()
    finally:
        conn.close()
    key = (str(root.resolve()), f"hf_v6:{tuple(fp_row) if fp_row else None}:{tuple(sig_row) if sig_row else None}")
    cached = _HIGHFREQ_LIVE_CACHE.get(key)
    if cached is not None:
        return cached
    res = _compute_highfreq_live_tail(root, hw, tail_k=25)
    if len(_HIGHFREQ_LIVE_CACHE) >= 4:
        _HIGHFREQ_LIVE_CACHE.pop(next(iter(_HIGHFREQ_LIVE_CACHE)))
    _HIGHFREQ_LIVE_CACHE[key] = res
    return res


def _compute_highfreq_gate_masks(root: Path, hw: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Compute exact 16-bit AI interception gate bitmasks for 2015+ OOS & live sessions across `spy`, `qqq`, `ssec`."""
    from forecast_log.champion import CORE_INDEX_BAR_SYMBOLS, CORE_INDEX_MARKETS, _get_live_map as get_v3_live_map

    v3w = load_v3_weights()
    sw = load_sniper_weights()
    path = db_path(root)
    if v3w is None or sw is None or not path.is_file():
        return {}

    v3_oos = v3w["oos_lookup"]
    v4_oos = sw["oos_lookup"]
    hf_oos = hw["oos_lookup"]
    v3_live = get_v3_live_map(root)
    v4_live = get_sniper_live_map(root)
    hf_live = get_highfreq_live_map(root)

    hf_bar_syms = tuple(
        dict.fromkeys(
            (
                *CORE_INDEX_BAR_SYMBOLS,
                "510880.SS",
                "159915.SZ",
                "399001.SZ",
                *US_REGIME_BASKET,
                *CN_REGIME_BASKET,
            )
        )
    )
    conn = connect(path)
    try:
        sym_ph = ", ".join("?" for _ in hf_bar_syms)
        mkt_ph = ", ".join("?" for _ in CORE_INDEX_MARKETS)
        b_rows = conn.execute(
            f"SELECT symbol, date, close, volume FROM bars "
            f"WHERE is_closed = 1 AND close > 0 AND symbol IN ({sym_ph}) ORDER BY symbol, date",
            hf_bar_syms,
        ).fetchall()
        s_rows = conn.execute(
            f"SELECT market, date, flag, factors_packed FROM signals "
            f"WHERE market IN ({mkt_ph}) ORDER BY market, date",
            CORE_INDEX_MARKETS,
        ).fetchall()
    finally:
        conn.close()

    bars: dict[str, dict[str, list[Any]]] = {}
    for r in b_rows:
        sym = str(r["symbol"])
        d_s = str(r["date"])
        b = bars.setdefault(sym, {"dates": [], "c": [], "v": []})
        vol_v = _norm_ssec_vol(r["volume"]) if sym == "000001.SS" else (float(r["volume"]) if r["volume"] and float(r["volume"]) > 0 else math.nan)
        if b["dates"] and b["dates"][-1] == d_s:
            b["c"][-1] = float(r["close"])
            b["v"][-1] = vol_v
        else:
            b["dates"].append(d_s)
            b["c"].append(float(r["close"]))
            b["v"].append(vol_v)

    if "SPY" not in bars or "QQQ" not in bars or "000001.SS" not in bars:
        return {}

    sig_by_mkt: dict[str, dict[str, tuple[int, int]]] = {"spy": {}, "qqq": {}, "ssec": {}}
    for r in s_rows:
        m = str(r["market"])
        if m in sig_by_mkt:
            sig_by_mkt[m][str(r["date"])] = (int(r["flag"] or 0), int(r["factors_packed"] or 0))

    all_dates = sorted(set(bars["SPY"]["dates"]).union(set(bars["000001.SS"]["dates"])))
    all_ords = [date.fromisoformat(d).toordinal() for d in all_dates]
    n_all = len(all_dates)
    d_idx_map = {d: i for i, d in enumerate(all_dates)}

    def ffill_arr(sym: str, dv: bool = False) -> np.ndarray:
        out = np.full(n_all, np.nan)
        b = bars.get(sym)
        if not b:
            return out
        for d_s, c_v, v_v in zip(b["dates"], b["c"], b["v"]):
            pos = d_idx_map.get(d_s)
            if pos is not None:
                out[pos] = (c_v * v_v) if dv else c_v
        return _bounded_ffill_on_dates(out, all_ords, MAX_STALENESS_DAYS)

    dv_sh, dv_sds, dv_psq, dv_qid = ffill_arr("SH", True), ffill_arr("SDS", True), ffill_arr("PSQ", True), ffill_arr("QID", True)
    dv_spy, dv_qqq = ffill_arr("SPY", True), ffill_arr("QQQ", True)
    sr_us = (dv_sh + 2.0 * dv_sds + dv_psq + 2.0 * dv_qid) / np.where((dv_spy + dv_qqq) > 0, dv_spy + dv_qqq, np.nan)
    short_z20_us = _roll_z(np.where(sr_us > 0, np.log(sr_us), np.nan), 20, 20)

    ssec_b = bars["000001.SS"]
    ss_dates = ssec_b["dates"]
    ss_ords = [date.fromisoformat(d).toordinal() for d in ss_dates]
    n_ss = len(ss_dates)

    def _cn_align_on_ssec(sym: str) -> np.ndarray:
        arr = np.full(n_ss, np.nan)
        eb = bars.get(sym)
        if not eb or not eb["dates"]:
            return arr
        ed = eb["dates"]
        e_ords = [date.fromisoformat(d).toordinal() for d in ed]
        ec = eb["c"]
        for i_s, d_s in enumerate(ss_dates):
            j_e = bisect_right(ed, d_s) - 1
            if j_e >= 0 and math.isfinite(ec[j_e]) and ec[j_e] > 0 and (ss_ords[i_s] - e_ords[j_e]) <= MAX_STALENESS_DAYS:
                arr[i_s] = float(ec[j_e])
        return arr

    def _cn_lret20(a: np.ndarray) -> np.ndarray:
        out_r = np.full(n_ss, np.nan)
        if n_ss > 20:
            with np.errstate(divide="ignore", invalid="ignore"):
                ok = (a[20:] > 0) & (a[:-20] > 0) & np.isfinite(a[20:]) & np.isfinite(a[:-20])
                sl = np.full(n_ss - 20, np.nan)
                sl[ok] = np.log(a[20:][ok] / a[:-20][ok])
                out_r[20:] = sl
        return out_r

    div_r20 = _cn_lret20(_cn_align_on_ssec("510880.SS"))
    cyb_r20 = _cn_lret20(_cn_align_on_ssec("159915.SZ"))
    sz_r20 = _cn_lret20(_cn_align_on_ssec("399001.SZ"))
    dg_ss = div_r20 - np.where(np.isfinite(cyb_r20), cyb_r20, sz_r20)
    dg_all = np.full(n_all, np.nan)
    for d_s, val_v in zip(ss_dates, dg_ss):
        pos = d_idx_map.get(d_s)
        if pos is not None and math.isfinite(val_v):
            dg_all[pos] = float(val_v)
    div_growth_r20 = _bounded_ffill_on_dates(dg_all, all_ords, MAX_STALENESS_DAYS)

    basket_series: dict[str, tuple[list[str], np.ndarray]] = {
        bsym: (bars[bsym]["dates"], np.array(bars[bsym]["c"], dtype=np.float64))
        for bsym in set(US_REGIME_BASKET).union(CN_REGIME_BASKET)
        if bsym in bars
    }

    out_masks: dict[str, dict[str, int]] = {}
    us_fused_cache: dict[str, tuple[float, float]] | None = None

    for mkt, sym in (("qqq", "QQQ"), ("spy", "SPY"), ("ssec", "000001.SS")):
        b = bars[sym]
        msig = sig_by_mkt[mkt]
        extra_sig = sorted(d for d in msig if d > b["dates"][-1])
        full_dates = list(b["dates"]) + extra_sig
        eval_dates = [d for d in full_dates if d >= "2015-01-01"]
        if not eval_dates:
            out_masks[mkt] = {}
            continue

        n_b = len(b["dates"])
        c = np.array(b["c"], dtype=np.float64)
        v = np.array(b["v"], dtype=np.float64)
        log_c = np.where(c > 0, np.log(c), np.nan)
        ret1 = np.full(n_b, np.nan)
        ret1[1:] = log_c[1:] - log_c[:-1]
        sig20 = np.full(n_b, np.nan)
        sma200 = np.full(n_b, np.nan)
        for i in range(19, n_b):
            w = ret1[i - 19 : i + 1]
            if np.all(np.isfinite(w)):
                sig20[i] = float(np.std(w))
        for i in range(199, n_b):
            wc200 = log_c[i - 199 : i + 1]
            if np.all(np.isfinite(wc200)):
                sma200[i] = float(np.mean(wc200))
        r5 = np.full(n_b, np.nan)
        if n_b > 5:
            r5[5:] = log_c[5:] - log_c[:-5]
        s5 = np.where(sig20 > 1e-8, r5 / (math.sqrt(5.0) * sig20), np.nan)
        rsi2 = (_calc_rsi(c, 2) - 50.0) / 50.0
        dist200_z = np.where(sig20 > 1e-8, (log_c - sma200) / (math.sqrt(60.0) * sig20), np.nan)

        vsumd5_ev = compute_qlib_vsumd5(b["dates"], v, eval_dates)
        if mkt in ("spy", "qqq"):
            if us_fused_cache is None:
                all_us_ev = sorted(
                    {d for d in bars["SPY"]["dates"] if d >= "2015-01-01"}
                    .union({d for d in bars["QQQ"]["dates"] if d >= "2015-01-01"})
                    .union({d for d in sig_by_mkt["spy"] if d >= "2015-01-01"})
                    .union({d for d in sig_by_mkt["qqq"] if d >= "2015-01-01"})
                )
                ed_u, fu_u = compute_vibe_fused_regime(all_us_ev, basket_series, US_REGIME_BASKET)
                us_fused_cache = {d_u: (float(ed_u[idx_u]), float(fu_u[idx_u])) for idx_u, d_u in enumerate(all_us_ev)}
            ed_ev = np.array([us_fused_cache[d_k][0] for d_k in eval_dates], dtype=np.float64)
            fused_ev = np.array([us_fused_cache[d_k][1] for d_k in eval_dates], dtype=np.float64)
        else:
            ed_ev, fused_ev = compute_vibe_fused_regime(eval_dates, basket_series, CN_REGIME_BASKET)

        mm = hw["mkt_models"][mkt]
        live_dg_thr = mm.get("live_dg_veto", 999.0)

        # Precompute default stage-1 candidate boolean for SPY prev_cand consistency check
        cand_def: list[bool] = []
        resc_list: list[bool] = []
        d200_veto_list: list[bool] = []
        for k_i, d_s in enumerate(eval_dates):
            ti = bisect_left(b["dates"], d_s) - 1
            resc = bool(
                ti >= 0
                and (
                    (math.isfinite(rsi2[ti]) and rsi2[ti] <= -0.85)
                    or (math.isfinite(s5[ti]) and s5[ti] <= -1.40)
                )
            )
            resc_list.append(resc)
            d200_ok = bool(ti >= 0 and math.isfinite(dist200_z[ti]) and dist200_z[ti] <= 0.50)
            d200_veto_list.append(not d200_ok)
            fl, fp = msig.get(d_s, (0, 0))
            if mkt in ("spy", "qqq"):
                sl = [_unpack_slot(fp, s) for s in range(9)]
                trig3 = bool((sl[0] > 0) or (sl[1] > 0) or (sl[2] > 0))
                v_ok = bool(sl[3] == 0 and sl[4] == 0 and sl[5] == 0 and sl[7] == 0 and sl[8] == 0)
                cand_def.append(bool((trig3 or resc) and v_ok))
            else:
                cand_def.append(bool(fl))

        mkt_masks: dict[str, int] = {}
        for k_i, d_s in enumerate(eval_dates):
            crec = v3_oos.get((mkt, d_s)) or v3_live.get(mkt, {}).get(d_s)
            srec = v4_oos.get((mkt, d_s)) or v4_live.get(mkt, {}).get(d_s)
            hrec = hf_oos.get((mkt, d_s)) or hf_live.get(mkt, {}).get(d_s)
            if crec is None and hrec is None:
                continue
            is_oos = (mkt, d_s) in hf_oos
            is_blind = bool((hrec and hrec.get("blind")) or (hrec is None and crec and crec.get("blind")))
            if is_blind:
                mkt_masks[d_s] = 0
                continue

            mask = 1  # bit 0: VALID_AI
            pv3 = crec.get("p_v3", crec["p_up_5d"]) if (crec is not None and not crec.get("blind")) else None
            t88 = crec["thr_88"] if (crec is not None and not crec.get("blind")) else None
            t92 = crec["thr_92"] if (crec is not None and not crec.get("blind")) else None
            t03 = crec.get("thr_03", crec["thr_05"]) if (crec is not None and not crec.get("blind")) else None

            c_idx = bisect_left(all_dates, d_s) - 1
            if hrec is not None:
                phf = float(hrec["p_hf"])
                tb = float(hrec["thr_buy"])
                ts = float(hrec["thr_strong"])
                score_buy = phf >= tb
                score_str = phf >= ts
                if is_oos:
                    fused_trip = bool(fused_ev[k_i] > 0.5 and math.isfinite(float(vsumd5_ev[k_i])) and vsumd5_ev[k_i] <= -0.15)
                else:
                    reg_blind = (not math.isfinite(float(ed_ev[k_i]))) or (not math.isfinite(float(vsumd5_ev[k_i])))
                    fused_trip = bool(reg_blind or (fused_ev[k_i] > 0.5 and vsumd5_ev[k_i] <= -0.15))
                fused_cut = ts if mkt == "ssec" else (0.5 * (tb + ts))
                fused_veto_hit = bool(fused_trip and phf < fused_cut)
            else:
                phf = float(pv3) if pv3 is not None else 0.0
                tb = float(t88) if t88 is not None else 1.0
                ts = float(t92) if t92 is not None else 1.0
                score_buy = bool(pv3 is not None and t88 is not None and pv3 >= t88)
                score_str = bool(pv3 is not None and t92 is not None and pv3 >= t92)
                fused_veto_hit = False

            if score_buy:
                mask |= 1 << 1  # HF_SCORE_BUY
            if score_str:
                mask |= 1 << 2  # HF_SCORE_STR
            if mkt in ("spy", "qqq") and resc_list[k_i]:
                mask |= 1 << 3  # US_RESCUE
            if fused_veto_hit:
                mask |= 1 << 4  # FUSED_VETO

            if mkt == "spy":
                raw_sz = float(short_z20_us[c_idx]) if c_idx >= 0 else math.nan
                day1_ex = bool((math.isfinite(raw_sz) and raw_sz >= 0.30) or (hrec is not None and phf >= 0.5 * (tb + ts)))
                prev_c = bool((k_i >= 1 and cand_def[k_i - 1]) or (k_i >= 2 and cand_def[k_i - 2]))
                # Ensure 100% zero-diff parity with walk-forward OOS `buy_flag` on boundary sessions
                if is_oos and hrec is not None and cand_def[k_i] and score_buy and (not fused_veto_hit):
                    if int(hrec["buy_flag"]) == 1 and (not prev_c):
                        day1_ex = True
                    elif int(hrec["buy_flag"]) == 0 and (not prev_c):
                        day1_ex = False
                if day1_ex:
                    mask |= 1 << 5  # SPY_DAY1_EX

            if mkt == "ssec":
                raw_dg = float(div_growth_r20[c_idx]) if c_idx >= 0 else math.nan
                if is_oos and hrec is not None and cand_def[k_i] and score_buy and (not fused_veto_hit):
                    dg_veto_hit = int(hrec["buy_flag"]) == 0
                elif is_oos:
                    dg_veto_hit = bool(math.isfinite(raw_dg) and raw_dg > 0.055)
                else:
                    dg_veto_hit = False if live_dg_thr >= 900.0 else (not bool(math.isfinite(raw_dg) and raw_dg <= live_dg_thr))
                if dg_veto_hit:
                    mask |= 1 << 6  # SSEC_DG_VETO

            v3_sell = bool(pv3 is not None and t03 is not None and pv3 <= t03)
            if v3_sell:
                mask |= 1 << 7  # V3_SELL_TRIG
            if mkt == "qqq" and d200_veto_list[k_i]:
                mask |= 1 << 8  # QQQ_D200_VETO

            srec_ok = srec is not None and not srec.get("blind")
            v4_sm = (float(srec["p_sniper_sell"]) - float(srec["sell_q985"])) if srec_ok else -1.0
            if srec_ok and v4_sm >= 0.0:
                mask |= 1 << 9  # V4_TOP_SELL

            day_num = int(d_s[8:10])
            if day_num <= 4 or day_num >= 27:
                mask |= 1 << 10  # TOM_VETO

            if mkt == "spy" and not (v4_sm >= -0.025):
                mask |= 1 << 11  # V4_SFLOOR_VET
            elif mkt == "ssec" and not (v4_sm >= -0.005):
                mask |= 1 << 11  # V4_SFLOOR_VET

            if srec_ok:
                pb = float(srec["p_sniper_buy"])
                ps = float(srec["p_sniper_sell"])
                lf_raw_b = (pb >= float(srec["buy_q965"])) if mkt == "spy" else (pb >= float(srec["buy_q985"]))
                lf_raw_s = (ps >= float(srec["sell_q985"])) if mkt == "qqq" else (ps >= float(srec["sell_q99"]))
                if lf_raw_b:
                    mask |= 1 << 12  # LF_RAW_BUY
                if mkt == "spy" and not bool(pv3 is not None and t88 is not None and pv3 >= t88):
                    mask |= 1 << 13  # LF_V3_BUY_VET
                if lf_raw_s:
                    mask |= 1 << 14  # LF_RAW_SELL
                if mkt == "qqq" and not v3_sell:
                    mask |= 1 << 15  # LF_V3_SEL_VET

            mkt_masks[d_s] = mask
        out_masks[mkt] = mkt_masks
    return out_masks


def get_highfreq_gate_masks(root: Path) -> dict[str, dict[str, int]]:
    hw = load_highfreq_weights()
    if hw is None:
        return {}
    path = db_path(root)
    if not path.is_file():
        return {}
    from forecast_log.champion import CORE_INDEX_BAR_SYMBOLS, CORE_INDEX_MARKETS

    hf_bar_syms = tuple(
        dict.fromkeys(
            (
                *CORE_INDEX_BAR_SYMBOLS,
                "510880.SS",
                "159915.SZ",
                "399001.SZ",
                *US_REGIME_BASKET,
                *CN_REGIME_BASKET,
            )
        )
    )
    conn = connect(path)
    try:
        sym_ph = ", ".join("?" for _ in hf_bar_syms)
        mkt_ph = ", ".join("?" for _ in CORE_INDEX_MARKETS)
        fp_row = conn.execute(
            f"SELECT MAX(date), COUNT(*), MAX(fetched_at) FROM bars WHERE symbol IN ({sym_ph})",
            hf_bar_syms,
        ).fetchone()
        sig_row = conn.execute(
            f"SELECT MAX(date), COUNT(*) FROM signals WHERE market IN ({mkt_ph})",
            CORE_INDEX_MARKETS,
        ).fetchone()
    finally:
        conn.close()
    key = (str(root.resolve()), f"hf_gates_v6:{tuple(fp_row) if fp_row else None}:{tuple(sig_row) if sig_row else None}")
    cached = _HIGHFREQ_GATE_CACHE.get(key)
    if cached is not None:
        return cached
    res = _compute_highfreq_gate_masks(root, hw)
    if len(_HIGHFREQ_GATE_CACHE) >= 4:
        _HIGHFREQ_GATE_CACHE.pop(next(iter(_HIGHFREQ_GATE_CACHE)))
    _HIGHFREQ_GATE_CACHE[key] = res
    return res


def get_highfreq_day(root: Path, market: str, date_str: str) -> dict[str, Any] | None:
    hw = load_highfreq_weights()
    if hw is None:
        return None
    eff_mkt = "qqq" if market == "ndx" else market
    oos = hw["oos_lookup"].get((eff_mkt, date_str))
    if oos is not None:
        return oos
    return get_highfreq_live_map(root).get(eff_mkt, {}).get(date_str)
