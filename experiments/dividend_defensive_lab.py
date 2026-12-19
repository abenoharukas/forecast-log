"""红利防御类（Dividend / Defensive）专属模型实验：池化训练 + Purged Walk-Forward OOS 验证 + 长江电力实时诊断。

用法:
    .venv/bin/python experiments/dividend_defensive_lab.py
"""
from __future__ import annotations

import json
import math
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from forecast_log.yahoo import fetch_daily

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "forecast.db"
CACHE_PATH = ROOT / "data" / "cache" / "dividend_bars_cache.json"

DIVIDEND_POOL: list[tuple[str, str]] = [
    ("600900.SS", "长江电力"),
    ("510880.SS", "红利ETF"),
    ("601088.SS", "中国神华"),
    ("601398.SS", "工商银行"),
    ("601288.SS", "农业银行"),
    ("600886.SS", "国投电力"),
    ("601985.SS", "中国核电"),
    ("600025.SS", "华能水电"),
]
BENCHMARKS = ["000001.SS", "510300.SS"]

FEAT_COLS = [
    "ret1_z", "s2", "s3", "s5", "s10", "s20",
    "rsi2", "rsi3", "rsi5", "rsi14",
    "bb_z20", "dist20_z", "dist60_z", "dist200_z",
    "dd20", "dd60", "down_streak", "up_streak",
    "clv", "ibs3", "lower_wick", "upper_wick", "vol_z20", "rng_z20",
    "quiet_pullback", "panic_dip",
    "rel_hs300_5d", "rel_hs300_20d",
    "rel_div_5d", "rel_div_20d",
    "div_style_5d", "div_style_20d", "div_vol_z20",
    "ssec_s5", "ssec_s20",
    "tnx_d5", "tnx_d20", "vix_z20", "hyg_tlt_r5", "cny_r20",
    "tom_flag", "div_season", "q3_hydro",
]


def load_or_fetch_yahoo() -> dict[str, dict[str, list[Any]]]:
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict[str, list[Any]]] = {}
    for sym, _ in DIVIDEND_POOL + [(b, b) for b in BENCHMARKS]:
        ser = fetch_daily(sym, start=date(2012, 1, 1))
        out[sym] = {
            "dates": [b.date.isoformat() for b in ser.bars],
            "o": [float(b.open if b.open is not None else b.close) for b in ser.bars],
            "h": [float(b.high if b.high is not None else b.close) for b in ser.bars],
            "l": [float(b.low if b.low is not None else b.close) for b in ser.bars],
            "c": [float(b.close) for b in ser.bars],
            "v": [float(b.volume if b.volume is not None else 0.0) for b in ser.bars],
            "closed": [bool(b.is_closed) for b in ser.bars],
        }
    CACHE_PATH.write_text(json.dumps(out), encoding="utf-8")
    return out


def load_db_macro() -> dict[str, tuple[list[str], np.ndarray]]:
    conn = sqlite3.connect(str(DB_PATH))
    out: dict[str, tuple[list[str], np.ndarray]] = {}
    for sym in ("^TNX", "^VIX", "HYG", "TLT", "CNY=X"):
        rows = conn.execute(
            "SELECT date, close FROM bars WHERE symbol = ? AND is_closed = 1 ORDER BY date",
            (sym,),
        ).fetchall()
        out[sym] = ([r[0] for r in rows], np.array([float(r[1]) for r in rows], dtype=float))
    conn.close()
    return out


def _rsi(c: np.ndarray, n: int) -> np.ndarray:
    d = np.diff(c, prepend=c[0])
    up = np.where(d > 0, d, 0.0)
    dn = np.where(d < 0, -d, 0.0)
    au = np.full_like(c, np.nan)
    ad = np.full_like(c, np.nan)
    if len(c) <= n:
        return np.full_like(c, 50.0)
    au[n] = np.mean(up[1 : n + 1])
    ad[n] = np.mean(dn[1 : n + 1])
    for i in range(n + 1, len(c)):
        au[i] = (au[i - 1] * (n - 1) + up[i]) / n
        ad[i] = (ad[i - 1] * (n - 1) + dn[i]) / n
    rs = au / np.where(ad > 1e-12, ad, 1e-12)
    return 100.0 - 100.0 / (1.0 + rs)


def _roll_mean(x: np.ndarray, w: int) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=float)
    for i in range(w - 1, len(x)):
        win = x[i - w + 1 : i + 1]
        if np.all(np.isfinite(win)):
            out[i] = float(np.mean(win))
    return out


def _roll_std(x: np.ndarray, w: int) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=float)
    for i in range(w - 1, len(x)):
        win = x[i - w + 1 : i + 1]
        if np.all(np.isfinite(win)):
            out[i] = float(np.std(win))
    return out


def _roll_z(x: np.ndarray, w: int) -> np.ndarray:
    mu = _roll_mean(x, w)
    sd = _roll_std(x, w)
    return (x - mu) / np.where(sd > 1e-12, sd, np.nan)


def _ffill_to_dates(src_dates: list[str], src_vals: np.ndarray, target_dates: list[str], strict_lt: bool = False) -> np.ndarray:
    """Align series to target_dates. If strict_lt=True, only use src_date < target_date (US close before CN open/close)."""
    from bisect import bisect_left, bisect_right

    out = np.full(len(target_dates), np.nan, dtype=float)
    for i, td in enumerate(target_dates):
        idx = bisect_left(src_dates, td) - 1 if strict_lt else bisect_right(src_dates, td) - 1
        if idx >= 0:
            out[i] = src_vals[idx]
    return out


def build_symbol_features(
    sym: str,
    raw: dict[str, dict[str, list[Any]]],
    macro: dict[str, tuple[list[str], np.ndarray]],
) -> dict[str, Any]:
    d = raw[sym]
    dates = d["dates"]
    o = np.array(d["o"], dtype=float)
    h = np.array(d["h"], dtype=float)
    l = np.array(d["l"], dtype=float)
    c = np.array(d["c"], dtype=float)
    v = np.array(d["v"], dtype=float)
    n = len(dates)

    r1 = np.diff(np.log(np.maximum(c, 1e-9)), prepend=np.nan)
    vol20 = _roll_std(r1, 20)
    vol20_s = np.where(vol20 > 1e-6, vol20, np.nan)

    def lret(k: int) -> np.ndarray:
        out = np.full(n, np.nan)
        out[k:] = np.log(np.maximum(c[k:], 1e-9) / np.maximum(c[:-k], 1e-9))
        return out

    ret1_z = r1 / vol20_s
    s2 = lret(2) / (vol20_s * math.sqrt(2))
    s3 = lret(3) / (vol20_s * math.sqrt(3))
    s5 = lret(5) / (vol20_s * math.sqrt(5))
    s10 = lret(10) / (vol20_s * math.sqrt(10))
    s20 = lret(20) / (vol20_s * math.sqrt(20))

    rsi2 = (_rsi(c, 2) - 50.0) / 50.0
    rsi3 = (_rsi(c, 3) - 50.0) / 50.0
    rsi5 = (_rsi(c, 5) - 50.0) / 50.0
    rsi14 = (_rsi(c, 14) - 50.0) / 50.0

    ma20 = _roll_mean(c, 20)
    sd20 = _roll_std(c, 20)
    bb_z20 = (c - ma20) / np.where(sd20 > 1e-9, sd20, np.nan)
    dist20_z = np.log(np.maximum(c, 1e-9) / np.maximum(ma20, 1e-9)) / (vol20_s * math.sqrt(20))
    ma60 = _roll_mean(c, 60)
    dist60_z = np.log(np.maximum(c, 1e-9) / np.maximum(ma60, 1e-9)) / (vol20_s * math.sqrt(60))
    ma200 = _roll_mean(c, 200)
    dist200_z = np.log(np.maximum(c, 1e-9) / np.maximum(ma200, 1e-9)) / (vol20_s * math.sqrt(200))

    dd20 = np.full(n, np.nan)
    dd60 = np.full(n, np.nan)
    for i in range(19, n):
        dd20[i] = c[i] / np.max(h[i - 19 : i + 1]) - 1.0
    for i in range(59, n):
        dd60[i] = c[i] / np.max(h[i - 59 : i + 1]) - 1.0

    down_streak = np.zeros(n)
    up_streak = np.zeros(n)
    for i in range(1, n):
        if c[i] < c[i - 1]:
            down_streak[i] = down_streak[i - 1] + 1.0
        elif c[i] > c[i - 1]:
            up_streak[i] = up_streak[i - 1] + 1.0

    rng = np.maximum(h - l, 1e-9)
    clv = (c - l) / rng
    ibs3 = _roll_mean(clv, 3)
    lower_wick = (np.minimum(o, c) - l) / rng
    upper_wick = (h - np.maximum(o, c)) / rng
    log_v = np.log(np.maximum(v, 1.0))
    vol_z20 = np.where(v > 0, _roll_z(log_v, 20), 0.0)
    rng_z20 = _roll_z(rng / np.maximum(c, 1e-9), 20)
    quiet_pullback = np.clip(-s5, 0.0, 3.0) * np.clip(-vol_z20, 0.0, 2.5)
    panic_dip = np.clip(-s3, 0.0, 3.0) * np.clip(vol_z20, 0.0, 3.0) * lower_wick

    # Benchmarks aligned to same CN dates
    hs300_c = _ffill_to_dates(raw["510300.SS"]["dates"], np.array(raw["510300.SS"]["c"], dtype=float), dates, strict_lt=False)
    div_c = _ffill_to_dates(raw["510880.SS"]["dates"], np.array(raw["510880.SS"]["c"], dtype=float), dates, strict_lt=False)
    div_v = _ffill_to_dates(raw["510880.SS"]["dates"], np.array(raw["510880.SS"]["v"], dtype=float), dates, strict_lt=False)
    ssec_c = _ffill_to_dates(raw["000001.SS"]["dates"], np.array(raw["000001.SS"]["c"], dtype=float), dates, strict_lt=False)

    def _al_lret(arr: np.ndarray, k: int) -> np.ndarray:
        out = np.full(n, np.nan)
        out[k:] = np.log(np.maximum(arr[k:], 1e-9) / np.maximum(arr[:-k], 1e-9))
        return out

    rel_hs300_5d = lret(5) - _al_lret(hs300_c, 5)
    rel_hs300_20d = lret(20) - _al_lret(hs300_c, 20)
    rel_div_5d = lret(5) - _al_lret(div_c, 5)
    rel_div_20d = lret(20) - _al_lret(div_c, 20)
    div_style_5d = _al_lret(div_c, 5) - _al_lret(hs300_c, 5)
    div_style_20d = _al_lret(div_c, 20) - _al_lret(hs300_c, 20)
    div_vol_z20 = _roll_z(np.log(np.maximum(div_v, 1.0)), 20)

    ssec_r1 = np.diff(np.log(np.maximum(ssec_c, 1e-9)), prepend=np.nan)
    ssec_vol20 = _roll_std(ssec_r1, 20)
    ssec_s5 = _al_lret(ssec_c, 5) / (np.where(ssec_vol20 > 1e-6, ssec_vol20, np.nan) * math.sqrt(5))
    ssec_s20 = _al_lret(ssec_c, 20) / (np.where(ssec_vol20 > 1e-6, ssec_vol20, np.nan) * math.sqrt(20))

    # Macro (strictly US close < CN date)
    tnx_d, tnx_v = macro["^TNX"]
    tnx = _ffill_to_dates(tnx_d, tnx_v, dates, strict_lt=True)
    tnx_d5 = np.full(n, 0.0)
    tnx_d20 = np.full(n, 0.0)
    tnx_d5[5:] = np.nan_to_num(tnx[5:] - tnx[:-5], nan=0.0)
    tnx_d20[20:] = np.nan_to_num(tnx[20:] - tnx[:-20], nan=0.0)

    vix_d, vix_v = macro["^VIX"]
    vix = _ffill_to_dates(vix_d, vix_v, dates, strict_lt=True)
    vix_z20 = np.nan_to_num(_roll_z(vix, 20), nan=0.0)

    hyg_d, hyg_v = macro["HYG"]
    tlt_d, tlt_v = macro["TLT"]
    hyg = _ffill_to_dates(hyg_d, hyg_v, dates, strict_lt=True)
    tlt = _ffill_to_dates(tlt_d, tlt_v, dates, strict_lt=True)
    hyg_tlt_r5 = np.nan_to_num(_al_lret(hyg, 5) - _al_lret(tlt, 5), nan=0.0)

    cny_d, cny_v = macro["CNY=X"]
    cny = _ffill_to_dates(cny_d, cny_v, dates, strict_lt=True)
    cny_r20 = np.nan_to_num(_al_lret(cny, 20), nan=0.0)

    # Calendar
    tom_flag = np.zeros(n)
    div_season = np.zeros(n)
    q3_hydro = np.zeros(n)
    for i, ds in enumerate(dates):
        dt = date.fromisoformat(ds)
        if dt.day <= 4 or dt.day >= 26:
            tom_flag[i] = 1.0
        if 5 <= dt.month <= 7:
            div_season[i] = 1.0
        if 6 <= dt.month <= 9:
            q3_hydro[i] = 1.0

    X = np.column_stack([
        ret1_z, s2, s3, s5, s10, s20,
        rsi2, rsi3, rsi5, rsi14,
        bb_z20, dist20_z, dist60_z, dist200_z,
        dd20, dd60, down_streak, up_streak,
        clv, ibs3, lower_wick, upper_wick, vol_z20, rng_z20,
        quiet_pullback, panic_dip,
        rel_hs300_5d, rel_hs300_20d,
        rel_div_5d, rel_div_20d,
        div_style_5d, div_style_20d, div_vol_z20,
        ssec_s5, ssec_s20,
        tnx_d5, tnx_d20, vix_z20, hyg_tlt_r5, cny_r20,
        tom_flag, div_season, q3_hydro,
    ])

    ret5 = np.full(n, np.nan)
    ret10 = np.full(n, np.nan)
    tdate5 = np.array([""] * n, dtype="U10")
    tdate10 = np.array([""] * n, dtype="U10")
    for i in range(n):
        if i + 5 < n:
            ret5[i] = c[i + 5] / c[i] - 1.0
            tdate5[i] = dates[i + 5]
        if i + 10 < n:
            ret10[i] = c[i + 10] / c[i] - 1.0
            tdate10[i] = dates[i + 10]

    return {
        "sym": sym,
        "dates": np.array(dates, dtype="U10"),
        "closes": c,
        "X": X,
        "ret5": ret5,
        "ret10": ret10,
        "tdate5": tdate5,
        "tdate10": tdate10,
        "closed": np.array(d["closed"], dtype=bool),
    }


def standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xi = np.where(np.isfinite(X), X, med)
    cen = np.mean(Xi, axis=0)
    scl = np.std(Xi, axis=0)
    scl = np.where(scl > 1e-6, scl, 1.0)
    return med, cen, scl


def standardize_apply(X: np.ndarray, med: np.ndarray, cen: np.ndarray, scl: np.ndarray) -> np.ndarray:
    Xi = np.where(np.isfinite(X), X, med)
    return np.clip((Xi - cen) / scl, -5.0, 5.0)


def fit_logistic(X: np.ndarray, y: np.ndarray, sw: np.ndarray, l2: float = 80.0) -> tuple[np.ndarray, float]:
    n, d = X.shape
    w = np.zeros(d, dtype=float)
    b = float(np.log(max(np.mean(y), 1e-3) / max(1.0 - np.mean(y), 1e-3)))
    for _ in range(30):
        z = np.clip(X @ w + b, -15.0, 15.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = sw * (p - y)
        h = sw * p * (1.0 - p) + 1e-6
        grad_w = X.T @ g + l2 * w
        grad_b = float(np.sum(g))
        H = (X * h[:, None]).T @ X + l2 * np.eye(d)
        step_w = np.linalg.solve(H, grad_w)
        step_b = grad_b / (float(np.sum(h)) + 1e-6)
        w -= step_w
        b -= step_b
        if np.max(np.abs(step_w)) < 1e-5:
            break
    return w, b


class Depth2GBDT:
    def __init__(self, n_trees: int = 60, lr: float = 0.04, reg: float = 60.0, min_child: float = 40.0, seed: int = 42):
        self.n_trees = n_trees
        self.lr = lr
        self.reg = reg
        self.min_child = min_child
        self.rng = np.random.default_rng(seed)
        self.base = 0.0
        self.trees: list[dict[str, Any]] = []

    def fit(self, X: np.ndarray, y: np.ndarray, sw: np.ndarray) -> "Depth2GBDT":
        p0 = float(np.clip(np.average(y, weights=sw), 0.05, 0.95))
        self.base = math.log(p0 / (1.0 - p0))
        raw = np.full(len(y), self.base)
        n, d = X.shape
        q_grid = np.linspace(0.1, 0.9, 9)

        for _ in range(self.n_trees):
            p = 1.0 / (1.0 + np.exp(-np.clip(raw, -12.0, 12.0)))
            g = sw * (p - y)
            h = sw * p * (1.0 - p)
            sub_idx = self.rng.choice(n, size=int(0.75 * n), replace=False)
            feat_idx = self.rng.choice(d, size=max(6, int(0.6 * d)), replace=False)

            def best_split(idxs: np.ndarray) -> tuple[int, float, float, np.ndarray, np.ndarray] | None:
                G_tot = float(np.sum(g[idxs]))
                H_tot = float(np.sum(h[idxs]))
                parent_score = (G_tot * G_tot) / (H_tot + self.reg)
                best = None
                best_gain = 1e-6
                for f in feat_idx:
                    vals = X[idxs, f]
                    thrs = np.unique(np.quantile(vals, q_grid))
                    for thr in thrs:
                        lm = vals <= thr
                        rm = ~lm
                        Hl = float(np.sum(h[idxs][lm]))
                        Hr = float(np.sum(h[idxs][rm]))
                        if Hl < self.min_child or Hr < self.min_child:
                            continue
                        Gl = float(np.sum(g[idxs][lm]))
                        Gr = G_tot - Gl
                        gain = (Gl * Gl) / (Hl + self.reg) + (Gr * Gr) / (Hr + self.reg) - parent_score
                        if gain > best_gain:
                            best_gain = gain
                            best = (int(f), float(thr), gain, idxs[lm], idxs[rm])
                return best

            root_sp = best_split(sub_idx)
            if root_sp is None:
                continue
            rf, rthr, _, l_idx, r_idx = root_sp
            lsp = best_split(l_idx)
            rsp = best_split(r_idx)

            def leaf_val(idxs: np.ndarray) -> float:
                return -float(np.sum(g[idxs])) / (float(np.sum(h[idxs])) + self.reg)

            tree = {"rf": rf, "rthr": rthr}
            if lsp is not None:
                tree["lf"], tree["lthr"] = lsp[0], lsp[1]
                tree["ll"], tree["lr"] = leaf_val(lsp[3]), leaf_val(lsp[4])
            else:
                tree["lf"], tree["lthr"] = -1, 0.0
                tree["ll"] = tree["lr"] = leaf_val(l_idx)

            if rsp is not None:
                tree["rrf"], tree["rrthr"] = rsp[0], rsp[1]
                tree["rl"], tree["rr"] = leaf_val(rsp[3]), leaf_val(rsp[4])
            else:
                tree["rrf"], tree["rrthr"] = -1, 0.0
                tree["rl"] = tree["rr"] = leaf_val(r_idx)

            self.trees.append(tree)
            raw += self.lr * self._eval_tree(X, tree)
        return self

    @staticmethod
    def _eval_tree(X: np.ndarray, t: dict[str, Any]) -> np.ndarray:
        go_left = X[:, t["rf"]] <= t["rthr"]
        out = np.empty(len(X), dtype=float)
        if t["lf"] >= 0:
            ll = X[go_left, t["lf"]] <= t["lthr"]
            out[go_left] = np.where(ll, t["ll"], t["lr"])
        else:
            out[go_left] = t["ll"]
        if t["rrf"] >= 0:
            rl = X[~go_left, t["rrf"]] <= t["rrthr"]
            out[~go_left] = np.where(rl, t["rl"], t["rr"])
        else:
            out[~go_left] = t["rl"]
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = np.full(len(X), self.base)
        for t in self.trees:
            raw += self.lr * self._eval_tree(X, t)
        return 1.0 / (1.0 + np.exp(-np.clip(raw, -12.0, 12.0)))


def main() -> None:
    raw = load_or_fetch_yahoo()
    macro = load_db_macro()

    all_syms: list[str] = []
    all_dates: list[str] = []
    all_tdates: list[str] = []
    all_X: list[np.ndarray] = []
    all_r5: list[np.ndarray] = []
    all_r10: list[np.ndarray] = []
    all_td10: list[str] = []
    all_c: list[np.ndarray] = []

    sym_data: dict[str, dict[str, Any]] = {}
    for sym, _ in DIVIDEND_POOL:
        sd = build_symbol_features(sym, raw, macro)
        sym_data[sym] = sd
        n = len(sd["dates"])
        all_syms.extend([sym] * n)
        all_dates.extend(sd["dates"].tolist())
        all_tdates.extend(sd["tdate5"].tolist())
        all_td10.extend(sd["tdate10"].tolist())
        all_X.append(sd["X"])
        all_r5.append(sd["ret5"])
        all_r10.append(sd["ret10"])
        all_c.append(sd["closes"])

    syms_arr = np.array(all_syms)
    dates_arr = np.array(all_dates)
    td5_arr = np.array(all_tdates)
    td10_arr = np.array(all_td10)
    X_all = np.vstack(all_X)
    r5_all = np.concatenate(all_r5)
    r10_all = np.concatenate(all_r10)

    # Strictly causal expanding Purged Walk-Forward by year: 2017..2026
    years = list(range(2017, 2027))
    oos_p5 = np.full(len(dates_arr), np.nan)
    oos_p10 = np.full(len(dates_arr), np.nan)

    latest_models: dict[str, Any] = {}
    for yr in years:
        y_start = f"{yr}-01-01"
        y_end = f"{yr + 1}-01-01"
        te_mask = (dates_arr >= y_start) & (dates_arr < y_end)
        if not np.any(te_mask):
            continue

        for horizon, td_arr, r_arr, oos_p in (
            ("5d", td5_arr, r5_all, oos_p5),
            ("10d", td10_arr, r10_all, oos_p10),
        ):
            tr_mask = (dates_arr >= "2013-01-01") & (td_arr != "") & (td_arr < y_start) & np.isfinite(r_arr)
            # Require at least 50% finite features
            tr_mask &= np.sum(np.isfinite(X_all), axis=1) >= int(0.8 * X_all.shape[1])
            X_tr_raw = X_all[tr_mask]
            y_tr = (r_arr[tr_mask] > 0).astype(float)
            # Asymmetric FP weight to penalize false positives
            sw = np.where(y_tr > 0.5, 1.0, 1.35)

            med, cen, scl = standardize_fit(X_tr_raw)
            X_tr = standardize_apply(X_tr_raw, med, cen, scl)
            w_lr, b_lr = fit_logistic(X_tr, y_tr, sw, l2=120.0)
            gb = Depth2GBDT(n_trees=65, lr=0.04, reg=60.0, min_child=45.0, seed=42 + yr).fit(X_tr, y_tr, sw)

            X_te = standardize_apply(X_all[te_mask], med, cen, scl)
            p_lr = 1.0 / (1.0 + np.exp(-np.clip(X_te @ w_lr + b_lr, -12.0, 12.0)))
            p_gb = gb.predict_proba(X_te)
            oos_p[te_mask] = 0.45 * p_lr + 0.55 * p_gb

            if yr == 2026:
                latest_models[horizon] = (med, cen, scl, w_lr, b_lr, gb)

    def _fast_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
        pos_n = int(np.sum(y_true > 0.5))
        neg_n = len(y_true) - pos_n
        if pos_n == 0 or neg_n == 0:
            return float("nan")
        order = np.argsort(y_score, kind="mergesort")
        ranks = np.empty(len(y_score), dtype=float)
        ranks[order] = np.arange(1, len(y_score) + 1, dtype=float)
        sum_pos = float(np.sum(ranks[y_true > 0.5]))
        return (sum_pos - pos_n * (pos_n + 1) / 2.0) / (pos_n * neg_n)

    def summarize(label: str, mask: np.ndarray, p_arr: np.ndarray, r_arr: np.ndarray) -> None:
        m = mask & np.isfinite(p_arr) & np.isfinite(r_arr)
        y = (r_arr[m] > 0).astype(float)
        p = p_arr[m]
        r = r_arr[m]
        if len(y) == 0:
            return
        acc_50 = float(np.mean((p >= 0.50) == (y > 0.5)))
        med_thr = float(np.median(p))
        acc_med = float(np.mean((p >= med_thr) == (y > 0.5)))
        auc = _fast_auc(y, p)
        print(
            f"\n=== {label} (n={int(np.sum(m))}, base_win={np.mean(y):.1%}, "
            f"acc@0.50={acc_50:.1%}, acc@med({med_thr:.2f})={acc_med:.1%}, AUC={auc:.3f}, avg_ret={np.mean(r)*100:+.2f}%) ==="
        )
        for thr in (0.50, 0.53, 0.55, 0.58, 0.60):
            pick = p >= thr
            cnt = int(np.sum(pick))
            if cnt < 5:
                continue
            win = float(np.mean(y[pick]))
            avg_r = float(np.mean(r[pick]) * 100)
            print(f"  p >= {thr:.2f} | trades={cnt:4d} ({cnt/len(y)*100:4.1f}%) | win={win:.1%} | avg_ret={avg_r:+.2f}%")

    for span_name, start_dt in (
        ("全样本 OOS (2017-2026)", "2017-01-01"),
        ("最近5年 (2022-2026)", "2022-01-01"),
        ("最近1年 (2025-12-17 ~ 2026-12-17)", "2025-12-17"),
    ):
        print(f"\n================ {span_name} ================")
        dm = dates_arr >= start_dt
        summarize("红利防御池 5日", dm, oos_p5, r5_all)
        summarize("红利防御池 10日", dm, oos_p10, r10_all)
        summarize("长江电力 600900.SS 5日", dm & (syms_arr == "600900.SS"), oos_p5, r5_all)
        summarize("长江电力 600900.SS 10日", dm & (syms_arr == "600900.SS"), oos_p10, r10_all)

    # Top feature weights from 2026 5d logistic model
    _, _, _, w5, _, _ = latest_models["5d"]
    top_idx = np.argsort(np.abs(w5))[::-1][:10]
    print("\n=== 2026 5日模型权重 Top-10 特征 ===")
    for j in top_idx:
        print(f"  {FEAT_COLS[j]:16s}: {w5[j]:+.4f}")

    # Recent 10 days + live 2026-12-17 for 600900.SS
    mask_cj = syms_arr == "600900.SS"
    cj_dates = dates_arr[mask_cj]
    cj_p5 = oos_p5[mask_cj]
    cj_p10 = oos_p10[mask_cj]
    cj_r5 = r5_all[mask_cj]
    cj_X = X_all[mask_cj]
    cj_c = sym_data["600900.SS"]["closes"]
    cj_closed = sym_data["600900.SS"]["closed"]
    col_i = {c: i for i, c in enumerate(FEAT_COLS)}

    print("\n=== 长江电力 (600900.SS) 近10个交易日诊断 ===")
    print("date       | close  | closed | p_5d  | p_10d | rsi5 | bb_z20 | rel_hs300_20d | div_style_20d | 5d_real")
    for idx in range(len(cj_dates) - 10, len(cj_dates)):
        real_s = f"{cj_r5[idx]*100:+.2f}%" if np.isfinite(cj_r5[idx]) else "pending"
        print(
            f"{cj_dates[idx]} | {cj_c[idx]:6.2f} | {str(cj_closed[idx]):6s} | "
            f"{cj_p5[idx]:.1%} | {cj_p10[idx]:.1%} | "
            f"{cj_X[idx, col_i['rsi5']]*50+50:4.1f} | {cj_X[idx, col_i['bb_z20']]:+6.2f} | "
            f"{cj_X[idx, col_i['rel_hs300_20d']]*100:+12.2f}% | {cj_X[idx, col_i['div_style_20d']]*100:+12.2f}% | {real_s}"
        )


if __name__ == "__main__":
    main()
