"""A 股个股独立预测与类债风控引擎：长江电力（600900.SS · 中国长江电力股份有限公司）。

设计原则（仅挂载于独立隐藏路由 `/changjiang`、别名 `/600900` 与 `/api/changjiang`，不污染主看板指数导航）：
1. **严格因果（Zero Lookahead）**：
   - A 股同市场因子（`600025.SS` 华能水电、`600886.SS` 国投电力、`510880.SS` 红利 ETF、
     `510300.SS` 沪深 300 ETF、`159915.SZ` 创业板 ETF、`000001.SS` 上证指数）按当日 15:00 BJT
     已收盘日线 `<= date` 对齐；
   - 跨市场隔夜利率/汇率因子（`^TNX`、`CNY=X`）严格按 `< date` 对齐（杜绝偷看同日欧美夜盘收盘）；
   - 五因子权重与上涨概率仅使用 `k <= i - 5` 已彻底完结的 5D 远期样本做扩张窗口贝叶斯 IC 收缩与因果校准；
   - 多周期分位预测锥（1D / 5D / 15D）仅使用 `k <= i - H` 的历史标准化残差做块状共形校准（Block-Conformal Quantiles）。
2. **V6.2 缺失与陈旧数据治理（Bounded Staleness & Fail-Closed）**：
   - 全部辅助品种对齐上限 `MAX_STALENESS_DAYS = 14` 自然日，超期自动置 `NaN`（绝不无限前向填充）；
   - 预热完成后若单个辅助因子陈旧缺失，按剩余 `>= 4/5` 有效因子权重重归一化并记录 `degraded_factors`，绝不塞伪造默认分；
   - 若核心标的 `600900.SS` 停更 `> 14` 天、核心红利基准 `510880.SS` 缺失或有效因子 `< 4/5`，触发 `BLIND` 闭锁
     （`buy_flag = 0`、`sell_flag = 0`、`recommended_max_position_pct = 0%`）。
3. **水电类债定价锚与单股确定性风控墙**：
   - 长江电力年化波动率常年处于 `13%~18%` 的低波类债区间，采用 `15%` 组合波动率预算与 Quarter-Kelly 双重约束，单股硬顶 `25%`；
   - 实时结合 2025 年报实派股息（`1.00 元/股`，分红率 `70.92%`）、2026–2030 章程刚性分红承诺（`>= 70%`）及 10 年期国债收益率锚点输出动态股息利差。
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from forecast_log import yahoo
from forecast_log.bars import Bar, Series, save_series
from forecast_log.db import get_series

SHANGHAI = ZoneInfo("Asia/Shanghai")
TARGET_SYMBOL = "600900.SS"
SSE_CODE = "600900"
TOTAL_SHARES_BILLION = 244.6822
DPS_2025_CNY = 1.00
PAYOUT_2025_PCT = 70.92
PAYOUT_FLOOR_2026_2030_PCT = 70.0
NET_PROFIT_2026E_YI = 358.7
DPS_2026E_CNY = 1.038
CGB_10Y_REF_PCT = 1.60
HIST_MEAN_SPREAD_BPS = 100

MAX_STALENESS_DAYS = 14
MIN_ACTIVE_FACTORS = 4
WARMUP_SESSIONS = 65
Z_WINDOW = 120
Z_MIN_PERIODS = 25
BUY_THRESHOLD = 0.70
SELL_COMPOSITE_FLOOR = -0.85
SINGLE_STOCK_MAX_WEIGHT = 0.25
TARGET_PORTFOLIO_VOL = 0.15
PRIOR_WEIGHT_PSEUDOCOUNT = 80.0
IC_GAIN_SCALE = 2.5

CHANGJIANG_CN_SYMBOLS: tuple[str, ...] = (
    "600900.SS",  # 长江电力
    "600025.SS",  # 华能水电（澜沧江水电龙头对标）
    "600886.SS",  # 国投电力（雅砻江水电龙头对标）
    "510880.SS",  # 华泰柏瑞上证红利 ETF
    "510300.SS",  # 华泰柏瑞沪深 300 ETF
    "159915.SZ",  # 易方达创业板 ETF
    "000001.SS",  # 上证综合指数
)
OPTIONAL_MACRO_SYMBOLS: tuple[str, ...] = ("^TNX", "CNY=X")

HYDRO_MILESTONES: tuple[dict[str, str], ...] = (
    {"month_day": "04-30", "label": "年报与年度分红预案披露窗口（核验 >=70% 分红兑现与三峡折旧节奏）"},
    {"month_day": "07-12", "label": "年度现金分红除权派息与主汛期三峡/金沙江入库流量高峰窗口"},
    {"month_day": "08-31", "label": "半年报与梯级水库汛期蓄水发电量披露窗口"},
    {"month_day": "10-31", "label": "三季报与枯水期蓄水调度收官披露窗口"},
)

FACTOR_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "hydro_peer_lag",
        "label": "水电同业补涨差 (vs 华能/国投)",
        "weight": 0.25,
        "source": "0.5*(600025+600886) - 600900",
        "desc": "水电双雄（华能水电、国投电力）5D 均值收益减长江电力 5D 收益的因果 Z 分数；同业先涨而长电滞后时收敛胜率最高。",
    },
    {
        "key": "div_regime_tailwind",
        "label": "红利防御风格顺风度 (20D)",
        "weight": 0.25,
        "source": "510880.SS vs 510300/159915",
        "desc": "红利 ETF 相对沪深 300（60%）与创业板（40%）20D 超额收益 Z 分数；市场避险资金向红利赛道迁移时提供趋势顺风。",
    },
    {
        "key": "rsi_oversold",
        "label": "RSI(14) 超卖赔率偏离",
        "weight": 0.20,
        "source": "600900.SS",
        "desc": "(50 - RSI_14) 的 120 日因果 Z 分数（标准 50 中轴，零事后调参）；捕捉低波类债资产回调至超卖区的高胜率赔率。",
    },
    {
        "key": "bollinger_pullback",
        "label": "20D 布林通道与 10D 回调回归",
        "weight": 0.15,
        "source": "600900.SS",
        "desc": "-0.6*BB_Z20 - 0.4*(10D 波动率标准化收益) 的因果 Z 分数；刻画股价回踩布林下轨后的均值回归弹性。",
    },
    {
        "key": "div_etf_lag",
        "label": "红利基准短期收敛差 (vs 510880)",
        "weight": 0.15,
        "source": "510880.SS - 600900.SS",
        "desc": "红利 ETF 与长江电力 5D 收益差的因果 Z 分数；捕捉红利板块整体企稳而个股短线错杀的补涨空间。",
    },
)


def ensure_changjiang_bars(
    root: Path,
    *,
    force_refresh: bool = False,
    timeout: float = 25.0,
) -> dict[str, Any]:
    """确保 `600900.SS` 及水电同业/红利基准日线已入库 `bars`；支持按需增量刷新。"""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    updated: dict[str, str] = {}
    errors: dict[str, str] = {}
    start_floor = date(2020, 1, 1)

    to_fetch: list[tuple[str, Series | None]] = []
    for sym in CHANGJIANG_CN_SYMBOLS:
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


def _align_closed_series(
    target_dates: list[date],
    other: Series | None,
    *,
    strict_prev: bool = False,
    max_staleness_days: int = MAX_STALENESS_DAYS,
) -> tuple[np.ndarray, int | None]:
    """在 `target_dates` 上因果对齐 `other` 的已收盘价；超 `max_staleness_days` 置 `NaN`。"""
    n = len(target_dates)
    out = np.full(n, np.nan, dtype=np.float64)
    bars = _closed_bars(other)
    if not bars:
        return out, None
    odates = [b.date for b in bars]
    ocloses = [float(b.close) for b in bars]
    last_gap: int | None = None
    for i, td in enumerate(target_dates):
        idx = bisect_left(odates, td) - 1 if strict_prev else bisect_right(odates, td) - 1
        if idx >= 0:
            gap = (td - odates[idx]).days
            if i == n - 1:
                last_gap = gap
            if gap <= max_staleness_days:
                out[i] = ocloses[idx]
    return out, last_gap


def _log_ret(arr: np.ndarray, k: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= k:
        return out
    a = arr[k:]
    b = arr[:-k]
    valid = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    out_slice = np.full(n - k, np.nan, dtype=np.float64)
    out_slice[valid] = np.log(a[valid] / b[valid])
    out[k:] = out_slice
    return out


def _diff_k(arr: np.ndarray, k: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= k:
        return out
    out[k:] = arr[k:] - arr[:-k]
    return out


def _causal_z(arr: np.ndarray, window: int = Z_WINDOW, min_periods: int = Z_MIN_PERIODS) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        v = arr[i]
        if not math.isfinite(v):
            continue
        w = arr[max(0, i - window + 1) : i + 1]
        wf = w[np.isfinite(w)]
        if len(wf) < min_periods:
            continue
        mean = float(np.mean(wf))
        sd = float(np.std(wf))
        if sd < 1e-9:
            out[i] = 0.0
        else:
            z = (float(v) - mean) / sd
            out[i] = max(-3.0, min(3.0, z))
    return out


def _next_hydro_milestone(day: date) -> dict[str, Any]:
    candidates: list[tuple[int, str, str]] = []
    for yr in (day.year, day.year + 1):
        for ev in HYDRO_MILESTONES:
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
    }


def _build_horizon_cone(
    closes: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    horizon: int,
    composite_last: float | None,
) -> dict[str, Any]:
    """构建严格无前视（`k <= idx - horizon`）块状共形分位价格锥（1D / 5D / 15D，单位 CNY）。"""
    n = len(closes)
    log_c = np.log(closes)
    r_h = _log_ret(closes, horizon)
    park_unit = (np.log(np.maximum(highs, lows) / np.maximum(lows, 1e-9)) ** 2) / (4.0 * math.log(2.0))

    scale_h = np.full(n, np.nan, dtype=np.float64)
    start_idx = 20 + horizon
    for i in range(start_idx, n):
        park_20 = math.sqrt(float(np.mean(park_unit[i - 19 : i + 1]))) * math.sqrt(horizon) * 1.15
        rh_win = r_h[i - 19 : i + 1]
        rh_f = rh_win[np.isfinite(rh_win)]
        rms_20 = math.sqrt(float(np.mean(rh_f**2))) if len(rh_f) >= 10 else park_20
        scale_h[i] = max(0.55 * rms_20 + 0.45 * park_20, 0.008 * math.sqrt(horizon))

    r_fwd = np.full(n, np.nan, dtype=np.float64)
    if n > horizon:
        r_fwd[:-horizon] = log_c[horizon:] - log_c[:-horizon]
    z_realized = r_fwd / scale_h

    def _quantiles_at(idx: int) -> tuple[float, float, float, float, float] | None:
        hi_k = idx - horizon
        if hi_k < start_idx + 15:
            return None
        lo_k = max(start_idx, hi_k - 504)
        past = z_realized[lo_k : hi_k + 1]
        past_f = past[np.isfinite(past)]
        if len(past_f) < 15:
            return None
        m_eff = max(len(past_f) / float(horizon), 8.0)
        pad50 = min(0.10, 0.80 / m_eff)
        pad80 = min(0.06, 0.60 / m_eff)
        qs = np.quantile(
            past_f,
            [
                max(0.01, 0.10 - pad80),
                max(0.04, 0.25 - pad50),
                0.50,
                min(0.96, 0.75 + pad50),
                min(0.99, 0.90 + pad80),
            ],
        )
        return float(qs[0]), float(qs[1]), float(qs[2]), float(qs[3]), float(qs[4])

    in50 = 0
    in80 = 0
    eval_n = 0
    for i in range(max(WARMUP_SESSIONS, start_idx + 15 + horizon), n - horizon):
        q = _quantiles_at(i)
        zi = z_realized[i]
        if q is None or not math.isfinite(zi):
            continue
        eval_n += 1
        if q[1] <= zi <= q[3]:
            in50 += 1
        if q[0] <= zi <= q[4]:
            in80 += 1

    last_idx = n - 1
    spot = float(closes[last_idx])
    cur_scale = float(scale_h[last_idx]) if math.isfinite(scale_h[last_idx]) else 0.012 * math.sqrt(horizon)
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
        log_move = qv * cur_scale + regime_shift
        px = spot * math.exp(log_move)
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


def compute_changjiang_forecast(
    root: Path,
    *,
    auto_fetch: bool = True,
    force_refresh: bool = False,
    reference_date: date | None = None,
) -> dict[str, Any]:
    """生成长江电力（`600900.SS`）零前视量化预测、共形价格锥、类债股息利差锚与单股风控报告。"""
    refresh_meta = {"fetched": False, "updated": {}, "errors": {}}
    if auto_fetch or force_refresh:
        refresh_meta = ensure_changjiang_bars(root, force_refresh=force_refresh)

    cj_series = get_series(root, TARGET_SYMBOL)
    bars = _closed_bars(cj_series)
    if len(bars) < WARMUP_SESSIONS + 6:
        raise RuntimeError(f"{TARGET_SYMBOL} 已收盘日线不足（当前 {len(bars)} 根，至少需要 {WARMUP_SESSIONS + 6} 根）")

    dates = [b.date for b in bars]
    n = len(bars)
    opens = np.array([float(b.open if b.open is not None else b.close) for b in bars], dtype=np.float64)
    highs = np.array([float(b.high if b.high is not None else b.close) for b in bars], dtype=np.float64)
    lows = np.array([float(b.low if b.low is not None else b.close) for b in bars], dtype=np.float64)
    closes = np.array([float(b.close) for b in bars], dtype=np.float64)
    volumes = np.array([float(b.volume if b.volume is not None else 0.0) for b in bars], dtype=np.float64)

    intraday = _intraday_preview(cj_series, dates[-1])

    # A 股同市场收盘对齐（<= date，14 自然日陈旧上限）
    hnsd_c, hnsd_gap = _align_closed_series(dates, get_series(root, "600025.SS"), strict_prev=False)
    gtdl_c, gtdl_gap = _align_closed_series(dates, get_series(root, "600886.SS"), strict_prev=False)
    div_c, div_gap = _align_closed_series(dates, get_series(root, "510880.SS"), strict_prev=False)
    hs300_c, hs300_gap = _align_closed_series(dates, get_series(root, "510300.SS"), strict_prev=False)
    cyb_c, cyb_gap = _align_closed_series(dates, get_series(root, "159915.SZ"), strict_prev=False)
    ssec_c, ssec_gap = _align_closed_series(dates, get_series(root, "000001.SS"), strict_prev=False)

    # 跨市场隔夜利率/汇率严格 `< date` 对齐（杜绝偷看同日夜盘）
    tnx_c, tnx_gap = _align_closed_series(dates, get_series(root, "^TNX"), strict_prev=True)
    cny_c, cny_gap = _align_closed_series(dates, get_series(root, "CNY=X"), strict_prev=True)

    log_c = np.log(closes)
    ret1 = np.zeros(n, dtype=np.float64)
    ret1[1:] = np.diff(log_c)

    r5_cj = _log_ret(closes, 5)
    r10_cj = _log_ret(closes, 10)
    r20_cj = _log_ret(closes, 20)
    r5_hnsd = _log_ret(hnsd_c, 5)
    r5_gtdl = _log_ret(gtdl_c, 5)
    r5_div = _log_ret(div_c, 5)
    r10_div = _log_ret(div_c, 10)
    r20_div = _log_ret(div_c, 20)
    r20_hs300 = _log_ret(hs300_c, 20)
    r20_cyb = _log_ret(cyb_c, 20)
    tnx_d5 = _diff_k(tnx_c, 5)
    r20_cny = _log_ret(cny_c, 20)

    # EWMA 波动率、RSI(14) 与 20D 布林位置（100% 因果滚动）
    rsi14 = np.full(n, np.nan, dtype=np.float64)
    bb_z20 = np.full(n, np.nan, dtype=np.float64)
    park_unit = (np.log(np.maximum(highs, lows) / np.maximum(lows, 1e-9)) ** 2) / (4.0 * math.log(2.0))
    ewma_var = np.zeros(n, dtype=np.float64)
    ewma_var[0] = max(float(park_unit[0]), 0.012**2)
    for i in range(1, n):
        ewma_var[i] = 0.92 * ewma_var[i - 1] + 0.08 * (0.5 * float(ret1[i] ** 2) + 0.5 * float(park_unit[i]))
    sigma_1d = np.sqrt(ewma_var)

    for i in range(14, n):
        diffs = np.diff(log_c[i - 14 : i + 1])
        up = float(np.mean(np.maximum(diffs, 0.0)))
        dn = float(np.mean(np.maximum(-diffs, 0.0)))
        rsi14[i] = 100.0 * up / max(up + dn, 1e-9)

    for i in range(19, n):
        w = closes[i - 19 : i + 1]
        bb_z20[i] = (float(closes[i]) - float(np.mean(w))) / max(float(np.std(w)), 1e-6)

    vol_z20 = _causal_z(np.log1p(np.maximum(volumes, 0.0)), window=20, min_periods=15)

    # 5 个正交因果子因子
    hydro_peer_diff = np.full(n, np.nan, dtype=np.float64)
    peer_source_last = "none"
    for i in range(n):
        if not math.isfinite(r5_cj[i]):
            continue
        ok_hn = math.isfinite(r5_hnsd[i])
        ok_gt = math.isfinite(r5_gtdl[i])
        if ok_hn and ok_gt:
            hydro_peer_diff[i] = 0.5 * float(r5_hnsd[i]) + 0.5 * float(r5_gtdl[i]) - float(r5_cj[i])
            if i == n - 1:
                peer_source_last = "0.5*(600025.SS + 600886.SS) - 600900.SS"
        elif ok_hn:
            hydro_peer_diff[i] = float(r5_hnsd[i]) - float(r5_cj[i])
            if i == n - 1:
                peer_source_last = "600025.SS - 600900.SS (单同业降级)"
        elif ok_gt:
            hydro_peer_diff[i] = float(r5_gtdl[i]) - float(r5_cj[i])
            if i == n - 1:
                peer_source_last = "600886.SS - 600900.SS (单同业降级)"
    f1_hydro_lag = _causal_z(hydro_peer_diff)

    div_regime_raw = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        if not math.isfinite(r20_div[i]):
            continue
        ok_hs = math.isfinite(r20_hs300[i])
        ok_cy = math.isfinite(r20_cyb[i])
        if ok_hs and ok_cy:
            div_regime_raw[i] = 0.6 * (float(r20_div[i]) - float(r20_hs300[i])) + 0.4 * (
                float(r20_div[i]) - float(r20_cyb[i])
            )
        elif ok_hs:
            div_regime_raw[i] = float(r20_div[i]) - float(r20_hs300[i])
        elif ok_cy:
            div_regime_raw[i] = float(r20_div[i]) - float(r20_cyb[i])
    f2_div_regime = _causal_z(div_regime_raw)

    f3_rsi_os = _causal_z(50.0 - rsi14)

    pullback_raw = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        if math.isfinite(bb_z20[i]) and math.isfinite(r10_cj[i]):
            pullback_raw[i] = -0.6 * float(bb_z20[i]) - 0.4 * (
                float(r10_cj[i]) / max(float(sigma_1d[i]) * math.sqrt(10.0), 0.01)
            )
    f4_pullback = _causal_z(pullback_raw)

    div_lag_raw = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        if math.isfinite(r5_div[i]) and math.isfinite(r5_cj[i]):
            div_lag_raw[i] = float(r5_div[i]) - float(r5_cj[i])
    f5_div_lag = _causal_z(div_lag_raw)

    tnx_z = _causal_z(tnx_d5, window=60, min_periods=18)

    # 5D 波动尺度与短线过热拉伸比
    scale5_arr = np.full(n, np.nan, dtype=np.float64)
    for i in range(25, n):
        park20 = math.sqrt(float(np.mean(park_unit[i - 19 : i + 1]))) * math.sqrt(5.0) * 1.15
        r5w = r5_cj[i - 19 : i + 1]
        r5f = r5w[np.isfinite(r5w)]
        rms5 = math.sqrt(float(np.mean(r5f**2))) if len(r5f) >= 10 else park20
        scale5_arr[i] = max(0.55 * rms5 + 0.45 * park20, 0.015)
    overheat_stretch = r10_cj / np.maximum(scale5_arr, 0.015)

    # 预计算 5D 远期收益（后续在时点 i 严格只访问 k <= i - 5 已完结样本！）
    ret5_fwd = np.full(n, np.nan, dtype=np.float64)
    outcome5 = np.full(n, -1, dtype=np.int32)
    peak5_hit15pct = np.zeros(n, dtype=np.int32)
    for i in range(n - 5):
        ret5_fwd[i] = math.log(closes[i + 5] / closes[i])
        outcome5[i] = 1 if closes[i + 5] > closes[i] else 0
        if float(np.max(highs[i + 1 : i + 6])) >= closes[i] * 1.015:
            peak5_hit15pct[i] = 1

    f_mat = np.column_stack([f1_hydro_lag, f2_div_regime, f3_rsi_os, f4_pullback, f5_div_lag])
    prior_weights = np.array([spec["weight"] for spec in FACTOR_SPECS], dtype=np.float64)
    factor_keys = [spec["key"] for spec in FACTOR_SPECS]

    overheat_flags = np.zeros(n, dtype=bool)
    style_veto_flags = np.zeros(n, dtype=bool)
    ex_div_flags = np.zeros(n, dtype=bool)
    for i, d in enumerate(dates):
        overheat_flags[i] = (
            (math.isfinite(overheat_stretch[i]) and overheat_stretch[i] > 1.55)
            or (math.isfinite(rsi14[i]) and rsi14[i] > 72.0)
            or (math.isfinite(bb_z20[i]) and bb_z20[i] > 2.05)
        )
        style_veto_flags[i] = (math.isfinite(r10_div[i]) and r10_div[i] < -0.045) or (
            math.isfinite(tnx_z[i]) and tnx_z[i] > 1.80
        )
        ex_div_flags[i] = d.month == 7 and 8 <= d.day <= 22

    # 严格零前视扩张窗口贝叶斯 IC 收缩 + 因果概率校准（k <= i - 5）
    composite = np.full(n, np.nan, dtype=np.float64)
    prob_series = np.full(n, np.nan, dtype=np.float64)
    active_counts = np.zeros(n, dtype=np.int32)
    eff_weights_last = prior_weights.copy()
    warmed_up = False

    for i in range(n):
        row = f_mat[i]
        mask = np.isfinite(row)
        cnt = int(np.sum(mask))
        active_counts[i] = cnt
        if cnt == len(prior_weights):
            warmed_up = True
        div_ok = math.isfinite(div_c[i])
        if not div_ok or not (cnt == len(prior_weights) or (warmed_up and cnt >= MIN_ACTIVE_FACTORS)):
            continue

        hi_k = i - 5
        w_raw = np.zeros(len(prior_weights), dtype=np.float64)
        for j in range(len(prior_weights)):
            if not mask[j]:
                continue
            valid_k = [
                k
                for k in range(WARMUP_SESSIONS, hi_k + 1)
                if math.isfinite(f_mat[k, j]) and math.isfinite(ret5_fwd[k])
            ]
            if len(valid_k) >= 30:
                xj = np.array([float(f_mat[k, j]) for k in valid_k], dtype=np.float64)
                yj = np.array([max(-0.12, min(0.12, float(ret5_fwd[k]))) for k in valid_k], dtype=np.float64)
                sx = float(np.std(xj))
                sy = float(np.std(yj))
                ic = (
                    float(np.mean((xj - float(np.mean(xj))) * (yj - float(np.mean(yj)))) / (sx * sy))
                    if (sx > 1e-9 and sy > 1e-9)
                    else 0.0
                )
                ic_scaled = max(0.0, min(0.35, ic) * IC_GAIN_SCALE)
                w_raw[j] = (PRIOR_WEIGHT_PSEUDOCOUNT * float(prior_weights[j]) + len(valid_k) * ic_scaled) / (
                    PRIOR_WEIGHT_PSEUDOCOUNT + len(valid_k)
                )
            else:
                w_raw[j] = float(prior_weights[j])

        denom = float(np.sum(np.abs(w_raw[mask])))
        if denom > 1e-9:
            w_norm = np.zeros(len(prior_weights), dtype=np.float64)
            w_norm[mask] = w_raw[mask] / denom
            composite[i] = float(np.sum(row[mask] * w_norm[mask]))
            if i == n - 1:
                eff_weights_last = w_norm

        if math.isfinite(composite[i]):
            cal_k = [
                k
                for k in range(WARMUP_SESSIONS, hi_k + 1)
                if math.isfinite(composite[k]) and int(outcome5[k]) >= 0
            ]
            if len(cal_k) >= 30:
                ck = np.array([float(composite[k]) for k in cal_k], dtype=np.float64)
                yk = np.array([float(outcome5[k]) for k in cal_k], dtype=np.float64)
                p_base = (20.0 * 0.52 + float(np.sum(yk))) / (20.0 + len(yk))
                b0 = math.log(p_base / (1.0 - p_base))
                var_c = float(np.var(ck))
                cov_cy = float(np.mean((ck - float(np.mean(ck))) * (yk - float(np.mean(yk)))))
                b1_emp = max(-1.0, min(1.5, (cov_cy / max(var_c, 0.05)) / max(p_base * (1.0 - p_base), 0.18)))
                b1 = (40.0 * 0.45 + len(yk) * b1_emp) / (40.0 + len(yk))
            else:
                b0 = 0.05
                b1 = 0.45
            raw_p = 1.0 / (1.0 + math.exp(-(b0 + b1 * float(composite[i]))))
            if overheat_flags[i]:
                raw_p *= 0.86
            if style_veto_flags[i]:
                raw_p *= 0.90
            if cnt < len(prior_weights):
                raw_p = 0.5 + (raw_p - 0.5) * 0.88
            prob_series[i] = max(0.12, min(0.88, raw_p))

    ref_day = reference_date
    if ref_day is None:
        today_sh = datetime.now(SHANGHAI).date()
        ref_day = max(dates[-1], min(today_sh, dates[-1] + timedelta(days=MAX_STALENESS_DAYS)))
    target_staleness_days = (ref_day - dates[-1]).days

    buy_flags = np.zeros(n, dtype=np.int32)
    sell_flags = np.zeros(n, dtype=np.int32)

    for i in range(n):
        ov = bool(overheat_flags[i])
        sv = bool(style_veto_flags[i])
        c_val = composite[i]
        if i >= WARMUP_SESSIONS and math.isfinite(c_val) and math.isfinite(div_c[i]):
            if c_val >= BUY_THRESHOLD and not ov and not sv:
                buy_flags[i] = 1
            elif (
                (ov and math.isfinite(rsi14[i]) and rsi14[i] >= 78.0 and c_val <= SELL_COMPOSITE_FLOOR)
                or (bool(ex_div_flags[i]) and c_val <= -0.65 and math.isfinite(r10_cj[i]) and r10_cj[i] > 0.02)
            ):
                sell_flags[i] = 1

    # 最新交易日盲区治理（Fail-Closed）
    last_i = n - 1
    blind_reasons: list[str] = []
    if target_staleness_days > MAX_STALENESS_DAYS:
        blind_reasons.append(f"600900.SS 日线停更 {target_staleness_days} 天 (> {MAX_STALENESS_DAYS} 天上限)")
    if active_counts[last_i] < MIN_ACTIVE_FACTORS:
        blind_reasons.append(f"有效子因子不足 ({int(active_counts[last_i])}/5 < {MIN_ACTIVE_FACTORS})")
    if div_gap is None or div_gap > MAX_STALENESS_DAYS or not math.isfinite(div_c[last_i]):
        blind_reasons.append("核心红利基准 510880.SS 缺失或超期")

    blind_live = len(blind_reasons) > 0
    if blind_live:
        buy_flags[last_i] = 0
        sell_flags[last_i] = 0
        prob_series[last_i] = np.nan

    degraded_factors = [
        factor_keys[j] for j in range(len(factor_keys)) if not math.isfinite(f_mat[last_i, j])
    ]

    # 样本外滚动评估（i >= WARMUP_SESSIONS 且 i < n - 5）
    eval_slice = [i for i in range(WARMUP_SESSIONS, n - 5)]
    base_up_rate = float(np.mean([outcome5[i] for i in eval_slice])) if eval_slice else 0.5
    base_med_ret = (
        float((math.exp(float(np.median([ret5_fwd[i] for i in eval_slice]))) - 1.0) * 100.0) if eval_slice else 0.0
    )

    buy_eval_idx = [i for i in eval_slice if buy_flags[i] == 1]
    buy_clusters = _non_overlapping_clusters(buy_eval_idx, 5)
    sell_eval_idx = [i for i in eval_slice if sell_flags[i] == 1]
    sell_clusters = _non_overlapping_clusters(sell_eval_idx, 5)

    buy_precision = float(np.mean([outcome5[i] for i in buy_eval_idx])) if buy_eval_idx else None
    buy_cluster_prec = float(np.mean([outcome5[i] for i in buy_clusters])) if buy_clusters else None
    buy_peak15_rate = float(np.mean([peak5_hit15pct[i] for i in buy_eval_idx])) if buy_eval_idx else None
    buy_rets_pct = [(math.exp(ret5_fwd[i]) - 1.0) * 100.0 for i in buy_eval_idx]
    buy_med_ret = float(np.median(buy_rets_pct)) if buy_rets_pct else None
    buy_mean_ret = float(np.mean(buy_rets_pct)) if buy_rets_pct else None

    sell_down_prec = float(np.mean([1 - outcome5[i] for i in sell_eval_idx])) if sell_eval_idx else None
    sell_cluster_prec = float(np.mean([1 - outcome5[i] for i in sell_clusters])) if sell_clusters else None
    sell_rets_pct = [(math.exp(ret5_fwd[i]) - 1.0) * 100.0 for i in sell_eval_idx]
    sell_med_ret = float(np.median(sell_rets_pct)) if sell_rets_pct else None

    comp_last = float(composite[last_i]) if math.isfinite(composite[last_i]) else None
    prob_up_5d = round(float(prob_series[last_i]), 4) if (not blind_live and math.isfinite(prob_series[last_i])) else None

    cones = {
        "d1": _build_horizon_cone(closes, highs, lows, 1, comp_last),
        "d5": _build_horizon_cone(closes, highs, lows, 5, comp_last),
        "d15": _build_horizon_cone(closes, highs, lows, 15, comp_last),
    }

    # 类债低波单股确定性风控墙
    ann_vol = float(sigma_1d[last_i] * math.sqrt(252.0))
    vol_target_cap = min(SINGLE_STOCK_MAX_WEIGHT, TARGET_PORTFOLIO_VOL / max(ann_vol, 0.12))
    wins = [r for r in buy_rets_pct if r > 0]
    losses = [abs(r) for r in buy_rets_pct if r <= 0]
    win_loss_b = (float(np.mean(wins)) / max(float(np.mean(losses)), 0.4)) if (wins and losses) else 1.10
    p_kelly = prob_up_5d if prob_up_5d is not None else 0.0
    full_kelly = max(0.0, p_kelly - (1.0 - p_kelly) / max(win_loss_b, 0.2))
    quarter_kelly = 0.25 * full_kelly

    next_milestone = _next_hydro_milestone(dates[last_i])
    if blind_live:
        verdict_code = "BLIND_HOLD_OFF"
        verdict_label = "数据盲区闭锁 · 暂停开仓"
        rec_weight = 0.0
    elif int(buy_flags[last_i]) == 1:
        verdict_code = "TACTICAL_BUY"
        verdict_label = "战术低吸 / 水电同业与红利共振（高赔率承接）"
        rec_weight = min(vol_target_cap, max(0.06, quarter_kelly))
    elif int(sell_flags[last_i]) == 1:
        verdict_code = "OVERHEAT_YIELD_TRIM"
        verdict_label = "短线拉伸过热 / 股息利差收窄 · 逢高减仓勿追"
        rec_weight = 0.0
    else:
        verdict_code = "NEUTRAL_WAIT"
        verdict_label = "中性观察 · 左侧超卖蓄力，等待同业/红利右侧共振"
        rec_weight = min(vol_target_cap * 0.40, quarter_kelly) if (p_kelly > 0.53 and not style_veto_flags[last_i]) else 0.0

    if degraded_factors and rec_weight > 0:
        rec_weight = min(rec_weight, 0.10)

    spot = float(closes[last_i])
    high_52w = float(np.max(highs[max(0, n - 252) :]))
    low_52w = float(np.min(lows[max(0, n - 252) :]))
    high_20d = float(np.max(highs[max(0, n - 20) :]))
    low_20d = float(np.min(lows[max(0, n - 20) :]))

    prev_year_end_idx = -1
    cur_year = dates[last_i].year
    for idx_k in range(last_i - 1, -1, -1):
        if dates[idx_k].year < cur_year:
            prev_year_end_idx = idx_k
            break
    ytd_pct = (
        round((spot / float(closes[prev_year_end_idx]) - 1.0) * 100.0, 2)
        if prev_year_end_idx >= 0
        else round((spot / float(closes[0]) - 1.0) * 100.0, 2)
    )

    trailing_yield_pct = round((DPS_2025_CNY / spot) * 100.0, 2)
    forward_yield_pct = round((DPS_2026E_CNY / spot) * 100.0, 2)
    spread_vs_cgb_bps = round((forward_yield_pct - CGB_10Y_REF_PCT) * 100.0)
    mkt_cap_yi = round(spot * TOTAL_SHARES_BILLION, 1)
    pe_2026e = round(mkt_cap_yi / NET_PROFIT_2026E_YI, 2)
    fair_price_180bps = round(DPS_2026E_CNY / ((CGB_10Y_REF_PCT + 1.80) / 100.0), 2)

    signal_events: list[dict[str, Any]] = []
    for i in range(WARMUP_SESSIONS, n):
        if buy_flags[i] == 1 or sell_flags[i] == 1:
            kind = "BUY" if buy_flags[i] == 1 else "TRIM"
            c5 = float(closes[i + 5]) if i + 5 < n else None
            r5_real = round((c5 / float(closes[i]) - 1.0) * 100.0, 2) if c5 is not None else None
            hit = (
                (c5 > float(closes[i]))
                if (c5 is not None and kind == "BUY")
                else ((c5 < float(closes[i])) if c5 is not None else None)
            )
            reasons: list[str] = []
            if kind == "BUY":
                if math.isfinite(f1_hydro_lag[i]) and f1_hydro_lag[i] >= 0.5:
                    reasons.append("水电同业领涨补涨")
                if math.isfinite(f2_div_regime[i]) and f2_div_regime[i] >= 0.4:
                    reasons.append("红利防御抱团顺风")
                if math.isfinite(f4_pullback[i]) and f4_pullback[i] >= 0.5:
                    reasons.append("回踩20D布林支撑")
                if math.isfinite(rsi14[i]) and rsi14[i] <= 38.0:
                    reasons.append(f"RSI超卖({rsi14[i]:.0f})")
                if math.isfinite(f5_div_lag[i]) and f5_div_lag[i] >= 0.5:
                    reasons.append("滞后红利ETF收敛")
            else:
                if overheat_flags[i]:
                    reasons.append(f"短线过热(RSI {rsi14[i]:.0f})" if math.isfinite(rsi14[i]) else "10D拉伸过热")
                if ex_div_flags[i]:
                    reasons.append("7月分红除权换手窗口")
                if math.isfinite(composite[i]) and composite[i] <= SELL_COMPOSITE_FLOOR:
                    reasons.append("短期跑赢同业+红利动能回落")
            signal_events.append(
                {
                    "date": dates[i].isoformat(),
                    "kind": kind,
                    "close": round(float(closes[i]), 2),
                    "composite": round(float(composite[i]), 3) if math.isfinite(composite[i]) else None,
                    "rsi14": round(float(rsi14[i]), 1) if math.isfinite(rsi14[i]) else None,
                    "close_t5": round(c5, 2) if c5 is not None else None,
                    "ret_5d_pct": r5_real,
                    "hit": hit,
                    "reasons": " · ".join(reasons) if reasons else kind,
                }
            )

    factor_breakdown = []
    for j, spec in enumerate(FACTOR_SPECS):
        val = float(f_mat[last_i, j])
        is_ok = math.isfinite(val)
        eff_w = float(eff_weights_last[j]) if is_ok else 0.0
        src = peer_source_last if spec["key"] == "hydro_peer_lag" else spec["source"]
        factor_breakdown.append(
            {
                "key": spec["key"],
                "label": spec["label"],
                "weight": round(abs(eff_w), 3),
                "signed_weight": round(eff_w, 3),
                "prior_weight": spec["weight"],
                "source": src,
                "z": round(val, 3) if is_ok else None,
                "contribution": round(val * eff_w, 3) if is_ok else None,
                "active": is_ok,
                "desc": spec["desc"],
            }
        )

    def _r_list(arr: np.ndarray, digits: int = 2) -> list[float | None]:
        return [round(float(x), digits) if math.isfinite(float(x)) else None for x in arr]

    def _norm_to_spot0(arr: np.ndarray) -> list[float | None]:
        valid_idx = next((idx for idx, x in enumerate(arr) if math.isfinite(float(x)) and float(x) > 0), None)
        if valid_idx is None:
            return [None] * len(arr)
        anchor_ratio = float(closes[valid_idx]) / float(arr[valid_idx])
        return [round(float(x) * anchor_ratio, 2) if math.isfinite(float(x)) else None for x in arr]

    return {
        "ok": True,
        "symbol": TARGET_SYMBOL,
        "sse_code": SSE_CODE,
        "name": "长江电力 · 中国长江电力股份有限公司",
        "currency": "CNY",
        "timezone": "Asia/Shanghai",
        "fetched_at": cj_series.fetched_at if cj_series else None,
        "refresh": refresh_meta,
        "intraday_preview": intraday,
        "latest": {
            "date": dates[last_i].isoformat(),
            "open": round(float(opens[last_i]), 2),
            "high": round(float(highs[last_i]), 2),
            "low": round(float(lows[last_i]), 2),
            "close": round(spot, 2),
            "volume": int(volumes[last_i]),
            "chg_1d_pct": round((math.exp(float(ret1[last_i])) - 1.0) * 100.0, 2) if n >= 2 else 0.0,
            "chg_5d_pct": round((math.exp(float(r5_cj[last_i])) - 1.0) * 100.0, 2) if math.isfinite(r5_cj[last_i]) else None,
            "chg_10d_pct": round((math.exp(float(r10_cj[last_i])) - 1.0) * 100.0, 2) if math.isfinite(r10_cj[last_i]) else None,
            "chg_20d_pct": round((math.exp(float(r20_cj[last_i])) - 1.0) * 100.0, 2) if math.isfinite(r20_cj[last_i]) else None,
            "ytd_pct": ytd_pct,
            "high_52w_cny": round(high_52w, 2),
            "low_52w_cny": round(low_52w, 2),
            "dd_from_52w_high_pct": round((spot / high_52w - 1.0) * 100.0, 2),
            "high_20d": round(high_20d, 2),
            "low_20d": round(low_20d, 2),
            "bb_z20": round(float(bb_z20[last_i]), 2) if math.isfinite(bb_z20[last_i]) else None,
            "rsi14": round(float(rsi14[last_i]), 1) if math.isfinite(rsi14[last_i]) else None,
            "vol_z20": round(float(vol_z20[last_i]), 2) if math.isfinite(vol_z20[last_i]) else None,
            "ann_vol_pct": round(ann_vol * 100.0, 1),
            "composite": round(comp_last, 3) if comp_last is not None else None,
            "prob_up_5d": prob_up_5d,
            "buy_flag": int(buy_flags[last_i]),
            "sell_flag": int(sell_flags[last_i]),
            "verdict_code": verdict_code,
            "verdict_label": verdict_label,
        },
        "fundamentals": {
            "total_shares_billion": TOTAL_SHARES_BILLION,
            "market_cap_yi_cny": mkt_cap_yi,
            "dps_2025_cny": DPS_2025_CNY,
            "payout_2025_pct": PAYOUT_2025_PCT,
            "payout_floor_2026_2030_pct": PAYOUT_FLOOR_2026_2030_PCT,
            "net_profit_2026e_yi": NET_PROFIT_2026E_YI,
            "dps_2026e_cny": DPS_2026E_CNY,
            "pe_2026e": pe_2026e,
            "trailing_div_yield_pct": trailing_yield_pct,
            "forward_div_yield_pct": forward_yield_pct,
            "cgb_10y_ref_pct": CGB_10Y_REF_PCT,
            "spread_vs_cgb10y_bps": int(spread_vs_cgb_bps),
            "hist_mean_spread_bps": HIST_MEAN_SPREAD_BPS,
            "fair_price_at_180bps_cny": fair_price_180bps,
        },
        "governance": {
            "max_staleness_days": MAX_STALENESS_DAYS,
            "min_active_factors": MIN_ACTIVE_FACTORS,
            "active_factor_count": int(active_counts[last_i]),
            "total_factor_count": len(FACTOR_SPECS),
            "degraded_factors": degraded_factors,
            "blind": blind_live,
            "blind_reasons": blind_reasons,
            "feed_gaps_days": {
                "600900.SS": target_staleness_days,
                "600025.SS": hnsd_gap,
                "600886.SS": gtdl_gap,
                "510880.SS": div_gap,
                "510300.SS": hs300_gap,
                "159915.SZ": cyb_gap,
                "000001.SS": ssec_gap,
                "^TNX": tnx_gap,
                "CNY=X": cny_gap,
            },
        },
        "gates": {
            "overheat_veto": bool(overheat_flags[last_i]),
            "style_crash_veto": bool(style_veto_flags[last_i]),
            "ex_div_window": bool(ex_div_flags[last_i]),
            "overheat_stretch_ratio": round(float(overheat_stretch[last_i]), 2)
            if math.isfinite(overheat_stretch[last_i])
            else None,
            "cny_20d_chg_pct": round((math.exp(float(r20_cny[last_i])) - 1.0) * 100.0, 2)
            if math.isfinite(r20_cny[last_i])
            else None,
            "next_milestone": next_milestone,
        },
        "risk_wall": {
            "target_portfolio_vol_pct": round(TARGET_PORTFOLIO_VOL * 100.0, 1),
            "single_stock_hard_cap_pct": round(SINGLE_STOCK_MAX_WEIGHT * 100.0, 1),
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
            "total_closed_bars": n,
            "evaluated_sessions": len(eval_slice),
            "base_up_rate_pct": round(base_up_rate * 100.0, 1),
            "base_median_ret_5d_pct": round(base_med_ret, 2),
            "buy_signals": len(buy_eval_idx),
            "buy_independent_episodes": len(buy_clusters),
            "buy_precision_5d_pct": round(buy_precision * 100.0, 1) if buy_precision is not None else None,
            "buy_episode_precision_5d_pct": round(buy_cluster_prec * 100.0, 1) if buy_cluster_prec is not None else None,
            "buy_peak_plus15pct_hit_rate": round(buy_peak15_rate * 100.0, 1) if buy_peak15_rate is not None else None,
            "buy_median_ret_5d_pct": round(buy_med_ret, 2) if buy_med_ret is not None else None,
            "buy_mean_ret_5d_pct": round(buy_mean_ret, 2) if buy_mean_ret is not None else None,
            "trim_signals": len(sell_eval_idx),
            "trim_independent_episodes": len(sell_clusters),
            "trim_down_precision_5d_pct": round(sell_down_prec * 100.0, 1) if sell_down_prec is not None else None,
            "trim_episode_down_precision_5d_pct": round(sell_cluster_prec * 100.0, 1) if sell_cluster_prec is not None else None,
            "trim_median_ret_5d_pct": round(sell_med_ret, 2) if sell_med_ret is not None else None,
        },
        "signals_log": list(reversed(signal_events)),
        "series": {
            "time": [d.isoformat() for d in dates],
            "open": _r_list(opens, 2),
            "high": _r_list(highs, 2),
            "low": _r_list(lows, 2),
            "close": _r_list(closes, 2),
            "volume": [int(x) for x in volumes],
            "composite": _r_list(composite, 3),
            "prob_up_5d": _r_list(prob_series, 4),
            "rsi14": _r_list(rsi14, 1),
            "buy_flag": [int(x) for x in buy_flags],
            "sell_flag": [int(x) for x in sell_flags],
            "peer_hnsd_norm": _norm_to_spot0(hnsd_c),
            "div_etf_norm": _norm_to_spot0(div_c),
        },
    }
