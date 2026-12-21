"""港股个股独立预测与风控引擎：MiniMax Group Inc.（0100.HK · MINIMAX-W）。

设计原则（仅挂载于独立路由 `/minimax` 与 `/api/minimax`，不污染主看板指数导航）：
1. **严格因果（Zero Lookahead）**：
   - 港股同市场因子（`2513.HK` 智谱、`3033.HK` 恒生科技 ETF、`^HSI` 恒指、`3086.HK` 港股纳指 100 ETF）按当日已收盘日线 `<= date` 对齐；
   - 美股隔夜因子（`QQQ`、`^VXN`、`^TNX`）严格按 `< date` 对齐（美股 `date` 收于次日凌晨 04:00/05:00 HKT，晚于港股 16:10 HKT 收盘）；
   - 多周期分位预测锥（1D / 5D / 15D）仅使用 `k <= i - H` 的已完结历史标准化残差做有限样本块状共形校准（Block-Conformal Quantiles）。
2. **V6.2 缺失与陈旧数据治理（Bounded Staleness & Fail-Closed）**：
   - 所有辅助品种对齐上限 `MAX_STALENESS_DAYS = 14` 自然日，超期自动置 `NaN`（绝不无限前向填充）；
   - 预热完成后若单个辅助因子陈旧缺失，按剩余 `>= 4/5` 有效因子权重重归一化并记录 `degraded_factors`，绝不塞入伪造默认分；
   - 若核心标的 `0100.HK` 停更 `> 14` 天或有效因子 `< 4/5`，触发 `BLIND` 闭锁（`buy_flag = 0`、`sell_flag = 0`、`position_cap_pct = 0%`）。
3. **港股新股结构门控与单股风控墙**：
   - 纳入港交所上市（`2026-01-09`，发售价 `165.00 HKD`）后的 6 个月基石/Pre-IPO 解禁（`2026-07-09`）与 12 个月核心团队自愿禁售到期（`2027-01-09`）窗口压制；
   - 单股年化波动率常年处于 `90%~150%`，采用目标波动率（`18%` 组合波动预算）与 Quarter-Kelly 双重上限，单股仓位硬顶 `20%`。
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

HONG_KONG = ZoneInfo("Asia/Hong_Kong")
TARGET_SYMBOL = "0100.HK"
IPO_DATE = date(2026, 1, 9)
IPO_OFFER_PRICE_HKD = 165.0
MAX_STALENESS_DAYS = 14
MIN_ACTIVE_FACTORS = 4
WARMUP_SESSIONS = 25
BUY_THRESHOLD = 0.55
SELL_COMPOSITE_FLOOR = -0.35
SINGLE_STOCK_MAX_WEIGHT = 0.20
TARGET_PORTFOLIO_VOL = 0.18
PRIOR_WEIGHT_PSEUDOCOUNT = 35.0

MINIMAX_HK_SYMBOLS: tuple[str, ...] = (
    "0100.HK",  # MINIMAX-W（稀宇科技）
    "2513.HK",  # Z.AI（智谱华章，同批次港股大模型对标）
    "3033.HK",  # 南方东英恒生科技指数 ETF
    "^HSI",     # 恒生指数
    "3086.HK",  # 华夏纳斯达克 100 ETF（港股时段纳指映射）
)
OPTIONAL_US_SYMBOLS: tuple[str, ...] = ("QQQ", "^VXN", "^TNX")

LOCKUP_EVENTS: tuple[dict[str, Any], ...] = (
    {
        "date": "2026-07-09",
        "label": "上市满 6 个月基石 / Pre-IPO 首轮解禁",
        "window_pre_days": 22,
        "window_post_days": 3,
    },
    {
        "date": "2027-01-09",
        "label": "上市满 12 个月周年 / 创始团队自愿禁售期满窗口",
        "window_pre_days": 22,
        "window_post_days": 3,
    },
)

FACTOR_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "hstech_washout",
        "label": "恒生科技 10D 超跌洗盘度",
        "weight": 0.25,
        "source": "3033.HK",
        "desc": "-log(C_t / C_{t-10}) 的 60 日因果 Z 分数；板块深跌洗盘后弹性显著高于追高。",
    },
    {
        "key": "peer_leadership",
        "label": "双雄相对强弱 (vs 2513.HK 智谱)",
        "weight": 0.20,
        "source": "0100.HK - 2513.HK",
        "desc": "MiniMax 与同周上市大模型股 2513.HK 的 5D 相对收益差 Z 分数；领涨抗跌为正，掉队补跌为负。",
    },
    {
        "key": "nasdaq_washout",
        "label": "隔夜纳指 / AI 恐慌洗盘度",
        "weight": 0.20,
        "source": "QQQ+^VXN (<T) / 3086.HK",
        "desc": "美股隔夜 QQQ 回撤与 VXN 脉冲（若美股库表停更 >14 天则自动无缝切换至港股 3086.HK 纳指 ETF）。",
    },
    {
        "key": "vol_conviction",
        "label": "波动率洗盘活跃度 (15D Vol Z)",
        "weight": 0.15,
        "source": "0100.HK",
        "desc": "15 日已实现日收益波动率 Z 分数；高换手剧烈震荡后的企稳胜率显著优于缩量阴跌。",
    },
    {
        "key": "rsi_extremity",
        "label": "RSI(14) 极值偏离度 (U 型弹性)",
        "weight": 0.20,
        "source": "0100.HK",
        "desc": "|RSI_14 - 50| 的因果 Z 分数（标准 50 中轴，零事后调参）；捕捉极端超卖反抽与强势突破两端弹性。",
    },
)


def ensure_minimax_bars(
    root: Path,
    *,
    force_refresh: bool = False,
    timeout: float = 25.0,
) -> dict[str, Any]:
    """确保 `0100.HK` 及港股对标指数/同业日线已写入 `bars` 表；支持按需增量刷新。"""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    updated: dict[str, str] = {}
    errors: dict[str, str] = {}
    start_floor = date(2024, 12, 1)

    to_fetch: list[tuple[str, Series | None]] = []
    for sym in MINIMAX_HK_SYMBOLS:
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

    with ThreadPoolExecutor(max_workers=min(5, len(to_fetch))) as pool:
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


def _causal_z(arr: np.ndarray, window: int = 60, min_periods: int = 18) -> np.ndarray:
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


def _lockup_state(day: date) -> tuple[bool, int | None, dict[str, Any] | None]:
    active = False
    nearest_days: int | None = None
    nearest_ev: dict[str, Any] | None = None
    for ev in LOCKUP_EVENTS:
        ev_date = date.fromisoformat(ev["date"])
        days_to = (ev_date - day).days
        pre_d = int(ev["window_pre_days"])
        post_d = int(ev["window_post_days"])
        if -post_d <= days_to <= pre_d:
            active = True
        if days_to >= -post_d and (nearest_days is None or days_to < nearest_days):
            nearest_days = days_to
            nearest_ev = {
                "date": ev["date"],
                "label": ev["label"],
                "days_to": days_to,
                "in_window": -post_d <= days_to <= pre_d,
            }
    return active, nearest_days, nearest_ev


def _build_horizon_cone(
    closes: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    horizon: int,
    composite_last: float | None,
    lockup_active_last: bool,
) -> dict[str, Any]:
    """构建无前视偏差块状共形分位锥（1D / 5D / 15D）及其历史样本外真实覆盖率。"""
    n = len(closes)
    log_c = np.log(closes)
    r_h = _log_ret(closes, horizon)
    park_unit = (np.log(np.maximum(highs, lows) / np.maximum(lows, 1e-9)) ** 2) / (4.0 * math.log(2.0))

    scale_h = np.full(n, np.nan, dtype=np.float64)
    start_idx = 20 + horizon
    for i in range(start_idx, n):
        park_20 = math.sqrt(float(np.mean(park_unit[i - 19 : i + 1]))) * math.sqrt(horizon) * 1.20
        rh_win = r_h[i - 19 : i + 1]
        rh_f = rh_win[np.isfinite(rh_win)]
        rms_20 = math.sqrt(float(np.mean(rh_f**2))) if len(rh_f) >= 10 else park_20
        scale_h[i] = max(0.55 * rms_20 + 0.45 * park_20, 0.03 * math.sqrt(horizon))

    r_fwd = np.full(n, np.nan, dtype=np.float64)
    if n > horizon:
        r_fwd[:-horizon] = log_c[horizon:] - log_c[:-horizon]
    z_realized = r_fwd / scale_h

    def _quantiles_at(idx: int) -> tuple[float, float, float, float, float] | None:
        # `z_realized[k]` 依赖 `closes[k + horizon]`，严格要求 `k + horizon <= idx` -> `k <= idx - horizon`
        hi_k = idx - horizon
        if hi_k < start_idx + 12:
            return None
        past = z_realized[start_idx : hi_k + 1]
        past_f = past[np.isfinite(past)]
        if len(past_f) < 12:
            return None
        m_eff = max(len(past_f) / float(horizon), 6.0)
        pad50 = min(0.13, 0.90 / m_eff)
        pad80 = min(0.08, 0.70 / m_eff)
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
    for i in range(start_idx + 15 + horizon, n - horizon):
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
    cur_scale = float(scale_h[last_idx]) if math.isfinite(scale_h[last_idx]) else 0.08 * math.sqrt(horizon)
    q_live = _quantiles_at(last_idx) or (-1.2816, -0.6745, 0.0, 0.6745, 1.2816)

    comp_clamped = max(-1.5, min(1.5, float(composite_last))) if (composite_last is not None and math.isfinite(composite_last)) else 0.0
    regime_shift = 0.10 * comp_clamped * cur_scale - (0.06 * cur_scale if lockup_active_last else 0.0)

    labels = ("p10", "p25", "p50", "p75", "p90")
    bands_hkd: dict[str, float] = {}
    bands_pct: dict[str, float] = {}
    for lab, qv in zip(labels, q_live):
        log_move = qv * cur_scale + regime_shift
        px = spot * math.exp(log_move)
        bands_hkd[lab] = round(px, 2)
        bands_pct[lab] = round((px / spot - 1.0) * 100.0, 2)

    return {
        "horizon_days": horizon,
        "scale_pct": round(cur_scale * 100.0, 2),
        "regime_shift_pct": round(regime_shift * 100.0, 2),
        "hkd": bands_hkd,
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


def compute_minimax_forecast(
    root: Path,
    *,
    auto_fetch: bool = True,
    force_refresh: bool = False,
    reference_date: date | None = None,
) -> dict[str, Any]:
    """生成 MiniMax（`0100.HK`）完整量化预测、共形价格锥、单股风控墙与样本外回测报告。"""
    refresh_meta = {"fetched": False, "updated": {}, "errors": {}}
    if auto_fetch or force_refresh:
        refresh_meta = ensure_minimax_bars(root, force_refresh=force_refresh)

    mm_series = get_series(root, TARGET_SYMBOL)
    bars = _closed_bars(mm_series)
    if len(bars) < WARMUP_SESSIONS + 6:
        raise RuntimeError(f"{TARGET_SYMBOL} 已收盘日线不足（当前 {len(bars)} 根，至少需要 {WARMUP_SESSIONS + 6} 根）")

    dates = [b.date for b in bars]
    n = len(bars)
    opens = np.array([float(b.open if b.open is not None else b.close) for b in bars], dtype=np.float64)
    highs = np.array([float(b.high if b.high is not None else b.close) for b in bars], dtype=np.float64)
    lows = np.array([float(b.low if b.low is not None else b.close) for b in bars], dtype=np.float64)
    closes = np.array([float(b.close) for b in bars], dtype=np.float64)
    volumes = np.array([float(b.volume if b.volume is not None else 0.0) for b in bars], dtype=np.float64)

    intraday = _intraday_preview(mm_series, dates[-1])

    # 对齐港股同市场与美股隔夜品种（全部强制 14 天陈旧上限）
    zp_c, zp_gap = _align_closed_series(dates, get_series(root, "2513.HK"), strict_prev=False)
    hst_c, hst_gap = _align_closed_series(dates, get_series(root, "3033.HK"), strict_prev=False)
    hsi_c, hsi_gap = _align_closed_series(dates, get_series(root, "^HSI"), strict_prev=False)
    hk_ndq_c, hk_ndq_gap = _align_closed_series(dates, get_series(root, "3086.HK"), strict_prev=False)

    qqq_c, qqq_gap = _align_closed_series(dates, get_series(root, "QQQ"), strict_prev=True)
    vxn_c, vxn_gap = _align_closed_series(dates, get_series(root, "^VXN"), strict_prev=True)
    tnx_c, tnx_gap = _align_closed_series(dates, get_series(root, "^TNX"), strict_prev=True)

    log_c = np.log(closes)
    ret1 = np.zeros(n, dtype=np.float64)
    ret1[1:] = np.diff(log_c)

    r5_mm = _log_ret(closes, 5)
    r10_mm = _log_ret(closes, 10)
    r20_mm = _log_ret(closes, 20)
    r5_zp = _log_ret(zp_c, 5)
    r10_hst = _log_ret(hst_c, 10)
    r5_hsi = _log_ret(hsi_c, 5)
    r5_hk_ndq = _log_ret(hk_ndq_c, 5)
    r5_qqq = _log_ret(qqq_c, 5)
    vxn_d5 = _diff_k(vxn_c, 5)
    tnx_d5 = _diff_k(tnx_c, 5)

    # 波动率与 RSI(14)（严格因果滚动窗口）
    vol15 = np.full(n, np.nan, dtype=np.float64)
    rsi14 = np.full(n, np.nan, dtype=np.float64)
    park_unit = (np.log(np.maximum(highs, lows) / np.maximum(lows, 1e-9)) ** 2) / (4.0 * math.log(2.0))
    ewma_var = np.zeros(n, dtype=np.float64)
    ewma_var[0] = max(float(park_unit[0]), 0.05**2)
    for i in range(1, n):
        ewma_var[i] = 0.90 * ewma_var[i - 1] + 0.10 * (0.5 * float(ret1[i] ** 2) + 0.5 * float(park_unit[i]))
    sigma_1d = np.sqrt(ewma_var)

    for i in range(14, n):
        vol15[i] = float(np.std(ret1[max(1, i - 14) : i + 1]))
        diffs = np.diff(log_c[i - 14 : i + 1])
        up = float(np.mean(np.maximum(diffs, 0.0)))
        dn = float(np.mean(np.maximum(-diffs, 0.0)))
        rsi14[i] = 100.0 * up / max(up + dn, 1e-9)

    vol_z20 = _causal_z(np.log1p(np.maximum(volumes, 0.0)), window=20, min_periods=15)

    # 5 个因果子因子
    f1_hstech = _causal_z(-r10_hst)
    f2_peer = _causal_z(r5_mm - r5_zp)

    z_qqq_wash = _causal_z(-r5_qqq)
    z_vxn_jump = _causal_z(vxn_d5)
    z_hk_ndq_wash = _causal_z(-r5_hk_ndq)
    f3_nasdaq = np.full(n, np.nan, dtype=np.float64)
    nasdaq_source_last = "none"
    for i in range(n):
        if math.isfinite(z_qqq_wash[i]) and math.isfinite(z_vxn_jump[i]):
            f3_nasdaq[i] = 0.5 * z_qqq_wash[i] + 0.5 * z_vxn_jump[i]
            if i == n - 1:
                nasdaq_source_last = "QQQ + ^VXN (隔夜美股)"
        elif math.isfinite(z_qqq_wash[i]):
            f3_nasdaq[i] = z_qqq_wash[i]
            if i == n - 1:
                nasdaq_source_last = "QQQ (隔夜美股)"
        elif math.isfinite(z_hk_ndq_wash[i]):
            f3_nasdaq[i] = z_hk_ndq_wash[i]
            if i == n - 1:
                nasdaq_source_last = "3086.HK (港股纳指 ETF 备份)"

    f4_vol = _causal_z(vol15)
    f5_rsi_ext = _causal_z(np.abs(rsi14 - 50.0))
    tnx_z = _causal_z(tnx_d5)

    # 5D 波动尺度（用于过热拉伸比判定）
    scale5_arr = np.full(n, np.nan, dtype=np.float64)
    for i in range(25, n):
        park20 = math.sqrt(float(np.mean(park_unit[i - 19 : i + 1]))) * math.sqrt(5.0) * 1.20
        r5w = r5_mm[i - 19 : i + 1]
        r5f = r5w[np.isfinite(r5w)]
        rms5 = math.sqrt(float(np.mean(r5f**2))) if len(r5f) >= 10 else park20
        scale5_arr[i] = max(0.55 * rms5 + 0.45 * park20, 0.08)
    overheat_stretch = r10_mm / np.maximum(scale5_arr, 0.08)

    # 预先计算完结 5D 远期收益（后续在任意时点 i 严格只允许访问 k <= i - 5，确保 C_{k+5} <= C_i 已收盘！）
    ret5_fwd = np.full(n, np.nan, dtype=np.float64)
    outcome5 = np.full(n, -1, dtype=np.int32)
    peak5_hit3pct = np.zeros(n, dtype=np.int32)
    for i in range(n - 5):
        ret5_fwd[i] = math.log(closes[i + 5] / closes[i])
        outcome5[i] = 1 if closes[i + 5] > closes[i] else 0
        if float(np.max(highs[i + 1 : i + 6])) >= closes[i] * 1.03:
            peak5_hit3pct[i] = 1

    f_mat = np.column_stack([f1_hstech, f2_peer, f3_nasdaq, f4_vol, f5_rsi_ext])
    prior_weights = np.array([spec["weight"] for spec in FACTOR_SPECS], dtype=np.float64)
    factor_keys = [spec["key"] for spec in FACTOR_SPECS]

    lockup_flags = np.zeros(n, dtype=bool)
    overheat_flags = np.zeros(n, dtype=bool)
    macro_veto_flags = np.zeros(n, dtype=bool)
    for i, d in enumerate(dates):
        lk_active, _, _ = _lockup_state(d)
        lockup_flags[i] = lk_active
        overheat_flags[i] = (math.isfinite(overheat_stretch[i]) and overheat_stretch[i] > 1.60) or (
            math.isfinite(rsi14[i]) and rsi14[i] > 78.0
        )
        macro_veto_flags[i] = (math.isfinite(tnx_z[i]) and tnx_z[i] > 1.50) or (
            math.isfinite(r5_hsi[i]) and r5_hsi[i] < -0.065 and math.isfinite(rsi14[i]) and rsi14[i] > 45.0
        )

    # 严格零前视扩张窗口贝叶斯收缩权重 + 因果概率校准（仅访问 k <= i - 5 已彻底完结样本）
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
        hst_ok = math.isfinite(hst_c[i])
        if not hst_ok or not (cnt == len(prior_weights) or (warmed_up and cnt >= MIN_ACTIVE_FACTORS)):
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
            if len(valid_k) >= 15:
                xj = np.array([float(f_mat[k, j]) for k in valid_k], dtype=np.float64)
                yj = np.array([max(-0.35, min(0.35, float(ret5_fwd[k]))) for k in valid_k], dtype=np.float64)
                sx = float(np.std(xj))
                sy = float(np.std(yj))
                ic = (
                    float(np.mean((xj - float(np.mean(xj))) * (yj - float(np.mean(yj)))) / (sx * sy))
                    if (sx > 1e-9 and sy > 1e-9)
                    else 0.0
                )
                ic_clamped = max(-0.35, min(0.45, ic))
                w_raw[j] = (PRIOR_WEIGHT_PSEUDOCOUNT * float(prior_weights[j]) + len(valid_k) * ic_clamped) / (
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
            if len(cal_k) >= 15:
                ck = np.array([float(composite[k]) for k in cal_k], dtype=np.float64)
                yk = np.array([float(outcome5[k]) for k in cal_k], dtype=np.float64)
                p_base = (12.0 * 0.50 + float(np.sum(yk))) / (12.0 + len(yk))
                b0 = math.log(p_base / (1.0 - p_base))
                var_c = float(np.var(ck))
                cov_cy = float(np.mean((ck - float(np.mean(ck))) * (yk - float(np.mean(yk)))))
                b1_emp = max(-1.5, min(2.0, (cov_cy / max(var_c, 0.05)) / max(p_base * (1.0 - p_base), 0.15)))
                b1 = (25.0 * 0.65 + len(yk) * b1_emp) / (25.0 + len(yk))
            else:
                b0 = 0.0
                b1 = 0.65
            raw_p = 1.0 / (1.0 + math.exp(-(b0 + b1 * float(composite[i]))))
            if lockup_flags[i]:
                raw_p *= 0.84
            if overheat_flags[i]:
                raw_p *= 0.88
            if cnt < len(prior_weights):
                raw_p = 0.5 + (raw_p - 0.5) * 0.88
            prob_series[i] = max(0.08, min(0.92, raw_p))

    # 目标标的新鲜度检查（V6.2 Blind Governance）
    ref_day = reference_date
    if ref_day is None:
        today_hk = datetime.now(HONG_KONG).date()
        ref_day = max(dates[-1], min(today_hk, dates[-1] + timedelta(days=MAX_STALENESS_DAYS)))
    target_staleness_days = (ref_day - dates[-1]).days

    buy_flags = np.zeros(n, dtype=np.int32)
    sell_flags = np.zeros(n, dtype=np.int32)

    for i in range(n):
        lk_active = bool(lockup_flags[i])
        ov = bool(overheat_flags[i])
        mv = bool(macro_veto_flags[i])
        c_val = composite[i]
        if i >= WARMUP_SESSIONS and math.isfinite(c_val) and math.isfinite(hst_c[i]):
            if c_val >= BUY_THRESHOLD and not lk_active and not ov and not mv:
                buy_flags[i] = 1
            elif (
                (lk_active and math.isfinite(r10_mm[i]) and r10_mm[i] > 0.12)
                or (
                    math.isfinite(overheat_stretch[i])
                    and overheat_stretch[i] > 1.50
                    and math.isfinite(rsi14[i])
                    and rsi14[i] > 72.0
                )
                or (c_val <= SELL_COMPOSITE_FLOOR and math.isfinite(r10_hst[i]) and r10_hst[i] > 0.02)
            ):
                sell_flags[i] = 1

    # 最新交易日盲区检查（Fail-Closed）
    last_i = n - 1
    blind_reasons: list[str] = []
    if target_staleness_days > MAX_STALENESS_DAYS:
        blind_reasons.append(f"0100.HK 日线停更 {target_staleness_days} 天 (> {MAX_STALENESS_DAYS} 天上限)")
    if active_counts[last_i] < MIN_ACTIVE_FACTORS:
        blind_reasons.append(f"有效子因子不足 ({int(active_counts[last_i])}/5 < {MIN_ACTIVE_FACTORS})")
    if hst_gap is None or hst_gap > MAX_STALENESS_DAYS or not math.isfinite(hst_c[last_i]):
        blind_reasons.append("核心港股基准 3033.HK 缺失或超期")

    blind_live = len(blind_reasons) > 0
    if blind_live:
        buy_flags[last_i] = 0
        sell_flags[last_i] = 0
        prob_series[last_i] = np.nan

    degraded_factors = [
        factor_keys[j] for j in range(len(factor_keys)) if not math.isfinite(f_mat[last_i, j])
    ]

    # 5D 样本外（严格零前视因果滚动，i >= WARMUP_SESSIONS 且 i < n - 5）回测统计
    eval_slice = [i for i in range(WARMUP_SESSIONS, n - 5)]
    base_up_rate = float(np.mean([outcome5[i] for i in eval_slice])) if eval_slice else 0.5
    base_med_ret = float((math.exp(float(np.median([ret5_fwd[i] for i in eval_slice]))) - 1.0) * 100.0) if eval_slice else 0.0

    buy_eval_idx = [i for i in eval_slice if buy_flags[i] == 1]
    buy_clusters = _non_overlapping_clusters(buy_eval_idx, 5)
    sell_eval_idx = [i for i in eval_slice if sell_flags[i] == 1]
    sell_clusters = _non_overlapping_clusters(sell_eval_idx, 5)

    buy_precision = float(np.mean([outcome5[i] for i in buy_eval_idx])) if buy_eval_idx else None
    buy_cluster_prec = float(np.mean([outcome5[i] for i in buy_clusters])) if buy_clusters else None
    buy_peak3_rate = float(np.mean([peak5_hit3pct[i] for i in buy_eval_idx])) if buy_eval_idx else None
    buy_rets_pct = [(math.exp(ret5_fwd[i]) - 1.0) * 100.0 for i in buy_eval_idx]
    buy_med_ret = float(np.median(buy_rets_pct)) if buy_rets_pct else None
    buy_mean_ret = float(np.mean(buy_rets_pct)) if buy_rets_pct else None

    sell_down_prec = float(np.mean([1 - outcome5[i] for i in sell_eval_idx])) if sell_eval_idx else None
    sell_cluster_prec = float(np.mean([1 - outcome5[i] for i in sell_clusters])) if sell_clusters else None
    sell_rets_pct = [(math.exp(ret5_fwd[i]) - 1.0) * 100.0 for i in sell_eval_idx]
    sell_med_ret = float(np.median(sell_rets_pct)) if sell_rets_pct else None

    comp_last = float(composite[last_i]) if math.isfinite(composite[last_i]) else None
    prob_up_5d = round(float(prob_series[last_i]), 4) if (not blind_live and math.isfinite(prob_series[last_i])) else None

    # 共形多周期价格锥（1D / 5D / 15D）
    cones = {
        "d1": _build_horizon_cone(closes, highs, lows, 1, comp_last, bool(lockup_flags[last_i])),
        "d5": _build_horizon_cone(closes, highs, lows, 5, comp_last, bool(lockup_flags[last_i])),
        "d15": _build_horizon_cone(closes, highs, lows, 15, comp_last, bool(lockup_flags[last_i])),
    }

    # 单股确定性风控墙（Quarter-Kelly + 目标波动率预算 + 解禁/盲区降档）
    ann_vol = float(sigma_1d[last_i] * math.sqrt(252.0))
    vol_target_cap = min(SINGLE_STOCK_MAX_WEIGHT, TARGET_PORTFOLIO_VOL / max(ann_vol, 0.25))
    wins = [r for r in buy_rets_pct if r > 0]
    losses = [abs(r) for r in buy_rets_pct if r <= 0]
    win_loss_b = (float(np.mean(wins)) / max(float(np.mean(losses)), 1.0)) if (wins and losses) else 1.25
    p_kelly = prob_up_5d if prob_up_5d is not None else 0.0
    full_kelly = max(0.0, p_kelly - (1.0 - p_kelly) / max(win_loss_b, 0.2))
    quarter_kelly = 0.25 * full_kelly

    _, _, next_lockup = _lockup_state(dates[last_i])
    if blind_live:
        verdict_code = "BLIND_HOLD_OFF"
        verdict_label = "数据盲区闭锁 · 暂停开仓"
        rec_weight = 0.0
    elif int(buy_flags[last_i]) == 1:
        verdict_code = "TACTICAL_BUY"
        verdict_label = "战术低吸 / 相对强势共振（严格限仓）"
        rec_weight = min(vol_target_cap, max(0.04, quarter_kelly))
    elif int(sell_flags[last_i]) == 1:
        verdict_code = "OVERHEAT_OR_LOCKUP_TRIM"
        verdict_label = "短线过热 / 解禁窗口压制 · 逢高减仓 / 勿追高"
        rec_weight = 0.0
    else:
        verdict_code = "NEUTRAL_WAIT"
        verdict_label = "中性观望 · 等待板块洗盘或极值赔率"
        rec_weight = min(vol_target_cap * 0.35, quarter_kelly * 0.5) if (p_kelly > 0.52 and not lockup_flags[last_i]) else 0.0

    if degraded_factors and rec_weight > 0:
        rec_weight = min(rec_weight, 0.08)

    spot = float(closes[last_i])
    ath = float(np.max(highs))
    atl = float(np.min(lows))
    high_20d = float(np.max(highs[max(0, n - 20) :]))
    low_20d = float(np.min(lows[max(0, n - 20) :]))

    # 最近历史信号明细（供前端表格与复盘展示）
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
                if math.isfinite(f1_hstech[i]) and f1_hstech[i] >= 0.5:
                    reasons.append("恒科超跌洗盘")
                if math.isfinite(f2_peer[i]) and f2_peer[i] >= 0.4:
                    reasons.append("强于智谱 2513.HK")
                if math.isfinite(f3_nasdaq[i]) and f3_nasdaq[i] >= 0.4:
                    reasons.append("隔夜纳指恐慌出清")
                if math.isfinite(rsi14[i]) and rsi14[i] <= 34:
                    reasons.append(f"RSI 超卖({rsi14[i]:.0f})")
                elif math.isfinite(rsi14[i]) and rsi14[i] >= 62:
                    reasons.append(f"放量突破(RSI {rsi14[i]:.0f})")
            else:
                if lockup_flags[i]:
                    reasons.append("解禁窗口压制")
                if overheat_flags[i]:
                    reasons.append(f"短线过热(RSI {rsi14[i]:.0f})" if math.isfinite(rsi14[i]) else "10D 涨幅过热")
                if math.isfinite(composite[i]) and composite[i] <= SELL_COMPOSITE_FLOOR:
                    reasons.append("板块高位+相对同业掉队")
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
        src = nasdaq_source_last if spec["key"] == "nasdaq_washout" else spec["source"]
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

    return {
        "ok": True,
        "symbol": TARGET_SYMBOL,
        "hkex_code": "00100",
        "name": "MINIMAX-W · MiniMax Group Inc.（稀宇科技）",
        "currency": "HKD",
        "timezone": "Asia/Hong_Kong",
        "ipo_date": IPO_DATE.isoformat(),
        "ipo_offer_price": IPO_OFFER_PRICE_HKD,
        "fetched_at": mm_series.fetched_at if mm_series else None,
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
            "chg_5d_pct": round((math.exp(float(r5_mm[last_i])) - 1.0) * 100.0, 2) if math.isfinite(r5_mm[last_i]) else None,
            "chg_10d_pct": round((math.exp(float(r10_mm[last_i])) - 1.0) * 100.0, 2) if math.isfinite(r10_mm[last_i]) else None,
            "chg_20d_pct": round((math.exp(float(r20_mm[last_i])) - 1.0) * 100.0, 2) if math.isfinite(r20_mm[last_i]) else None,
            "vs_ipo_offer_pct": round((spot / IPO_OFFER_PRICE_HKD - 1.0) * 100.0, 2),
            "ath_hkd": round(ath, 2),
            "atl_hkd": round(atl, 2),
            "dd_from_ath_pct": round((spot / ath - 1.0) * 100.0, 2),
            "high_20d": round(high_20d, 2),
            "low_20d": round(low_20d, 2),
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
        "governance": {
            "max_staleness_days": MAX_STALENESS_DAYS,
            "min_active_factors": MIN_ACTIVE_FACTORS,
            "active_factor_count": int(active_counts[last_i]),
            "total_factor_count": len(FACTOR_SPECS),
            "degraded_factors": degraded_factors,
            "blind": blind_live,
            "blind_reasons": blind_reasons,
            "feed_gaps_days": {
                "0100.HK": target_staleness_days,
                "2513.HK": zp_gap,
                "3033.HK": hst_gap,
                "^HSI": hsi_gap,
                "3086.HK": hk_ndq_gap,
                "QQQ": qqq_gap,
                "^VXN": vxn_gap,
                "^TNX": tnx_gap,
            },
        },
        "gates": {
            "lockup_veto": bool(lockup_flags[last_i]),
            "overheat_veto": bool(overheat_flags[last_i]),
            "macro_veto": bool(macro_veto_flags[last_i]),
            "overheat_stretch_ratio": round(float(overheat_stretch[last_i]), 2) if math.isfinite(overheat_stretch[last_i]) else None,
            "next_lockup": next_lockup,
        },
        "risk_wall": {
            "target_portfolio_vol_pct": round(TARGET_PORTFOLIO_VOL * 100.0, 1),
            "single_stock_hard_cap_pct": round(SINGLE_STOCK_MAX_WEIGHT * 100.0, 1),
            "vol_budget_cap_pct": round(vol_target_cap * 100.0, 1),
            "quarter_kelly_pct": round(quarter_kelly * 100.0, 1),
            "recommended_max_position_pct": round(rec_weight * 100.0, 1),
            "stop_loss_5d_p25_hkd": cones["d5"]["hkd"]["p25"],
            "extreme_tail_5d_p10_hkd": cones["d5"]["hkd"]["p10"],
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
            "buy_peak_plus3pct_hit_rate": round(buy_peak3_rate * 100.0, 1) if buy_peak3_rate is not None else None,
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
            "lockup_veto": [1 if x else 0 for x in lockup_flags],
            "peer_zai_norm": _r_list(zp_c / (zp_c[0] if math.isfinite(zp_c[0]) and zp_c[0] > 0 else 1.0) * closes[0], 2),
            "hstech_norm": _r_list(hst_c / (hst_c[0] if math.isfinite(hst_c[0]) and hst_c[0] > 0 else 1.0) * closes[0], 2),
        },
    }
