"""跨资产与本土护盘资金流合成信号：预测 A 股上证综指（`000001.SS`）自开盘起 5 日表现。

严格开盘前 `T-1` 无未来函数口径（所有输入均在 A 股交易日 T 的 09:30 开盘前已正式收盘）：

    1. 美股跨资产盘前信号（`composite` ≥ 90% 分位，或 `CPI` 0-3d / `NFP` 3-7d 窗口且 ≥ 中位）：
       还原至真实已收盘美股日 `D_us < T`（北京时间凌晨 04:00/05:00 收盘）。
    2. 国家队多宽基 ETF 护盘脉冲（`huijin_etf_buy`）：截至前一 A 股收盘日 `T-1`，四大核心宽基 ETF
       （`510050.SS` 上证50、`510300.SS` 华泰柏瑞沪深300、`159919.SZ` 嘉实沪深300、`510500.SS` 南方中证500）
       至少 3 只齐备且「单只成交额 ÷ 上证归一化成交额」的 20 日滚动对数 Z 分数均值 `mean(Z20) ≥ +1.5`。
    3. 本土防追高否决（`ssec_gap_veto`）：T 日 09:30 高开超过 `+1.0%` 时否决买入。
    4. 做空共振确认（`SELL`）：美股复合分数 ≤ 10% 分位，默认需美股反向 ETF 做空放量共振（`Short Z20 ≥ +1.0`）
       确认（可选叠加人民币 20 日贬值通道 `CNY=X 20d > 0`），且当日未触发买点（国家队护盘日自动禁空）。

    成交与结算：入场与比较基准统一为 `T` 日 09:30 开盘价（`Open[T]`），观察窗口 `T .. T+4` 共 5 个交易日收盘。
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from forecast_log.bars import Bar, Series, has_series, load_series

HORIZON = 5
HOLDOUT = "2015-01-01"
TARGET = "000001.SS"
TARGET_NAME = "Shanghai composite"

NATIONAL_TEAM_ETFS: tuple[tuple[str, str], ...] = (
    ("510300.SS", "沪深300ETF(沪)"),
    ("510050.SS", "上证50ETF"),
    ("510500.SS", "中证500ETF"),
    ("159919.SZ", "沪深300ETF(深)"),
)
HUIJIN_MIN_ACTIVE_ETFS = 3
HUIJIN_SHARE_Z20_THRESHOLD = 1.5
SSEC_VOL_CONFIRM_Z20 = 1.0
SSEC_VOL_SURGE_Z20 = 1.5
SSEC_OVERSOLD_EXEMPT_S5 = -1.25
SSEC_DEEP_OVERSOLD_S5 = -1.75
SSEC_GAP_VETO_RET = 0.010

# fetch / refresh 用：A 股结算指数 + 国家队四大宽基护盘 ETF + 夜盘中国资产与人民币汇率。
CHINA_SYMBOLS = (
    TARGET,
    "510300.SS",
    "510050.SS",
    "510500.SS",
    "159919.SZ",
    "510880.SS",
    "159915.SZ",
    "399001.SZ",
    "ASHR",
    "FXI",
    "CNY=X",
    "CN_RZRQ.EM",
)


@dataclass(frozen=True)
class Entry:
    """一次 A 股 09:30 开盘入场记录（严格依据盘前已收盘的美股跨资产或 T-1 宽基护盘信号）。"""

    date: str                 # A 股入场交易日 T
    us_date: str              # 当日盘前最新已收盘的美股交易日 D_us（D_us < date）
    entry: float              # 入场价 = T 日 09:30 开盘价
    base_close: float | None  # 判定基准价 = T 日 09:30 开盘价
    close3: float | None      # 入场起第 3 个 A 股交易日收盘（T+2）
    close5: float | None      # 入场起第 5 个 A 股交易日收盘（T+4）
    hit3: int | None          # T+2 收盘是否高于入场开盘价
    outcome: int | None       # T+4 收盘是否高于入场开盘价
    target: str | None        # 第 5 个交易日日期（T+4）
    peak: float | None        # 5 日窗口（T..T+4）内最高收盘价
    peak_at: str | None


def _sessions(
    series: Series,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int | None]]:
    dates = [bar.date.isoformat() for bar in series.bars]
    closes = np.array([bar.close for bar in series.bars], dtype=float)
    opens = np.array([np.nan if bar.open is None else bar.open for bar in series.bars], dtype=float)
    highs = np.array([np.nan if bar.high is None else bar.high for bar in series.bars], dtype=float)
    lows = np.array([np.nan if bar.low is None else bar.low for bar in series.bars], dtype=float)
    volumes = [bar.volume for bar in series.bars]
    return dates, opens, highs, lows, closes, volumes


def _norm_ssec_volume(vol: float | int | None) -> float | None:
    """归一化 Yahoo 上证综指成交量量级（Yahoo 当日实时行偶发放大 10,000 倍为手/十股，历史行统一为十万股）。"""
    if vol is None:
        return None
    v = float(vol)
    if not np.isfinite(v) or v <= 0:
        return None
    return v / 10000.0 if v > 50_000_000.0 else v


def national_team_etf_history(root: Path) -> dict[str, dict[str, Any]]:
    """按日计算国家队四大宽基 ETF（510300/510050/510500/159919）相对大盘成交占比的 20 日滚动对数 Z 分数。

    仅使用已正式收盘（`is_closed=True`）且 `volume > 0` 的日线：
    - 单只宽基先各自做 20 日滚动 `log((close_etf * vol_etf) / (close_ssec * norm_vol_ssec))` Z 分数，消除新基金上市扩容跳变；
    - 汇总当日有效宽基只数 `active_count`、篮子均值 `mean_z20`、最大 `max_z20` 与四大宽基合计成交额 `total_rmb_yi`（亿元）。
    """
    from forecast_log.db import get_series

    ssec_series = get_series(root, TARGET)
    if ssec_series is None or not ssec_series.bars:
        return {}

    ssec_denom: dict[str, float] = {}
    for b in ssec_series.bars:
        if not b.is_closed or b.close <= 0:
            continue
        nv = _norm_ssec_volume(b.volume)
        if nv is not None and nv > 0:
            ssec_denom[b.date.isoformat()] = float(b.close) * nv

    if not ssec_denom:
        return {}

    per_etf_z: dict[str, dict[str, float]] = {}
    per_etf_yi: dict[str, dict[str, float]] = {}
    for sym, _label in NATIONAL_TEAM_ETFS:
        ser = get_series(root, sym)
        if ser is None or not ser.bars:
            continue
        pts: list[tuple[str, float]] = []
        yi_map: dict[str, float] = {}
        for b in ser.bars:
            if not b.is_closed or b.close <= 0 or b.volume is None or b.volume <= 0:
                continue
            d_iso = b.date.isoformat()
            dv = float(b.close) * float(b.volume)
            yi_map[d_iso] = dv / 1e8
            den = ssec_denom.get(d_iso)
            if den and den > 0:
                pts.append((d_iso, float(np.log(dv / den))))
        per_etf_yi[sym] = yi_map
        if len(pts) < 20:
            continue
        vals = np.array([p[1] for p in pts], dtype=float)
        z_map: dict[str, float] = {}
        for idx in range(19, len(pts)):
            win = vals[idx - 19 : idx + 1]
            std = float(np.std(win))
            if std > 0:
                z_map[pts[idx][0]] = (float(win[-1]) - float(np.mean(win))) / std
        per_etf_z[sym] = z_map

    out: dict[str, dict[str, Any]] = {}
    for d_iso in sorted(ssec_denom):
        z_items: list[tuple[str, float]] = []
        total_yi = 0.0
        yi_breakdown: dict[str, float] = {}
        z_breakdown: dict[str, float] = {}
        for sym, _label in NATIONAL_TEAM_ETFS:
            if sym in per_etf_yi and d_iso in per_etf_yi[sym]:
                yi_val = per_etf_yi[sym][d_iso]
                total_yi += yi_val
                yi_breakdown[sym] = round(yi_val, 2)
            if sym in per_etf_z and d_iso in per_etf_z[sym]:
                zv = per_etf_z[sym][d_iso]
                z_items.append((sym, zv))
                z_breakdown[sym] = round(zv, 2)
        if not z_items and total_yi <= 0:
            continue
        mean_z = float(np.mean([v for _, v in z_items])) if z_items else None
        max_z = float(np.max([v for _, v in z_items])) if z_items else None
        top_sym = max(z_items, key=lambda kv: kv[1])[0] if z_items else None
        active_cnt = len(z_items)
        triggered = bool(
            active_cnt >= HUIJIN_MIN_ACTIVE_ETFS
            and mean_z is not None
            and mean_z >= HUIJIN_SHARE_Z20_THRESHOLD
        )
        out[d_iso] = {
            "date": d_iso,
            "active_count": active_cnt,
            "mean_z20": round(mean_z, 4) if mean_z is not None else None,
            "max_z20": round(max_z, 4) if max_z is not None else None,
            "top_symbol": top_sym,
            "total_rmb_yi": round(total_yi, 2),
            "etf_yi": yi_breakdown,
            "etf_z20": z_breakdown,
            "triggered": triggered,
        }
    return out


def _cny_deprec_flags(root: Path, dates: list[str], *, max_staleness_days: int = 14) -> list[int]:
    """严格盘前口径（`bar.date < A_day`）：判断美元兑人民币 `CNY=X` 20 日变化是否 > 0（人民币贬值通道）。
    若 `CNY=X` 最新已收盘日期滞后超过 `max_staleness_days` 自然日，视为过期置 0（不沿用过期旧汇率确认做空）。
    """
    from forecast_log.db import get_series

    ser = get_series(root, "CNY=X")
    if ser is None or not ser.bars:
        return [0] * len(dates)
    closed = [b for b in ser.bars if b.is_closed and b.close > 0]
    if len(closed) < 21:
        return [0] * len(dates)
    c_dates = [b.date.isoformat() for b in closed]
    c_ords = [b.date.toordinal() for b in closed]
    c_vals = [float(b.close) for b in closed]
    out: list[int] = []
    for day in dates:
        idx = bisect_left(c_dates, day) - 1
        if (
            idx >= 20
            and c_vals[idx - 20] > 0
            and (date.fromisoformat(day).toordinal() - c_ords[idx]) <= max_staleness_days
        ):
            out.append(int(c_vals[idx] > c_vals[idx - 20]))
        else:
            out.append(0)
    return out


def ssec_volume_z20_history(root: Path) -> dict[str, float]:
    """按日计算上证综指（`000001.SS`）归一化成交量的 20 日滚动对数 Z 分数（仅使用已正式收盘日线）。"""
    from forecast_log.db import get_series

    ser = get_series(root, TARGET)
    if ser is None or not ser.bars:
        return {}
    closed = [b for b in ser.bars if b.is_closed]
    if len(closed) < 20:
        return {}
    b_dates = [b.date.isoformat() for b in closed]
    logs = np.array(
        [
            float(np.log(nv)) if (nv := _norm_ssec_volume(b.volume)) is not None and nv > 0 else np.nan
            for b in closed
        ],
        dtype=float,
    )
    out: dict[str, float] = {}
    for idx in range(19, len(closed)):
        win = logs[idx - 19 : idx + 1]
        if np.all(np.isfinite(win)):
            std = float(np.std(win))
            if std > 0:
                out[b_dates[idx]] = round((float(win[-1]) - float(np.mean(win))) / std, 4)
    return out


def ssec_stretch_s5_history(root: Path) -> dict[str, float]:
    """按日计算上证综指（`000001.SS`）5 日无量纲势能伸展度 S5 = ln(C_t / C_{t-5}) / (sqrt(5) * sigma_20)（仅使用已正式收盘日线）。"""
    from forecast_log.db import get_series

    ser = get_series(root, TARGET)
    if ser is None or not ser.bars:
        return {}
    closed = [b for b in ser.bars if b.is_closed and b.close > 0]
    if len(closed) < 21:
        return {}
    b_dates = [b.date.isoformat() for b in closed]
    log_c = np.log([float(b.close) for b in closed])
    sqrt5 = float(np.sqrt(5.0))
    out: dict[str, float] = {}
    for idx in range(20, len(closed)):
        rets20 = np.diff(log_c[idx - 20 : idx + 1])
        sig = float(np.std(rets20))
        if sig > 0 and np.isfinite(sig):
            s5_val = (float(log_c[idx]) - float(log_c[idx - 5])) / (sqrt5 * sig)
            out[b_dates[idx]] = round(s5_val, 4)
    return out


def _next_weekday(d: date) -> date:
    nxt = d + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt


def _compute_tail_preopen_slot(root: Path, ndx_series: Series, virt_day: date) -> dict | None:
    """毫秒级补算单个未开盘美股交易日的盘前信号（跳过 12.9 万条历史新闻扫描）。"""
    from forecast_log import cross as cross_mod, events

    virt_bar = Bar(date=virt_day, close=ndx_series.bars[-1].close, is_closed=False)
    ext_series = Series(
        symbol=ndx_series.symbol,
        timezone=ndx_series.timezone,
        fetched_at=ndx_series.fetched_at,
        bars=(*ndx_series.bars, virt_bar),
    )
    scores = cross_mod.composite(root, ext_series)
    last_score = float(scores[-1])
    if np.isnan(last_score):
        return None
    valid_hist = scores[~np.isnan(scores)]
    if valid_hist.size < cross_mod.MIN_HISTORY:
        return None

    threshold = float(np.quantile(valid_hist, cross_mod.QUANTILE))
    sell_threshold = float(np.quantile(valid_hist, cross_mod.SELL_QUANTILE))
    middle = float(np.quantile(valid_hist, 0.50))

    cal = events.load(root)
    if cal:
        above_mid = last_score >= middle
        lo_w, hi_w = cross_mod.NFP_WINDOW
        cal_cpi = int(above_mid and events.days_to_next(cal["cpi"], virt_day) <= cross_mod.CPI_WINDOW)
        cal_nfp = int(above_mid and lo_w <= events.days_to_next(cal["nfp"], virt_day) <= hi_w)
    else:
        cal_cpi = cal_nfp = 0

    comp_flag = int(last_score >= threshold)
    sell_comp_flag = int(last_score <= sell_threshold)

    dates_np = np.array([np.datetime64(b.date) for b in ext_series.bars])
    tnx_pre = cross_mod._aligned(dates_np, load_series(root, "^TNX"), strict_before=True)
    tnx_d5 = cross_mod._leg(tnx_pre, "diff5")
    tnx_blind = not np.isfinite(tnx_d5[-1])
    tnx_surge = int(not tnx_blind and tnx_d5[-1] >= cross_mod.TNX_SURGE_5D_BP)

    short_days, _, short_z20_hist = cross_mod.short_positioning_history(root, mode="us")
    short_res = 0
    short_ok = True
    if short_days:
        z_arr = cross_mod._align_dated_array(dates_np[-1:], short_days, short_z20_hist, strict_before=True)
        z_val = float(z_arr[0])
        short_ok = bool(np.isfinite(z_val) and z_val >= cross_mod.SHORT_RESONANCE_Z20)
        if np.isfinite(z_val):
            if z_val >= cross_mod.SHORT_SQUEEZE_Z20:
                short_res = 2
            elif z_val >= cross_mod.SHORT_RESONANCE_Z20:
                short_res = 1

    flag = int(bool(comp_flag or cal_cpi or cal_nfp) and (not tnx_blind) and (not tnx_surge))
    sell_flag = int(bool(sell_comp_flag) and short_ok)
    return {
        "date": virt_day.isoformat(),
        "score": round(last_score, 4),
        "flag": flag,
        "sell_flag": sell_flag,
        "components": {
            "composite": comp_flag,
            "cal_cpi": cal_cpi,
            "cal_nfp": cal_nfp,
            "tnx_surge_veto": tnx_surge,
            "sell_composite": sell_comp_flag,
            "short_vol_resonance": short_res,
        },
    }


def _us_close_signal_doc(root: Path) -> tuple[dict, list[str]]:
    """将数据库里的 `ndx` 盘前信号还原到其真实依赖的美股收盘日 `D_us`。"""
    from forecast_log.artifacts_db import load_cross_market

    base_doc = load_cross_market(root, "ndx")
    if base_doc is None:
        raise FileNotFoundError("数据库中缺少 ndx 信号，请先运行 forecast-log cross")

    us_open_days: list[str] = list(base_doc["time"])
    if not us_open_days:
        return base_doc, []

    closed_us: list[str] = []
    ndx_series: Series | None = None
    if has_series(root, "^NDX"):
        ndx_series = load_series(root, "^NDX")
        closed_us = [b.date.isoformat() for b in ndx_series.bars if b.is_closed]

    close_days: list[str] = []
    for idx, open_day in enumerate(us_open_days):
        if closed_us:
            pos = bisect_left(closed_us, open_day) - 1
            if pos >= 0:
                close_days.append(closed_us[pos])
                continue
        if idx > 0:
            close_days.append(us_open_days[idx - 1])
        else:
            prev_dt = date.fromisoformat(open_day) - timedelta(days=1)
            close_days.append(prev_dt.isoformat())

    if ndx_series is not None and closed_us and closed_us[-1] > close_days[-1]:
        try:
            virt_day = _next_weekday(ndx_series.bars[-1].date)
            if virt_day.isoformat() > us_open_days[-1]:
                tail = _compute_tail_preopen_slot(root, ndx_series, virt_day)
                if tail is not None:
                    merged_components = {
                        k: [*base_doc["components"][k], tail["components"].get(k, 0)]
                        for k in base_doc["components"]
                    }
                    merged_doc = {
                        **base_doc,
                        "time": [*us_open_days, tail["date"]],
                        "score": [*base_doc["score"], tail["score"]],
                        "flag": [*base_doc["flag"], tail["flag"]],
                        "sell_flag": [*(base_doc.get("sell_flag") or []), tail["sell_flag"]],
                        "components": merged_components,
                    }
                    close_days.append(closed_us[-1])
                    return merged_doc, close_days
        except Exception:
            pass

    return base_doc, close_days


def us_close_dates(root: Path) -> list[str]:
    """返回每条美股盘前信号实际对应的美股已收盘交易日列表。"""
    _, close_days = _us_close_signal_doc(root)
    return close_days


def _settlement_arrays(
    opens: np.ndarray, closes: np.ndarray, dates: list[str]
) -> tuple[
    np.ndarray,
    list[str | None],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[int | None],
    list[int | None],
    list[int | None],
    list[int | None],
    list[int | None],
    list[int | None],
]:
    n = len(dates)
    peak = np.full(n, np.nan)
    peak_at: list[str | None] = [None] * n
    close3 = np.full(n, np.nan)
    close5 = np.full(n, np.nan)
    base_close = np.full(n, np.nan)
    hit_1_3: list[int | None] = [None] * n
    hit_3_5: list[int | None] = [None] * n
    hit_1_5: list[int | None] = [None] * n
    sell_hit_1_3: list[int | None] = [None] * n
    sell_hit_3_5: list[int | None] = [None] * n
    sell_hit_1_5: list[int | None] = [None] * n
    for i in range(n - HORIZON + 1):
        window = closes[i : i + HORIZON]
        if np.isfinite(opens[i]) and opens[i] > 0 and np.all(np.isfinite(window)):
            offset = int(np.argmax(window))
            peak[i] = window[offset]
            peak_at[i] = dates[i + offset]
            base_close[i] = opens[i]
            close3[i] = closes[i + 2]
            close5[i] = closes[i + HORIZON - 1]
            b0 = float(opens[i])
            hit_1_3[i] = int(float(np.max(window[:3])) > b0)
            hit_3_5[i] = int(float(np.max(window[2:])) > b0)
            hit_1_5[i] = int(float(np.max(window)) > b0)
            sell_hit_1_3[i] = int(float(np.min(window[:3])) < b0)
            sell_hit_3_5[i] = int(float(np.min(window[2:])) < b0)
            sell_hit_1_5[i] = int(float(np.min(window)) < b0)
    return (
        peak,
        peak_at,
        close3,
        close5,
        base_close,
        hit_1_3,
        hit_3_5,
        hit_1_5,
        sell_hit_1_3,
        sell_hit_3_5,
        sell_hit_1_5,
    )


def _component_row(
    signal_doc: dict, close_days: list[str], dates: list[str], kept: list[int], pos_in_kept: int
) -> tuple[dict[str, int], str | None]:
    """返回 A 股交易日 `dates[i]` 开盘前最新产生的美股分量列及其对应的美股收盘日 `D_us`。"""
    i = kept[pos_in_kept]
    previous = dates[kept[pos_in_kept - 1]] if pos_in_kept > 0 else None
    high = int(np.searchsorted(close_days, dates[i], side="left"))
    ref_us_day = close_days[high - 1] if high > 0 else None
    low = max(0, high - 1) if previous is None else int(np.searchsorted(close_days, previous, side="left"))
    components = signal_doc["components"]
    if high <= low:
        return {key: 0 for key in components}, ref_us_day
    chosen = high - 1
    for j in range(low, high):
        if signal_doc["flag"][j] or (signal_doc.get("sell_flag") and signal_doc["sell_flag"][j]):
            chosen = j
            break
    else:
        for j in range(high - 1, low - 1, -1):
            if components["composite"][j] or components["cal_cpi"][j] or components["cal_nfp"][j]:
                chosen = j
                break
            if "sell_composite" in components and components["sell_composite"][j]:
                chosen = j
                break
    return {key: int(components[key][chosen]) for key in components}, close_days[chosen]


def _build_session_state(root: Path) -> dict[str, Any]:
    """统一计算 A 股逐日信号分量、默认买卖标记与结算结果，确保 entries() 与 document() 完全同源。"""
    signal_doc, close_days = _us_close_signal_doc(root)
    series = load_series(root, TARGET)
    dates, opens, highs, lows, closes, volumes = _sessions(series)
    n = len(dates)
    (
        peak,
        peak_at,
        close3,
        close5,
        base_close,
        hit_1_3,
        hit_3_5,
        hit_1_5,
        sell_hit_1_3,
        sell_hit_3_5,
        sell_hit_1_5,
    ) = _settlement_arrays(opens, closes, dates)

    first_us_close = close_days[0] if close_days else signal_doc["time"][0]
    first = int(np.searchsorted(np.array(dates), first_us_close, side="right"))
    kept = list(range(first, n))

    nt_hist = national_team_etf_history(root)
    vol_z20_hist = ssec_volume_z20_history(root)
    s5_hist = ssec_stretch_s5_history(root)
    closed_a_days = [b.date.isoformat() for b in series.bars if b.is_closed]
    kept_dates = [dates[i] for i in kept]
    cny_deprec = _cny_deprec_flags(root, kept_dates)

    comp_rows: list[dict[str, int]] = []
    ref_us_dates: list[str | None] = []
    huijin_buy: list[int] = []
    vol_confirm: list[int] = []
    oversold_exempt: list[int] = []
    gap_veto: list[int] = []
    buy_flags: list[int] = []
    sell_flags: list[int] = []

    for pos, i in enumerate(kept):
        us_row, us_day = _component_row(signal_doc, close_days, dates, kept, pos)
        comp_rows.append(us_row)
        ref_us_dates.append(us_day)

        prev_pos = bisect_left(closed_a_days, dates[i]) - 1
        prev_a_day = closed_a_days[prev_pos] if prev_pos >= 0 else None
        nt_rec = nt_hist.get(prev_a_day) if prev_a_day else None
        hj_hit = int(bool(nt_rec and nt_rec.get("triggered")))
        huijin_buy.append(hj_hit)

        vz = vol_z20_hist.get(prev_a_day) if prev_a_day else None
        vc = 2 if (vz is not None and vz >= SSEC_VOL_SURGE_Z20) else 1 if (vz is not None and vz >= SSEC_VOL_CONFIRM_Z20) else 0
        vol_confirm.append(vc)

        s5_prev = s5_hist.get(prev_a_day) if prev_a_day else None
        ov_ex = (
            2
            if (s5_prev is not None and s5_prev <= SSEC_DEEP_OVERSOLD_S5)
            else 1
            if (s5_prev is not None and s5_prev <= SSEC_OVERSOLD_EXEMPT_S5)
            else 0
        )
        oversold_exempt.append(ov_ex)

        gv = int(
            i > 0
            and np.isfinite(opens[i])
            and np.isfinite(closes[i - 1])
            and closes[i - 1] > 0
            and (opens[i] / closes[i - 1] - 1.0) > SSEC_GAP_VETO_RET
        )
        gap_veto.append(gv)

        valid_open = np.isfinite(opens[i]) and opens[i] > 0
        us_buy_trigger = bool(us_row.get("composite") or us_row.get("cal_cpi") or us_row.get("cal_nfp"))
        b_flag = int(valid_open and ((us_buy_trigger and (vc >= 1 or ov_ex >= 1)) or bool(hj_hit)) and not gv)
        s_flag = int(
            valid_open
            and not b_flag
            and bool(us_row.get("sell_composite"))
            and int(us_row.get("short_vol_resonance", 0)) >= 1
        )
        buy_flags.append(b_flag)
        sell_flags.append(s_flag)

    return {
        "signal_doc": signal_doc,
        "close_days": close_days,
        "series": series,
        "dates": dates,
        "opens": opens,
        "highs": highs,
        "lows": lows,
        "closes": closes,
        "volumes": volumes,
        "peak": peak,
        "peak_at": peak_at,
        "close3": close3,
        "close5": close5,
        "base_close": base_close,
        "hit_1_3": hit_1_3,
        "hit_3_5": hit_3_5,
        "hit_1_5": hit_1_5,
        "sell_hit_1_3": sell_hit_1_3,
        "sell_hit_3_5": sell_hit_3_5,
        "sell_hit_1_5": sell_hit_1_5,
        "first": first,
        "kept": kept,
        "comp_rows": comp_rows,
        "ref_us_dates": ref_us_dates,
        "huijin_buy": huijin_buy,
        "vol_confirm": vol_confirm,
        "oversold_exempt": oversold_exempt,
        "gap_veto": gap_veto,
        "cny_deprec": cny_deprec,
        "buy_flags": buy_flags,
        "sell_flags": sell_flags,
    }


def _entries_from_state(st: dict[str, Any], sell: bool = False) -> list[Entry]:
    flags = st["sell_flags"] if sell else st["buy_flags"]
    kept = st["kept"]
    dates = st["dates"]
    opens = st["opens"]
    peak = st["peak"]
    peak_at = st["peak_at"]
    close3 = st["close3"]
    close5 = st["close5"]
    base_close = st["base_close"]
    ref_us_dates = st["ref_us_dates"]

    out: list[Entry] = []
    for pos, flag in enumerate(flags):
        if not flag:
            continue
        i = kept[pos]
        us_day = ref_us_dates[pos] or ""
        resolved = np.isfinite(peak[i]) and np.isfinite(base_close[i])
        out.append(
            Entry(
                date=dates[i],
                us_date=us_day,
                entry=float(opens[i]),
                base_close=float(base_close[i]) if resolved else None,
                close3=float(close3[i]) if resolved else None,
                close5=float(close5[i]) if resolved else None,
                hit3=int(close3[i] > base_close[i]) if resolved else None,
                outcome=int(close5[i] > base_close[i]) if resolved else None,
                target=dates[i + HORIZON - 1] if resolved else None,
                peak=float(peak[i]) if resolved else None,
                peak_at=peak_at[i],
            )
        )
    return out


def entries(root: Path) -> list[Entry]:
    """返回默认规则下的 A 股买入入场序列（美股跨资产盘前触发 OR 国家队宽基护盘脉冲，且未超 +1.0% 高开）。"""
    return _entries_from_state(_build_session_state(root), sell=False)


def sell_entries(root: Path) -> list[Entry]:
    """返回默认规则下的 A 股卖出入场序列（美股盘前卖出复合 ≤ 10% + 美股做空放量共振，且非买入日）。"""
    return _entries_from_state(_build_session_state(root), sell=True)


def ssec_contexts(first_day: str | None, ref_first_day: str | None = None) -> list[dict[str, Any]]:
    """A 股 9 开关上下文定义（由 `china.py` 与 `artifacts_db.py` 共用，保证打包/解包槽位严格一致）。"""
    from forecast_log.cross import CONTEXTS

    us_start = ref_first_day or first_day
    base = [
        {**item, "available_from": item.get("available_from") or us_start}
        if item["key"] == "composite"
        else dict(item)
        for item in CONTEXTS
    ]
    extra = [
        {
            "key": "huijin_etf_buy",
            "label": "National Team broad-ETF surge (Share Z20 ≥ +1.5)",
            "kind": "trigger",
            "default": True,
            "note": "昨日四大宽基 ETF (510300/510050/510500/159919) 占大盘成交比均值 Z20 ≥ +1.5（≥3只齐备）触发护盘买点并屏蔽做空",
            "available_from": "2012-08-16",
        },
        {
            "key": "ssec_vol_confirm",
            "label": "A-share T-1 volume surge (SSEC Vol Z20 ≥ +1.0, Huijin/oversold exempt)",
            "kind": "buy_confirm",
            "default": True,
            "exempt_triggers": ["huijin_etf_buy"],
            "exempt_by": ["ssec_oversold_exempt"],
            "note": "本土放量共振：隔夜美股买点需叠加昨日上证成交量 Z20 ≥ +1.0 确认，避免缩量一日游（国家队护盘脉冲与 S5 ≤ -1.25 深跌地量坑自动豁免；2015+ 胜率 68.2%）",
            "available_from": first_day,
        },
        {
            "key": "ssec_oversold_exempt",
            "label": "A-share T-1 deep-oversold vol exemption (S5 ≤ -1.25)",
            "kind": "buy_exempt",
            "default": True,
            "note": "深跌负势能地量豁免：昨日上证 5 日无量纲跌幅 S5 ≤ -1.25（约 2.8 倍日波幅）时豁免放量门槛，挽救缩量黄金坑买点（挽救样本 OOS 胜率 70.0%）",
            "available_from": first_day,
        },
        {
            "key": "ssec_gap_veto",
            "label": "A-share open gap > +1.0%",
            "kind": "veto",
            "default": True,
            "note": "A 股当日高开超过 +1.0% 时否决追高（被砍样本 5 日均值 -0.55%）",
            "available_from": first_day,
        },
        {
            "key": "short_vol_resonance",
            "label": "US inverse-ETF short surge (Short Z20 ≥ +1.0)",
            "kind": "sell_confirm",
            "default": True,
            "note": "做空放量共振：隔夜美股反向 ETF 名义成交占比 Z20 ≥ +1.0 确认 A 股卖出（OOS 3日命中率 74.3%）",
            "available_from": first_day,
        },
        {
            "key": "cny_deprec_confirm",
            "label": "RMB depreciation trend (USD/CNY 20d > 0)",
            "kind": "sell_confirm",
            "default": False,
            "note": "汇率贬值共振：盘前美元兑人民币 (CNY=X) 20 日上行（人民币走弱）时确认 A 股卖出",
            "available_from": first_day,
        },
    ]
    return [*base, *extra]


def document(root: Path) -> dict:
    """生成 A 股信号文档（含美股跨资产 + 国家队宽基护盘脉冲 + 做空共振确认）。"""
    st = _build_session_state(root)
    signal_doc = st["signal_doc"]
    close_days = st["close_days"]
    series = st["series"]
    dates = st["dates"]
    opens = st["opens"]
    highs = st["highs"]
    lows = st["lows"]
    closes = st["closes"]
    volumes = st["volumes"]
    peak = st["peak"]
    peak_at = st["peak_at"]
    close3 = st["close3"]
    close5 = st["close5"]
    base_close = st["base_close"]
    first = st["first"]
    kept = st["kept"]
    comp_rows = st["comp_rows"]
    ref_us_dates = st["ref_us_dates"]
    buy_flags = st["buy_flags"]
    sell_flags = st["sell_flags"]

    flagged = {kept[pos] for pos, f in enumerate(buy_flags) if f and np.isfinite(peak[kept[pos]]) and np.isfinite(base_close[kept[pos]])}
    all_flagged = {kept[pos] for pos, f in enumerate(buy_flags) if f}
    sell_flagged = {kept[pos] for pos, f in enumerate(sell_flags) if f and np.isfinite(peak[kept[pos]]) and np.isfinite(base_close[kept[pos]])}
    all_sell_flagged = {kept[pos] for pos, f in enumerate(sell_flags) if f}

    any_candidates = [
        bool(
            buy_flags[pos]
            or sell_flags[pos]
            or comp_rows[pos].get("composite")
            or comp_rows[pos].get("cal_cpi")
            or comp_rows[pos].get("cal_nfp")
            or comp_rows[pos].get("sell_composite")
            or st["huijin_buy"][pos]
            or pos == len(kept) - 1
        )
        for pos in range(len(kept))
    ]
    us_date_col: list[str | None] = [
        ref_us_dates[pos] if any_candidates[pos] else None
        for pos in range(len(kept))
    ]

    def rate(pairs) -> float | None:
        pairs = list(pairs)
        return round(float(np.mean([hit for _, hit in pairs])), 4) if pairs else None

    def split(indexes, sell: bool = False) -> dict:
        indexes = [i for i in indexes if np.isfinite(peak[i]) and np.isfinite(base_close[i])]
        if not indexes:
            return {"hit3": None, "hit45": None, "miss": None}
        if sell:
            three = sum(1 for i in indexes if close3[i] < base_close[i]) / len(indexes)
            later = sum(1 for i in indexes if close3[i] >= base_close[i] and close5[i] < base_close[i]) / len(indexes)
        else:
            three = sum(1 for i in indexes if close3[i] > base_close[i]) / len(indexes)
            later = sum(1 for i in indexes if close3[i] <= base_close[i] and close5[i] > base_close[i]) / len(indexes)
        return {"hit3": round(three, 4), "hit45": round(later, 4), "miss": round(1 - three - later, 4)}

    def summary(low: str, high: str, picks, sell: bool = False) -> dict:
        window = [i for i in kept if low <= dates[i] < high]
        usable = [i for i in window if np.isfinite(peak[i]) and np.isfinite(base_close[i])]
        if sell:
            base = rate((dates[i], int(close5[i] < base_close[i])) for i in usable)
            chosen = [i for i in window if i in picks and np.isfinite(peak[i]) and np.isfinite(base_close[i])]
            hit = rate((dates[i], int(close5[i] < base_close[i])) for i in chosen)
        else:
            base = rate((dates[i], int(close5[i] > base_close[i])) for i in usable)
            chosen = [i for i in window if i in picks and np.isfinite(peak[i]) and np.isfinite(base_close[i])]
            hit = rate((dates[i], int(close5[i] > base_close[i])) for i in chosen)
        return {
            "sessions": len(usable),
            "signals": len(chosen),
            "hit": hit,
            "base_rate": base,
            "lift": None if hit is None or base is None else round(hit - base, 4),
            "hit3": split(chosen, sell=sell)["hit3"],
            "hit45": split(chosen, sell=sell)["hit45"],
            "miss": split(chosen, sell=sell)["miss"],
            "base3": split(usable, sell=sell)["hit3"],
            "base45": split(usable, sell=sell)["hit45"],
        }

    bands = []
    signal_scores = signal_doc["score"]
    scored = []
    pointer = 0
    for i in sorted(flagged):
        day = dates[i]
        while pointer + 1 < len(close_days) and close_days[pointer + 1] < day:
            pointer += 1
        if pointer < len(signal_scores) and signal_scores[pointer] is not None:
            scored.append((float(signal_scores[pointer]), int(close5[i] > base_close[i])))
    if scored:
        ordered = sorted(scored)
        size = len(ordered) // 10
        for band in range(10):
            chunk = ordered[band * size : (band + 1) * size] if band < 9 else ordered[9 * size :]
            bands.append({"band": band + 1, "hit": round(float(np.mean([hit for _, hit in chunk])), 4)})

    ndx = signal_doc["summary"]
    first_day = dates[first] if kept else None
    ref_first = signal_doc["time"][0] if signal_doc.get("time") else first_day
    contexts = ssec_contexts(first_day, ref_first)

    return {
        "instrument": TARGET,
        "name": TARGET_NAME,
        "question": {
            "horizon": HORIZON,
            "text": (
                f"Pre-open US cross-asset + National Team ETF flow → is the {TARGET_NAME} close {HORIZON} sessions from open above today's open?"
            ),
            "factors": [
                "BUY trigger 1 — US pre-open 5-factor composite ≥ 90th percentile (or CPI 0-3d / NFP 3-7d ≥ median), confirmed by SSEC T-1 Vol Z20 ≥ +1.0 (or exempted on deep oversold S5 ≤ -1.25)",
                "BUY trigger 2 — National Team 4 broad-ETF share-of-turnover mean Z20 ≥ +1.5 (510300/510050/510500/159919, exempt from index volume gate)",
                "BUY guard — veto chasing when Shanghai composite opens more than +1.0% above prior close",
                "SELL confirmation — US composite ≤ 10th percentile confirmed by US short surge (Z20 ≥ +1.0) or RMB depreciation (CNY=X 20d > 0)",
            ],
            "rule": (
                "Strictly pre-open (`T-1` closed data only): require prior-day A-share volume expansion (`SSEC Vol Z20 ≥ +1.0`) "
                "to confirm overnight US cross-asset BUY triggers (`D_us < T`), while exempting deep-oversold pits (`S5 ≤ -1.25`) and National Team broad-ETF stabilization surges "
                "(`Share Z20 ≥ +1.5`), guarded by `gap ≤ +1.0%`. Confirm SELL signals with US inverse-ETF short surges (`Z20 ≥ +1.0`) "
                f"or RMB depreciation (`CNY=X 20d > 0`), suppressing shorts on rescue days. Entry and basis equal `Open[T]`, settled at `Close[T+2]` and `Close[T+{HORIZON - 1}]`."
            ),
        },
        "fetched_at": series.fetched_at,
        "first_session": first_day,
        "last_session": dates[-1],
        "time": [dates[i] for i in kept],
        "open": [round(float(opens[i]), 2) if np.isfinite(opens[i]) else None for i in kept],
        "high": [round(float(highs[i]), 2) if np.isfinite(highs[i]) else None for i in kept],
        "low": [round(float(lows[i]), 2) if np.isfinite(lows[i]) else None for i in kept],
        "close": [round(float(closes[i]), 2) for i in kept],
        "volume": [volumes[i] for i in kept],
        "entry": [
            round(float(opens[kept[pos]]), 2)
            if any_candidates[pos] and np.isfinite(opens[kept[pos]])
            else None
            for pos in range(len(kept))
        ],
        "base_close": [round(float(base_close[i]), 2) if np.isfinite(base_close[i]) else None for i in kept],
        "close3": [round(float(close3[i]), 2) if np.isfinite(close3[i]) else None for i in kept],
        "close5": [round(float(close5[i]), 2) if np.isfinite(close5[i]) else None for i in kept],
        "hit3": [int(close3[i] > base_close[i]) if np.isfinite(close3[i]) and np.isfinite(base_close[i]) else None for i in kept],
        "hit_1_3": [st["hit_1_3"][i] for i in kept],
        "hit_3_5": [st["hit_3_5"][i] for i in kept],
        "hit_1_5": [st["hit_1_5"][i] for i in kept],
        "sell_hit_1_3": [st["sell_hit_1_3"][i] for i in kept],
        "sell_hit_3_5": [st["sell_hit_3_5"][i] for i in kept],
        "sell_hit_1_5": [st["sell_hit_1_5"][i] for i in kept],
        "flag": buy_flags,
        "sell_flag": sell_flags,
        "us_date": us_date_col,
        "outcome": [int(close5[i] > base_close[i]) if np.isfinite(peak[i]) and np.isfinite(base_close[i]) else None for i in kept],
        "target": [dates[i + HORIZON - 1] if np.isfinite(peak[i]) and np.isfinite(base_close[i]) else None for i in kept],
        "peak": [round(float(peak[i]), 2) if np.isfinite(peak[i]) else None for i in kept],
        "peak_at": [peak_at[i] for i in kept],
        "is_closed": [1 if series.bars[i].is_closed else 0 for i in kept],
        "summary": {
            "all": summary("1900", "2100", flagged),
            "holdout": summary(HOLDOUT, "2100", flagged),
            "holdout_from": HOLDOUT,
        },
        "summary_sell": {
            "all": summary("1900", "2100", sell_flagged, sell=True),
            "holdout": summary(HOLDOUT, "2100", sell_flagged, sell=True),
            "holdout_from": HOLDOUT,
        },
        "components": {
            "composite": [int(r.get("composite", 0)) for r in comp_rows],
            "cal_cpi": [int(r.get("cal_cpi", 0)) for r in comp_rows],
            "cal_nfp": [int(r.get("cal_nfp", 0)) for r in comp_rows],
            "huijin_etf_buy": st["huijin_buy"],
            "ssec_vol_confirm": st["vol_confirm"],
            "ssec_oversold_exempt": st["oversold_exempt"],
            "ssec_gap_veto": st["gap_veto"],
            "short_vol_resonance": [int(r.get("short_vol_resonance", 0)) for r in comp_rows],
            "cny_deprec_confirm": st["cny_deprec"],
            "sell_composite": [int(r.get("sell_composite", 0)) for r in comp_rows],
        },
        "contexts": contexts,
        "bands": bands,
        "reference": {
            "instrument": "^NDX",
            "signals": ndx["flagged"],
            "hit": ndx["hit"],
            "base_rate": ndx["base_rate"],
            "lift": round(ndx["hit"] - ndx["base_rate"], 4),
            "holdout_signals": ndx["holdout_flagged"],
            "holdout_hit": ndx["holdout_hit"],
            "holdout_base_rate": ndx["holdout_base_rate"],
            "holdout_lift": round(ndx["holdout_hit"] - ndx["holdout_base_rate"], 4),
        },
        "latest": {
            "date": dates[-1],
            "open": round(float(opens[-1]), 2) if np.isfinite(opens[-1]) else None,
            "high": round(float(highs[-1]), 2) if np.isfinite(highs[-1]) else None,
            "low": round(float(lows[-1]), 2) if np.isfinite(lows[-1]) else None,
            "close": round(float(closes[-1]), 2),
            "volume": volumes[-1],
            "us_date": ref_us_dates[-1] if ref_us_dates else None,
            "flag": buy_flags[-1] if buy_flags else 0,
            "sell_flag": sell_flags[-1] if sell_flags else 0,
            "is_closed": bool(series.bars[kept[-1]].is_closed) if kept else True,
        },
        "signals_seen": sum(buy_flags),
    }
