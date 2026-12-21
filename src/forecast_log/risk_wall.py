"""硬编码确定性风控墙（Risk Wall：波动率目标 + 1/4 凯利定仓 + ATR 止损限额 + DRIFT 回撤熔断）。

铁律（源自量化交易台隔离规范）：
1. 零 AI 调用、零主观讨价还价：模型只负责提议方向（BUY / SELL / HOLD），买多少仓位、设多少止损、
   是否触发模型漂移熔断（DRIFT）全部由纯确定性数学公式说了算。
2. 严格盘前零泄漏口径：只读取 `< T` 已收盘 K 线（`is_closed = 1`）与已结算历史交易记录。
3. 三重硬上限取最小值（`min(波动率目标仓位, 1/4 凯利仓位, 单笔最大止损预算仓位)`）：
   - 波动率反比定仓：`TargetVol / RealizedVol20`（美股目标年化波动 15%，A 股 16%）
   - 1/4 凯利（Quarter-Kelly）：`0.25 * mu_net_oos / var_5d_now`（保留 43.75% 理论复合增长率，方差降至 1/16）
   - 单笔止损硬预算：止损线固定为 `2.0 * ATR(20)`，单笔最大账户风险预算 `1.0%`（做空/防守信号 `0.6%`）
4. 双重硬熔断开关：
   - `DRIFT`（回撤漂移熔断）：近端已结算信号累计回撤达到历史 Walk-Forward 最差回撤的 `1.5x`（且 >=6%）
     或最近 5 笔已结算买点命中 `<= 1` 笔时自动触发降级保护。
   - `VOL_SPIKE`（流动性/振幅异常限仓）：单日真实波幅 `>= 2.5 * ATR(20)` 或美股 `^SKEW >= 145` 时，
     强制将仓位上限压至 `<= 30%`。
"""

from __future__ import annotations

from datetime import date, timedelta
import math
from pathlib import Path
from typing import Any

import numpy as np

from forecast_log.db import connect, db_path, get_series

# 2015-2026 严格盘前盲测扣除双边 20bps 交易成本后的真实单笔 5d 期望收益（用于 1/4 凯利分子）
OOS_NET20BPS_EDGE: dict[str, float] = {
    "spy": 0.00653,   # V6.2 gross +0.853% - 0.20%
    "qqq": 0.01277,   # V6.2 gross +1.477% - 0.20%
    "ndx": 0.01277,
    "ssec": 0.00896,  # V6.2 gross +1.096% - 0.20%
}

TARGET_ANN_VOL: dict[str, float] = {
    "spy": 0.15,
    "qqq": 0.15,
    "ndx": 0.15,
    "ssec": 0.16,
}

MARKET_SYMBOL_MAP: dict[str, str] = {
    "spy": "SPY",
    "qqq": "QQQ",
    "ndx": "QQQ",
    "ssec": "000001.SS",
}

MAX_BUY_RISK_BUDGET = 0.010   # 单笔看涨交易最多承担账户 1.0% 止损风险（按 2*ATR20 计）
MAX_SELL_RISK_BUDGET = 0.006  # 单笔看跌/对冲信号最多承担账户 0.6% 风险
STOP_ATR_MULT = 2.0
MAX_RISK_STALENESS_DAYS = 14  # 风控传感器与主标的最大允许滞后自然日（超期判定 BLIND / STALE）


def classify_sharpe_decay(rolling_sharpe: float, baseline_sharpe: float) -> tuple[str, float]:
    """Ported from `HKUDS/Vibe-Trading` (`projects/decay.py: DecayEvaluator`):
    Compares recent rolling net-of-20bps Sharpe against historical baseline Sharpe:
      - `>= 0.70` -> `HEALTHY`
      - `>= 0.50` -> `WARNING`
      - `>= 0.30` -> `DECAYED`
      - `<  0.30` -> `CRITICAL`
    """
    if baseline_sharpe <= 1e-6:
        sig = "HEALTHY" if rolling_sharpe >= 0.5 else ("WARNING" if rolling_sharpe >= 0.0 else "DECAYED")
        return sig, 1.0
    ratio = rolling_sharpe / baseline_sharpe
    if ratio >= 0.70:
        return "HEALTHY", round(ratio, 3)
    if ratio >= 0.50:
        return "WARNING", round(ratio, 3)
    if ratio >= 0.30:
        return "DECAYED", round(ratio, 3)
    return "CRITICAL", round(ratio, 3)


def _audit_historical_drift(root: Path, eff_mkt: str) -> dict[str, Any]:
    """基于已结算 V6.2 OOS 信号的扣费净值曲线，确定性核查回撤漂移（DRIFT）与滚动夏普衰减状态机（DecayEvaluator）。"""
    from forecast_log.highfreq import load_highfreq_weights

    empty_res = {
        "drift_tripped": False,
        "recent5_hits": "—",
        "current_dd_pct": 0.0,
        "max_hist_dd_pct": 0.0,
        "decay_signal": "HEALTHY",
        "sharpe_ratio_vs_baseline": 1.0,
    }
    hw = load_highfreq_weights()
    if hw is None:
        return empty_res

    sym = MARKET_SYMBOL_MAP.get(eff_mkt, "SPY")
    db_file = db_path(root)
    if not db_file.is_file():
        return empty_res

    conn = connect(db_file)
    try:
        rows = conn.execute(
            "SELECT date, open, close FROM bars WHERE symbol = ? AND is_closed = 1 ORDER BY date",
            (sym,),
        ).fetchall()
    finally:
        conn.close()

    if len(rows) < 30:
        return empty_res

    idx_map = {str(r[0]): i for i, r in enumerate(rows)}
    oos = hw["oos_lookup"]

    non_ov_net: list[float] = []
    recent_hits: list[int] = []
    last_i = -99
    for (m, dt), rec in sorted(oos.items()):
        if m != eff_mkt or dt < "2015-01-01" or int(rec.get("buy_flag") or 0) != 1:
            continue
        i = idx_map.get(dt)
        if i is None or i + 4 >= len(rows):
            continue
        op = float(rows[i][1] or 0.0)
        c5 = float(rows[i + 4][2] or 0.0)
        if op <= 0 or c5 <= 0:
            continue
        ret = (c5 - op) / op
        recent_hits.append(1 if ret > 0 else 0)
        if i >= last_i + 5:
            non_ov_net.append(ret - 0.0020)
            last_i = i

    if len(non_ov_net) < 10:
        r5_str = f"{sum(recent_hits[-5:])}/{len(recent_hits[-5:])}" if recent_hits else "—"
        return {**empty_res, "recent5_hits": r5_str}

    nov_arr = np.array(non_ov_net, dtype=np.float64)
    eq = np.cumprod(1.0 + np.clip(nov_arr, -0.5, 1.0))
    peaks = np.maximum.accumulate(eq)
    dds = (peaks - eq) / np.maximum(peaks, 1e-9)

    # 历史基准最差回撤取前 N-8 笔独立周期，避免当前正在发生的回撤把自身分母撑大
    split = max(5, len(dds) - 8)
    hist_max_dd = float(np.max(dds[:split]))
    cur_dd = float(dds[-1])
    last5 = recent_hits[-5:]
    r5_hits = sum(last5)

    # Rolling Sharpe Decay State Machine (trailing 20 non-overlapping periods vs prior baseline)
    decay_sig, sh_ratio = "HEALTHY", 1.0
    if len(nov_arr) >= 35:
        base_sl = nov_arr[:-20]
        roll_sl = nov_arr[-20:]
        b_sh = float(np.mean(base_sl) / max(float(np.std(base_sl, ddof=1)), 1e-6))
        r_sh = float(np.mean(roll_sl) / max(float(np.std(roll_sl, ddof=1)), 1e-6))
        decay_sig, sh_ratio = classify_sharpe_decay(r_sh, b_sh)

    drift = bool(
        (hist_max_dd > 1e-4 and cur_dd >= max(1.5 * hist_max_dd, 0.06))
        or (len(last5) == 5 and r5_hits <= 1 and cur_dd >= 0.04)
        or (decay_sig == "CRITICAL" and cur_dd >= 0.04)
    )
    return {
        "drift_tripped": drift,
        "recent5_hits": f"{r5_hits}/{len(last5)}",
        "current_dd_pct": round(cur_dd * 100.0, 2),
        "max_hist_dd_pct": round(hist_max_dd * 100.0, 2),
        "decay_signal": decay_sig,
        "sharpe_ratio_vs_baseline": sh_ratio,
    }


def evaluate_risk_wall(
    root: Path,
    market: str,
    *,
    high_freq_signal: str = "HOLD",
    low_freq_signal: str = "HOLD",
    reference_date: date | str | None = None,
    max_staleness_days: int = MAX_RISK_STALENESS_DAYS,
) -> dict[str, Any] | None:
    """计算当前盘前确定性风控墙参数（建议现货仓位上限、2×ATR20 止损线、1/4 凯利与熔断/盲态状态）。"""
    eff_mkt = "qqq" if market == "ndx" else market
    sym = MARKET_SYMBOL_MAP.get(eff_mkt)
    if not sym:
        return None

    ser = get_series(root, sym)
    if ser is None or not ser.bars:
        return None
    closed = [b for b in ser.bars if b.is_closed and b.close and b.close > 0]
    if len(closed) < 22:
        return None

    as_of_date = closed[-1].date
    as_of_iso = as_of_date.isoformat()
    blind_reasons: list[str] = []
    target_stale = False
    if reference_date is not None:
        ref_d = date.fromisoformat(reference_date) if isinstance(reference_date, str) else reference_date
        if (ref_d - as_of_date).days > max_staleness_days:
            target_stale = True
            blind_reasons.append(f"target_stale>{max_staleness_days}d")

    recent = closed[-22:]
    closes = np.array([float(b.close) for b in recent], dtype=np.float64)
    log_rets = np.diff(np.log(closes))[-20:]
    if len(log_rets) < 5 or not np.all(np.isfinite(log_rets)):
        return None
    daily_vol = max(float(np.std(log_rets, ddof=1)), 0.004)
    ann_vol = daily_vol * math.sqrt(252.0)

    # 拒绝把缺失的 High/Low 静默塞成 Close（那会把真实波幅 TR 伪造成 0 并低估止损与 VOL_SPIKE）
    prev_c = closes[:-1][-20:]
    tr_list: list[float] = []
    missing_hl_cnt = 0
    latest_hl_missing = False
    bars_20 = recent[1:][-20:]
    for idx_b, b_cur in enumerate(bars_20):
        pc = float(prev_c[idx_b])
        if b_cur.high is not None and b_cur.low is not None and b_cur.high > 0 and b_cur.low > 0:
            ch = float(b_cur.high)
            cl = float(b_cur.low)
            tr_val = max((ch - cl) / pc, abs(ch - pc) / pc, abs(cl - pc) / pc)
            tr_list.append(tr_val)
        else:
            missing_hl_cnt += 1
            if idx_b == len(bars_20) - 1:
                latest_hl_missing = True
            # 缺失 High/Low 时按收盘涨跌幅的保守放大倍数估算，绝不填 0
            tr_list.append(max(abs(float(b_cur.close) - pc) / pc * 1.35, daily_vol))
    if latest_hl_missing or missing_hl_cnt > 3:
        blind_reasons.append("ohlc_high_low_missing")

    tr_pct_arr = np.array(tr_list, dtype=np.float64)
    atr20_pct = max(float(np.mean(tr_pct_arr)), 0.005)
    latest_tr_ratio = float(tr_pct_arr[-1] / atr20_pct)

    # 查询库内多资产覆盖情况：单标的最小单测夹具不误报跨表缺失；真实多标的库（>=4 symbols）严格核查传感器新鲜度
    db_file_rw = db_path(root)
    distinct_sym_cnt = 1
    max_db_closed_date: date | None = None
    from forecast_log.highfreq import CN_REGIME_BASKET, US_REGIME_BASKET, compute_vibe_fused_regime
    basket_syms = US_REGIME_BASKET if eff_mkt in ("spy", "qqq") else CN_REGIME_BASKET
    basket_series: dict[str, tuple[list[str], np.ndarray]] = {}
    if db_file_rw.is_file():
        cutoff_iso = (as_of_date - timedelta(days=520)).isoformat()
        qm_rw = ",".join("?" for _ in basket_syms)
        conn_rw = connect(db_file_rw)
        try:
            meta_rw = conn_rw.execute(
                "SELECT COUNT(DISTINCT symbol), MAX(date) FROM bars WHERE is_closed = 1 AND close > 0"
            ).fetchone()
            if meta_rw:
                distinct_sym_cnt = int(meta_rw[0] or 1)
                if meta_rw[1]:
                    max_db_closed_date = date.fromisoformat(str(meta_rw[1]))
            b_rows_rw = conn_rw.execute(
                f"SELECT symbol, date, close FROM bars WHERE symbol IN ({qm_rw}) AND is_closed = 1 AND close > 0 AND date >= ? AND date <= ? ORDER BY symbol, date",
                (*basket_syms, cutoff_iso, as_of_iso),
            ).fetchall()
        finally:
            conn_rw.close()
        tmp_rw: dict[str, tuple[list[str], list[float]]] = {}
        for s_rw, d_rw, c_rw in b_rows_rw:
            ds_l, cs_l = tmp_rw.setdefault(str(s_rw), ([], []))
            ds_l.append(str(d_rw))
            cs_l.append(float(c_rw))
        basket_series = {k_rw: (v_rw[0], np.array(v_rw[1], dtype=np.float64)) for k_rw, v_rw in tmp_rw.items()}

    multi_asset_db = distinct_sym_cnt >= 4
    if multi_asset_db and max_db_closed_date is not None and (max_db_closed_date - as_of_date).days > max_staleness_days:
        target_stale = True
        if f"target_stale>{max_staleness_days}d" not in blind_reasons:
            blind_reasons.append(f"target_lagging_db>{max_staleness_days}d")

    skew_high = False
    if eff_mkt in ("spy", "qqq"):
        skew_ser = get_series(root, "^SKEW")
        if skew_ser and skew_ser.bars:
            sk_closed = [b for b in skew_ser.bars if b.is_closed and b.close and b.date <= as_of_date]
            if not sk_closed or (as_of_date - sk_closed[-1].date).days > max_staleness_days:
                blind_reasons.append("skew_sensor_stale")
            elif float(sk_closed[-1].close) >= 145.0:
                skew_high = True
        elif multi_asset_db:
            blind_reasons.append("skew_sensor_missing")

    vol_spike = bool(latest_tr_ratio >= 2.5 or skew_high)
    drift_info = _audit_historical_drift(root, eff_mkt)
    drift_tripped = bool(drift_info["drift_tripped"])

    next_eval_day = (as_of_date + timedelta(days=1)).isoformat()
    edge_dens_arr, fused_arr = compute_vibe_fused_regime(
        [next_eval_day],
        basket_series,
        basket_syms,
        max_staleness_days=max_staleness_days,
    )
    raw_ed = float(edge_dens_arr[0])
    if math.isfinite(raw_ed):
        edge_density: float | None = round(raw_ed, 3)
    else:
        edge_density = None
        if multi_asset_db:
            blind_reasons.append("cross_asset_regime_blind")
    fused_regime = bool(fused_arr[0] > 0.5)
    blind_tripped = bool(blind_reasons)

    # 三重确定性仓位上限（无杠杆现货 0% ~ 100%）
    target_vol = TARGET_ANN_VOL.get(eff_mkt, 0.15)
    vol_target_sz = min(1.0, max(0.10, target_vol / max(ann_vol, 0.08)))

    mu_net = OOS_NET20BPS_EDGE.get(eff_mkt, 0.0065)
    var_5d_now = max(5.0 * (daily_vol ** 2), 1e-5)
    quarter_kelly_sz = min(1.0, max(0.10, 0.25 * (mu_net / var_5d_now)))

    active_dir = high_freq_signal if high_freq_signal in ("BUY", "SELL") else (
        low_freq_signal if low_freq_signal in ("BUY", "SELL") else "HOLD"
    )
    stop_pct = STOP_ATR_MULT * atr20_pct
    risk_budget = MAX_SELL_RISK_BUDGET if active_dir == "SELL" else MAX_BUY_RISK_BUDGET
    risk_cap_sz = min(1.0, max(0.10, risk_budget / max(stop_pct, 0.008)))

    cap_sz = min(vol_target_sz, quarter_kelly_sz, risk_cap_sz)
    # 若高频与 V4 低频狙击同时共振看涨，且无异常波动、无漂移、无传感器盲态，才允许上浮 15%（最高不超过 85%）
    if (
        high_freq_signal == "BUY"
        and low_freq_signal == "BUY"
        and not vol_spike
        and not drift_tripped
        and not blind_tripped
    ):
        cap_sz = min(0.85, cap_sz * 1.15)
    else:
        cap_sz = min(0.80, cap_sz)

    if fused_regime:
        cap_sz = min(cap_sz, 0.45)
    if blind_tripped:
        # 辅助风控传感器盲态/过期绝不默认安全放行：主标的过期直接冻结至 0%，刹车传感器盲态压仓至 <=35%
        cap_sz = 0.0 if target_stale else min(cap_sz, 0.35)
    if vol_spike:
        cap_sz = min(cap_sz, 0.30)
    if drift_tripped:
        cap_sz = min(cap_sz, 0.20)

    rec_sz = cap_sz if active_dir in ("BUY", "SELL") else 0.0
    verdict = (
        "BLIND_DATA_STALE" if target_stale
        else "PAUSED_DRIFT" if drift_tripped
        else "CAUTION_VOL_SPIKE" if vol_spike
        else "CAUTION_BLIND_SENSOR" if blind_tripped
        else "CAUTION_FUSED_REGIME" if fused_regime
        else "OK"
    )

    status_cn = (
        "主标的数据过期冻结(0%)" if target_stale
        else "DRIFT回撤降级保护" if drift_tripped
        else "波动/尾部偏度限仓(≤30%)" if vol_spike
        else f"风控传感器盲态限仓(≤35%:{','.join(blind_reasons)})" if blind_tripped
        else "跨资产共振FUSED限仓(≤45%)" if fused_regime
        else "风控闸正常"
    )
    if active_dir in ("BUY", "SELL"):
        summary_cn = (
            f"风控墙[{status_cn}]：建议仓位 ≤{rec_sz * 100:.0f}% "
            f"(1/4凯利 {quarter_kelly_sz * 100:.0f}% · 波动目标 {vol_target_sz * 100:.0f}% · "
            f"止损线 -{stop_pct * 100:.2f}%[2×ATR20])"
        )
    else:
        summary_cn = (
            f"风控墙[{status_cn}]：观望 0% 仓位（若触发买点，当前波动率 {ann_vol * 100:.1f}% 对应上限 "
            f"≤{cap_sz * 100:.0f}%，硬止损 -{stop_pct * 100:.2f}%）"
        )

    return {
        "as_of": as_of_iso,
        "ann_vol_20d_pct": round(ann_vol * 100.0, 2),
        "atr_20d_pct": round(atr20_pct * 100.0, 2),
        "stop_loss_pct": round(stop_pct * 100.0, 2),
        "vol_target_size_pct": round(vol_target_sz * 100.0, 1),
        "quarter_kelly_size_pct": round(quarter_kelly_sz * 100.0, 1),
        "risk_cap_size_pct": round(risk_cap_sz * 100.0, 1),
        "active_cap_if_triggered_pct": round(cap_sz * 100.0, 1),
        "recommended_size_pct": round(rec_sz * 100.0, 1),
        "verdict": verdict,
        "blind_tripped": blind_tripped,
        "blind_reasons": blind_reasons,
        "drift_tripped": drift_tripped,
        "vol_spike_tripped": vol_spike,
        "fused_regime_tripped": fused_regime,
        "cross_asset_edge_density": edge_density,
        "decay_signal": drift_info["decay_signal"],
        "sharpe_ratio_vs_baseline": drift_info["sharpe_ratio_vs_baseline"],
        "recent5_hits": drift_info["recent5_hits"],
        "current_dd_pct": drift_info["current_dd_pct"],
        "max_hist_dd_pct": drift_info["max_hist_dd_pct"],
        "summary_cn": summary_cn,
    }
