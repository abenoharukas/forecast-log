"""信号箭头逐日溯源面板数据聚合（`GET /api/signal-detail`）。

针对任意一个 BUY / SELL 信号箭头，按严格无未来函数口径（`<= signal_date`）汇总：
1. 跨资产定量因子与本土过滤指标快照（`^TNX`、`DX-Y.NYB`、`HYG/TLT`、`^VIX` 及 QQQ/A股均线跳空）
2. 宏观事件日历倒计时窗口（当日距下一次 `CPI`、`NFP`、`FOMC` 天数及窗口状态）
3. 当日参考新闻列表（按财经/宏观相关性优先排序）、风险/利好关键字命中及 DeepSeek × Qwen 历史打分
4. Polymarket 预测市场截至信号当日收盘（`21:15 UTC`）的隐含赔率与 24h 变化
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from datetime import date, timedelta
import math
from pathlib import Path
from typing import Any

from forecast_log import events, keywords, news_ab, news_labels, polymarket, surprise
from forecast_log.agent.env import merged_env
from forecast_log.db import connect, db_path, get_news_fetch, get_series


def _bar_index_lt(bars: tuple, target_day: date) -> int:
    """严格早于 target_day 的最后一个已收盘索引（开盘前口径）。"""
    dates = [b.date for b in bars]
    pos = bisect_left(dates, target_day) - 1
    while pos >= 0 and not bars[pos].is_closed:
        pos -= 1
    return pos


def _bar_index_le(bars: tuple, target_day: date) -> int:
    dates = [b.date for b in bars]
    pos = bisect_right(dates, target_day) - 1
    return pos


def _pct(curr: float, prev: float) -> float | None:
    if not prev or not math.isfinite(curr) or not math.isfinite(prev):
        return None
    return round((curr / prev - 1.0) * 100.0, 2)


def _short_snapshot_before(root: Path, sig_day: date, mode: str) -> dict[str, Any] | None:
    from forecast_log.cross import short_positioning_history

    days, ratios, z20 = short_positioning_history(root, mode=mode)
    if not days:
        return None
    idx = bisect_left(days, sig_day) - 1
    if idx < 0 or not math.isfinite(float(ratios[idx])):
        return None
    r0 = float(ratios[idx]) * 100.0
    z0 = float(z20[idx]) if math.isfinite(float(z20[idx])) else None
    return {"date": days[idx].isoformat(), "ratio_pct": round(r0, 2), "z20": round(z0, 2) if z0 is not None else None}


def _cross_factors_as_of(
    root: Path,
    sig_day: date,
    market: str,
    mkt_day: date,
    is_buy_signal: bool = False,
) -> list[dict[str, Any]]:
    """计算截至 `sig_day` 开盘前已知的 5 个核心跨资产因子与本土辅助指标（严格 `bar.date < sig_day`，零未来函数）。"""
    from forecast_log.champion import signal_popover_item

    items: list[dict[str, Any]] = []
    ai_item = signal_popover_item(root, market, mkt_day.isoformat())
    if ai_item is not None:
        items.append(ai_item)

    tnx = get_series(root, "^TNX")
    if tnx and tnx.bars:
        idx = _bar_index_lt(tnx.bars, sig_day)
        if idx >= 0:
            c0 = float(tnx.bars[idx].close)
            c5 = float(tnx.bars[idx - 5].close) if idx >= 5 else None
            c20 = float(tnx.bars[idx - 20].close) if idx >= 20 else None
            d5_bp = round((c0 - c5) * 100) if c5 is not None else None
            d20_bp = round((c0 - c20) * 100) if c20 is not None else None
            parts = []
            if d5_bp is not None:
                parts.append(f"5d {d5_bp:+d}bp")
            if d20_bp is not None:
                parts.append(f"20d {d20_bp:+d}bp")
            items.append(
                {
                    "symbol": "^TNX",
                    "label": "10Y 美债收益率（开盘前）",
                    "date": tnx.bars[idx].date.isoformat(),
                    "close": round(c0, 3),
                    "metric": " · ".join(parts) if parts else "—",
                    "tone": "bull" if (d20_bp is not None and d20_bp < 0) else "bear" if (d20_bp is not None and d20_bp > 0) else "neutral",
                    "note": (
                        "5日急升 ≥ +15bp（利率冲击偏空）"
                        if (d5_bp is not None and d5_bp >= 15)
                        else "5日急降 ≤ -20bp（贴现率下行催化）"
                        if (d5_bp is not None and d5_bp <= -20)
                        else "收益率下行 → 估值偏多"
                        if (d20_bp is not None and d20_bp < 0)
                        else "收益率上行 → 贴现偏空"
                    ),
                }
            )

    tlt = get_series(root, "TLT")
    if tlt and tlt.bars:
        idx = _bar_index_lt(tlt.bars, sig_day)
        if idx >= 0:
            c0 = float(tlt.bars[idx].close)
            p5 = _pct(c0, float(tlt.bars[idx - 5].close)) if idx >= 5 else None
            p20 = _pct(c0, float(tlt.bars[idx - 20].close)) if idx >= 20 else None
            items.append(
                {
                    "symbol": "TLT",
                    "label": "20Y+ 长债 ETF（开盘前）",
                    "date": tlt.bars[idx].date.isoformat(),
                    "close": round(c0, 2),
                    "metric": (
                        f"5d {p5:+.2f}% · 20d {p20:+.2f}%"
                        if (p5 is not None and p20 is not None)
                        else f"20d {p20:+.2f}%"
                        if p20 is not None
                        else "—"
                    ),
                    "tone": "bull" if (p5 is not None and p5 > 0) else "bear" if (p5 is not None and p5 < 0) else "neutral",
                    "note": "长债走强 → 长端利率缓和" if (p5 is not None and p5 > 0) else "长债承压 → 利率上行压力",
                }
            )

    dxy = get_series(root, "DX-Y.NYB")
    if dxy and dxy.bars:
        idx = _bar_index_lt(dxy.bars, sig_day)
        if idx >= 0:
            c0 = float(dxy.bars[idx].close)
            p20 = _pct(c0, float(dxy.bars[idx - 20].close)) if idx >= 20 else None
            items.append(
                {
                    "symbol": "DX-Y.NYB",
                    "label": "美元指数 DXY（开盘前）",
                    "date": dxy.bars[idx].date.isoformat(),
                    "close": round(c0, 2),
                    "metric": f"20d {p20:+.2f}%" if p20 is not None else "—",
                    "tone": "bull" if (p20 is not None and p20 < 0) else "bear" if (p20 is not None and p20 > 0) else "neutral",
                    "note": "美元走弱 → 风险偏好偏多" if (p20 is not None and p20 < 0) else "美元走强 → 流动性收紧",
                }
            )

    hyg = get_series(root, "HYG")
    if hyg and tlt and hyg.bars and tlt.bars:
        tlt_map = {b.date: float(b.close) for b in tlt.bars if b.date < sig_day and b.is_closed and float(b.close) > 0}
        ratios = [(b.date, float(b.close) / tlt_map[b.date]) for b in hyg.bars if b.is_closed and b.date in tlt_map]
        if ratios:
            d0, r0 = ratios[-1]
            p20 = _pct(r0, ratios[-21][1]) if len(ratios) >= 21 else None
            items.append(
                {
                    "symbol": "HYG/TLT",
                    "label": "信用利差比 HYG/TLT",
                    "date": d0.isoformat(),
                    "close": round(r0, 4),
                    "metric": f"20d {p20:+.2f}%" if p20 is not None else "—",
                    "tone": "bull" if (p20 is not None and p20 > 0) else "bear" if (p20 is not None and p20 < 0) else "neutral",
                    "note": "高收益债跑赢长债 → 信用偏多" if (p20 is not None and p20 > 0) else "信用利差走弱 → 避险偏空",
                }
            )

    vix = get_series(root, "^VIX")
    if vix and vix.bars:
        idx = _bar_index_lt(vix.bars, sig_day)
        if idx >= 0:
            c0 = float(vix.bars[idx].close)
            vs_med = None
            if idx >= 60:
                start = max(0, idx - 251)
                win = sorted(float(b.close) for b in vix.bars[start : idx + 1])
                med = win[len(win) // 2]
                vs_med = _pct(c0, med)
            items.append(
                {
                    "symbol": "^VIX",
                    "label": "恐慌指数 VIX（开盘前）",
                    "date": vix.bars[idx].date.isoformat(),
                    "close": round(c0, 2),
                    "metric": f"vs年均中位 {vs_med:+.1f}%" if vs_med is not None else "—",
                    "tone": "bull" if (vs_med is not None and vs_med > 0) else "neutral",
                    "note": "高于年均中位 → 恐慌溢价补偿偏多" if (vs_med is not None and vs_med > 0) else "低于年均中位 → 波动平静",
                }
            )

    if market in ("ndx", "spy", "qqq"):
        uso = get_series(root, "USO")
        if uso and uso.bars:
            idx = _bar_index_lt(uso.bars, sig_day)
            if idx >= 0:
                c0 = float(uso.bars[idx].close)
                p20 = _pct(c0, float(uso.bars[idx - 20].close)) if idx >= 20 else None
                items.append(
                    {
                        "symbol": "USO",
                        "label": "原油 WTI · USO（开盘前）",
                        "date": uso.bars[idx].date.isoformat(),
                        "close": round(c0, 2),
                        "metric": f"20d {p20:+.2f}%" if p20 is not None else "—",
                        "tone": "bear" if (p20 is not None and p20 >= 12.0) else "neutral",
                        "note": "20日大涨 ≥ +12%（油价通胀冲击否决）" if (p20 is not None and p20 >= 12.0) else "油价波动处于常规区间",
                    }
                )

    # 昨日反向 ETF 名义做空成交占比 + Z20（严格开盘前 T-1 口径）
    us_short = _short_snapshot_before(root, sig_day, "us")
    mkt_short = (
        _short_snapshot_before(root, sig_day, market)
        if market in ("spy", "qqq")
        else us_short
    ) or us_short
    if mkt_short is not None:
        ratio_pct = mkt_short["ratio_pct"]
        z_local = mkt_short["z20"]
        z_us = us_short["z20"] if us_short is not None else z_local
        short_sym = "SHORT·SPY" if market == "spy" else "SHORT·QQQ" if market == "qqq" else "SHORT·US"
        short_label = (
            "昨日反向ETF做空占比 (SH+2×SDS)"
            if market == "spy"
            else "昨日反向ETF做空占比 (PSQ+2×QID)"
            if market == "qqq"
            else "昨日美股反向ETF做空占比"
        )
        if z_local is not None and z_us is not None and market in ("spy", "qqq"):
            metric_str = f"Z20 {z_local:+.2f} · 全美 {z_us:+.2f}"
        elif z_local is not None:
            metric_str = f"Z20 {z_local:+.2f}"
        else:
            metric_str = "—"
        ref_z = z_us if z_us is not None else z_local
        if ref_z is not None and ref_z >= 1.5:
            short_tone = "bull" if is_buy_signal else "bear"
            short_note = "做空拥挤 Z20 ≥ +1.5：买入侧为逼空燃料（保留不否决），卖出侧为放量激增共振"
        elif ref_z is not None and ref_z >= 1.0:
            short_tone = "bear"
            short_note = "昨日反向 ETF 做空放量 Z20 ≥ +1.0 → 触发卖出放量共振确认"
        else:
            short_tone = "neutral"
            short_note = "昨日反向 ETF 名义做空成交占比处于常规区间"
        items.append(
            {
                "symbol": short_sym,
                "label": short_label,
                "date": mkt_short["date"],
                "close": ratio_pct,
                "display": f"{ratio_pct:.2f}%",
                "z20": z_local,
                "us_z20": z_us,
                "metric": metric_str,
                "tone": short_tone,
                "note": short_note,
            }
        )

    # 昨日 Cboe ^SKEW 尾部期权偏度（严格开盘前 T-1 口径）
    skew = get_series(root, "^SKEW")
    if skew and skew.bars:
        idx = _bar_index_lt(skew.bars, sig_day)
        if idx >= 0:
            c0 = float(skew.bars[idx].close)
            d20 = round(c0 - float(skew.bars[idx - 20].close), 1) if idx >= 20 else None
            vetoed = c0 >= 145.0
            if vetoed:
                skew_metric = f"≥145 尾部否决" + (f" (20d {d20:+.1f})" if d20 is not None else "")
            else:
                skew_metric = (f"20d {d20:+.1f} · " if d20 is not None else "") + "警戒 145"
            items.append(
                {
                    "symbol": "^SKEW",
                    "label": "昨日尾部期权偏度 ^SKEW",
                    "date": skew.bars[idx].date.isoformat(),
                    "close": round(c0, 2),
                    "metric": skew_metric,
                    "tone": "bear" if vetoed else "neutral",
                    "note": (
                        "^SKEW ≥ 145：机构重度买远端暴跌 Put 保护（触发买入尾部否决）"
                        if vetoed
                        else "低于 145 尾部期权警戒线（未触发买入否决）"
                    ),
                }
            )

    if market in ("spy", "qqq"):
        from forecast_log.cross import STRETCH_S5_VETO, STRETCH_WEAK_VOL_Z20, stretch_vol_history

        tgt_sym = "QQQ" if market == "qqq" else "SPY"
        sv_days, s5_arr, vz_arr, _ = stretch_vol_history(root, tgt_sym)
        if sv_days:
            sv_pos = bisect_left(sv_days, sig_day) - 1
            if sv_pos >= 0 and math.isfinite(float(s5_arr[sv_pos])):
                s5_v = float(s5_arr[sv_pos])
                vz_v = float(vz_arr[sv_pos]) if math.isfinite(float(vz_arr[sv_pos])) else None
                veto_sv = vz_v is not None and s5_v >= STRETCH_S5_VETO and vz_v < STRETCH_WEAK_VOL_Z20
                hi_break = vz_v is not None and s5_v >= STRETCH_S5_VETO and vz_v >= STRETCH_WEAK_VOL_Z20
                items.append(
                    {
                        "symbol": f"{tgt_sym}·S5",
                        "label": f"昨日{tgt_sym}势能×冲量 (T-1)",
                        "date": sv_days[sv_pos].isoformat(),
                        "close": round(s5_v, 2),
                        "display": f"S5 {s5_v:+.2f}",
                        "z20": round(vz_v, 2) if vz_v is not None else None,
                        "metric": f"Vol Z20 {vz_v:+.2f}" if vz_v is not None else "—",
                        "tone": "bear" if veto_sv else "bull" if (hi_break or s5_v <= -1.25) else "neutral",
                        "note": (
                            "S5 ≥ +1.25 且 Vol Z20 < +0.8：高位无量虚涨耗竭（触发追高否决）"
                            if veto_sv
                            else "S5 ≥ +1.25 且 Vol Z20 ≥ +0.8：放量真突破接力（保留买点不否决）"
                            if hi_break
                            else "S5 ≤ -1.25：前5日深跌释放负势能（均值回归弹性充足）"
                            if s5_v <= -1.25
                            else "前5日无量纲涨幅与量能处于常规慢牛区间（未触发耗竭否决）"
                        ),
                    }
                )

    if market == "ssec":
        from forecast_log.china import (
            NATIONAL_TEAM_ETFS,
            SSEC_OVERSOLD_EXEMPT_S5,
            _norm_ssec_volume,
            national_team_etf_history,
            ssec_stretch_s5_history,
            ssec_volume_z20_history,
        )

        ssec_ser = get_series(root, "000001.SS")
        vol_z_hist = ssec_volume_z20_history(root)
        s5_hist = ssec_stretch_s5_history(root)
        if ssec_ser and ssec_ser.bars:
            idx_v = _bar_index_lt(ssec_ser.bars, mkt_day)
            if idx_v >= 0:
                b_v = ssec_ser.bars[idx_v]
                d_v = b_v.date.isoformat()
                nv0 = _norm_ssec_volume(b_v.volume)
                vz = vol_z_hist.get(d_v)
                s5_val = s5_hist.get(d_v)
                nv20_list = [
                    nv_k
                    for b_k in ssec_ser.bars[max(0, idx_v - 19) : idx_v + 1]
                    if b_k.is_closed and (nv_k := _norm_ssec_volume(b_k.volume)) is not None
                ]
                vs_avg20 = _pct(nv0, sum(nv20_list) / len(nv20_list)) if (nv0 and len(nv20_list) >= 10) else None
                vol_confirmed = vz is not None and vz >= 1.0
                ov_exempted = s5_val is not None and s5_val <= SSEC_OVERSOLD_EXEMPT_S5
                items.append(
                    {
                        "symbol": "SSEC·VOL",
                        "label": "昨日上证量能（T-1）",
                        "date": d_v,
                        "close": round(vz, 2) if vz is not None else 0.0,
                        "display": f"Z20 {vz:+.2f}" if vz is not None else "—",
                        "z20": round(vz, 2) if vz is not None else None,
                        "metric": (
                            f"较20d均量 {vs_avg20:+.1f}%"
                            if vs_avg20 is not None
                            else ("放量确认" if vol_confirmed else "常规量能")
                        ),
                        "tone": "bull" if (vol_confirmed or ov_exempted) else "neutral",
                        "note": (
                            "★ 触发本土放量买点共振（SSEC Vol Z20 ≥ +1.0 → 放行美股盘前买点）"
                            if vol_confirmed
                            else f"量能未超 +1.0，但昨日 S5 = {s5_val:+.2f} ≤ -1.25 触发缩量地量坑豁免（放行买点）"
                            if ov_exempted
                            else "未达 +1.0 放量门槛（拦截缩量一日游，仅深跌地量坑与国家队护盘豁免）"
                        ),
                    }
                )
                if s5_val is not None:
                    p5_ssec = _pct(float(b_v.close), float(ssec_ser.bars[idx_v - 5].close)) if idx_v >= 5 else None
                    items.append(
                        {
                            "symbol": "SSEC·S5",
                            "label": "昨日上证势能 S5（T-1）",
                            "date": d_v,
                            "close": round(s5_val, 2),
                            "display": f"S5 {s5_val:+.2f}",
                            "metric": f"5d {p5_ssec:+.2f}%" if p5_ssec is not None else ("深跌豁免" if ov_exempted else "常规势能"),
                            "tone": "bull" if ov_exempted else "neutral",
                            "note": (
                                "★ 触发深跌负势能地量豁免（S5 ≤ -1.25 → 豁免放量要求挽救黄金坑）"
                                if ov_exempted
                                else "未达 -1.25 深跌豁免线（维持 Vol Z20 ≥ +1.0 放量门槛）"
                            ),
                        }
                    )

        nt_hist = national_team_etf_history(root)
        if nt_hist:
            nt_days = sorted(nt_hist.keys())
            nt_pos = bisect_left(nt_days, mkt_day.isoformat()) - 1
            if nt_pos >= 0:
                rec = nt_hist[nt_days[nt_pos]]
                mz = rec.get("mean_z20")
                cnt = int(rec.get("active_count") or 0)
                yi = float(rec.get("total_rmb_yi") or 0.0)
                trig = bool(rec.get("triggered"))
                z_map = rec.get("etf_z20") or {}
                short_tags = {"510300.SS": "沪300", "510050.SS": "上证50", "510500.SS": "中证500", "159919.SZ": "深300"}
                sub_parts = [
                    f"{short_tags.get(sym, sym)} {z_map[sym]:+.2f}"
                    for sym, _ in NATIONAL_TEAM_ETFS
                    if sym in z_map
                ]
                items.append(
                    {
                        "symbol": "HUIJIN·ETF",
                        "label": "昨日四大宽基护盘（T-1）",
                        "date": rec["date"],
                        "close": round(yi, 2),
                        "display": f"{yi:.1f}亿",
                        "z20": round(float(mz), 2) if mz is not None else None,
                        "metric": (
                            f"均值 Z20 {float(mz):+.2f} ({cnt}只)"
                            if mz is not None
                            else f"{cnt}只有效"
                        ),
                        "tone": "bull" if trig else "neutral",
                        "note": (
                            ("★ 触发国家队宽基护盘买点（均值 Z20 ≥ +1.5）· " if trig else "未达 +1.5 护盘阈值 · ")
                            + (" / ".join(sub_parts) if sub_parts else "")
                        ),
                    }
                )

        for sym, lbl in (("ASHR", "夜盘沪深300 · ASHR"), ("FXI", "夜盘中国大盘 · FXI")):
            ser = get_series(root, sym)
            if ser and ser.bars:
                idx = _bar_index_lt(ser.bars, mkt_day)
                if idx >= 0:
                    c0 = float(ser.bars[idx].close)
                    p1 = _pct(c0, float(ser.bars[idx - 1].close)) if idx >= 1 else None
                    p5 = _pct(c0, float(ser.bars[idx - 5].close)) if idx >= 5 else None
                    p20 = _pct(c0, float(ser.bars[idx - 20].close)) if idx >= 20 else None
                    m_parts = []
                    if p1 is not None:
                        m_parts.append(f"1d {p1:+.2f}%")
                    if p5 is not None:
                        m_parts.append(f"5d {p5:+.2f}%")
                    items.append(
                        {
                            "symbol": sym,
                            "label": lbl,
                            "date": ser.bars[idx].date.isoformat(),
                            "close": round(c0, 2),
                            "metric": " · ".join(m_parts) if m_parts else "—",
                            "tone": "bull" if (p1 is not None and p1 > 0) else "bear" if (p1 is not None and p1 < 0) else "neutral",
                            "note": (
                                f"20d {p20:+.2f}% · 隔夜海外中国资产风向标（观察参考）"
                                if p20 is not None
                                else "隔夜海外中国资产风向标（观察参考）"
                            ),
                        }
                    )

        cny = get_series(root, "CNY=X")
        if cny and cny.bars:
            idx = _bar_index_lt(cny.bars, mkt_day)
            if idx >= 0:
                c0 = float(cny.bars[idx].close)
                p5 = _pct(c0, float(cny.bars[idx - 5].close)) if idx >= 5 else None
                p20 = _pct(c0, float(cny.bars[idx - 20].close)) if idx >= 20 else None
                deprec = p20 is not None and p20 > 0
                m_parts = []
                if p5 is not None:
                    m_parts.append(f"5d {p5:+.2f}%")
                if p20 is not None:
                    m_parts.append(f"20d {p20:+.2f}%")
                items.append(
                    {
                        "symbol": "CNY=X",
                        "label": "美元兑人民币 · USD/CNY",
                        "date": cny.bars[idx].date.isoformat(),
                        "close": round(c0, 4),
                        "display": f"{c0:.4f}",
                        "metric": " · ".join(m_parts) if m_parts else "—",
                        "tone": "bear" if deprec else "bull" if (p20 is not None and p20 < 0) else "neutral",
                        "note": (
                            "20日上行（人民币贬值通道 → 触发卖出汇率共振项）"
                            if deprec
                            else "20日下行（人民币升值 → 外资汇率环境偏多）"
                        ),
                    }
                )

    return items


def _calendar_as_of(root: Path, sig_day: date) -> list[dict[str, Any]]:
    cal = events.load(root)
    if not cal:
        return []
    out: list[dict[str, Any]] = []
    for key, label in (("cpi", "CPI 通胀"), ("nfp", "NFP 非农"), ("fomc", "FOMC 决议")):
        days_list = cal.get(key) or []
        dist = events.days_to_next(days_list, sig_day)
        next_dt = next((d.isoformat() for d in days_list if d >= sig_day), None)
        status = "常规期"
        active_kind = ""
        if dist <= 3 and key == "cpi":
            status = "买入触发窗口 (0-3d)"
            active_kind = "trigger"
        elif 3 <= dist <= 7 and key == "nfp":
            status = "买入触发窗口 (3-7d)"
            active_kind = "trigger"
        elif dist == 0 and key == "fomc":
            status = "FOMC 决议日（观察）"
            active_kind = ""
        out.append(
            {
                "key": key,
                "label": label,
                "next_date": next_dt,
                "days_away": int(dist) if dist < 900 else None,
                "status": status,
                "active_kind": active_kind,
            }
        )
    return out


def _llm_labels_on_day(root: Path, day_iso: str) -> dict[str, Any]:
    from forecast_log import inefficiency
    from forecast_log.db import load_news_labels

    ds_rec: dict[str, Any] | None = None
    qw_rec: dict[str, Any] | None = None

    # 优先读取 `inefficiency-v2`（四大定价偏差与被迫交易归因），无记录时自动兼容映射旧版历史行
    rows = load_news_labels(root, as_of=day_iso)
    for target_pv in (inefficiency.PROMPT_VERSION, surprise.PROMPT_VERSION, news_labels.PROMPT_VERSION):
        for row in rows:
            if row["prompt_version"] != target_pv:
                continue
            model_l = str(row.get("model") or "").lower()
            norm = inefficiency.normalize_label_record(day_iso, row)
            norm["veto"] = bool(norm.get("structural_alert"))
            norm["size_multiplier"] = float(norm.get("size_haircut", 1.0))
            if "qwen" in model_l:
                if qw_rec is None:
                    qw_rec = norm
            else:
                if ds_rec is None:
                    ds_rec = norm

    return {"deepseek": ds_rec, "qwen": qw_rec}


import json  # noqa: E402


def _news_on_day(root: Path, sig_day: date, market: str, mkt_day: date, limit: int = 10) -> dict[str, Any]:
    target_days = [sig_day]
    if market == "ssec" and mkt_day != sig_day:
        target_days.append(mkt_day)

    raw_docs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for d in target_days:
        rec = get_news_fetch(root, d)
        if not rec or not rec.get("documents"):
            continue
        src_default = str(rec.get("source") or "")
        for doc in rec["documents"]:
            title = str(doc.get("title") or "").strip()
            if not title:
                continue
            domain = str(doc.get("domain") or "")
            if "wikipedia.org" in domain.lower() and len(title) < 36 and "." not in title:
                continue
            key = title.lower()
            if key in seen:
                continue
            seen.add(key)
            hits = [name for name, pat in keywords.COMPILED.items() if pat.search(title)]
            off_hits = [h for h in hits if h in keywords.RISK_OFF]
            on_hits = [h for h in hits if h in keywords.RISK_ON]
            sentiment = (
                "risk-off"
                if off_hits and not on_hits
                else "risk-on"
                if on_hits and not off_hits
                else "mixed"
                if off_hits and on_hits
                else "neutral"
            )
            domain = str(doc.get("domain") or "")
            is_fin = any(k in domain.lower() for k in ("wsj", "cnbc", "yahoo", "federalreserve", "sec.gov", "reuters", "bloomberg"))
            relevance = (3 if is_fin else 0) + len(hits) * 2
            raw_docs.append(
                {
                    "as_of": d.isoformat(),
                    "title": title,
                    "url": str(doc.get("url") or ""),
                    "domain": domain or src_default,
                    "tags": hits[:4],
                    "sentiment": sentiment,
                    "_rel": relevance,
                }
            )

    all_titles = [d["title"] for d in raw_docs]
    kw_scan = keywords.scan(all_titles) if all_titles else {"items": 0, "hits": [], "risk_off_hits": [], "risk_on_hits": []}
    raw_docs.sort(key=lambda x: x["_rel"], reverse=True)
    top_items = [{k: v for k, v in item.items() if k != "_rel"} for item in raw_docs[:limit]]

    return {
        "as_of": sig_day.isoformat(),
        "total_count": len(raw_docs),
        "keywords": {
            "risk_off_hits": kw_scan.get("risk_off_hits") or [],
            "risk_on_hits": kw_scan.get("risk_on_hits") or [],
            "hits": (kw_scan.get("hits") or [])[:8],
        },
        "llm": _llm_labels_on_day(root, sig_day.isoformat()),
        "items": top_items,
    }


def load_signal_detail(
    root: Path,
    market: str,
    date_str: str,
    us_date_str: str | None = None,
    fetch_poly: bool = True,
) -> dict[str, Any] | None:
    """加载单个信号日（`date_str`）的全部参考依据、当日新闻与 Polymarket 赔率。"""
    from forecast_log.stock_signals import compute_stock_forecast, resolve_any_stock_slug

    stock_slug = resolve_any_stock_slug(market)
    if stock_slug is not None:
        try:
            mkt_day = date.fromisoformat(str(date_str)[:10])
        except ValueError:
            return None
        doc = compute_stock_forecast(root, stock_slug, auto_fetch=False)
        d_iso = mkt_day.isoformat()
        times = doc.get("time") or []
        idx = bisect_left(times, d_iso)
        if idx >= len(times) or times[idx] != d_iso:
            idx = len(times) - 1 if times else -1
        if idx < 0:
            return None
        us_iso = (us_date_str or (doc["us_date"][idx] if doc.get("us_date") else None) or d_iso)[:10]
        try:
            sig_day = date.fromisoformat(us_iso)
        except ValueError:
            sig_day = mkt_day
        ch = doc.get("champion") or {}
        p5 = ch["p_up_5d"][idx] if ch.get("p_up_5d") else None
        ptp = ch["p_tp_5d"][idx] if ch.get("p_tp_5d") else None
        stock_items = list((doc.get("day_details") or {}).get(d_iso) or [])
        factor_cutoff = min(mkt_day, sig_day + timedelta(days=1))
        macro_items = [
            it for it in _cross_factors_as_of(root, factor_cutoff, "spy", mkt_day, is_buy_signal=bool(ch.get("buy_flag", [0])[idx]))
            if it.get("symbol") in ("^TNX", "DX-Y.NYB", "HYG/TLT", "^VIX")
        ]
        return {
            "ok": True,
            "market": stock_slug,
            "market_date": d_iso,
            "signal_date": sig_day.isoformat(),
            "champion": {
                "model_version": ch.get("model_version"),
                "p_up_5d": p5,
                "p_tp_5d": ptp,
                "buy_flag": ch["buy_flag"][idx] if ch.get("buy_flag") else 0,
                "sell_flag": ch["sell_flag"][idx] if ch.get("sell_flag") else 0,
                "risk_wall": doc.get("risk_wall"),
            },
            "signal_row": {
                "score": doc["score"][idx],
                "threshold": doc["threshold"][idx],
                "sell_threshold": doc["sell_threshold"][idx],
                "entry": doc["entry"][idx],
                "entry_at": doc["entry_at"][idx],
                "base_close": doc["base_close"][idx],
                "close3": doc["close3"][idx],
                "close5": doc["close5"][idx],
                "outcome": doc["outcome"][idx],
                "hit3": doc["hit3"][idx],
            },
            "cross_factors": stock_items + macro_items,
            "macro_calendar": _calendar_as_of(root, sig_day),
            "news": _news_on_day(root, sig_day, "ssec", mkt_day),
            "polymarket": polymarket.load_polymarket_as_of(root, sig_day.isoformat(), allow_network=fetch_poly),
        }

    mkt = market if market in ("ndx", "spy", "qqq", "ssec") else "spy"
    try:
        mkt_day = date.fromisoformat(str(date_str)[:10])
    except ValueError:
        return None

    sig_iso = mkt_day.isoformat()
    sig_row: dict[str, Any] | None = None
    path = db_path(root)
    if path.is_file():
        conn = connect(path)
        try:
            row = conn.execute(
                "SELECT * FROM signals WHERE market = ? AND date = ?",
                (mkt, mkt_day.isoformat()),
            ).fetchone()
            if row is not None:
                sig_row = dict(row)
                if mkt == "ssec" and (us_date_str or row["us_date"]):
                    sig_iso = str(us_date_str or row["us_date"])[:10]
            if mkt == "ssec" and sig_iso != mkt_day.isoformat():
                us_row = conn.execute(
                    "SELECT score, threshold, sell_threshold FROM signals WHERE market = 'ndx' AND date > ? ORDER BY date ASC LIMIT 1",
                    (sig_iso,),
                ).fetchone() or conn.execute(
                    "SELECT score, threshold, sell_threshold FROM signals WHERE market = 'ndx' AND date = ?",
                    (sig_iso,),
                ).fetchone()
                if us_row is not None and sig_row is not None:
                    sig_row["score"] = us_row["score"]
                    sig_row["threshold"] = us_row["threshold"]
                    sig_row["sell_threshold"] = us_row["sell_threshold"]
        finally:
            conn.close()

    if mkt == "ssec" and us_date_str:
        sig_iso = str(us_date_str)[:10]

    try:
        sig_day = date.fromisoformat(sig_iso)
    except ValueError:
        sig_day = mkt_day

    # ssec 的 sig_day 是已收盘的美股日期 D_us（严格 < mkt_day），读取 <= D_us 的收盘等价于 < D_us + 1d
    factor_cutoff_day = min(mkt_day, sig_day + timedelta(days=1)) if mkt == "ssec" else sig_day

    from forecast_log.champion import get_day_prediction

    return {
        "ok": True,
        "market": mkt,
        "market_date": mkt_day.isoformat(),
        "signal_date": sig_day.isoformat(),
        "champion": get_day_prediction(root, mkt, mkt_day.isoformat()),
        "signal_row": {
            "score": round(float(sig_row["score"]), 4) if (sig_row and sig_row.get("score") is not None) else None,
            "threshold": round(float(sig_row["threshold"]), 4) if (sig_row and sig_row.get("threshold") is not None) else None,
            "sell_threshold": round(float(sig_row["sell_threshold"]), 4) if (sig_row and sig_row.get("sell_threshold") is not None) else None,
            "entry": round(float(sig_row["entry"]), 2) if (sig_row and sig_row.get("entry") is not None) else None,
            "entry_at": sig_row.get("entry_at") if sig_row else None,
            "base_close": round(float(sig_row["base_close"]), 2) if (sig_row and sig_row.get("base_close") is not None) else None,
            "close3": round(float(sig_row["close3"]), 2) if (sig_row and sig_row.get("close3") is not None) else None,
            "close5": round(float(sig_row["close5"]), 2) if (sig_row and sig_row.get("close5") is not None) else None,
            "outcome": sig_row.get("outcome") if sig_row else None,
            "hit3": sig_row.get("hit3") if sig_row else None,
        },
        "cross_factors": _cross_factors_as_of(
            root,
            factor_cutoff_day,
            mkt,
            mkt_day,
            is_buy_signal=bool(sig_row and sig_row.get("flag")),
        ),
        "macro_calendar": _calendar_as_of(root, sig_day),
        "news": _news_on_day(root, sig_day, mkt, mkt_day),
        "polymarket": polymarket.load_polymarket_as_of(root, sig_day.isoformat(), allow_network=fetch_poly),
    }
