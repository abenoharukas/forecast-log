"""信号箭头逐日溯源面板数据聚合（`GET /api/signal-detail`）。

针对任意一个 BUY / SELL 信号箭头，按严格无未来函数口径（`<= signal_date`）汇总：
1. 跨资产定量因子与本土过滤指标快照（`^TNX`、`DX-Y.NYB`、`HYG/TLT`、`^VIX` 及 QQQ/A股均线跳空）
2. 宏观事件日历倒计时窗口（当日距下一次 `CPI`、`NFP`、`FOMC` 天数及窗口状态）
3. 当日参考新闻列表（按财经/宏观相关性优先排序）、风险/利好关键字命中及 DeepSeek × Qwen 历史打分
4. Polymarket 预测市场截至信号当日收盘（`21:15 UTC`）的隐含赔率与 24h 变化
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from datetime import date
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
    items: list[dict[str, Any]] = []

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
        shy = get_series(root, "SHY")
        if shy and shy.bars:
            idx = _bar_index_lt(shy.bars, sig_day)
            if idx >= 0:
                c0 = float(shy.bars[idx].close)
                p20 = _pct(c0, float(shy.bars[idx - 20].close)) if idx >= 20 else None
                items.append(
                    {
                        "symbol": "SHY",
                        "label": "1–3Y 短债 · 加息/降息定价（开盘前）",
                        "date": shy.bars[idx].date.isoformat(),
                        "close": round(c0, 2),
                        "metric": f"20d {p20:+.2f}%" if p20 is not None else "—",
                        "tone": "bear" if (p20 is not None and p20 <= -0.5) else "bull" if (p20 is not None and p20 >= 0.5) else "neutral",
                        "note": (
                            "20日跌 ≥ 0.5%（加息/紧缩定价否决）"
                            if (p20 is not None and p20 <= -0.5)
                            else "20日涨 ≥ 0.5%（降息/宽松定价催化）"
                            if (p20 is not None and p20 >= 0.5)
                            else "政策利率预期平稳"
                        ),
                    }
                )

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

        gold = get_series(root, "GC=F")
        if gold and gold.bars:
            idx = _bar_index_lt(gold.bars, sig_day)
            if idx >= 0:
                c0 = float(gold.bars[idx].close)
                p20 = _pct(c0, float(gold.bars[idx - 20].close)) if idx >= 20 else None
                items.append(
                    {
                        "symbol": "GC=F",
                        "label": "黄金期货 · GC=F（开盘前）",
                        "date": gold.bars[idx].date.isoformat(),
                        "close": round(c0, 2),
                        "metric": f"20d {p20:+.2f}%" if p20 is not None else "—",
                        "tone": "bear" if (p20 is not None and p20 >= 8.0) else "neutral",
                        "note": "20日大涨 ≥ +8%（避险/通胀压力否决）" if (p20 is not None and p20 >= 8.0) else "贵金属波动温和",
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
        elif ref_z is not None and ref_z >= 0.5:
            short_tone = "bear"
            short_note = "昨日反向 ETF 做空放量 Z20 ≥ +0.5 → 触发卖出放量共振确认"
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
        etf_sym = "SPY" if market == "spy" else "QQQ"
        etf = get_series(root, etf_sym)
        if etf and etf.bars:
            idx = _bar_index_lt(etf.bars, sig_day)
            if idx >= 19:
                c0 = float(etf.bars[idx].close)
                ma20 = sum(float(b.close) for b in etf.bars[idx - 19 : idx + 1]) / 20.0
                diff_ma = _pct(c0, ma20)
                items.append(
                    {
                        "symbol": f"{etf_sym}·MA20",
                        "label": f"{etf_sym} 20日均线位置（开盘前）",
                        "date": etf.bars[idx].date.isoformat(),
                        "close": round(ma20, 2),
                        "metric": f"偏离 {diff_ma:+.2f}%" if diff_ma is not None else "—",
                        "tone": "bull" if (diff_ma or 0) >= 0 else "bear",
                        "note": "前收盘站上 20 日均线" if (diff_ma or 0) >= 0 else "前收盘跌破 20 日均线（可选趋势否决）",
                    }
                )
    elif market == "ssec":
        ssec = get_series(root, "000001.SS")
        if ssec and ssec.bars:
            idx = _bar_index_le(ssec.bars, mkt_day)
            if idx >= 19:
                c0 = float(ssec.bars[idx].close)
                ma20 = sum(float(b.close) for b in ssec.bars[idx - 19 : idx + 1]) / 20.0
                diff_ma = _pct(c0, ma20)
                items.append(
                    {
                        "symbol": "SSEC·MA20",
                        "label": "上证 20日均线位置",
                        "date": ssec.bars[idx].date.isoformat(),
                        "close": round(ma20, 2),
                        "metric": f"偏离 {diff_ma:+.2f}%" if diff_ma is not None else "—",
                        "tone": "bull" if (diff_ma or 0) >= 0 else "bear",
                        "note": "站上 20 日均线" if (diff_ma or 0) >= 0 else "低于 20 日均线（可选趋势否决）",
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
            status = "决议日否决窗口"
            active_kind = "veto"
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
    from forecast_log.db import load_news_labels

    ds_rec: dict[str, Any] | None = None
    qw_rec: dict[str, Any] | None = None
    env = merged_env(root)
    qw_model = env.get("QWEN_MODEL") or "qwen3.8-flash"
    qw_slug = news_ab.slug_of(qw_model)

    for row in load_news_labels(root, as_of=day_iso):
        pv = row["prompt_version"]
        lbl = row["label"]
        if pv == surprise.PROMPT_VERSION and ds_rec is None:
            sur = str(lbl.get("surprise") or "none")
            direc = str(lbl.get("direction") or "ambiguous")
            ds_rec = {
                "model": row["model"] or "deepseek-chat",
                "surprise": sur,
                "direction": direc,
                "category": str(lbl.get("category") or ""),
                "evidence": str(lbl.get("evidence") or ""),
                "veto": sur == "strong" and direc == "bearish",
                "boost": sur == "strong" and direc == "bullish",
            }
        elif pv == news_labels.PROMPT_VERSION and (row["model"] == qw_slug or "qwen" in row["model"]):
            sev = float(lbl.get("severity") or 0.0)
            qw_rec = {
                "model": row["model"] or qw_model,
                "regime": str(lbl.get("regime") or "neutral"),
                "severity": round(sev, 3),
                "size_multiplier": news_labels.size_multiplier(sev),
                "veto": sev >= 0.6,
                "note": str(lbl.get("note") or ""),
            }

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

    return {
        "ok": True,
        "market": mkt,
        "market_date": mkt_day.isoformat(),
        "signal_date": sig_day.isoformat(),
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
            sig_day,
            mkt,
            mkt_day,
            is_buy_signal=bool(sig_row and sig_row.get("flag")),
        ),
        "macro_calendar": _calendar_as_of(root, sig_day),
        "news": _news_on_day(root, sig_day, mkt, mkt_day),
        "polymarket": polymarket.load_polymarket_as_of(root, sig_day.isoformat(), allow_network=fetch_poly),
    }
