"""Strictly causal (zero-leakage) backtest of US post-market / pre-market data for SPY & QQQ.

Timeline for signal at index `i` (day D = times[i]):
- `entry_at[i]` = day D regular open (09:30 ET), `base_close[i]` = open[i].
- Known BEFORE day D 09:30 ET open:
  1. `prev_post_ret`: day D-1 after-hours (16:00-20:00 ET on D-1) vs day D-1 regular close.
  2. `curr_pre_ret`:  day D pre-market (04:00-09:30 ET on D) vs day D-1 regular close.
- Target: `outcome[i]` = (close5[i] > open[i]) for BUY; (close5[i] < open[i]) for SELL.
"""
from __future__ import annotations

import json
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from forecast_log.artifacts_db import load_cross_market

ROOT = Path(__file__).resolve().parents[1]
NY = ZoneInfo("America/New_York")


def fetch_1h_prepost(symbol: str, range_str: str = "2y") -> dict:
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?interval=1h&range={range_str}&includePrePost=true"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "forecast-log"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.load(resp)


def extract_daily_prepost(payload: dict) -> dict[str, dict[str, float]]:
    res = payload["chart"]["result"][0]
    stamps = res.get("timestamp") or []
    q = res["indicators"]["quote"][0]
    closes = q.get("close") or []
    opens = q.get("open") or [None] * len(stamps)

    by_day: dict[str, dict[str, list[tuple[int, float, float | None]]]] = {}
    for ts, c, o in zip(stamps, closes, opens):
        if ts is None or c is None or c <= 0:
            continue
        dt = datetime.fromtimestamp(int(ts), NY)
        day = dt.date().isoformat()
        hm = (dt.hour, dt.minute)
        bucket = by_day.setdefault(day, {"pre": [], "reg": [], "post": []})
        o_val = float(o) if (o is not None and o > 0) else None
        if (4, 0) <= hm < (9, 30):
            bucket["pre"].append((int(ts), float(c), o_val))
        elif (9, 30) <= hm < (16, 0):
            bucket["reg"].append((int(ts), float(c), o_val))
        elif (16, 0) <= hm <= (20, 0):
            bucket["post"].append((int(ts), float(c), o_val))

    out: dict[str, dict[str, float]] = {}
    for day, b in sorted(by_day.items()):
        row: dict[str, float] = {}
        if b["pre"]:
            row["pre_last"] = b["pre"][-1][1]
        if b["reg"]:
            row["reg_open"] = b["reg"][0][2] or b["reg"][0][1]
            row["reg_close"] = b["reg"][-1][1]
        if b["post"]:
            row["post_last"] = b["post"][-1][1]
        if row:
            out[day] = row
    return out


def _corr(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 10:
        return None
    a = np.array(xs, dtype=float)
    b = np.array(ys, dtype=float)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _win_rate(hits: list[int]) -> str:
    if not hits:
        return "— (n=0)"
    return f"{sum(hits) / len(hits) * 100:.1f}% (n={len(hits)})"


def analyze_market(mkt: str, symbol: str) -> None:
    print(f"\n==================== {mkt.upper()} ({symbol}) [严格零未来数据] ====================")
    data = load_cross_market(ROOT, mkt)
    if not data:
        print("No local data")
        return

    times: list[str] = data["time"]
    opens: list[float | None] = data["open"]
    closes: list[float] = data["close"]
    base_closes: list[float | None] = data["base_close"]
    close5s: list[float | None] = data["close5"]
    outcomes: list[int | None] = data["outcome"]
    champ = data.get("champion") or {}
    buy_flags: list[int] = champ.get("buy_flag") or [0] * len(times)
    sell_flags: list[int] = champ.get("sell_flag") or [0] * len(times)
    p_up: list[float | None] = champ.get("p_up_5d") or [None] * len(times)

    pp = extract_daily_prepost(fetch_1h_prepost(symbol, "2y"))

    rows = []
    for i in range(1, len(times) - 5):
        d_prev, d = times[i - 1], times[i]
        c_prev = closes[i - 1]
        o_d = opens[i]
        base_c = base_closes[i]
        c_5 = close5s[i]
        out = outcomes[i]
        if c_prev is None or o_d is None or base_c is None or c_5 is None or out is None:
            continue

        r_prev = pp.get(d_prev)
        r_d = pp.get(d)
        if not (r_prev and "post_last" in r_prev and r_d and "pre_last" in r_d):
            continue

        reg_c_prev = r_prev.get("reg_close") or c_prev
        prev_post_ret = r_prev["post_last"] / reg_c_prev - 1.0  # D-1 盘后 (16:00-20:00 ET)
        curr_pre_ret = r_d["pre_last"] / c_prev - 1.0           # D 盘前 (04:00-09:30 ET)
        open_gap = o_d / c_prev - 1.0                           # D 正股开盘跳空
        fwd_5d_from_open = c_5 / base_c - 1.0                   # D 开盘买入到第5天收盘
        sell_hit = 1 if c_5 < base_c else 0

        rows.append({
            "d": d,
            "prev_post": prev_post_ret,
            "curr_pre": curr_pre_ret,
            "gap": open_gap,
            "fwd5": fwd_5d_from_open,
            "buy": buy_flags[i],
            "sell": sell_flags[i],
            "p_up": p_up[i],
            "buy_hit": out,
            "sell_hit": sell_hit,
        })

    print(f"有效样本天数: {len(rows)} 天")
    print(f"  - 上日盘后 vs 今日开盘跳空 相关系数: {_corr([r['prev_post'] for r in rows], [r['gap'] for r in rows]):.3f}")
    print(f"  - 今日盘前 vs 今日开盘跳空 相关系数: {_corr([r['curr_pre'] for r in rows], [r['gap'] for r in rows]):.3f}")
    print(f"  - 上日盘后 vs 今日开盘起5d收益 相关系数: {_corr([r['prev_post'] for r in rows], [r['fwd5'] for r in rows]):.3f}")
    print(f"  - 今日盘前 vs 今日开盘起5d收益 相关系数: {_corr([r['curr_pre'] for r in rows], [r['fwd5'] for r in rows]):.3f}")

    base_all = [r["buy_hit"] for r in rows if r["buy"] == 1] + [r["sell_hit"] for r in rows if r["sell"] == 1]
    veto_post = [r["buy_hit"] for r in rows if r["buy"] == 1 and r["prev_post"] >= 0] + [r["sell_hit"] for r in rows if r["sell"] == 1 and r["prev_post"] <= 0]
    veto_pre = [r["buy_hit"] for r in rows if r["buy"] == 1 and r["curr_pre"] >= 0] + [r["sell_hit"] for r in rows if r["sell"] == 1 and r["curr_pre"] <= 0]
    div_post = [r["buy_hit"] for r in rows if r["buy"] == 1 and r["prev_post"] < 0] + [r["sell_hit"] for r in rows if r["sell"] == 1 and r["prev_post"] > 0]
    div_pre = [r["buy_hit"] for r in rows if r["buy"] == 1 and r["curr_pre"] < 0] + [r["sell_hit"] for r in rows if r["sell"] == 1 and r["curr_pre"] > 0]

    print(f"  - Baseline V5 (BUY+SELL): {_win_rate(base_all)}")
    print(f"  - 仅在【上日盘后同向】时出手: {_win_rate(veto_post)}  (背离时胜率: {_win_rate(div_post)})")
    print(f"  - 仅在【今日盘前同向】时出手: {_win_rate(veto_pre)}  (背离时胜率: {_win_rate(div_pre)})")

    k_buy = sum(1 for r in rows if r["buy"] == 1)
    base_buy = [r["buy_hit"] for r in rows if r["buy"] == 1]
    print(f"  - Baseline BUY only (n={k_buy}): {_win_rate(base_buy)}")
    for w in (2.0, 5.0):
        ranked_post = sorted(rows, key=lambda r: (r["p_up"] or 0.5) + w * r["prev_post"], reverse=True)[:k_buy]
        ranked_pre = sorted(rows, key=lambda r: (r["p_up"] or 0.5) + w * r["curr_pre"], reverse=True)[:k_buy]
        print(f"  - 同出手次数(n={k_buy}) + 上日盘后加权(w={w}): {_win_rate([r['buy_hit'] for r in ranked_post])}")
        print(f"  - 同出手次数(n={k_buy}) + 今日盘前加权(w={w}): {_win_rate([r['buy_hit'] for r in ranked_pre])}")


if __name__ == "__main__":
    for mkt, sym in (("spy", "SPY"), ("qqq", "QQQ")):
        analyze_market(mkt, sym)
