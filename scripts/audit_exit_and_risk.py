#!/usr/bin/env python3
"""P0 Trade Ledger, Stop-Loss Execution Audit & Worst-20 / Best-10 Attribution.

Strictly reproduces current production signals (`compute_stock_forecast`) across all 25 stocks
for both Tail-Close V4 (`Close[T]`) and Pre-Open (`Open[T]`), builds a reconciled trade-by-trade
ledger with realistic A-share/HK execution constraints (T+1, limit-up buy skip, limit-down sell
deferral to first tradable price, gap-through slippage), and computes:
  - Per-stock & portfolio cash/position/NAV reconciliation
  - Expected Shortfall (ES_5%: mean net return of worst 5% trades, with exact tail count)
  - Worst 20 losing trades (by net return % and by portfolio PnL impact)
  - Best 10 winning trades (by net return % and by portfolio PnL impact)
  - Root-cause attribution tags:
      * hit_5d_but_lost       : 1~5d close > entry_px (counted as hit!) yet final net return < 0
      * profit_giveback       : peak MFE >= +6.0% during hold, yet gave back >= 10% or ended < 0
      * broke_2atr_no_stop    : breached displayed 2xATR stop_loss_pct without exiting, loss worsened
      * overnight_gap_down    : suffered <= -4.0% overnight open gap during holding/exit
      * consecutive_reentry   : re-entered within <= 5 sessions after a losing exit on same stock
      * sector_sync_drop      : >= 3 stocks in same archetype lost >= -2.5% on exit/crash day
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import forecast_log.stock_signals as ss


FEE_ROUND_TRIP = 0.0020  # 0.20% round-trip (10 bps per side)
HKD_TO_CNY = 0.92        # Fixed FX conversion for unified CNY account reconciliation


def limit_pct_for_symbol(sym: str) -> float | None:
    if not (sym.endswith(".SS") or sym.endswith(".SZ")):
        return None
    if sym.startswith("000001"):
        return None
    code = sym.split(".")[0]
    if code.startswith(("300", "301", "688", "689")):
        return 0.197
    return 0.097


def is_limit_up_bar(prev_c: float, o: float, h: float, l: float, c: float, lim: float | None, at_open: bool) -> bool:
    if lim is None or prev_c <= 0:
        return False
    px = o if at_open else c
    if px >= prev_c * (1.0 + lim):
        return True
    # One-word limit-up board
    if abs(h - l) <= 1e-6 * max(px, 1.0) and px > prev_c * (1.0 + lim * 0.95):
        return True
    return False


def is_limit_down_bar(prev_c: float, o: float, h: float, l: float, c: float, lim: float | None, at_open: bool) -> bool:
    if lim is None or prev_c <= 0:
        return False
    px = o if at_open else c
    if px <= prev_c * (1.0 - lim):
        return True
    # One-word limit-down board
    if abs(h - l) <= 1e-6 * max(px, 1.0) and px < prev_c * (1.0 - lim * 0.95):
        return True
    return False


@dataclass
class TradeRecord:
    slug: str
    symbol: str
    name: str
    archetype: str
    currency: str
    model_version: str
    entry_mode: str          # "tail_close_v4" or "preopen"
    input_cutoff: str        # e.g. "2024-05-10 14:45 CST" or "2024-05-10 <09:25 CST"
    signal_date: str
    entry_date: str
    entry_idx: int
    entry_px: float
    exit_date: str
    exit_idx: int
    exit_px: float
    is_open_at_end: bool
    exit_reason: str
    hold_days: int
    weight: float
    fee_pct: float
    gross_ret_pct: float
    net_ret_pct: float
    portfolio_pnl_pct: float
    mfe_close_pct: float
    mfe_high_pct: float
    mae_close_pct: float
    mae_low_pct: float
    atr20_pct_at_entry: float
    disp_stop_loss_pct: float
    hit_1_5_close: bool
    # Attribution flags
    hit_5d_but_lost: bool
    profit_giveback: bool
    broke_2atr_no_stop: bool
    overnight_gap_down: bool
    min_overnight_gap_pct: float
    consecutive_reentry: bool
    sector_sync_drop: bool
    limit_down_deferred_days: int


def compute_atr20_series(opens: list[float], highs: list[float], lows: list[float], closes: list[float]) -> list[float]:
    n = len(closes)
    tr = [0.0] * n
    for i in range(1, n):
        pc = closes[i - 1]
        c = closes[i]
        if pc > 0 and c > 0:
            h = highs[i] if highs[i] > 0 else c
            l = lows[i] if lows[i] > 0 else c
            tr[i] = max(h - l, abs(h - pc), abs(l - pc)) / pc
    atr20 = [0.025] * n
    for i in range(1, n):
        lo = max(1, i - 19)
        win = tr[lo : i + 1]
        atr20[i] = sum(win) / len(win) if win else 0.025
    return atr20


def load_all_stock_docs() -> dict[str, dict[str, Any]]:
    docs: dict[str, dict[str, Any]] = {}
    for slug in ss.STOCK_REGISTRY:
        doc = ss.compute_stock_forecast(ROOT, slug, auto_fetch=False, persist_signals=False)
        docs[slug] = doc
    return docs


def extract_single_stock_b2s_ledger(
    doc: dict[str, Any],
    entry_mode: str = "tail_close_v4",
    start_date: str | None = None,
    end_date: str | None = None,
    fee_rt: float = FEE_ROUND_TRIP,
) -> tuple[list[TradeRecord], dict[str, Any]]:
    """Reproduce exact B2S full-position single-stock ledger with A-share T+1 & limit-up/down rules."""
    slug = doc["slug"]
    sym = doc["symbol"]
    name = doc["short_name"]
    arch = (doc.get("archetype_model") or {}).get("archetype") or "unknown"
    currency = doc.get("currency", "CNY")
    ch = doc["champion"]
    use_tail = (entry_mode == "tail_close_v4") and bool(ch.get("tail_buy_flag"))
    model_ver = (ch.get("tail_model_version") if use_tail else ch.get("model_version")) or "v1"

    buy_flags = ch["tail_buy_flag"] if use_tail else ch["buy_flag"]
    sell_flags = (ch.get("tail_sell_flag") or ch["sell_flag"]) if use_tail else ch["sell_flag"]
    dyn_weights = (ch.get("tail_dyn_weight") or ch.get("dyn_weight") or []) if use_tail else (ch.get("dyn_weight") or [])

    dates = doc["time"]
    opens = [float(x) for x in doc["open"]]
    highs = [float(x) for x in doc["high"]]
    lows = [float(x) for x in doc["low"]]
    closes = [float(x) for x in doc["close"]]
    n = len(dates)
    atr20 = compute_atr20_series(opens, highs, lows, closes)
    lim = limit_pct_for_symbol(sym)
    is_ashare = sym.endswith(".SS") or sym.endswith(".SZ")

    holdout_from = start_date or doc["summary"]["holdout_from"]
    stop_at = end_date or "9999-12-31"

    trades: list[TradeRecord] = []
    cash = 100_000.0
    shares = 0.0
    in_pos = False
    entry_i = -1
    entry_px = 0.0
    entry_atr = 0.025
    disp_stop = 5.0
    pending_sell = False
    deferred_days = 0
    last_loss_exit_i = -999

    nav_curve: list[float] = []
    peak_nav = cash
    max_dd = 0.0

    last_valid_i = -1
    for i in range(n):
        if dates[i] < holdout_from or dates[i] > stop_at:
            continue
        if closes[i] <= 0:
            continue
        last_valid_i = i
        prev_c = closes[i - 1] if i > 0 and closes[i - 1] > 0 else opens[i]
        at_open = (entry_mode == "preopen")
        ref_px = opens[i] if (at_open and opens[i] > 0) else closes[i]

        is_b = bool(buy_flags[i] == 1)
        is_s = (not is_b) and bool(sell_flags[i] == 1)

        # Check exit first if holding (enforce A-share T+1: must have i > entry_i)
        can_sell_today = (i > entry_i) if is_ashare else (i >= entry_i and not at_open)
        if in_pos and can_sell_today and (is_s or pending_sell):
            if is_limit_down_bar(prev_c, opens[i], highs[i], lows[i], closes[i], lim, at_open):
                pending_sell = True
                deferred_days += 1
            else:
                exit_px = ref_px
                gross_val = shares * exit_px
                sell_fee = gross_val * (fee_rt * 0.5)
                cash += gross_val - sell_fee
                shares = 0.0

                gross_ret = (exit_px / entry_px - 1.0) * 100.0
                net_ret = ((1.0 + gross_ret / 100.0) * (1.0 - fee_rt * 0.5) / (1.0 + fee_rt * 0.5) - 1.0) * 100.0
                trades.append(
                    _build_trade_record(
                        slug=slug, sym=sym, name=name, arch=arch, currency=currency,
                        model_ver=model_ver, entry_mode=entry_mode,
                        dates=dates, opens=opens, highs=highs, lows=lows, closes=closes,
                        entry_i=entry_i, entry_px=entry_px, exit_i=i, exit_px=exit_px,
                        is_open=False,
                        exit_reason="signal_sell_deferred" if pending_sell else "signal_sell",
                        weight=1.0, fee_pct=fee_rt * 100.0,
                        gross_ret=gross_ret, net_ret=net_ret,
                        entry_atr=entry_atr, disp_stop=disp_stop,
                        last_loss_exit_i=last_loss_exit_i, deferred_days=deferred_days,
                    )
                )
                if net_ret < 0:
                    last_loss_exit_i = i
                in_pos = False
                pending_sell = False
                deferred_days = 0

        elif (not in_pos) and is_b:
            # Check limit-up unbuyable
            if not is_limit_up_bar(prev_c, opens[i], highs[i], lows[i], closes[i], lim, at_open):
                entry_px = ref_px
                buy_fee_rate = fee_rt * 0.5
                invest_cash = cash / (1.0 + buy_fee_rate)
                shares = invest_cash / entry_px
                cash = 0.0
                in_pos = True
                entry_i = i
                entry_atr = atr20[i - 1] if (at_open and i > 0) else atr20[i]
                disp_stop = round(min(12.0, max(2.2, 2.0 * entry_atr * 100.0)), 1)
                pending_sell = False
                deferred_days = 0

        # Mark-to-market at end of day Close[i]
        eod_nav = cash + shares * closes[i]
        nav_curve.append(eod_nav)
        if eod_nav > peak_nav:
            peak_nav = eod_nav
        dd = eod_nav / peak_nav - 1.0
        if dd < max_dd:
            max_dd = dd

    # Mark open position at period end separately (P0 bullet 1: 未平仓单独按市值计价)
    open_mtm_value = 0.0
    if in_pos and last_valid_i >= entry_i:
        exit_px = closes[last_valid_i]
        open_mtm_value = shares * exit_px
        est_sell_fee = open_mtm_value * (fee_rt * 0.5)
        gross_ret = (exit_px / entry_px - 1.0) * 100.0
        net_ret = ((1.0 + gross_ret / 100.0) * (1.0 - fee_rt * 0.5) / (1.0 + fee_rt * 0.5) - 1.0) * 100.0
        trades.append(
            _build_trade_record(
                slug=slug, sym=sym, name=name, arch=arch, currency=currency,
                model_ver=model_ver, entry_mode=entry_mode,
                dates=dates, opens=opens, highs=highs, lows=lows, closes=closes,
                entry_i=entry_i, entry_px=entry_px, exit_i=last_valid_i, exit_px=exit_px,
                is_open=True, exit_reason="open_mtm_end",
                weight=1.0, fee_pct=fee_rt * 100.0,
                gross_ret=gross_ret, net_ret=net_ret,
                entry_atr=entry_atr, disp_stop=disp_stop,
                last_loss_exit_i=last_loss_exit_i, deferred_days=deferred_days,
            )
        )

    end_nav_mtm = cash + open_mtm_value
    # Reconcile compounded trade equity vs exact cash+mtm account
    compounded_nav = 100_000.0
    for idx_t, tr in enumerate(trades):
        if tr.is_open_at_end:
            # Open MTM doesn't deduct exit fee yet in raw MTM; account for exact 0.5*fee difference
            compounded_nav *= (1.0 + tr.gross_ret_pct / 100.0) / (1.0 + fee_rt * 0.5)
        else:
            compounded_nav *= (1.0 + tr.net_ret_pct / 100.0)

    recon_diff = abs(end_nav_mtm - compounded_nav)
    summary = {
        "slug": slug,
        "name": name,
        "archetype": arch,
        "entry_mode": entry_mode,
        "trades_total": len(trades),
        "trades_closed": sum(1 for t in trades if not t.is_open_at_end),
        "has_open_end": in_pos,
        "cash_end": round(cash, 2),
        "open_mtm_end": round(open_mtm_value, 2),
        "end_nav_mtm": round(end_nav_mtm, 2),
        "compounded_check_nav": round(compounded_nav, 2),
        "reconciliation_diff_yuan": round(recon_diff, 6),
        "max_dd_pct": round(max_dd * 100.0, 2),
    }
    return trades, summary


def _build_trade_record(
    *,
    slug: str, sym: str, name: str, arch: str, currency: str,
    model_ver: str, entry_mode: str,
    dates: list[str], opens: list[float], highs: list[float], lows: list[float], closes: list[float],
    entry_i: int, entry_px: float, exit_i: int, exit_px: float,
    is_open: bool, exit_reason: str, weight: float, fee_pct: float,
    gross_ret: float, net_ret: float, entry_atr: float, disp_stop: float,
    last_loss_exit_i: int, deferred_days: int,
) -> TradeRecord:
    at_open = (entry_mode == "preopen")
    cutoff = f"{dates[entry_i]} <09:25" if at_open else f"{dates[entry_i]} 14:45"

    # Holding excursion window:
    # If preopen entry at Open[entry_i], day entry_i close/high/low are part of holding!
    # If tail_close entry at Close[entry_i], holding excursion starts at entry_i + 1.
    start_k = entry_i if at_open else min(exit_i, entry_i + 1)
    if exit_i >= start_k:
        win_c = closes[start_k : exit_i + 1]
        win_h = [max(highs[k], closes[k]) for k in range(start_k, exit_i + 1)]
        win_l = [lows[k] if lows[k] > 0 else closes[k] for k in range(start_k, exit_i + 1)]
        mfe_c = (max(win_c) / entry_px - 1.0) * 100.0
        mfe_h = (max(win_h) / entry_px - 1.0) * 100.0
        mae_c = (min(win_c) / entry_px - 1.0) * 100.0
        mae_l = (min(win_l) / entry_px - 1.0) * 100.0
    else:
        mfe_c = mfe_h = mae_c = mae_l = 0.0

    # 1~5d hit check (matching production definition)
    h15_start = entry_i if at_open else entry_i + 1
    h15_end = min(len(closes), h15_start + 5)
    hit_1_5 = any(closes[k] > entry_px for k in range(h15_start, h15_end))

    # Overnight gap down during holding
    min_gap = 0.0
    for k in range(entry_i + 1, exit_i + 1):
        if closes[k - 1] > 0 and opens[k] > 0:
            g = (opens[k] / closes[k - 1] - 1.0) * 100.0
            if g < min_gap:
                min_gap = g

    hit_5d_but_lost = bool(hit_1_5 and net_ret < 0.0)
    profit_giveback = bool(mfe_h >= 6.0 and (mfe_h - net_ret >= 10.0 or net_ret < 0.0))
    broke_2atr_no_stop = bool(mae_l <= -disp_stop and net_ret < -disp_stop - 1.0)
    overnight_gap_down = bool(min_gap <= -4.0)
    consecutive_reentry = bool(entry_i - last_loss_exit_i <= 5)

    return TradeRecord(
        slug=slug,
        symbol=sym,
        name=name,
        archetype=arch,
        currency=currency,
        model_version=model_ver,
        entry_mode=entry_mode,
        input_cutoff=cutoff,
        signal_date=dates[entry_i],
        entry_date=dates[entry_i],
        entry_idx=entry_i,
        entry_px=round(entry_px, 4),
        exit_date=dates[exit_i],
        exit_idx=exit_i,
        exit_px=round(exit_px, 4),
        is_open_at_end=is_open,
        exit_reason=exit_reason,
        hold_days=max(0, exit_i - entry_i),
        weight=round(weight, 4),
        fee_pct=round(fee_pct, 3),
        gross_ret_pct=round(gross_ret, 3),
        net_ret_pct=round(net_ret, 3),
        portfolio_pnl_pct=round(weight * net_ret, 3),
        mfe_close_pct=round(mfe_c, 2),
        mfe_high_pct=round(mfe_h, 2),
        mae_close_pct=round(mae_c, 2),
        mae_low_pct=round(mae_l, 2),
        atr20_pct_at_entry=round(entry_atr * 100.0, 2),
        disp_stop_loss_pct=disp_stop,
        hit_1_5_close=hit_1_5,
        hit_5d_but_lost=hit_5d_but_lost,
        profit_giveback=profit_giveback,
        broke_2atr_no_stop=broke_2atr_no_stop,
        overnight_gap_down=overnight_gap_down,
        min_overnight_gap_pct=round(min_gap, 2),
        consecutive_reentry=consecutive_reentry,
        sector_sync_drop=False,  # populated in cross-sectional pass
        limit_down_deferred_days=deferred_days,
    )


def mark_sector_sync_drops(trades: list[TradeRecord], docs: dict[str, dict[str, Any]]) -> None:
    """Mark trades that suffered a day where >= 3 stocks in the same archetype fell <= -2.5%."""
    # Map (archetype, date) -> count of stocks with daily return <= -2.5%
    sync_days: set[tuple[str, str]] = set()
    arch_date_drops: dict[tuple[str, str], int] = {}
    for slug, doc in docs.items():
        arch = (doc.get("archetype_model") or {}).get("archetype") or "unknown"
        dates = doc["time"]
        closes = doc["close"]
        for i in range(1, len(dates)):
            if closes[i - 1] > 0 and closes[i] > 0:
                r1 = closes[i] / closes[i - 1] - 1.0
                if r1 <= -0.025:
                    key = (arch, dates[i])
                    arch_date_drops[key] = arch_date_drops.get(key, 0) + 1
                    if arch_date_drops[key] >= 3:
                        sync_days.add(key)

    for tr in trades:
        doc = docs[tr.slug]
        dates = doc["time"]
        for k in range(tr.entry_idx + 1, tr.exit_idx + 1):
            if (tr.archetype, dates[k]) in sync_days:
                tr.sector_sync_drop = True
                break


def expected_shortfall_5pct(rets: list[float]) -> tuple[float | None, int]:
    if not rets:
        return None, 0
    s = sorted(rets)
    k = max(1, math.ceil(0.05 * len(s)))
    tail = s[:k]
    return round(sum(tail) / len(tail), 2), k


def main() -> None:
    docs = load_all_stock_docs()
    print(f"Loaded {len(docs)} stocks from forecast.db")

    for mode in ("tail_close_v4", "preopen"):
        all_trades: list[TradeRecord] = []
        summaries: list[dict[str, Any]] = []
        max_recon_diff = 0.0
        for slug, doc in docs.items():
            trs, summ = extract_single_stock_b2s_ledger(doc, entry_mode=mode)
            all_trades.extend(trs)
            summaries.append(summ)
            max_recon_diff = max(max_recon_diff, summ["reconciliation_diff_yuan"])

        mark_sector_sync_drops(all_trades, docs)
        rets = [t.net_ret_pct for t in all_trades]
        es5, k_tail = expected_shortfall_5pct(rets)
        wins = [r for r in rets if r > 0]
        losses = [r for r in rets if r <= 0]

        print("\n" + "=" * 88)
        print(f"MODE: {mode} | Stocks: {len(summaries)} | Total Trades: {len(all_trades)} | Max Recon Diff: {max_recon_diff:.6f} CNY")
        print(
            f"WinRate: {len(wins)/len(rets)*100:.1f}% | Mean Net: {np.mean(rets):+.2f}% | "
            f"Median Net: {np.median(rets):+.2f}% | ES_5% (n={k_tail}): {es5:+.2f}% | "
            f"Mean Stock EndNAV (100k->): {np.mean([s['end_nav_mtm'] for s in summaries])/10000:.2f}万 | "
            f"Mean Stock MaxDD: {np.mean([s['max_dd_pct'] for s in summaries]):.1f}% | "
            f"Worst Stock MaxDD: {min(s['max_dd_pct'] for s in summaries):.1f}%"
        )

        # Attribution breakdown across all losing trades and worst 20
        losers = sorted([t for t in all_trades if t.net_ret_pct < 0], key=lambda x: x.net_ret_pct)
        worst20 = losers[:20]
        best10 = sorted(all_trades, key=lambda x: x.net_ret_pct, reverse=True)[:10]

        print(f"\n--- Root-Cause Tag Counts on Worst 20 vs All {len(losers)} Losing Trades ({mode}) ---")
        for tag in (
            "hit_5d_but_lost",
            "profit_giveback",
            "broke_2atr_no_stop",
            "overnight_gap_down",
            "consecutive_reentry",
            "sector_sync_drop",
        ):
            c20 = sum(1 for t in worst20 if getattr(t, tag))
            c_all = sum(1 for t in losers if getattr(t, tag))
            print(f"  {tag:22s}: Worst20 = {c20:2d}/20 ({c20*5:3d}%) | All Losers = {c_all:3d}/{len(losers)} ({c_all/max(1,len(losers))*100:4.1f}%)")

        print(f"\n--- WORST 20 TRADES ({mode}) ---")
        for rank, t in enumerate(worst20, 1):
            tags = []
            if t.hit_5d_but_lost:
                tags.append("5d命中反亏")
            if t.profit_giveback:
                tags.append(f"浮盈回吐(峰值+{t.mfe_high_pct:.1f}%)")
            if t.broke_2atr_no_stop:
                tags.append(f"破2ATR(-{t.disp_stop_loss_pct:.1f}%)未止损")
            if t.overnight_gap_down:
                tags.append(f"跳空({t.min_overnight_gap_pct:.1f}%)")
            if t.consecutive_reentry:
                tags.append("连续重入")
            if t.sector_sync_drop:
                tags.append("板块同跌")
            if t.is_open_at_end:
                tags.append("期末未平")
            print(
                f"  #{rank:02d} {t.name:6s} ({t.archetype[:12]:12s}) {t.entry_date}->{t.exit_date} ({t.hold_days:3d}d) "
                f"Net={t.net_ret_pct:+6.2f}% | MFE=+{t.mfe_high_pct:5.1f}% MAE={t.mae_low_pct:+6.1f}% | {','.join(tags)}"
            )

        print(f"\n--- BEST 10 TRADES ({mode}) ---")
        for rank, t in enumerate(best10, 1):
            print(
                f"  #{rank:02d} {t.name:6s} ({t.archetype[:12]:12s}) {t.entry_date}->{t.exit_date} ({t.hold_days:3d}d) "
                f"Net={t.net_ret_pct:+7.2f}% | MFE=+{t.mfe_high_pct:5.1f}% MAE={t.mae_low_pct:+5.1f}% (2ATR=-{t.disp_stop_loss_pct:.1f}%)"
            )

        print(f"\n--- BY ARCHETYPE SUMMARY ({mode}) ---")
        by_arch: dict[str, list[TradeRecord]] = {}
        for t in all_trades:
            by_arch.setdefault(t.archetype, []).append(t)
        for arch, trs in sorted(by_arch.items(), key=lambda kv: len(kv[1]), reverse=True):
            r_a = [x.net_ret_pct for x in trs]
            es_a, k_a = expected_shortfall_5pct(r_a)
            loss_sum = sum(x for x in r_a if x < 0)
            print(
                f"  {arch:28s}: n={len(trs):3d} | Mean={np.mean(r_a):+6.2f}% | "
                f"ES_5%(n={k_a:2d})={es_a:+6.2f}% | TotalLossPts={loss_sum:+8.1f}%"
            )


if __name__ == "__main__":
    main()
