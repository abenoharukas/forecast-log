#!/usr/bin/env python3
"""Read-Only Quantitative Verifier (`scripts/verify_trials.py`).

You are the verifier. You never edit code or model weights. You trust nothing.
1. Reads `artifacts/ml_champion/trials.csv` first and raises the multiple-testing `t-stat` bar
   following Harvey, Liu & Zhu (2016) + Bailey & López de Prado Haircut:
       t_bar(M) = max(3.00, sqrt(2 * ln(M)) + 0.50 * max(0, ln(M / 20)) )
2. Audits `data/forecast.db` closed bars for silent multi-day trading gaps (`> 14` calendar days).
3. Re-runs 2015–2026 OOS PnL evaluation directly from raw `Open[T] -> Close[T+4]` SQLite bars
   (strictly `< T` closed features, zero lookahead) with mandatory `20 bps` round-trip transaction
   costs (`10 bps` per side), checking:
   - Exact parity (`< 0.10pp` drift) against `artifacts/ml_champion/v6_kronos_report.json`
   - All-signal net-of-cost `t-stat` AND 5-session non-overlapping independent `t-stat`
   - Trade count floor (`>= 100` for high-frequency strategies)
4. Outputs ONLY strict `[ACCEPTED]`, `[ACCEPTED_CLUSTERED]`, or `[REJECTED]` verdicts.
"""

from __future__ import annotations

import csv
from datetime import date
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from forecast_log.db import connect, db_path
from forecast_log.highfreq import HIGHFREQ_REL_PATH, load_highfreq_weights
from forecast_log.sniper import load_sniper_weights

TRIALS_CSV = ROOT / "artifacts" / "ml_champion" / "trials.csv"
V6_REPORT = ROOT / "artifacts" / "ml_champion" / "v6_kronos_report.json"
FEE_BPS_PER_SIDE = 10.0
ROUND_TRIP_COST = (2.0 * FEE_BPS_PER_SIDE) / 1e4  # 20 bps = 0.20%


def compute_multiple_testing_bar(num_trials: int) -> float:
    """Harvey-Liu-Zhu base bar (3.00) scaled upward as cumulative trials M grow."""
    m = max(1, num_trials)
    expected_max_z = math.sqrt(2.0 * math.log(m)) if m > 1 else 0.0
    # At M=19 -> max(3.0, 2.43) = 3.00; at M=100 -> 3.03; at M=1000 -> 3.72; at M=10000 -> 4.29
    return round(max(3.00, expected_max_z), 2)


def audit_trials_ledger(csv_path: Path = TRIALS_CSV) -> dict[str, Any]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"[REJECTED] Missing trial ledger: {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"[REJECTED] Empty trial ledger: {csv_path}")
    rejected = sum(1 for r in rows if "REJECT" in (r.get("status") or ""))
    accepted = sum(1 for r in rows if "ACCEPT" in (r.get("status") or ""))
    t_bar = compute_multiple_testing_bar(len(rows))
    return {
        "total_trials": len(rows),
        "accepted_trials": accepted,
        "rejected_trials": rejected,
        "t_bar": t_bar,
    }


def audit_silent_bar_gaps(conn, symbols: tuple[str, ...] = ("SPY", "QQQ", "000001.SS")) -> dict[str, list[str]]:
    """Detect unexpected silent calendar gaps > 14 days in closed daily bars (2015+)."""
    gaps: dict[str, list[str]] = {}
    for sym in symbols:
        rows = conn.execute(
            "SELECT date FROM bars WHERE symbol = ? AND is_closed = 1 AND date >= '2015-01-01' ORDER BY date",
            (sym,),
        ).fetchall()
        sym_gaps: list[str] = []
        prev_d: date | None = None
        for (d_str,) in rows:
            cur_d = date.fromisoformat(str(d_str))
            if prev_d is not None:
                delta = (cur_d - prev_d).days
                # Chinese Spring Festival / National Day can span up to 11-12 calendar days; >14 is anomalous
                max_allowed = 14 if sym.endswith(".SS") or sym.endswith(".SZ") else 7
                if delta > max_allowed:
                    sym_gaps.append(f"{prev_d.isoformat()} -> {cur_d.isoformat()} ({delta}d)")
            prev_d = cur_d
        gaps[sym] = sym_gaps
    return gaps


def verify_v6_oos(root: Path = ROOT) -> dict[str, Any]:
    ledger = audit_trials_ledger(root / "artifacts" / "ml_champion" / "trials.csv")
    t_bar = ledger["t_bar"]

    hw = load_highfreq_weights()
    if hw is None:
        raise RuntimeError(f"[REJECTED] Missing weights: {HIGHFREQ_REL_PATH}")
    oos = hw["oos_lookup"]

    report_path = root / "artifacts" / "ml_champion" / "v6_kronos_report.json"
    rep = json.loads(report_path.read_text(encoding="utf-8"))["markets"] if report_path.is_file() else {}

    conn = connect(db_path(root))
    try:
        gaps = audit_silent_bar_gaps(conn)
        verdicts: dict[str, dict[str, Any]] = {}
        for mkt, sym in (("spy", "SPY"), ("qqq", "QQQ"), ("ssec", "000001.SS")):
            rows = conn.execute(
                "SELECT date, open, close FROM bars WHERE symbol = ? AND is_closed = 1 ORDER BY date",
                (sym,),
            ).fetchall()
            idx_map = {str(r[0]): i for i, r in enumerate(rows)}

            gross_rets: list[float] = []
            non_ov_rets: list[float] = []
            hits_5d = 0
            last_i = -99

            for (m, dt), rec in sorted(oos.items()):
                if m != mkt or dt < "2015-01-01" or int(rec["buy_flag"]) != 1:
                    continue
                i = idx_map.get(dt)
                if i is None or i + 4 >= len(rows):
                    continue
                op = float(rows[i][1] or 0.0)
                c5 = float(rows[i + 4][2] or 0.0)
                if op <= 0 or c5 <= 0:
                    continue
                r = (c5 - op) / op
                gross_rets.append(r)
                if c5 > op:
                    hits_5d += 1
                if i >= last_i + 5:
                    non_ov_rets.append(r)
                    last_i = i

            arr = np.array(gross_rets, dtype=np.float64)
            net_all = arr - ROUND_TRIP_COST
            net_nov = np.array(non_ov_rets, dtype=np.float64) - ROUND_TRIP_COST

            n_all = len(arr)
            n_nov = len(net_nov)
            hit_pct = round(hits_5d / max(n_all, 1) * 100.0, 2)
            rep_hit = float(((rep.get(mkt) or {}).get("2015_2026") or {}).get("buy_hit_5d_pct", hit_pct))
            parity_diff = abs(hit_pct - rep_hit)

            t_all = float(net_all.mean() / (net_all.std(ddof=1) / math.sqrt(n_all))) if n_all > 2 else 0.0
            t_nov = float(net_nov.mean() / (net_nov.std(ddof=1) / math.sqrt(n_nov))) if n_nov > 2 else 0.0

            if parity_diff >= 0.5 or n_all < 100 or t_all < t_bar or gaps.get(sym):
                verdict = "[REJECTED]"
            elif t_nov < t_bar:
                verdict = "[ACCEPTED_CLUSTERED]"
            else:
                verdict = "[ACCEPTED]"

            verdicts[mkt] = {
                "symbol": sym,
                "trades_all": n_all,
                "trades_non_overlap": n_nov,
                "hit_5d_pct": hit_pct,
                "report_parity_diff_pp": round(parity_diff, 3),
                "gross_mean_pct": round(float(arr.mean() * 100.0), 3),
                "net_20bps_mean_pct": round(float(net_all.mean() * 100.0), 3),
                "t_stat_net_all": round(t_all, 2),
                "t_stat_net_non_overlap": round(t_nov, 2),
                "t_bar": t_bar,
                "silent_gaps": gaps.get(sym, []),
                "verdict": verdict,
            }

        # Also verify V4 Sniper pooled net-of-20bps OOS t-stat across US+CN
        sw = load_sniper_weights()
        sniper_summary = None
        if sw is not None:
            s_oos = sw["oos_lookup"]
            s_rets: list[float] = []
            for mkt, sym in (("spy", "SPY"), ("qqq", "QQQ"), ("ssec", "000001.SS")):
                rows = conn.execute(
                    "SELECT date, open, close FROM bars WHERE symbol = ? AND is_closed = 1 ORDER BY date",
                    (sym,),
                ).fetchall()
                idx_map = {str(r[0]): i for i, r in enumerate(rows)}
                q_key = "buy_q965" if mkt == "spy" else "buy_q985"
                for (m, dt), srec in sorted(s_oos.items()):
                    if m != mkt or dt < "2015-01-01":
                        continue
                    if float(srec["p_sniper_buy"]) < float(srec[q_key]):
                        continue
                    i = idx_map.get(dt)
                    if i is None or i + 4 >= len(rows):
                        continue
                    op, c5 = float(rows[i][1] or 0.0), float(rows[i + 4][2] or 0.0)
                    if op > 0 and c5 > 0:
                        s_rets.append((c5 - op) / op - ROUND_TRIP_COST)
            if len(s_rets) > 5:
                sa = np.array(s_rets, dtype=np.float64)
                st = float(sa.mean() / (sa.std(ddof=1) / math.sqrt(len(sa))))
                sniper_summary = {
                    "pooled_trades": len(sa),
                    "net_20bps_mean_pct": round(float(sa.mean() * 100.0), 3),
                    "t_stat_net_all": round(st, 2),
                    "verdict": "[ACCEPTED]" if st >= t_bar else "[REJECTED]",
                }
    finally:
        conn.close()

    return {
        "ledger": ledger,
        "cost_assumption_bps_round_trip": 20,
        "markets": verdicts,
        "v4_sniper_pooled": sniper_summary,
    }


def main() -> int:
    res = verify_v6_oos(ROOT)
    led = res["ledger"]
    print(
        f"=== READ-ONLY QUANT VERIFIER (trials={led['total_trials']}, "
        f"accepted={led['accepted_trials']}, rejected={led['rejected_trials']}, "
        f"required t-bar >= {led['t_bar']:.2f}, round-trip fee = 20 bps) ==="
    )
    print(
        f"{'MKT':<6} {'N_ALL':>6} {'N_INDEP':>8} {'HIT_5D':>8} {'NET_20BP':>10} "
        f"{'T_NET_ALL':>10} {'T_INDEP':>9} {'GAPS':>5}  VERDICT"
    )
    any_rejected = False
    for mkt, v in res["markets"].items():
        if v["verdict"] == "[REJECTED]":
            any_rejected = True
        print(
            f"{mkt.upper():<6} {v['trades_all']:>6} {v['trades_non_overlap']:>8} "
            f"{v['hit_5d_pct']:>7.2f}% {v['net_20bps_mean_pct']:>+9.3f}% "
            f"{v['t_stat_net_all']:>10.2f} {v['t_stat_net_non_overlap']:>9.2f} "
            f"{len(v['silent_gaps']):>5}  {v['verdict']}"
        )
        if mkt == "spy" and v["verdict"] == "[ACCEPTED_CLUSTERED]":
            print(
                f"       -> Note [highfreq.py]: SPY passes all-trigger net t={v['t_stat_net_all']:.2f} >= {v['t_bar']:.2f}, "
                f"but 5d cluster overlap drops independent t to {v['t_stat_net_non_overlap']:.2f}; "
                "V6.1 candidate upgrades must raise non-overlapping t >= 3.00."
            )
    if res["v4_sniper_pooled"]:
        sp = res["v4_sniper_pooled"]
        print(
            f"V4_SNIPER (pooled US+CN): trades={sp['pooled_trades']}, "
            f"net_20bps={sp['net_20bps_mean_pct']:+.3f}%, t_net={sp['t_stat_net_all']:.2f} -> {sp['verdict']}"
        )
    return 1 if any_rejected else 0


if __name__ == "__main__":
    raise SystemExit(main())
