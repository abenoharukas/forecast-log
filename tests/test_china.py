import json
import shutil
import sqlite3
import subprocess
from bisect import bisect_left
from datetime import date
from pathlib import Path

from forecast_log import china, cross
from forecast_log.artifacts_db import load_cross_market, save_cross_market
from forecast_log.bars import has_series, load_series
from forecast_log.db import db_path

ROOT = Path(__file__).resolve().parents[1]


def _have_inputs() -> bool:
    return load_cross_market(ROOT, "ndx") is not None and has_series(ROOT, china.TARGET)


def test_every_signal_is_strictly_pre_open_and_volume_confirmed_or_exempt():
    if not _have_inputs():
        return
    series = load_series(ROOT, china.TARGET)
    days = [bar.date.isoformat() for bar in series.bars]
    bars_by_day = {bar.date.isoformat(): bar for bar in series.bars}
    closed_days = [bar.date.isoformat() for bar in series.bars if bar.is_closed]
    nt_hist = china.national_team_etf_history(ROOT)
    vol_z_hist = china.ssec_volume_z20_history(ROOT)
    s5_hist = china.ssec_stretch_s5_history(ROOT)
    signal_doc, close_days = china._us_close_signal_doc(ROOT)
    us_flagged = {
        day
        for day, comp, cpi, nfp in zip(
            close_days,
            signal_doc["components"]["composite"],
            signal_doc["components"]["cal_cpi"],
            signal_doc["components"]["cal_nfp"],
        )
        if comp or cpi or nfp
    }

    rows = china.entries(ROOT)
    assert rows
    assert len({row.date for row in rows}) == len(rows)

    huijin_exempt_count = 0
    oversold_exempt_count = 0
    for row in rows:
        assert row.us_date < row.date
        index = days.index(row.date)
        assert index > 0
        prev_pos = bisect_left(closed_days, row.date) - 1
        assert prev_pos >= 0
        prev_a_day = closed_days[prev_pos]
        assert prev_a_day < row.date

        nt_rec = nt_hist.get(prev_a_day)
        hj_fired = bool(nt_rec and nt_rec.get("triggered"))
        vz = vol_z_hist.get(prev_a_day)
        vol_ok = vz is not None and vz >= china.SSEC_VOL_CONFIRM_Z20
        s5_prev = s5_hist.get(prev_a_day)
        ov_exempt = s5_prev is not None and s5_prev <= china.SSEC_OVERSOLD_EXEMPT_S5

        # US triggers must satisfy T-1 SSEC Vol Z20 >= +1.0 OR T-1 S5 <= -1.25; Huijin rescues are exempt.
        assert (row.us_date in us_flagged and (vol_ok or ov_exempt)) or hj_fired
        if hj_fired and not vol_ok:
            huijin_exempt_count += 1
        if (row.us_date in us_flagged) and ov_exempt and not vol_ok and not hj_fired:
            oversold_exempt_count += 1
        if not hj_fired:
            assert prev_a_day <= row.us_date

        prev_close = bars_by_day[days[index - 1]].close
        curr_open = bars_by_day[row.date].open
        assert curr_open is not None and prev_close > 0
        assert (curr_open / prev_close - 1.0) <= china.SSEC_GAP_VETO_RET + 1e-12

    if nt_hist:
        assert huijin_exempt_count >= 20
    assert oversold_exempt_count >= 40


def test_the_entry_is_the_open_and_the_window_starts_there():
    if not _have_inputs():
        return
    series = load_series(ROOT, china.TARGET)
    days = [bar.date.isoformat() for bar in series.bars]
    bars = {bar.date.isoformat(): bar for bar in series.bars}
    position = {day: index for index, day in enumerate(days)}
    for row in [*china.entries(ROOT), *china.sell_entries(ROOT)]:
        index = position[row.date]
        # 入场价与比较基准统一为当日 09:30 开盘价（Open[T]），观察窗口为 T..T+4 共 5 个交易日收盘。
        assert row.entry == bars[row.date].open
        if row.outcome is None:
            assert row.peak is None and row.target is None
            continue
        window = days[index : index + china.HORIZON]
        best = max(bars[day].close for day in window)
        assert row.target == days[index + china.HORIZON - 1]
        assert row.peak == best
        assert row.base_close == bars[row.date].open
        assert row.close3 == bars[days[index + 2]].close
        assert row.close5 == bars[days[index + 4]].close
        assert row.hit3 == int(row.close3 > row.base_close)
        assert row.outcome == int(row.close5 > row.base_close)


def test_national_team_etf_history_and_sell_resonance():
    if not _have_inputs():
        return
    nt_hist = china.national_team_etf_history(ROOT)
    assert nt_hist
    sample = next(iter(nt_hist.values()))
    assert "total_rmb_yi" in sample and "mean_z20" in sample
    triggered_days = [d for d, r in nt_hist.items() if r["triggered"]]
    assert len(triggered_days) >= 100
    for d in triggered_days[:10]:
        rec = nt_hist[d]
        assert rec["active_count"] >= china.HUIJIN_MIN_ACTIVE_ETFS
        assert rec["mean_z20"] >= china.HUIJIN_SHARE_Z20_THRESHOLD
        assert rec["total_rmb_yi"] > 0

    buy_days = {r.date for r in china.entries(ROOT)}
    sell_rows = china.sell_entries(ROOT)
    assert sell_rows
    for srow in sell_rows:
        assert srow.date not in buy_days
        assert srow.us_date < srow.date


def test_document_switches_and_db_roundtrip(tmp_path: Path):
    if not _have_inputs():
        return
    doc = china.document(ROOT)
    assert doc["instrument"] == "000001.SS"
    assert len(doc["time"]) == len(doc["close"]) == len(doc["flag"]) == len(doc["sell_flag"])
    assert sum(doc["flag"]) > 300
    assert doc["summary"]["holdout"]["hit"] >= 0.68
    assert sum(doc["sell_flag"]) > 20
    assert doc["summary"]["all"]["lift"] >= 0.12
    assert doc["summary_sell"]["all"]["signals"] == sum(
        1 for f, o in zip(doc["sell_flag"], doc["outcome"]) if f and o is not None
    )
    assert doc["reference"]["instrument"] == "^NDX"
    assert len(doc["bands"]) == 10

    ctx_keys = [c["key"] for c in doc["contexts"]]
    assert ctx_keys == [
        "composite",
        "cal_cpi",
        "cal_nfp",
        "huijin_etf_buy",
        "ssec_vol_confirm",
        "ssec_oversold_exempt",
        "ssec_gap_veto",
        "short_vol_resonance",
        "cny_deprec_confirm",
    ]
    vol_ctx = next(c for c in doc["contexts"] if c["key"] == "ssec_vol_confirm")
    assert vol_ctx["kind"] == "buy_confirm"
    assert vol_ctx["exempt_triggers"] == ["huijin_etf_buy"]
    assert vol_ctx["exempt_by"] == ["ssec_oversold_exempt"]
    ov_ctx = next(c for c in doc["contexts"] if c["key"] == "ssec_oversold_exempt")
    assert ov_ctx["kind"] == "buy_exempt"
    assert ov_ctx["default"] is True
    assert "sell_composite" in doc["components"]
    assert sum(doc["components"]["huijin_etf_buy"]) >= 100
    assert sum(1 for v in doc["components"]["ssec_vol_confirm"] if v >= 1) >= 500
    assert sum(1 for v in doc["components"]["ssec_oversold_exempt"] if v >= 1) >= 300
    assert sum(doc["components"]["sell_composite"]) > sum(doc["sell_flag"])

    # Verify lossless factors_packed roundtrip (including slot 9 sell_composite) in lightweight temp DB
    tmp_data = tmp_path / "data"
    tmp_data.mkdir(parents=True, exist_ok=True)
    tmp_db = tmp_data / "forecast.db"
    src_conn = sqlite3.connect(db_path(ROOT))
    dst_conn = sqlite3.connect(tmp_db)
    try:
        for (ddl,) in src_conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name IN ('bars', 'signals', 'news', 'news_labels')"
        ):
            if ddl:
                dst_conn.execute(ddl)
        bar_rows = src_conn.execute("SELECT * FROM bars WHERE symbol IN ('000001.SS', '^NDX')").fetchall()
        if bar_rows:
            dst_conn.executemany(f"INSERT INTO bars VALUES ({','.join(['?'] * len(bar_rows[0]))})", bar_rows)
        sig_rows = src_conn.execute("SELECT * FROM signals WHERE market = 'ndx'").fetchall()
        if sig_rows:
            dst_conn.executemany(f"INSERT INTO signals VALUES ({','.join(['?'] * len(sig_rows[0]))})", sig_rows)
        dst_conn.commit()
    finally:
        src_conn.close()
        dst_conn.close()

    save_cross_market(tmp_path, "ssec", doc)
    reloaded = load_cross_market(tmp_path, "ssec")
    assert reloaded is not None
    assert [c["key"] for c in reloaded["contexts"]] == ctx_keys
    reloaded_vol_ctx = next(c for c in reloaded["contexts"] if c["key"] == "ssec_vol_confirm")
    assert reloaded_vol_ctx.get("exempt_triggers") == ["huijin_etf_buy"]
    assert reloaded_vol_ctx.get("exempt_by") == ["ssec_oversold_exempt"]
    for k in [*ctx_keys, "sell_composite"]:
        assert reloaded["components"][k] == doc["components"][k]


def test_us_stretch_vol_veto_strict_preopen_and_edge_worker_parity():
    if not _have_inputs() or not has_series(ROOT, "SPY") or not has_series(ROOT, "QQQ"):
        return

    for mkt, sym in (("spy", "SPY"), ("qqq", "QQQ")):
        doc = load_cross_market(ROOT, mkt)
        assert doc is not None
        veto_key = f"{mkt}_stretch_vol_veto"
        assert veto_key in [c["key"] for c in doc["contexts"]]
        veto_col = doc["components"][veto_key]
        assert sum(veto_col) >= 100

        sv_days, s5_arr, vz_arr, _ = cross.stretch_vol_history(ROOT, sym)
        for idx, d_str in enumerate(doc["time"]):
            d_obj = date.fromisoformat(d_str)
            prev_pos = bisect_left(sv_days, d_obj) - 1
            if prev_pos < 0:
                assert veto_col[idx] == 0
                continue
            assert sv_days[prev_pos] < d_obj
            s5_v = float(s5_arr[prev_pos])
            vz_v = float(vz_arr[prev_pos])
            expected = int(
                s5_v == s5_v
                and vz_v == vz_v
                and s5_v >= cross.STRETCH_S5_VETO
                and vz_v < cross.STRETCH_WEAK_VOL_Z20
            )
            assert veto_col[idx] == expected

    node_bin = (
        shutil.which("node")
        or ("/opt/homebrew/bin/node" if Path("/opt/homebrew/bin/node").is_file() else None)
        or ("/usr/local/bin/node" if Path("/usr/local/bin/node").is_file() else None)
    )
    if node_bin is None:
        return

    node_script = """
import fs from "node:fs";
import { DatabaseSync } from "node:sqlite";
import {
  computeComposite,
  computeShortZ20Pre,
  computeUsMarket,
  computeSsecMarket,
} from "./deploy/signals.mjs";

function rnd(value, digits) {
  if (value === null || value === undefined) return null;
  const x = Number(value);
  if (!Number.isFinite(x)) return null;
  const negative = x < 0;
  const abs = Math.abs(x);
  const text = abs.toFixed(digits + 25);
  const dot = text.indexOf(".");
  const integerPart = text.slice(0, dot);
  const fraction = text.slice(dot + 1);
  const head = fraction.slice(0, digits);
  const rest = fraction.slice(digits);
  let scaled = BigInt(integerPart + head);
  const first = rest[0] || "0";
  const tail = rest.slice(1);
  let roundUp = false;
  if (first > "5") roundUp = true;
  else if (first === "5") {
    if (tail.replace(/0+$/, "") !== "") roundUp = true;
    else roundUp = scaled % 2n === 1n;
  }
  if (roundUp) scaled += 1n;
  const out = Number(scaled) / 10 ** digits;
  return negative ? -out : out;
}

const db = new DatabaseSync("data/forecast.db", { readOnly: true });
const targetRows = db.prepare(
  "SELECT symbol, date, open, close, volume, is_closed FROM bars WHERE symbol IN ('^NDX', 'SPY', 'QQQ', '000001.SS') ORDER BY symbol ASC, date ASC"
).all();
const factorRows = db.prepare(
  "SELECT symbol, date, close, volume, is_closed FROM bars WHERE symbol IN ('^TNX', 'DX-Y.NYB', 'HYG', 'TLT', '^VIX', 'SHY', 'USO', 'GC=F', '^SKEW', 'SH', 'SDS', 'PSQ', 'QID', '510300.SS', '510050.SS', '510500.SS', '159919.SZ', 'ASHR', 'FXI', 'CNY=X') ORDER BY symbol ASC, date ASC"
).all();
const dbSigs = db.prepare(
  "SELECT market, date, flag, sell_flag, factors_packed, us_date FROM signals ORDER BY market ASC, date ASC"
).all();

const byTarget = new Map();
for (const r of targetRows) {
  if (!byTarget.has(r.symbol)) byTarget.set(r.symbol, []);
  byTarget.get(r.symbol).push(r);
}
const byFactor = new Map();
for (const r of factorRows) {
  if (!byFactor.has(r.symbol)) byFactor.set(r.symbol, []);
  byFactor.get(r.symbol).push(r);
}
const calRaw = JSON.parse(fs.readFileSync("data/events.json", "utf8"));
const calendar = calRaw.calendar || calRaw;

const ndxBars = byTarget.get("^NDX") || [];
const spyBars = byTarget.get("SPY") || [];
const qqqBars = byTarget.get("QQQ") || [];
const ssecBars = byTarget.get("000001.SS") || [];
const dates = ndxBars.map((b) => b.date);
const scores = computeComposite(dates, byFactor);
const shortZ20Pre = computeShortZ20Pre(dates, byFactor, spyBars, qqqBars);
const shared = {
  tnxBars: byFactor.get("^TNX") || [],
  shyBars: byFactor.get("SHY") || [],
  usoBars: byFactor.get("USO") || [],
  goldBars: byFactor.get("GC=F") || [],
  skewBars: byFactor.get("^SKEW") || [],
  shortZ20Pre,
  calendar,
  fetchedAt: "2026-12-03T00:00:00Z",
  rnd,
};

const ndxRes = computeUsMarket({ market: "ndx", ndxBars, targetBars: null, scores, ...shared });
const spyRes = computeUsMarket({ market: "spy", ndxBars, targetBars: spyBars, scores, ...shared });
const qqqRes = computeUsMarket({ market: "qqq", ndxBars, targetBars: qqqBars, scores, ...shared });
const ssecRes = computeSsecMarket({
  ndxResult: ndxRes,
  ndxBars,
  ssecBars,
  factorBarsBySym: byFactor,
  spyBars,
  qqqBars,
  calendar,
  fetchedAt: "2026-12-03T00:00:00Z",
  rnd,
});

const pyByMkt = { ndx: new Map(), spy: new Map(), qqq: new Map(), ssec: new Map() };
for (const r of dbSigs) { if (pyByMkt[r.market]) pyByMkt[r.market].set(r.date, r); }

const jsByMkt = { ndx: ndxRes.rows, spy: spyRes.rows, qqq: qqqRes.rows, ssec: ssecRes.rows };
const diffs = {};
for (const m of ["ndx", "spy", "qqq", "ssec"]) {
  let bad = 0;
  for (const r of jsByMkt[m]) {
    const p = pyByMkt[m].get(r.date);
    if (!p) { bad += 1; continue; }
    if (
      Number(p.flag || 0) !== Number(r.flag || 0) ||
      Number(p.sell_flag || 0) !== Number(r.sell_flag || 0) ||
      Number(p.factors_packed || 0) !== Number(r.factors_packed || 0) ||
      (p.us_date || null) !== (r.us_date || null)
    ) {
      bad += 1;
    }
  }
  diffs[m] = { count: jsByMkt[m].length, dbCount: pyByMkt[m].size, mismatches: bad };
}
console.log(JSON.stringify(diffs));
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", node_script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    diffs = json.loads(proc.stdout.strip())
    for mkt in ("ndx", "spy", "qqq", "ssec"):
        assert diffs[mkt]["count"] == diffs[mkt]["dbCount"]
        assert diffs[mkt]["mismatches"] == 0, f"JS/Python mismatch in {mkt}: {diffs[mkt]}"
