import sqlite3
from pathlib import Path

from forecast_log import china
from forecast_log.artifacts_db import load_cross_market, save_cross_market
from forecast_log.bars import has_series, load_series
from forecast_log.db import db_path

ROOT = Path(__file__).resolve().parents[1]


def _have_inputs() -> bool:
    return load_cross_market(ROOT, "ndx") is not None and has_series(ROOT, china.TARGET)


def test_every_signal_is_strictly_pre_open_and_volume_confirmed_or_huijin_exempt():
    if not _have_inputs():
        return
    series = load_series(ROOT, china.TARGET)
    days = [bar.date.isoformat() for bar in series.bars]
    bars_by_day = {bar.date.isoformat(): bar for bar in series.bars}
    nt_hist = china.national_team_etf_history(ROOT)
    vol_z_hist = china.ssec_volume_z20_history(ROOT)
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
    for row in rows:
        assert row.us_date < row.date
        index = days.index(row.date)
        assert index > 0
        prev_a_day = days[index - 1]
        nt_rec = nt_hist.get(prev_a_day)
        hj_fired = bool(nt_rec and nt_rec.get("triggered"))
        vz = vol_z_hist.get(prev_a_day)
        vol_ok = vz is not None and vz >= china.SSEC_VOL_CONFIRM_Z20

        # Non-Huijin US triggers must satisfy T-1 SSEC Vol Z20 >= +1.0; Huijin rescues are exempt.
        assert (row.us_date in us_flagged and vol_ok) or hj_fired
        if hj_fired and not vol_ok:
            huijin_exempt_count += 1
        if not hj_fired:
            assert prev_a_day <= row.us_date

        prev_close = bars_by_day[prev_a_day].close
        curr_open = bars_by_day[row.date].open
        assert curr_open is not None and prev_close > 0
        assert (curr_open / prev_close - 1.0) <= china.SSEC_GAP_VETO_RET + 1e-12

    if nt_hist:
        assert huijin_exempt_count >= 20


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
    assert sum(doc["flag"]) > 200
    assert doc["summary"]["holdout"]["hit"] >= 0.67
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
        "ssec_gap_veto",
        "short_vol_resonance",
        "cny_deprec_confirm",
    ]
    vol_ctx = next(c for c in doc["contexts"] if c["key"] == "ssec_vol_confirm")
    assert vol_ctx["kind"] == "buy_confirm"
    assert vol_ctx["exempt_triggers"] == ["huijin_etf_buy"]
    assert "sell_composite" in doc["components"]
    assert sum(doc["components"]["huijin_etf_buy"]) >= 100
    assert sum(1 for v in doc["components"]["ssec_vol_confirm"] if v >= 1) >= 500
    assert sum(doc["components"]["sell_composite"]) > sum(doc["sell_flag"])

    # Verify lossless factors_packed roundtrip (including slot 8 sell_composite) in lightweight temp DB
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
    for k in [*ctx_keys, "sell_composite"]:
        assert reloaded["components"][k] == doc["components"][k]
