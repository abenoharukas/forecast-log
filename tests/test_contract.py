import json
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from forecast_log.bars import Bar, Series, last_completed_bar, save_series
from forecast_log.yahoo import _assert_daily
from forecast_log.commands import lock_command, resolve_command, score_command
from forecast_log.horizon import sessions_after, sessions_from_as_of_through_resolve
from forecast_log.questions import load_questions

NY = ZoneInfo("America/New_York")


def test_monthly_history_is_rejected():
    monthly = tuple(Bar(date(2000, 1, 1) + timedelta(days=31 * i), 18.0) for i in range(12))
    with pytest.raises(RuntimeError):
        _assert_daily("^VXN", monthly)


def test_live_horizons_match_the_question_file():
    assert sessions_from_as_of_through_resolve(date(2026, 11, 11), date(2026, 11, 20)) == 7
    assert sessions_from_as_of_through_resolve(date(2026, 11, 11), date(2026, 11, 30)) == 12
    after = sessions_after(date(2026, 11, 11), 12)
    assert after[0] == date(2026, 11, 12)
    assert after[6] == date(2026, 11, 20)
    assert after[11] == date(2026, 11, 30)
    assert date(2026, 11, 26) not in after


def test_questions_are_strictly_greater_than():
    from forecast_log.paths import repo_root

    questions = load_questions(repo_root() / "questions.json")
    assert [question.id for question in questions] == [
        "vxn-2026-11-20-gt-30",
        "vxn-2026-11-30-gt-30",
        "ndx-2026-11-30-gt-baseline",
    ]


def test_same_day_bar_is_ignored_before_the_close():
    bars = (
        Bar(date(2026, 11, 11), 17.49),
        Bar(date(2026, 11, 12), 18.0),
    )
    series = Series("^VXN", "America/New_York", "t", bars)
    morning = datetime(2026, 11, 12, 10, 0, tzinfo=NY)
    evening = datetime(2026, 11, 12, 16, 15, tzinfo=NY)
    assert last_completed_bar(series, morning).date == date(2026, 11, 11)
    assert last_completed_bar(series, evening).date == date(2026, 11, 12)


def _write_cache(root, symbol, closes, start):
    day = start
    bars = []
    for close in closes:
        bars.append(Bar(day, float(close)))
        day += timedelta(days=1)
    save_series(root, Series(symbol, "America/New_York", "2026-11-12T12:00:00-05:00", tuple(bars)))
    return bars


def test_lock_writes_once_and_score_waits_for_settlement(tmp_path):
    questions = {
        "questions": [
            {
                "id": "vxn-demo",
                "resolve_session": "2026-11-20",
                "symbol": "^VXN",
                "comparison": "gt",
                "threshold": 30,
                "yes_when": "^VXN daily Close > 20",
            }
        ]
    }
    (tmp_path / "questions.json").write_text(json.dumps(questions))
    # Long enough for the analogue model: a year of state history plus 30 finished analogues.
    _write_cache(tmp_path, "^VXN", [18.0] * 400, date(2025, 9, 6))
    _write_cache(tmp_path, "^NDX", [100.0 + (i % 5) for i in range(400)], date(2025, 9, 6))
    # Last cached session is 2026-10-10. Freeze "now" after that close and before resolution.
    now = datetime(2026, 10, 11, 12, 0, tzinfo=NY)
    written = lock_command(tmp_path, now=now)
    assert len(written) == 1
    payload = json.loads(written[0].read_text())
    assert 0.0 <= payload["probability"] <= 1.0
    assert payload["evidence"][-1]["date"] <= payload["as_of_session"]
    with pytest.raises(SystemExit):
        lock_command(tmp_path, now=now)
    assert score_command(tmp_path) is None


def test_resolution_keeps_the_first_close(tmp_path, monkeypatch):
    questions = {
        "questions": [
            {
                "id": "vxn-demo",
                "resolve_session": "2026-11-11",
                "symbol": "^VXN",
                "comparison": "gt",
                "threshold": 30,
                "yes_when": "^VXN daily Close > 20",
            }
        ]
    }
    (tmp_path / "questions.json").write_text(json.dumps(questions))
    calls = {"n": 0}

    def fake_fetch(symbol):
        calls["n"] += 1
        close = 17.49 if calls["n"] == 1 else 30.0
        return Series(
            symbol,
            "America/New_York",
            f"fetch-{calls['n']}",
            (
                Bar(date(2026, 11, 10), 18.0),
                Bar(date(2026, 11, 11), close),
                Bar(date(2026, 11, 12), 18.2),
            ),
        )

    monkeypatch.setattr("forecast_log.commands.fetch_daily", fake_fetch)
    now = datetime(2026, 11, 12, 12, 0, tzinfo=NY)
    resolve_command(tmp_path, now=now)
    resolve_command(tmp_path, now=now)
    document = json.loads((tmp_path / "resolutions.json").read_text())
    assert document["resolutions"] == [
        {
            "question_id": "vxn-demo",
            "resolve_session": "2026-11-11",
            "symbol": "^VXN",
            "close": 17.49,
            "threshold": 30.0,
            "outcome": 0,
            "fetched_at": "fetch-1",
        }
    ]
    assert calls["n"] == 1


def test_missing_session_is_not_replaced_with_another_day(tmp_path, monkeypatch):
    questions = {
        "questions": [
            {
                "id": "vxn-demo",
                "resolve_session": "2026-11-11",
                "symbol": "^VXN",
                "comparison": "gt",
                "threshold": 30,
                "yes_when": "x",
            }
        ]
    }
    (tmp_path / "questions.json").write_text(json.dumps(questions))

    def fake_fetch(symbol):
        return Series(
            symbol,
            "America/New_York",
            "fetch",
            (Bar(date(2026, 11, 10), 18.0), Bar(date(2026, 11, 12), 19.0)),
        )

    monkeypatch.setattr("forecast_log.commands.fetch_daily", fake_fetch)
    resolve_command(tmp_path, now=datetime(2026, 11, 13, 12, 0, tzinfo=NY))
    document = json.loads((tmp_path / "resolutions.json").read_text())
    assert document["resolutions"] == []
    assert document["failures"][0]["reason"] == "no daily close for the resolve session"


def test_unclosed_intraday_bar_is_refetched_and_locked_after_close(tmp_path, monkeypatch):
    from forecast_log.bars import is_session_closed
    from forecast_log.db import get_series, unclosed_bars_summary, upsert_series
    from forecast_log.yahoo import fetch_incremental

    intraday_at = "2026-11-16T21:53:45-05:00"
    assert not is_session_closed(date(2026, 11, 17), "Asia/Shanghai", intraday_at)

    base_bars = [
        Bar(date(2026, 11, 10) + timedelta(days=i), 3600.0 + i, open=3595.0, high=3610.0, low=3590.0, is_closed=True)
        for i in range(6)
    ]
    intraday_bar = Bar(
        date(2026, 11, 17),
        3574.29,
        open=3585.67,
        high=3586.25,
        low=3565.59,
        volume=1000,
        is_closed=False,
    )
    upsert_series(
        tmp_path,
        Series("000001.SS", "Asia/Shanghai", intraday_at, tuple([*base_bars, intraday_bar])),
    )
    assert unclosed_bars_summary(tmp_path) == {"000001.SS": ["2026-11-17"]}

    post_close_at = "2026-11-17T02:30:00-05:00"
    assert is_session_closed(date(2026, 11, 17), "Asia/Shanghai", post_close_at)

    captured_starts = []

    def fake_fetch_daily(symbol, timeout=60, start=None):
        captured_starts.append(start)
        closed_bar = Bar(
            date(2026, 11, 17),
            3592.88,
            open=3585.67,
            high=3598.00,
            low=3565.59,
            volume=5000,
            is_closed=True,
        )
        return Series(symbol, "Asia/Shanghai", post_close_at, tuple([*base_bars[-3:], closed_bar]))

    monkeypatch.setattr("forecast_log.yahoo.fetch_daily", fake_fetch_daily)

    existing = get_series(tmp_path, "000001.SS")
    assert existing is not None
    assert not existing.bars[-1].is_closed

    refreshed = fetch_incremental("000001.SS", existing)
    upsert_series(tmp_path, refreshed)

    assert captured_starts[0] <= date(2026, 11, 12)
    final_series = get_series(tmp_path, "000001.SS")
    assert final_series.bars[-1].close == 3592.88
    assert final_series.bars[-1].volume == 5000
    assert final_series.bars[-1].is_closed is True
    assert unclosed_bars_summary(tmp_path) == {}


def test_all_refresh_symbols_and_intraday_cooldown(tmp_path):
    from forecast_log.db import refresh_check_summary, upsert_series
    from forecast_log.server import all_refresh_symbols

    # Custom DB symbol + GC=F + ^VXN are all included in the unified refresh symbol list
    base_bars = [
        Bar(date(2026, 11, 10) + timedelta(days=i), 100.0 + i, is_closed=True)
        for i in range(6)
    ]
    upsert_series(
        tmp_path,
        Series("GC=F", "America/New_York", "2026-11-16T01:02:04-05:00", tuple([*base_bars, Bar(date(2026, 11, 16), 3842.9, is_closed=False)])),
    )
    syms = all_refresh_symbols(tmp_path)
    assert "GC=F" in syms
    assert "^VXN" in syms
    assert "000001.SS" in syms
    assert "DX-Y.NYB" in syms

    # Case 1: GC=F on 2026-11-16 checked after close (2026-11-17 02:45 ET) -> overdue_bars triggers immediate refresh!
    after_close_now = datetime(2026, 11, 17, 2, 45, tzinfo=NY)
    check1 = refresh_check_summary(tmp_path, now=after_close_now, intraday_cooldown_sec=300)
    assert check1["overdue_bars"] == {"GC=F": ["2026-11-16"]}
    assert check1["needs_refresh"] is True

    # Case 2: Once GC=F 2026-11-16 is closed, and 2026-11-17 is active intraday fetched 30s ago -> cooldown suppresses redundant auto-refresh
    just_fetched_iso = "2026-11-17T02:44:30-05:00"
    upsert_series(
        tmp_path,
        Series(
            "GC=F",
            "America/New_York",
            just_fetched_iso,
            tuple([
                *base_bars,
                Bar(date(2026, 11, 16), 3855.0, is_closed=True),
                Bar(date(2026, 11, 17), 3860.0, is_closed=False),
            ]),
        ),
    )
    check2 = refresh_check_summary(tmp_path, now=after_close_now, intraday_cooldown_sec=300)
    assert check2["overdue_bars"] == {}
    assert check2["active_intraday_bars"] == {"GC=F": ["2026-11-17"]}
    assert check2["stale_intraday_bars"] == {}
    assert check2["needs_refresh"] is False

    # Case 3: 6 minutes later (still intraday), cooldown expires -> stale_intraday_bars triggers auto-refresh
    six_min_later = datetime(2026, 11, 17, 2, 51, tzinfo=NY)
    check3 = refresh_check_summary(tmp_path, now=six_min_later, intraday_cooldown_sec=300)
    assert check3["stale_intraday_bars"] == {"GC=F": ["2026-11-17"]}
    assert check3["needs_refresh"] is True


def test_needs_refresh_detects_qqq_bar_lag_behind_ndx_and_signals(tmp_path, monkeypatch):
    from forecast_log import server
    from forecast_log.artifacts_db import save_cross_market
    from forecast_log.db import upsert_series

    fetched_et = "2026-12-29T21:31:38-05:00"
    fetched_sh = "2026-12-30T10:31:38+08:00"
    upsert_series(
        tmp_path,
        Series("^NDX", "America/New_York", fetched_et, (
            Bar(date(2026, 12, 28), 27924.63, open=27814.03, is_closed=True),
            Bar(date(2026, 12, 29), 27755.77, open=27864.54, is_closed=True),
        )),
    )
    upsert_series(
        tmp_path,
        Series("SPY", "America/New_York", fetched_et, (
            Bar(date(2026, 12, 28), 738.58, open=736.55, is_closed=True),
            Bar(date(2026, 12, 29), 736.27, open=737.67, is_closed=True),
        )),
    )
    # QQQ bar stopped at 2026-12-28 while ^NDX and qqq signals already reached 2026-12-29
    upsert_series(
        tmp_path,
        Series("QQQ", "America/New_York", fetched_et, (
            Bar(date(2026, 12, 28), 678.67, open=676.19, is_closed=True),
        )),
    )
    upsert_series(
        tmp_path,
        Series("000001.SS", "Asia/Shanghai", fetched_sh, (
            Bar(date(2026, 12, 29), 3560.0, open=3555.0, is_closed=True),
        )),
    )
    for mkt, dates, fat in [
        ("ndx", ["2026-12-28", "2026-12-29"], fetched_et),
        ("spy", ["2026-12-28", "2026-12-29"], fetched_et),
        ("qqq", ["2026-12-28", "2026-12-29"], fetched_et),
        ("ssec", ["2026-12-29"], fetched_sh),
    ]:
        save_cross_market(tmp_path, mkt, {"fetched_at": fat, "time": dates, "flag": [0] * len(dates)})

    monkeypatch.setattr(server, "ROOT", tmp_path)
    assert server._needs_refresh(market="qqq") is True


def test_refresh_scope_isolation_and_missing_weekday_retry(tmp_path, monkeypatch):
    from forecast_log import server
    from forecast_log.artifacts_db import save_cross_market
    from forecast_log.db import symbol_needs_refresh, upsert_series

    # 1. US scope must never include A-share index, A-share stocks, or HK stocks
    us_syms = server.refresh_symbols_for_scope(tmp_path, market="qqq")
    assert "QQQ" in us_syms and "SPY" in us_syms and "^NDX" in us_syms
    assert all(not s.endswith((".SS", ".SZ", ".HK")) and s != "CN_RZRQ.EM" for s in us_syms)

    # 2. SSEC scope must only include China-side index/cross symbols (zero US core indices or single stocks)
    ssec_syms = server.refresh_symbols_for_scope(tmp_path, market="ssec")
    assert "000001.SS" in ssec_syms and "510300.SS" in ssec_syms and "CNY=X" in ssec_syms
    assert "QQQ" not in ssec_syms and "SPY" not in ssec_syms and "^NDX" not in ssec_syms
    assert "600900.SS" not in ssec_syms and "002463.SZ" not in ssec_syms and "0100.HK" not in ssec_syms
    assert server._SCOPE_LOCKS["us"] is not server._SCOPE_LOCKS["ssec"]

    # 3. Stale A-share / single-stock unclosed bar must NOT trigger US market refresh
    fetched_et = "2026-12-29T21:31:00-05:00"
    now_et = datetime(2026, 12, 29, 21, 50, tzinfo=NY)  # Beijing 2026-12-30 10:50
    for sym, px in [("^NDX", 27755.77), ("SPY", 736.27), ("QQQ", 674.72)]:
        upsert_series(
            tmp_path,
            Series(sym, "America/New_York", fetched_et, (
                Bar(date(2026, 12, 28), px, open=px, is_closed=True),
                Bar(date(2026, 12, 29), px, open=px, is_closed=True),
            )),
        )
    # A-share index and single stock have stale intraday unclosed bars fetched 20 min ago
    stale_sh = "2026-12-30T10:30:00+08:00"
    for sym in ("000001.SS", "600900.SS"):
        upsert_series(
            tmp_path,
            Series(sym, "Asia/Shanghai", stale_sh, (
                Bar(date(2026, 12, 29), 100.0, open=100.0, is_closed=True),
                Bar(date(2026, 12, 30), 101.0, open=100.5, is_closed=False),
            )),
        )
    for mkt in ("ndx", "spy", "qqq"):
        save_cross_market(tmp_path, mkt, {"fetched_at": fetched_et, "time": ["2026-12-28", "2026-12-29"], "flag": [0, 0]})
    save_cross_market(tmp_path, "ssec", {"fetched_at": stale_sh, "time": ["2026-12-29", "2026-12-30"], "flag": [0, 0]})

    monkeypatch.setattr(server, "ROOT", tmp_path)
    assert server._needs_refresh(market="qqq", now=now_et) is False
    assert server._needs_refresh(market="ssec", now=now_et) is True

    # 3b. Conversely, US midday unclosed bar must NOT trigger SSEC refresh when overnight closed US deps & SSEC are fresh;
    #     but once a new US session closes and SSEC's overnight US factor deps are missing, SSEC cascades to fetch them.
    fresh_sh = "2026-12-30T10:49:00+08:00"
    upsert_series(
        tmp_path,
        Series("000001.SS", "Asia/Shanghai", fresh_sh, (
            Bar(date(2026, 12, 29), 100.0, open=100.0, is_closed=True),
            Bar(date(2026, 12, 30), 101.0, open=100.5, is_closed=False),
        )),
    )
    save_cross_market(tmp_path, "ssec", {"fetched_at": fresh_sh, "time": ["2026-12-29", "2026-12-30"], "flag": [0, 0]})
    for dep_sym in server._ssec_us_closed_dep_symbols():
        upsert_series(
            tmp_path,
            Series(dep_sym, "America/New_York", fetched_et, (
                Bar(date(2026, 12, 28), 100.0, open=100.0, is_closed=True),
                Bar(date(2026, 12, 29), 101.0, open=100.5, is_closed=True),
            )),
        )
    # US midday trading (10:30 ET on 12-30, after A-share closed at 15:05 BJT): SSEC already closed + overnight 12-29 US closed
    after_cn_close = "2026-12-30T15:10:00+08:00"
    upsert_series(
        tmp_path,
        Series("000001.SS", "Asia/Shanghai", after_cn_close, (
            Bar(date(2026, 12, 29), 100.0, open=100.0, is_closed=True),
            Bar(date(2026, 12, 30), 101.0, open=100.5, is_closed=True),
        )),
    )
    save_cross_market(tmp_path, "ssec", {"fetched_at": after_cn_close, "time": ["2026-12-29", "2026-12-30"], "flag": [0, 0]})
    us_midday = datetime(2026, 12, 30, 10, 30, tzinfo=NY)
    assert server._needs_refresh(market="qqq", now=us_midday) is True
    assert server._needs_refresh(market="ssec", now=us_midday) is False
    # After US closes on 12-30 (17:00 ET = 06:00 BJT on 12-31), SSEC cascades to fetch missing 12-30 closed US deps
    after_us_close = datetime(2026, 12, 30, 17, 0, tzinfo=NY)
    assert server._needs_refresh(market="ssec", now=after_us_close) is True

    # 4. Missing expected weekday bar (Yahoo EOD lag on ALL US symbols) retries after 15-min cooldown
    lag_fetched = "2026-12-29T16:20:00-05:00"
    lag_series = Series("QQQ", "America/New_York", lag_fetched, (
        Bar(date(2026, 12, 28), 678.67, open=676.19, is_closed=True),
    ))
    assert symbol_needs_refresh("QQQ", lag_series, now=datetime(2026, 12, 29, 16, 25, tzinfo=NY)) is False
    assert symbol_needs_refresh("QQQ", lag_series, now=datetime(2026, 12, 29, 16, 40, tzinfo=NY)) is True

    # 5. Cross-market closed_only dependency: US midday trading must NOT trigger refresh on closed A-share stock;
    #    once US market closes (16:20 ET), it refreshes to capture the newly closed US macro bar.
    closed_us_prev = Series("SPY", "America/New_York", "2026-12-29T17:00:00-05:00", (
        Bar(date(2026, 12, 29), 736.27, open=737.67, is_closed=True),
    ))
    assert symbol_needs_refresh("SPY", closed_us_prev, now=datetime(2026, 12, 30, 10, 30, tzinfo=NY), closed_only=True) is False
    assert symbol_needs_refresh("SPY", closed_us_prev, now=datetime(2026, 12, 30, 16, 20, tzinfo=NY), closed_only=True) is True


def test_single_stock_fetch_budget_and_index_cache_isolation():
    import json
    import shutil
    import subprocess
    from pathlib import Path
    from forecast_log.champion import CORE_INDEX_BAR_SYMBOLS
    from forecast_log.stock_signals import STOCK_REGISTRY, stock_fetch_symbols

    repo_root = Path(__file__).resolve().parents[1]

    # 1. Index model cache symbol set must never include any single stock
    stock_syms = {cfg["symbol"] for cfg in STOCK_REGISTRY.values()}
    assert stock_syms.isdisjoint(set(CORE_INDEX_BAR_SYMBOLS))

    # 2. Every single stock's fetch list stays strictly bounded (<=25, safe under CF Free 50-subrequest cap)
    #    and HK stock `minimax` never fetches A-share stocks.
    for slug in STOCK_REGISTRY:
        fs = stock_fetch_symbols(slug)
        assert 3 <= len(fs) <= 25, f"{slug} fetch list too large: {len(fs)}"
    assert all(not s.endswith((".SS", ".SZ")) for s in stock_fetch_symbols("minimax"))

    # 3. Worker JS `fetchSymbolsForStock` must match Python `stock_fetch_symbols` 1:1 for all 25 stocks
    if shutil.which("node"):
        out = subprocess.check_output(
            [
                "node",
                "-e",
                (
                    'import("./deploy/stock_signals.mjs").then(({STOCK_REGISTRY, fetchSymbolsForStock}) => {'
                    'const res = {};'
                    'for (const slug of Object.keys(STOCK_REGISTRY)) res[slug] = fetchSymbolsForStock(slug);'
                    'console.log(JSON.stringify(res));'
                    '});'
                ),
            ],
            cwd=str(repo_root),
            text=True,
        )
        js_map = json.loads(out)
        assert set(js_map.keys()) == set(STOCK_REGISTRY.keys())
        for slug in STOCK_REGISTRY:
            assert js_map[slug] == list(stock_fetch_symbols(slug)), f"JS/Py fetch mismatch for {slug}"


def test_four_core_tables_schema_and_orthogonal_signals_join(tmp_path):
    from forecast_log.artifacts_db import load_agent_eval, load_cross_market, save_agent_eval, save_cross_market
    from forecast_log.db import connect, db_path, get_news_fetch, get_series, has_news_fetch, save_news_fetch, upsert_series

    # 1. 纯净股价写入 bars（保留 4 位小数原始精度，无信号列）
    upsert_series(
        tmp_path,
        Series(
            "QQQ",
            "America/New_York",
            "2026-11-16T21:30:00-05:00",
            (
                Bar(date(2026, 11, 13), 650.1234, open=648.5, high=652.0, low=647.0, volume=100, is_closed=True),
                Bar(date(2026, 11, 16), 661.7543, open=671.04, high=672.15, low=660.48, volume=200, is_closed=False),
            ),
        ),
    )

    # 2. 纯信号写入独立的 signals 表（不重复存 OHLCV）
    save_cross_market(
        tmp_path,
        "qqq",
        {
            "instrument": "QQQ",
            "fetched_at": "2026-11-16T21:30:00-05:00",
            "time": ["2026-11-13", "2026-11-16"],
            "flag": [1, 0],
            "flag_price_only": [1, 0],
            "score": [0.82, 0.12],
            "threshold": [0.54, 0.54],
            "outcome": [1, None],
            "hit3": [1, None],
            "components": {"composite": [1, 0], "cal_cpi": [0, 1]},
        },
    )

    # 3. 新闻写入单张 news 表（含空日占位）
    save_news_fetch(tmp_path, {"as_of": "2026-11-12", "source": "test", "documents": []})
    save_news_fetch(
        tmp_path,
        {
            "as_of": "2026-11-13",
            "source": "test",
            "documents": [{"id": "d1", "published_at": "2026-11-13", "title": "headline", "text": "body", "url": "https://e.com"}],
        },
    )
    assert has_news_fetch(tmp_path, date(2026, 11, 12))
    assert get_news_fetch(tmp_path, date(2026, 11, 12))["documents"] == []
    assert len(get_news_fetch(tmp_path, date(2026, 11, 13))["documents"]) == 1

    # 4. 做题结果写入扁平表 agent_eval
    save_agent_eval(
        tmp_path,
        "deepseek",
        {
            "n": 1,
            "scored_on_shared": 1,
            "generated_at": "2026-11-15T00:00:00Z",
            "bench": ["VXN-2026-01-05-h5"],
            "question_meta": {
                "VXN-2026-01-05-h5": {
                    "symbol": "^VXN",
                    "as_of": "2026-01-05",
                    "as_of_close": 19.5,
                    "resolve_session": "2026-01-12",
                    "horizon": 5,
                    "family": "level",
                    "threshold": 19.5,
                    "text": "Will ^VXN close above 19.5?",
                    "outcome": 1,
                }
            },
            "predictors": {
                "agent deepseek-chat": {"answers": {"VXN-2026-01-05-h5": 0.8}, "cost_usd_total": 0.01, "cost_usd_per_forecast": 0.01},
                "constant 0.5": {"answers": {"VXN-2026-01-05-h5": 0.5}},
            },
            "config": {"symbol": "^VXN", "model": "deepseek-chat", "models_merged": ["deepseek-chat"]},
        },
    )
    ag = load_agent_eval(tmp_path, "deepseek")
    assert ag is not None and ag["n"] == 1
    assert ag["predictors"]["agent deepseek-chat"]["brier"] == pytest.approx(0.04)

    # 4b. 多模型新闻打标写入 news_labels（JSON 文档列 + 联合主键）
    from forecast_log.db import existing_news_label_dates, list_news_label_models, load_news_labels, save_news_labels

    saved_cnt = save_news_labels(
        tmp_path,
        [
            {
                "as_of": "2026-11-13",
                "model": "deepseek-chat@api.deepseek.com",
                "prompt_version": "surprise-v1",
                "label": {"surprise": "strong", "direction": "bearish", "category": "macro", "evidence": "headline"},
                "meta": {"headlines_used": 1},
                "generated_at": "2026-11-13T12:00:00Z",
            },
            {
                "as_of": "2026-11-13",
                "model": "qwen3.8-flash",
                "prompt_version": "news-label-v1",
                "label": {"regime": "risk_off", "severity": 0.72, "novelty": 0.6},
                "meta": {"usage": {"cost_usd": 0.001}},
                "generated_at": "2026-11-13T12:01:00Z",
            },
        ],
    )
    assert saved_cnt == 2
    assert existing_news_label_dates(tmp_path, prompt_version="surprise-v1", model="deepseek-chat") == {"2026-11-13"}
    assert list_news_label_models(tmp_path, prompt_version="news-label-v1") == ["qwen3.8-flash"]
    loaded_labels = load_news_labels(tmp_path, as_of="2026-11-13")
    assert [r["model"] for r in loaded_labels] == ["deepseek-chat", "qwen3.8-flash"]
    assert loaded_labels[0]["meta"]["raw_model"] == "deepseek-chat@api.deepseek.com"

    # 确认全库严格只存在 6 张核心业务表（无外键约束）
    conn = connect(db_path(tmp_path))
    try:
        tables = sorted(
            r["name"]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        )
        sig_cols = {r["name"] for r in conn.execute("PRAGMA table_info(signals)").fetchall()}
        bar_cols = {r["name"] for r in conn.execute("PRAGMA table_info(bars)").fetchall()}
        fk_count = sum(
            len(conn.execute(f"PRAGMA foreign_key_list({t})").fetchall())
            for t in tables
        )
    finally:
        conn.close()
    assert tables == ["agent_eval", "bars", "chat_messages", "news", "news_labels", "signals"]
    assert fk_count == 0
    assert "close" not in sig_cols and "open" not in sig_cols
    assert "flag" not in bar_cols and "factors_packed" not in bar_cols

    # 更新 bars 收盘价与状态后，load_cross_market 自动通过关联拿到最新 OHLCV 与收盘状态
    upsert_series(
        tmp_path,
        Series(
            "QQQ",
            "America/New_York",
            "2026-11-17T17:00:00-05:00",
            (
                Bar(date(2026, 11, 13), 650.1234, open=648.5, high=652.0, low=647.0, volume=100, is_closed=True),
                Bar(date(2026, 11, 16), 662.00, open=671.04, high=673.00, low=660.48, volume=500, is_closed=True),
            ),
        ),
    )
    assert get_series(tmp_path, "QQQ").bars[0].close == 650.1234
    loaded = load_cross_market(tmp_path, "qqq")
    assert loaded["close"] == [650.12, 662.0]
    assert loaded["volume"] == [100, 500]
    assert loaded["flag"] == [1, 0]
    assert loaded["components"]["composite"] == [1, 0]
    assert loaded["components"]["cal_cpi"] == [0, 1]
    assert loaded["summary"]["flagged"] == 1
    assert loaded["latest"]["is_closed"] is True


def test_sell_signals_round_trip_and_summary(tmp_path):
    from forecast_log.artifacts_db import load_cross_market, save_cross_market
    from forecast_log.db import upsert_series

    upsert_series(
        tmp_path,
        Series(
            "^NDX",
            "America/New_York",
            "2026-11-18T17:00:00-05:00",
            (
                Bar(date(2026, 11, 10), 20000.0, open=19950.0, high=20050.0, low=19900.0, volume=100, is_closed=True),
                Bar(date(2026, 11, 11), 20100.0, open=20000.0, high=20150.0, low=19980.0, volume=110, is_closed=True),
                Bar(date(2026, 11, 12), 19800.0, open=20050.0, high=20080.0, low=19750.0, volume=120, is_closed=True),
            ),
        ),
    )
    save_cross_market(
        tmp_path,
        "ndx",
        {
            "instrument": "^NDX",
            "fetched_at": "2026-11-18T17:00:00-05:00",
            "time": ["2026-11-10", "2026-11-11", "2026-11-12"],
            "base_close": [20000.0, 20100.0, None],
            "close3": [19700.0, 20200.0, None],
            "close5": [19600.0, 20300.0, None],
            "hit3": [0, 1, None],
            "outcome": [0, 1, None],
            "flag": [0, 1, 0],
            "flag_price_only": [0, 1, 0],
            "sell_flag": [1, 0, 1],
            "score": [-1.2, 1.3, -1.5],
            "threshold": [0.9, 0.9, 0.9],
            "sell_threshold": [-0.8, -0.8, -0.8],
            "components": {"composite": [0, 1, 0]},
        },
    )
    loaded = load_cross_market(tmp_path, "ndx")
    assert loaded is not None
    assert loaded["sell_flag"] == [1, 0, 1]
    assert loaded["sell_threshold"] == [-0.8, -0.8, -0.8]
    assert loaded["components"]["sell_composite"] == [1, 0, 1]
    assert loaded["summary_sell"]["flagged"] == 1
    assert loaded["summary_sell"]["hit"] == 1.0
    assert loaded["summary_sell"]["hit3"] == 1.0
    assert loaded["latest"]["sell_flag"] == 1
    assert loaded["latest"]["sell_threshold"] == -0.8





