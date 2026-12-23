from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import patch

from forecast_log import fuyao, yahoo
from forecast_log.bars import Bar, Series


def _ms(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, 0, 0, 0, tzinfo=fuyao.SHANGHAI).timestamp() * 1000)


def test_fuyao_index_and_etf_volume_normalization(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("FUYAO_API_KEY=test-key\n", encoding="utf-8")

    def fake_get(path: str, params: dict, api_key: str, timeout: float = 20.0) -> dict:
        assert api_key == "test-key"
        if path == "/api/a-share-index/prices/historical":
            assert params["thscode"] == "000001.SH"
            return {
                "code": 0,
                "data": {
                    "item": [
                        {
                            "date_ms": _ms(date(2026, 12, 11)),
                            "open_price": 3616.7,
                            "high_price": 3634.02,
                            "low_price": 3604.43,
                            "close_price": 3629.1,
                            "volume": 55840353000,
                        }
                    ]
                },
            }
        assert path == "/api/fund/market/historical"
        assert params["thscode"] == "510300.SH"
        return {
            "code": 0,
            "data": {
                "item": [
                    {
                        "date_ms": _ms(date(2026, 12, 11)),
                        "open_price": 4.06,
                        "high_price": 4.075,
                        "low_price": 4.025,
                        "close_price": 4.067,
                        "volume": 1097390930,
                    }
                ]
            },
        }

    with patch.object(fuyao, "_get_json", side_effect=fake_get):
        ssec = fuyao.fetch_daily("000001.SS", root=tmp_path)
        etf = fuyao.fetch_daily("510300.SS", root=tmp_path)

    assert ssec.bars[0].volume == 558404
    assert ssec.bars[0].close == 3629.1
    assert etf.bars[0].volume == 1097390930
    assert etf.bars[0].close == 4.067


def test_fuyao_incremental_preserves_old_history(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("FUYAO_API_KEY=test-key\n", encoding="utf-8")
    existing = Series(
        symbol="000001.SS",
        timezone="Asia/Shanghai",
        fetched_at="2026-12-10T15:10:00+08:00",
        bars=(
            Bar(date=date(2015, 1, 5), close=3350.5, volume=500000, is_closed=True),
            Bar(date=date(2026, 12, 10), close=3652.71, volume=473410, is_closed=True),
        ),
    )
    delta = Series(
        symbol="000001.SS",
        timezone="Asia/Shanghai",
        fetched_at="2026-12-11T15:10:00+08:00",
        bars=(
            Bar(date=date(2026, 12, 10), close=3652.71, volume=473410, is_closed=True),
            Bar(date=date(2026, 12, 11), close=3629.1, volume=558404, is_closed=True),
        ),
    )
    with patch.object(fuyao, "fetch_daily", return_value=delta):
        merged = fuyao.fetch_incremental("000001.SS", existing, root=tmp_path)

    assert [b.date for b in merged.bars] == [
        date(2015, 1, 5),
        date(2026, 12, 10),
        date(2026, 12, 11),
    ]


def test_market_incremental_falls_back_to_yahoo_on_fuyao_error(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("FUYAO_API_KEY=test-key\n", encoding="utf-8")
    existing = Series(
        symbol="000001.SS",
        timezone="Asia/Shanghai",
        fetched_at="2026-12-10T15:10:00+08:00",
        bars=(Bar(date=date(2026, 12, 10), close=3652.71, volume=473410, is_closed=True),),
    )
    yahoo_series = Series(
        symbol="000001.SS",
        timezone="Asia/Shanghai",
        fetched_at="2026-12-11T15:10:00+08:00",
        bars=(
            Bar(date=date(2026, 12, 10), close=3652.71, volume=473410, is_closed=True),
            Bar(date=date(2026, 12, 11), close=3629.1, volume=558400, is_closed=True),
        ),
    )

    with (
        patch.object(fuyao, "fetch_incremental", side_effect=fuyao.FuyaoError("rate limited")),
        patch.object(yahoo, "fetch_incremental", return_value=yahoo_series) as mock_yahoo,
    ):
        res = fuyao.fetch_market_incremental("000001.SS", existing, root=tmp_path)

    mock_yahoo.assert_called_once()
    assert res.bars[-1].date == date(2026, 12, 11)


def test_fuyao_news_flash_normalizes_items(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("FUYAO_API_KEY=test-key\n", encoding="utf-8")
    ts_ms = int(datetime(2026, 12, 14, 5, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)

    with patch.object(
        fuyao,
        "_get_json",
        return_value={
            "code": 0,
            "data": {
                "items": [
                    {
                        "id": "5885899",
                        "title": "央行开展逆回购操作",
                        "summary": "维护银行体系流动性合理充裕",
                        "encoded_url": "https://news.10jqka.com.cn/20261214/demo.shtml",
                        "create_time_ms": ts_ms,
                    }
                ]
            },
        },
    ):
        docs, err = fuyao.fetch_news_flash(root=tmp_path)

    assert err == ""
    assert len(docs) == 1
    assert docs[0]["source"] == "fuyao-ashare"
    assert docs[0]["title"] == "央行开展逆回购操作"
    assert docs[0]["domain"] == "news.10jqka.com.cn"
    assert docs[0]["published_at"] == "2026-12-14T05:00:00+00:00"


def test_resolve_fuyao_spec_covers_all_ashare_assets() -> None:
    assert fuyao.resolve_fuyao_spec("300475.SZ") == ("stock", "300475.SZ")
    assert fuyao.resolve_fuyao_spec("002475.SZ") == ("stock", "002475.SZ")
    assert fuyao.resolve_fuyao_spec("600900.SS") == ("stock", "600900.SH")
    assert fuyao.resolve_fuyao_spec("688041.SS") == ("stock", "688041.SH")
    assert fuyao.resolve_fuyao_spec("159732.SZ") == ("etf", "159732.SZ")
    assert fuyao.resolve_fuyao_spec("510300.SS") == ("etf", "510300.SH")
    assert fuyao.resolve_fuyao_spec("000001.SS") == ("index", "000001.SH")
    assert fuyao.resolve_fuyao_spec("399001.SZ") == ("index", "399001.SZ")
    assert fuyao.resolve_fuyao_spec("0100.HK") is None
    assert fuyao.resolve_fuyao_spec("^NDX") is None


def test_fuyao_stock_forward_adjust_and_ex_dividend_resync(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("FUYAO_API_KEY=test-key\n", encoding="utf-8")
    calls: list[dict] = []

    def fake_get(path: str, params: dict, api_key: str, timeout: float = 20.0) -> dict:
        calls.append({"path": path, "params": params})
        assert path == "/api/a-share/prices/historical"
        assert params["thscode"] == "300475.SZ"
        assert params["adjust"] == "forward"
        if len(calls) == 1:
            return {
                "code": 0,
                "data": {
                    "item": [
                        {
                            "date_ms": _ms(date(2026, 12, 22)),
                            "open_price": 93.81,
                            "high_price": 93.98,
                            "low_price": 89.31,
                            "close_price": 89.43,
                            "volume": 25531360,
                        },
                        {
                            "date_ms": _ms(date(2026, 12, 23)),
                            "open_price": 89.0,
                            "high_price": 90.63,
                            "low_price": 88.3,
                            "close_price": 88.31,
                            "volume": 8937625,
                        },
                    ]
                },
            }
        # Second call: full forward-adjusted resync from 2020-01-02
        return {
            "code": 0,
            "data": {
                "item": [
                    {
                        "date_ms": _ms(date(2020, 1, 2)),
                        "open_price": 6.82,
                        "high_price": 6.95,
                        "low_price": 6.72,
                        "close_price": 6.93,
                        "volume": 3843905,
                    },
                    {
                        "date_ms": _ms(date(2026, 12, 22)),
                        "open_price": 93.81,
                        "high_price": 93.98,
                        "low_price": 89.31,
                        "close_price": 89.43,
                        "volume": 25531360,
                    },
                    {
                        "date_ms": _ms(date(2026, 12, 23)),
                        "open_price": 89.0,
                        "high_price": 90.63,
                        "low_price": 88.3,
                        "close_price": 88.31,
                        "volume": 8937625,
                    },
                ]
            },
        }

    existing = Series(
        symbol="300475.SZ",
        timezone="Asia/Shanghai",
        fetched_at="2026-12-22T23:24:55-05:00",
        bars=(
            Bar(date=date(2020, 1, 2), open=7.59, high=7.72, low=7.50, close=7.71, volume=3843905, is_closed=True),
            Bar(date=date(2026, 12, 22), open=94.51, high=94.68, low=90.01, close=90.13, volume=25531360, is_closed=True),
        ),
    )
    with patch.object(fuyao, "_get_json", side_effect=fake_get):
        res = fuyao.fetch_incremental("300475.SZ", existing, root=tmp_path)

    assert len(calls) == 2  # triggered full forward-adjusted resync on 0.70 ex-dividend shift
    assert res.bars[0].close == 6.93
    assert res.bars[-2].close == 89.43
    assert res.bars[-1].open == 89.0
    assert res.bars[-1].high == 90.63
    assert res.bars[-1].volume == 8937625
