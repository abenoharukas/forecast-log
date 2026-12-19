from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from forecast_log import yahoo


NY = ZoneInfo("America/New_York")


def _sample_payload() -> dict:
    pre_start = int(datetime(2026, 12, 17, 4, 0, tzinfo=NY).timestamp())
    reg_start = int(datetime(2026, 12, 17, 9, 30, tzinfo=NY).timestamp())
    post_start = int(datetime(2026, 12, 17, 16, 0, tzinfo=NY).timestamp())
    post_end = int(datetime(2026, 12, 17, 20, 0, tzinfo=NY).timestamp())

    return {
        "chart": {
            "error": None,
            "result": [
                {
                    "meta": {
                        "exchangeTimezoneName": "America/New_York",
                        "regularMarketPrice": 667.39,
                        "regularMarketTime": post_start,
                        "chartPreviousClose": 640.0,
                        "currentTradingPeriod": {
                            "pre": {"start": pre_start, "end": reg_start},
                            "regular": {"start": reg_start, "end": post_start},
                            "post": {"start": post_start, "end": post_end},
                        },
                    },
                    "timestamp": [
                        pre_start + 60,
                        reg_start + 60,
                        post_start - 60,
                        post_start + 300,
                        post_end,
                    ],
                    "indicators": {
                        "quote": [
                            {
                                "close": [650.0, 665.0, 667.39, 663.0, 662.5],
                                "volume": [1200, 50000, 80000, 3500, 1500],
                            }
                        ]
                    },
                }
            ],
        }
    }


def test_parse_extended_hours_post_and_closed():
    payload = _sample_payload()
    in_post = datetime(2026, 12, 17, 17, 30, tzinfo=NY).timestamp()
    res = yahoo._parse_extended_hours("QQQ", payload, now_ts=in_post)

    assert res["session_phase"] == "post"
    assert res["extended_session"] == "post"
    assert res["regular_close"] == 667.39
    assert res["extended_price"] == 662.5
    assert res["extended_volume"] == 5000
    assert res["extended_change"] == round(662.5 - 667.39, 4)
    assert res["extended_change_pct"] == round(662.5 / 667.39 - 1.0, 6)
    assert res["session_date"] == "2026-12-17"

    # After 20:00 ET (closed), it still surfaces the latest post-market quote as sentiment reference.
    after_close = datetime(2026, 12, 17, 22, 0, tzinfo=NY).timestamp()
    closed_res = yahoo._parse_extended_hours("QQQ", payload, now_ts=after_close)
    assert closed_res["session_phase"] == "closed"
    assert closed_res["extended_session"] == "post"
    assert closed_res["extended_price"] == 662.5


def test_parse_extended_hours_pre_market_only():
    pre_start = int(datetime(2026, 12, 18, 4, 0, tzinfo=NY).timestamp())
    reg_start = int(datetime(2026, 12, 18, 9, 30, tzinfo=NY).timestamp())
    post_start = int(datetime(2026, 12, 18, 16, 0, tzinfo=NY).timestamp())
    post_end = int(datetime(2026, 12, 18, 20, 0, tzinfo=NY).timestamp())

    payload = {
        "chart": {
            "error": None,
            "result": [
                {
                    "meta": {
                        "exchangeTimezoneName": "America/New_York",
                        "regularMarketPrice": 667.39,
                        "chartPreviousClose": 667.39,
                        "currentTradingPeriod": {
                            "pre": {"start": pre_start, "end": reg_start},
                            "regular": {"start": reg_start, "end": post_start},
                            "post": {"start": post_start, "end": post_end},
                        },
                    },
                    "timestamp": [pre_start + 300, pre_start + 600],
                    "indicators": {"quote": [{"close": [669.0, 670.5], "volume": [400, 600]}]},
                }
            ],
        }
    }
    in_pre = datetime(2026, 12, 18, 6, 0, tzinfo=NY).timestamp()
    res = yahoo._parse_extended_hours("QQQ", payload, now_ts=in_pre)

    assert res["session_phase"] == "pre"
    assert res["extended_session"] == "pre"
    assert res["regular_close"] == 667.39
    assert res["extended_price"] == 670.5
    assert res["extended_volume"] == 1000
    assert res["extended_change_pct"] == round(670.5 / 667.39 - 1.0, 6)
