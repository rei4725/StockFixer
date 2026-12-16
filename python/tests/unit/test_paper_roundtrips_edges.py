"""紙の往復の時差つきの時刻・入口0の往復・時差の外しのテスト（#3429）"""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.reporting.paper_roundtrips import (
    ROUTE_PREDICTION,
    ROUTE_RULE,
    ROUTE_UNKNOWN,
    RoundTrip,
    _naive_utc,
    classify_route,
    summarize_roundtrips,
)

_JST = ZoneInfo("Asia/Tokyo")


def _trip(entry: float, exit_: float, qty: int = 10) -> RoundTrip:
    return RoundTrip(
        "A",
        qty,
        ROUTE_PREDICTION,
        entry,
        exit_,
        datetime(2026, 9, 1, 23, 50),
        datetime(2026, 9, 3, 7, 30),
    )


@pytest.mark.parametrize(
    ("jst", "naive_utc", "expected"),
    [
        # 8:50 JST は前の日の 23:50 UTC
        (datetime(2026, 9, 2, 8, 50, tzinfo=_JST), datetime(2026, 9, 1, 23, 50), ROUTE_PREDICTION),
        # 16:30 JST は 7:30 UTC
        (datetime(2026, 9, 2, 16, 30, tzinfo=_JST), datetime(2026, 9, 2, 7, 30), ROUTE_RULE),
        # 12:00 JST は 3:00 UTC
        (datetime(2026, 9, 2, 12, 0, tzinfo=_JST), datetime(2026, 9, 2, 3, 0), ROUTE_UNKNOWN),
    ],
)
def test_classify_route_converts_aware_time_to_utc(jst, naive_utc, expected):
    assert classify_route(jst) == expected
    assert classify_route(naive_utc) == expected
    assert classify_route(jst) == classify_route(naive_utc)


def test_classify_route_jst_hours_are_not_read_as_utc():
    # 時差を外さずに時だけを見ると 8 時・16 時で unknown になるはずのところ
    assert classify_route(datetime(2026, 9, 2, 8, 50)) == ROUTE_UNKNOWN
    assert classify_route(datetime(2026, 9, 2, 8, 50, tzinfo=_JST)) == ROUTE_PREDICTION


@pytest.mark.parametrize("entry", [0.0, -5.0])
def test_return_rate_is_none_for_non_positive_entry(entry):
    assert _trip(entry, 10.0).return_rate is None


def test_return_rate_for_positive_entry():
    assert _trip(100.0, 110.0).return_rate == pytest.approx(110.0 / 100.0 - 1)
    assert _trip(200.0, 150.0).return_rate == pytest.approx(150.0 / 200.0 - 1)


def test_zero_entry_win_is_counted_but_left_out_of_avg_win_return():
    trips = [
        _trip(100.0, 120.0),  # 勝ち 損益 +200、騰落率 +20%
        _trip(0.0, 10.0),  # 勝ち 損益 +100、騰落率は None
    ]
    for g in (lambda s: s.by_route[0], lambda s: s.by_month[0]):
        group = g(summarize_roundtrips(trips))
        assert group.trips == 2
        assert group.wins == 2
        assert group.pnl == pytest.approx(300.0)
        assert group.avg_win_return == pytest.approx(0.20)


def test_only_zero_entry_wins_have_no_avg_win_return():
    group = summarize_roundtrips([_trip(0.0, 10.0), _trip(0.0, 5.0)]).by_route[0]
    assert group.trips == 2
    assert group.wins == 2
    assert group.pnl == pytest.approx(150.0)
    assert group.avg_win_return is None


def test_naive_utc_converts_aware_value_to_naive_utc():
    ts = _naive_utc(pd.Timestamp("2026-09-02 08:50", tz="Asia/Tokyo"))
    assert ts.tzinfo is None
    assert ts == pd.Timestamp("2026-09-01 23:50")


def test_naive_utc_converts_aware_datetime_to_naive_utc():
    ts = _naive_utc(datetime(2026, 9, 2, 16, 30, tzinfo=_JST))
    assert ts.tzinfo is None
    assert ts == pd.Timestamp("2026-09-02 07:30")
    assert _naive_utc(datetime(2026, 9, 2, 7, 30, tzinfo=timezone.utc)) == ts


def test_naive_utc_keeps_naive_value():
    ts = _naive_utc(datetime(2026, 9, 2, 8, 50))
    assert ts.tzinfo is None
    assert ts == pd.Timestamp("2026-09-02 08:50")
