"""last_closed_day と note_empty_diff を直に呼び、市場外・引けの時刻の境・過去の日の枝を固めるテスト（#3603）"""

from datetime import date, datetime, timezone
from unittest.mock import patch

import pandas as pd
import pytest

from src.domain.types import StaleBarLag
from src.market_data import stale_bar_lag
from src.market_data.stale_bar_lag import (
    last_closed_day,
    note_empty_diff,
    reset_stale_bar_lags,
    take_stale_bar_lags,
)

_UTCNOW = "src.market_data.bar_close._utcnow"

# 2026-10-22（木）の東証の引けの前 15:29 JST と、引けちょうど 15:30 JST
_JP_BEFORE_CLOSE = datetime(2026, 10, 22, 6, 29, tzinfo=timezone.utc)
_JP_AT_CLOSE = datetime(2026, 10, 22, 6, 30, tzinfo=timezone.utc)
# 2026-12-08（火）の米国の引けの前 15:59 ET と、引けちょうど 16:00 ET（EST は UTC-5）
_US_BEFORE_CLOSE = datetime(2026, 12, 8, 20, 59, tzinfo=timezone.utc)
_US_AT_CLOSE = datetime(2026, 12, 8, 21, 0, tzinfo=timezone.utc)
# 2026-10-22（木）16:00 JST、東証の引けの後
_JP_AFTER_CLOSE = datetime(2026, 10, 22, 7, 0, tzinfo=timezone.utc)


def test_last_closed_day_returns_end_date_for_market_without_close_time():
    """MARKET_CLOSE に無い市場は、時刻を見ずに end_date の日を返す"""
    with patch(_UTCNOW, return_value=_JP_BEFORE_CLOSE) as utcnow:
        assert last_closed_day("hk", "2026-10-22") == date(2026, 10, 22)
    utcnow.assert_not_called()


@pytest.mark.parametrize(
    "market, now_utc, expected",
    [
        ("jp", _JP_BEFORE_CLOSE, date(2026, 10, 21)),
        ("jp", _JP_AT_CLOSE, date(2026, 10, 22)),
        ("us", _US_BEFORE_CLOSE, date(2026, 12, 7)),
        ("us", _US_AT_CLOSE, date(2026, 12, 8)),
    ],
)
def test_last_closed_day_splits_at_close_time(market, now_utc, expected):
    """引けの時刻の1分前は前の日、引けの時刻ちょうどは当日を返す"""
    end_date = now_utc.strftime("%Y-%m-%d")
    with patch(_UTCNOW, return_value=now_utc):
        assert last_closed_day(market, end_date) == expected


def test_last_closed_day_returns_past_end_date():
    """過去の日を取り直す回は、引けた日より前の end_date の日を返す"""
    with patch(_UTCNOW, return_value=_JP_AFTER_CLOSE):
        assert last_closed_day("jp", "2026-10-20") == date(2026, 10, 20)


def test_note_empty_diff_ignores_market_outside_jp_us():
    """jp・us 以外の市場は False を返し、控えも WARNING も増えない"""
    reset_stale_bar_lags()
    with (
        patch(_UTCNOW, return_value=_JP_AFTER_CLOSE),
        patch.object(stale_bar_lag, "logger") as lag_logger,
    ):
        noted = note_empty_diff("hk", "0700", pd.Timestamp("2026-10-01"), "2026-10-22")

    assert noted is False
    lag_logger.warning.assert_not_called()
    assert take_stale_bar_lags() == []


def test_note_empty_diff_holiday_only_gap_is_not_recorded():
    """休場日だけの空き（2026-11-23 勤労感謝の日の明けの朝、遅れ0）は False で控えが増えない"""
    reset_stale_bar_lags()
    morning = datetime(2026, 11, 23, 22, 32, tzinfo=timezone.utc)  # 11-24 07:32 JST
    with (
        patch(_UTCNOW, return_value=morning),
        patch.object(stale_bar_lag, "logger") as lag_logger,
    ):
        noted = note_empty_diff("jp", "7203", pd.Timestamp("2026-11-20"), "2026-11-24")

    assert noted is False
    lag_logger.warning.assert_not_called()
    assert take_stale_bar_lags() == []


def test_note_empty_diff_records_lag_and_take_empties_it():
    """遅れが1以上なら True を返し、控えを1件返したあと空になる"""
    reset_stale_bar_lags()
    with (
        patch(_UTCNOW, return_value=_JP_AFTER_CLOSE),
        patch.object(stale_bar_lag, "logger") as lag_logger,
    ):
        noted = note_empty_diff("jp", "7203", pd.Timestamp("2026-10-20"), "2026-10-22")

    assert noted is True
    lag_logger.warning.assert_called_once()
    assert take_stale_bar_lags() == [StaleBarLag("jp", "7203", "2026-10-20", 2)]
    assert take_stale_bar_lags() == []
