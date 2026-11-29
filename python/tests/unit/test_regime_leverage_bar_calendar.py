"""bar_calendar の引けと営業日を数える関数を直に import して確かめる(#2213)。

日付の例は src/domain/us_market_holidays.py の規則から出した。
"""

from datetime import date, datetime, timedelta, timezone

from src.domain.us_market_holidays import is_us_business_day
from src.trading.regime_leverage_strategy.bar_calendar import (
    _as_aware,
    _latest_expected_bar_date,
    _us_business_days_behind,
    _weekdays_behind,
)

JST = timezone(timedelta(hours=9))


class TestLatestExpectedBarDate:
    def test_summer_time_before_close_returns_previous_business_day(self) -> None:
        # 2026-07-15 は水曜で夏時間(EDT, UTC-4)なので、16:00 の引けは 20:00 UTC
        now = datetime(2026, 7, 15, 19, 59, tzinfo=timezone.utc)
        assert _latest_expected_bar_date(now) == date(2026, 7, 14)

    def test_summer_time_at_close_returns_same_day(self) -> None:
        # 夏時間の 2026-07-15 は 20:00 UTC ちょうどで引けている
        now = datetime(2026, 7, 15, 20, 0, tzinfo=timezone.utc)
        assert _latest_expected_bar_date(now) == date(2026, 7, 15)

    def test_winter_time_before_close_returns_previous_business_day(self) -> None:
        # 2026-01-14 は水曜で冬時間(EST, UTC-5)なので、引けは 21:00 UTC。
        # 前の日の 01-13 は火曜で、キング牧師記念日(1月の第3月曜 01-19)より前なので営業日
        now = datetime(2026, 1, 14, 20, 59, tzinfo=timezone.utc)
        assert _latest_expected_bar_date(now) == date(2026, 1, 13)

    def test_winter_time_at_close_returns_same_day(self) -> None:
        # 冬時間の 2026-01-14 は 21:00 UTC ちょうどで引けている
        now = datetime(2026, 1, 14, 21, 0, tzinfo=timezone.utc)
        assert _latest_expected_bar_date(now) == date(2026, 1, 14)

    def test_same_utc_time_differs_between_summer_and_winter(self) -> None:
        # 20:30 UTC は、夏時間なら引けの後(20:00)、冬時間なら引けの前(21:00)
        summer = datetime(2026, 7, 15, 20, 30, tzinfo=timezone.utc)
        winter = datetime(2026, 1, 14, 20, 30, tzinfo=timezone.utc)
        assert _latest_expected_bar_date(summer) == date(2026, 7, 15)
        assert _latest_expected_bar_date(winter) == date(2026, 1, 13)

    def test_saturday_after_good_friday_returns_thursday(self) -> None:
        # 2026 年の復活祭は 04-05 の日曜で、Good Friday はその2日前の 04-03(金曜)
        assert not is_us_business_day(date(2026, 4, 3))
        now = datetime(2026, 4, 4, 15, 0, tzinfo=timezone.utc)
        assert _latest_expected_bar_date(now) == date(2026, 4, 2)

    def test_naive_now_is_treated_as_utc(self) -> None:
        # タイムゾーンの無い 20:30 は UTC とみなすので、夏時間の 07-15 は引けの後
        naive = datetime(2026, 7, 15, 20, 30)
        aware = datetime(2026, 7, 15, 20, 30, tzinfo=timezone.utc)
        assert _latest_expected_bar_date(naive) == _latest_expected_bar_date(aware)
        assert _latest_expected_bar_date(naive) == date(2026, 7, 15)


class TestBusinessDaysBehind:
    def test_thanksgiving_counts_for_weekdays_but_not_business_days(self) -> None:
        # 2026 年の感謝祭は11月の第4木曜の 11-26。翌日の 11-27(金曜)は規則に無く営業日
        last_bar = date(2026, 11, 25)
        expected_bar = date(2026, 11, 27)
        assert _us_business_days_behind(last_bar, expected_bar) == 1
        assert _weekdays_behind(last_bar, expected_bar) == 2

    def test_same_day_is_zero(self) -> None:
        # 2026-11-25 は水曜の営業日で、自分自身との差は数えない
        day = date(2026, 11, 25)
        assert _us_business_days_behind(day, day) == 0
        assert _weekdays_behind(day, day) == 0

    def test_weekend_is_skipped_by_both(self) -> None:
        # 2026-11-20 は金曜、11-23 は月曜で、間の土日はどちらも数えない
        assert _us_business_days_behind(date(2026, 11, 20), date(2026, 11, 23)) == 1
        assert _weekdays_behind(date(2026, 11, 20), date(2026, 11, 23)) == 1


class TestAsAware:
    def test_naive_gets_utc(self) -> None:
        result = _as_aware(datetime(2026, 7, 15, 20, 30))
        assert result == datetime(2026, 7, 15, 20, 30, tzinfo=timezone.utc)
        assert result.tzinfo is timezone.utc

    def test_aware_is_returned_unchanged(self) -> None:
        # JST の時刻は UTC に直さず、そのタイムゾーンのまま返す
        aware = datetime(2026, 7, 16, 5, 30, tzinfo=JST)
        result = _as_aware(aware)
        assert result is aware
        assert result.tzinfo is JST
