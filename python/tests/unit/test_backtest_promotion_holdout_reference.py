"""holdout_reference.snap_to_trading_day を直に確かめる（週末・東証の休場・窓の外）。"""

import pandas as pd
import pytest

from src.prediction.backtest_promotion.holdout_reference import snap_to_trading_day

# 2026-07-16 は木曜、07-17 は金曜。07-20 は海の日（東証の休場、月曜）
WINDOW = [pd.Timestamp("2026-07-14"), pd.Timestamp("2026-07-16"), pd.Timestamp("2026-07-17")]


@pytest.mark.parametrize("market", ["jp", "us"])
def test_weekend_after_window_end_snaps_to_friday(market):
    assert snap_to_trading_day("2026-07-19", market, WINDOW) == "2026-07-17"


def test_jp_holiday_after_window_end_snaps_to_previous_trading_day():
    assert snap_to_trading_day("2026-07-20", "jp", WINDOW) == "2026-07-17"


def test_us_weekday_after_window_end_is_outside_window():
    # us は東証の表を使わず平日で見るので、海の日の月曜は取引日になりうる
    assert snap_to_trading_day("2026-07-20", "us", WINDOW) is None


def test_trading_day_after_window_end_is_outside_window():
    assert snap_to_trading_day("2026-07-22", "jp", WINDOW) is None


def test_day_inside_window_snaps_to_last_earlier_day():
    assert snap_to_trading_day("2026-07-15", "jp", WINDOW) == "2026-07-14"


@pytest.mark.parametrize("base, days", [(None, WINDOW), ("2026-07-17", []), ("2026-07-13", WINDOW)])
def test_no_snap_without_base_days_or_earlier_day(base, days):
    assert snap_to_trading_day(base, "jp", days) is None
