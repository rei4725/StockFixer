"""取得の道の分割の残りの判定を、市場の営業日で数えること（#3614）

jp: 2026-12-25 の段差を 2027-01-05 の最新の足から数えると、平日では 7 日で窓（5営業日）の外、
東証の営業日（12-31・01-01 は休場）では 12-28・29・30・01-04・05 の 5 日で窓の内になる。
us: 2026-12-28 の段差を 2027-01-05 から数えると、平日では 6 日、米国の営業日（元日を除く）では 5 日。
分割の記録の近さ（near_day）も、記録の日と段差の日の間を同じ休場をまたいで数える。
"""

from typing import List, Optional

import pandas as pd

from src.market_data.split_refetch import split_residual_steps, steps_near_split_records

_JP_HOLIDAYS = ["2026-12-31", "2027-01-01"]
_US_HOLIDAYS = ["2026-12-25", "2027-01-01"]
_LATEST = "2027-01-05"


def _days(holidays: List[str]) -> pd.DatetimeIndex:
    days = pd.bdate_range("2026-12-01", _LATEST)
    return days[~days.isin(pd.DatetimeIndex(holidays))]


def _bars(
    holidays: List[str],
    step: str,
    ratio: float,
    split_day: Optional[str] = None,
    split_ratio: float = 3.0,
) -> pd.DataFrame:
    """step の足から終値が ratio 倍になる足。split_day に分割の記録を置く（休場の日の足は無い）"""
    days = _days(holidays)
    close = pd.Series(1000.0, index=days)
    close[days >= pd.Timestamp(step)] *= ratio
    splits = pd.Series(0.0, index=days)
    if split_day is not None:
        splits[pd.Timestamp(split_day)] = split_ratio
    return pd.DataFrame({"Close": close, "Stock Splits": splits})


# --- 記録待ちの分割の窓（is_pending_split に market を渡す） ---


def test_jp_pending_split_across_year_end_holidays_is_residual():
    bars = _bars(_JP_HOLIDAYS, "2026-12-25", 0.5)

    assert split_residual_steps("jp", "7203", bars, bars) == [("2026-12-25", 0.5)]


def test_us_pending_split_across_new_year_holiday_is_residual():
    bars = _bars(_US_HOLIDAYS, "2026-12-28", 0.5)

    assert split_residual_steps("us", "AAPL", bars, bars) == [("2026-12-28", 0.5)]


def test_pending_split_without_market_still_counts_weekdays():
    bars = _bars(_JP_HOLIDAYS, "2026-12-25", 0.5)

    assert steps_near_split_records([("2026-12-25", 0.5)], bars) == []


# --- 分割の記録の近さ（near_day） ---
# 比 0.4 は単純な分割の比にも記録の比 3.0 にも近くないので、近さだけで決まる


def test_jp_split_record_across_year_end_holidays_is_near():
    bars = _bars(_JP_HOLIDAYS, _LATEST, 0.4, split_day="2026-12-25")

    assert split_residual_steps("jp", "7203", bars, bars) == [(_LATEST, 0.4)]


def test_us_split_record_across_new_year_holiday_is_near():
    bars = _bars(_US_HOLIDAYS, _LATEST, 0.4, split_day="2026-12-28")

    assert split_residual_steps("us", "AAPL", bars, bars) == [(_LATEST, 0.4)]


def test_split_record_without_market_still_counts_weekdays():
    bars = _bars(_JP_HOLIDAYS, _LATEST, 0.4, split_day="2026-12-25")

    assert steps_near_split_records([(_LATEST, 0.4)], bars) == []


def test_jp_split_record_beyond_window_is_not_near():
    """東証の営業日でも 6 日離れた記録は近くない（12-24 から 01-05）。"""
    bars = _bars(_JP_HOLIDAYS, _LATEST, 0.4, split_day="2026-12-24")

    assert split_residual_steps("jp", "7203", bars, bars) == []
