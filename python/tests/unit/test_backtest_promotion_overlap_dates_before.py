"""
仮の入れ替えの後の夜に、取っておく日のうち候補の締め日より前の日を数える
overlap_dates_before を直に確かめるテスト（#3534）

締め日は swapped_train_end と同じく、時刻帯の無い日に丸めた値で渡す。
"""

import pandas as pd

from src.prediction.backtest_promotion.production_overlap import overlap_dates_before

_TRAIN_END = pd.Timestamp("2026-10-06")


def test_day_of_train_end_and_after_are_not_counted():
    """締め日の当日と後の日は数えず、前の日だけを YYYY-MM-DD で返す。"""
    days = [
        pd.Timestamp("2026-10-02"),
        pd.Timestamp("2026-10-05"),
        pd.Timestamp("2026-10-06"),
        pd.Timestamp("2026-10-07"),
    ]

    assert overlap_dates_before(days, _TRAIN_END) == ["2026-10-02", "2026-10-05"]


def test_unordered_dates_are_returned_oldest_first():
    """並びの崩れた日のリストを渡しても、古い順で返す。"""
    days = [
        pd.Timestamp("2026-10-05"),
        pd.Timestamp("2026-10-08"),
        pd.Timestamp("2026-10-01"),
        pd.Timestamp("2026-10-02"),
    ]

    assert overlap_dates_before(days, _TRAIN_END) == ["2026-10-01", "2026-10-02", "2026-10-05"]


def test_timestamps_with_time_are_compared_by_day():
    """時刻帯の無い時刻つきの日は日に丸めて比べ、締め日の当日の時刻つきの日は数えない。"""
    days = [
        pd.Timestamp("2026-10-05 15:00"),
        pd.Timestamp("2026-10-06 00:01"),
        pd.Timestamp("2026-10-06 23:59"),
    ]

    assert overlap_dates_before(days, _TRAIN_END) == ["2026-10-05"]


def test_empty_list_returns_empty():
    assert overlap_dates_before([], _TRAIN_END) == []
