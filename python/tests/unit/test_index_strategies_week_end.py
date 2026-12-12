"""週の最後の営業日を決める week_end_flags のテスト（#3101）。"""

from __future__ import annotations

import pandas as pd

from src.backtest.index_strategies import week_end_flags


def test_thursday_is_week_end_when_friday_is_missing() -> None:
    # 2024-03-25(月)〜03-28(木)、金曜 03-29 は休み、次の週は 04-01(月)〜04-02(火)
    index = pd.DatetimeIndex(
        ["2024-03-25", "2024-03-26", "2024-03-27", "2024-03-28", "2024-04-01", "2024-04-02"]
    )
    flags = week_end_flags(index)
    assert list(flags.index) == list(index)
    assert flags.tolist() == [False, False, False, True, False, True]


def test_friday_is_week_end_in_full_week() -> None:
    index = pd.bdate_range("2024-01-01", "2024-01-12")
    flags = week_end_flags(index)
    week_ends = [d.strftime("%Y-%m-%d") for d in index[flags.to_numpy()]]
    assert week_ends == ["2024-01-05", "2024-01-12"]


def test_last_day_of_series_is_week_end_even_midweek() -> None:
    # 並びの最後の日（水曜）は、次の行が無いので週の最後とみなす
    index = pd.DatetimeIndex(["2024-01-08", "2024-01-09", "2024-01-10"])
    flags = week_end_flags(index)
    assert flags.tolist() == [False, False, True]


def test_single_day_is_week_end() -> None:
    flags = week_end_flags(pd.DatetimeIndex(["2024-01-10"]))
    assert flags.tolist() == [True]
