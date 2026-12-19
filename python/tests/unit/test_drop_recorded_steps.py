"""紙の split_adjust の drop_recorded_steps と公開の名前（#3663）

分割の記録に載った日を段差の並びから除く式を1か所にまとめた関数を直に呼ぶ。
"""

from datetime import date

import pandas as pd

from src.trading.brokers.paper.split_adjust import (
    PENDING_SPLIT_PERIOD,
    drop_recorded_steps,
    to_jst_date,
)

STEPS = [("2026-12-10", 2.0), ("2026-12-15", 3.0)]


def test_series_drops_recorded_days():
    splits = pd.Series([2.0], index=pd.to_datetime(["2026-12-10"]))
    assert drop_recorded_steps(STEPS, splits) == [("2026-12-15", 3.0)]


def test_not_series_keeps_all_steps():
    assert drop_recorded_steps(STEPS, None) == STEPS
    assert drop_recorded_steps(STEPS, {"2026-12-10": 2.0}) == STEPS


def test_non_positive_ratio_is_not_recorded():
    splits = pd.Series([0.0, -1.0], index=pd.to_datetime(["2026-12-10", "2026-12-15"]))
    assert drop_recorded_steps(STEPS, splits) == STEPS


def test_recorded_day_is_compared_as_jst_date():
    # 2026-12-14 15:30 UTC は JST で 2026-12-15 0:30
    index = pd.DatetimeIndex([pd.Timestamp("2026-12-14 15:30", tz="UTC")])
    splits = pd.Series([3.0], index=index)
    assert drop_recorded_steps(STEPS, splits) == [("2026-12-10", 2.0)]


def test_public_names():
    assert to_jst_date(pd.Timestamp("2026-12-14 15:30", tz="UTC")) == date(2026, 12, 15)
    assert PENDING_SPLIT_PERIOD.endswith("d")
