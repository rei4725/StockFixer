"""流れの表の tail_days が accuracy_skip_trend の1つに寄っていることを確かめる（#3337）。"""

import pandas as pd
import pytest

from src.reporting import (
    accuracy_skip_trend,
    horizon_exit_trend,
    pre_close_alerts_trend,
    prediction_run_stats_trend,
    settle_trend,
)

# horizon_exit_trend は #3442 で包みから re-export に寄せた
_MODULES = [pre_close_alerts_trend, prediction_run_stats_trend, settle_trend, horizon_exit_trend]


def _old_tail_days(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """直す前の3つの写しの本文（4行とも同じだった）。"""
    if days <= 0:
        return df.iloc[0:0].reset_index(drop=True)
    keep = sorted(df["date"].unique())[-days:]
    return df[df["date"].isin(keep)].reset_index(drop=True)


def _frames() -> list[pd.DataFrame]:
    two_rows_same_day = pd.DataFrame(
        {
            "date": ["2026-12-01", "2026-12-02", "2026-12-02", "2026-12-03"],
            "value": [1, 2, 3, 4],
        }
    )
    shuffled_days = pd.DataFrame(
        {
            "date": ["2026-12-03", "2026-12-01", "2026-12-04", "2026-12-02"],
            "value": [10, 20, 30, 40],
        }
    )
    return [two_rows_same_day, shuffled_days]


@pytest.mark.parametrize("module", _MODULES, ids=lambda m: m.__name__)
def test_tail_days_is_the_accuracy_skip_trend_one(module) -> None:
    assert module.tail_days is accuracy_skip_trend.tail_days


@pytest.mark.parametrize("module", _MODULES, ids=lambda m: m.__name__)
@pytest.mark.parametrize("frame_index", [0, 1])
@pytest.mark.parametrize("days", [0, -1, 1, 2, 3, 10])
def test_tail_days_returns_same_rows_as_before(module, frame_index: int, days: int) -> None:
    df = _frames()[frame_index]
    got = module.tail_days(df, days)
    want = _old_tail_days(df, days)
    pd.testing.assert_frame_equal(got, want)


def test_tail_days_boundary_values() -> None:
    two_rows_same_day, shuffled_days = _frames()
    assert settle_trend.tail_days(two_rows_same_day, 0).empty
    assert settle_trend.tail_days(two_rows_same_day, -3).empty
    assert settle_trend.tail_days(two_rows_same_day, 1)["value"].tolist() == [4]
    assert settle_trend.tail_days(two_rows_same_day, 2)["value"].tolist() == [2, 3, 4]
    assert settle_trend.tail_days(two_rows_same_day, 10)["value"].tolist() == [1, 2, 3, 4]
    # 日の並びが入れ替わっていても、日付で新しい2日を残し、行の順は元のまま
    assert pre_close_alerts_trend.tail_days(shuffled_days, 2)["value"].tolist() == [10, 30]
