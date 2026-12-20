"""戻しの判定の上げ率の線と、偏った日の半分の境を直に縛るテスト（#3743）。

線ちょうどの 0.1・0.9 は線の内（judge.py の _outside_band の `>`・`<`）、
偏った日がちょうど半分なら当たり（judge_rollback の `skewed_days * 2 >= n_days`）。
"""

import pytest

from src.prediction.backtest_promotion.judge import (
    UP_RATE_HIGH,
    UP_RATE_LOW,
    _outside_band,
    _skewed_day_count,
    judge_rollback,
)

BT_CAND = {"hit_rate_minus_majority": 0.0}
OLD_BETTER = {"hit_rate_minus_majority": 0.1, "daily_rank_corr": 0.1}


def _live(up_rate: float) -> dict:
    return {"hit_rate_minus_majority": 0.0, "daily_rank_corr": 0.05, "predicted_up_rate": up_rate}


def _skew_reasons(triggered: list[str]) -> list[str]:
    return [t for t in triggered if "上がる予想の割合" in t]


def test_band_constants_are_point_one_and_point_nine():
    assert UP_RATE_LOW == 0.1
    assert UP_RATE_HIGH == 0.9


@pytest.mark.parametrize("rate", [0.1, 0.9, 0.5])
def test_rates_on_or_inside_the_line_are_inside_band(rate):
    assert _outside_band(rate) is False


@pytest.mark.parametrize("rate", [0.0999, 0.9001])
def test_rates_just_beyond_the_line_are_outside_band(rate):
    assert _outside_band(rate) is True


@pytest.mark.parametrize("daily", [None, {}])
def test_skewed_day_count_is_zero_without_daily_rates(daily):
    assert _skewed_day_count(daily) == 0


def test_skewed_day_count_counts_only_days_beyond_the_line():
    daily = {"jp:d1": 0.1, "jp:d2": 0.9, "jp:d3": 0.95, "us:d1": 0.05}
    assert _skewed_day_count(daily) == 2


@pytest.mark.parametrize("up_rate", [0.1, 0.9])
def test_pooled_rate_on_the_line_does_not_trigger(up_rate):
    d = judge_rollback(_live(up_rate), BT_CAND, OLD_BETTER, None, None)
    assert _skew_reasons(d.triggered) == []


def test_exactly_half_skewed_days_trigger_once():
    daily = {"jp:d1": 0.95, "jp:d2": 0.05, "jp:d3": 0.5, "jp:d4": 0.5}
    d = judge_rollback(_live(0.5), BT_CAND, OLD_BETTER, None, daily)
    reasons = _skew_reasons(d.triggered)
    assert len(reasons) == 1 and "2/4" in reasons[0]


def test_less_than_half_skewed_days_do_not_trigger():
    daily = {"jp:d1": 0.95, "jp:d2": 0.5, "jp:d3": 0.5, "jp:d4": 0.5}
    d = judge_rollback(_live(0.5), BT_CAND, OLD_BETTER, None, daily)
    assert _skew_reasons(d.triggered) == []


@pytest.mark.parametrize("daily", [None, {}])
def test_without_daily_rates_only_pooled_rate_is_seen(daily):
    d = judge_rollback(_live(0.5), BT_CAND, OLD_BETTER, None, daily)
    assert _skew_reasons(d.triggered) == []
    assert d.triggered == []
