"""バックテストのシグナルに、本番の 8:50 と同じ閾値の床を当てる（#3858）。

床は2つ。予想の変化が MIN_CHANGE_RATIO 未満の足は買いも売りもしない（R-214）。
基準の閾値が 0 以下なら abs(BUY_THRESHOLD) に置き換える。同じ予想の系列と
同じ基準の閾値で、make_signal の最後の日の売買が本番の判定と合うことを確かめる。
"""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from config.settings import BUY_THRESHOLD, MIN_CHANGE_RATIO
from src.backtest.task import ReturnRegressionTask
from src.domain.threshold_floor import floor_base_threshold, is_small_change
from src.trading.execution.entry_sizing import _skip_small_change
from src.trading.execution.params import _attach_dynamic_thresholds, _attach_threshold_scale
from src.trading.execution.stats import _new_stats


def _history(pred: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": "7203",
            "predicted_at": [f"202612{i:02d}_225000" for i in range(len(pred))],
            "diff_ratio": pred.to_numpy(),
        }
    )


def _series(last: float, n: int = 40) -> pd.Series:
    rng = np.random.default_rng(3858)
    pred = pd.Series(rng.normal(0.0, 0.001, n))
    pred.iloc[-1] = last
    return pred


def _production_side(pred: pd.Series, base: float) -> tuple[int, float]:
    """本番の 8:50 の判定（_attach_dynamic_thresholds と _skip_small_change）で最後の日の向き。"""
    last = float(pred.iloc[-1])
    today = pd.DataFrame(
        {
            "market": ["jp"],
            "symbol": ["7203"],
            "predicted_at": ["20261299_225000"],
            "diff_ratio": [last],
            "multi_horizon_score": [last],
        }
    )
    with patch("src.trading.execution.params.get_optimal_params", return_value={"threshold": base}):
        enriched = _attach_dynamic_thresholds(_attach_threshold_scale(today, _history(pred[:-1])))
    row = enriched.iloc[0]
    effective = float(row["effective_buy_threshold"])
    if _skip_small_change(row, "7203", _new_stats(), "min_change", "スキップ"):
        return 0, effective
    if row["multi_horizon_score"] >= row["effective_buy_threshold"]:
        return 1, effective
    if row["multi_horizon_score"] <= row["effective_sell_threshold"]:
        return -1, effective
    return 0, effective


# (最後の日の予想, 基準の閾値)
_CASES = [
    (0.0025, 0.001),  # 0.003 未満で閾値×倍率を超える買い
    (-0.0025, 0.001),  # 0.003 未満で閾値×倍率を超える売り
    (0.0045, 0.0),  # 基準の閾値 0.0（本番は BUY_THRESHOLD×倍率）
    (-0.0045, 0.0),
    (0.0020, 0.0),
    (0.0200, 0.0),
    (-0.0200, 0.0),
    (0.0200, 0.001),
    (-0.0200, 0.001),
]


@pytest.mark.parametrize("last,base", _CASES)
def test_make_signal_last_day_matches_production(last: float, base: float) -> None:
    pred = _series(last)

    expected, effective = _production_side(pred, base)
    signal = ReturnRegressionTask(threshold=base).make_signal(pred)

    # 前提: 境目ちょうどの日は選ばない（本番は >=、バックテストは >）
    assert abs(abs(last) - effective) > 1e-6
    if base > 0 and abs(last) < MIN_CHANGE_RATIO:
        assert abs(last) > effective
    assert int(signal.iloc[-1]) == expected


def test_zero_base_equals_buy_threshold_base() -> None:
    rng = np.random.default_rng(1)
    pred = pd.Series(rng.normal(0.0, 0.006, 120))

    zero = ReturnRegressionTask(threshold=0.0).make_signal(pred)
    floored = ReturnRegressionTask(threshold=abs(BUY_THRESHOLD)).make_signal(pred)

    pd.testing.assert_series_equal(zero, floored)
    assert (zero != 0).any()


def test_small_change_days_never_trade() -> None:
    pred = pd.Series([0.0029, -0.0029, 0.0001, -0.0001] * 10)

    signal = ReturnRegressionTask(threshold=0.0001).make_signal(pred)

    assert (signal == 0).all()


def test_floor_base_threshold() -> None:
    assert floor_base_threshold(0.0, 0.005) == 0.005
    assert floor_base_threshold(-0.0, -0.005) == 0.005
    assert floor_base_threshold(-0.002, 0.005) == 0.002
    assert floor_base_threshold(0.004, 0.005) == 0.004


def test_is_small_change() -> None:
    assert is_small_change(0.0029, 0.003)
    assert is_small_change(-0.0029, 0.003)
    assert not is_small_change(0.003, 0.003)
    assert not is_small_change(-0.01, 0.003)
    assert not is_small_change(float("nan"), 0.003)
