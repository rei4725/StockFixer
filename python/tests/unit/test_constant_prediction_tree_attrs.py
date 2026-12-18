"""_best_iteration と _tree_count を LightGBM・XGBoost・属性の無い形で直接確かめる（#2952）。

LightGBM の形は実学習のテストでしか見ておらず、そのテストは並列の回で飛ぶ。
ここはフェイクだけで、`-n 2` でも動く。
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import patch

from src.prediction.constant_prediction import (
    _best_iteration,
    _tree_count,
    check_unified_training,
)


def _lightgbm_like(best_iteration_: int, n_trees: int) -> SimpleNamespace:
    return SimpleNamespace(
        best_iteration_=best_iteration_,
        booster_=SimpleNamespace(num_trees=lambda: n_trees),
    )


def _xgboost_like(best_iteration: int, n_rounds: int) -> SimpleNamespace:
    return SimpleNamespace(
        best_iteration=best_iteration,
        get_booster=lambda: SimpleNamespace(num_boosted_rounds=lambda: n_rounds),
    )


def test_lightgbm_shape_reads_best_iteration_underscore() -> None:
    assert _best_iteration(_lightgbm_like(12, 30)) == 12


def test_lightgbm_shape_counts_trees_from_booster() -> None:
    assert _tree_count(_lightgbm_like(12, 30)) == 30


def test_xgboost_shape_zero_best_iteration_is_zero_not_none() -> None:
    result = _best_iteration(_xgboost_like(0, 51))
    assert result == 0
    assert result is not None


def test_xgboost_shape_counts_boosted_rounds() -> None:
    assert _tree_count(_xgboost_like(0, 51)) == 51


def test_best_iteration_wins_over_underscore_when_both_present() -> None:
    estimator = SimpleNamespace(best_iteration=5, best_iteration_=12)
    assert _best_iteration(estimator) == 5


def test_lightgbm_shape_zero_best_iteration_is_none() -> None:
    """LightGBM の best_iteration_ 0 は early stopping 無しの意味で、None と書く（#3615）。"""
    assert _best_iteration(_lightgbm_like(0, 500)) is None


def test_lightgbm_without_eval_set_logs_null_best_iteration(caplog) -> None:
    """eval_set 無しで木を全部学んだ LightGBM の形は、ログと記録で best_iteration が None。"""

    class _FakeLightGBM:
        model_name = "UnifiedStockLightGBM_challenger"

        def __init__(self) -> None:
            self.model = _lightgbm_like(0, 500)

    with (
        caplog.at_level(logging.INFO),
        patch("src.prediction.constant_prediction.write_training_record") as write,
        patch("src.prediction.ports._notification_port", None),
    ):
        check_unified_training(_FakeLightGBM(), None)

    assert "best_iteration=None trees=500" in caplog.text
    assert write.call_args.args[0].best_iteration is None


def test_no_tree_attributes_give_none() -> None:
    estimator = SimpleNamespace()
    assert _best_iteration(estimator) is None
    assert _tree_count(estimator) is None
