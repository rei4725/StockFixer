"""統合モデルの学習の記録の部品を直に確かめる（#3559）。

write_training_record を通す既存のテストでは通らない枝
（空の配列・予想と実際の長さの違い・整数でない市場の値・数字にならない市場の列）を見る。
"""

from unittest.mock import MagicMock

import numpy as np

from src.prediction import training_record
from src.prediction.training_record import (
    _direction_accuracy,
    _market_name,
    _paired,
    _rank_corr,
    _up_rate,
    _val_by_market,
)


def test_up_rate_empty_is_none():
    assert _up_rate([]) is None


def test_up_rate_counts_positive_share():
    assert _up_rate([1.0, -1.0, 0.0, 2.0]) == 0.5


def test_paired_length_mismatch_is_none():
    assert _paired([0.1, 0.2], [0.1]) is None


def test_paired_empty_is_none():
    assert _paired([], []) is None


def test_paired_same_length_returns_float_arrays():
    pair = _paired([1, 2], [3, 4])
    assert pair is not None
    pred, actual = pair
    assert pred.dtype == np.float64
    np.testing.assert_array_equal(pred, [1.0, 2.0])
    np.testing.assert_array_equal(actual, [3.0, 4.0])


def test_direction_accuracy_length_mismatch_is_none():
    assert _direction_accuracy([0.1, -0.2], [0.1]) is None


def test_rank_corr_length_mismatch_is_none():
    assert _rank_corr([0.1, -0.2, 0.3], [0.1, 0.2]) is None


def test_market_name_non_integer_value():
    assert _market_name(0.5) == "code_0.5"


def test_market_name_integer_float_maps_to_name():
    assert _market_name(1.0) == "jp"


def test_val_by_market_non_numeric_market_logs_error_once(monkeypatch):
    fake_logger = MagicMock()
    monkeypatch.setattr(training_record, "logger", fake_logger)

    result = _val_by_market([0.1, -0.2], [0.2, -0.1], ["jp", "us"])

    assert result is None
    assert fake_logger.error.call_count == 1


def test_val_by_market_pred_actual_length_mismatch_is_none(monkeypatch):
    fake_logger = MagicMock()
    monkeypatch.setattr(training_record, "logger", fake_logger)

    result = _val_by_market([0.1, -0.2, 0.3], [0.2, -0.1], [0, 1, 1])

    assert result is None
    fake_logger.error.assert_not_called()
