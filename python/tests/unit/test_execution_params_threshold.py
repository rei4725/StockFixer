"""8:50 の閾値の部品 _compute_market_threshold_scale と _base_threshold_with_readable を直に確かめる（#3625）。"""

from unittest.mock import patch

import pandas as pd
import pytest

from config.settings import BUY_THRESHOLD
from src.domain.trading_rules import (
    THRESHOLD_SCALE_MAX,
    THRESHOLD_SCALE_MIN,
    THRESHOLD_SCALE_MIN_ROWS,
)
from src.trading.execution.params import (
    _base_threshold_with_readable,
    _compute_market_threshold_scale,
)
from src.utils.optimal_params_loader import OptimalParamsUnreadableError

_GET_PARAMS = "src.trading.execution.params.get_optimal_params"

# 中央値 0.02・標準偏差 約0.038 で、倍率が上下の切り詰めの間に入る並び
_MID_SCALE_VALUES = [0.01, 0.01, 0.02, 0.05, 0.10]


def _preds(values: list) -> pd.DataFrame:
    return pd.DataFrame({"diff_ratio": values})


class TestComputeMarketThresholdScale:
    def test_empty_frame_returns_one(self):
        assert _compute_market_threshold_scale(pd.DataFrame()) == 1.0

    def test_missing_column_returns_one(self):
        frame = pd.DataFrame({"symbol": ["A"] * THRESHOLD_SCALE_MIN_ROWS})
        assert _compute_market_threshold_scale(frame) == 1.0

    def test_too_few_rows_returns_one(self):
        values = _MID_SCALE_VALUES[: THRESHOLD_SCALE_MIN_ROWS - 1]
        assert _compute_market_threshold_scale(_preds(values)) == 1.0

    def test_non_numeric_rows_are_not_counted(self):
        values: list = list(_MID_SCALE_VALUES[: THRESHOLD_SCALE_MIN_ROWS - 1]) + ["abc"]
        assert len(values) == THRESHOLD_SCALE_MIN_ROWS
        assert _compute_market_threshold_scale(_preds(values)) == 1.0

    def test_zero_median_returns_one(self):
        zeros = [0.0] * (THRESHOLD_SCALE_MIN_ROWS // 2 + 1)
        values = zeros + [0.1] * (THRESHOLD_SCALE_MIN_ROWS - len(zeros))
        assert _compute_market_threshold_scale(_preds(values)) == 1.0

    def test_zero_dispersion_returns_one(self):
        values = [0.01] * THRESHOLD_SCALE_MIN_ROWS
        assert _compute_market_threshold_scale(_preds(values)) == 1.0

    def test_small_dispersion_is_clamped_to_min(self):
        values = [1.0] * (THRESHOLD_SCALE_MIN_ROWS - 1) + [1.01]
        assert _compute_market_threshold_scale(_preds(values)) == THRESHOLD_SCALE_MIN

    def test_large_dispersion_is_clamped_to_max(self):
        values = [0.01] * (THRESHOLD_SCALE_MIN_ROWS - 1) + [1.0]
        assert _compute_market_threshold_scale(_preds(values)) == THRESHOLD_SCALE_MAX

    def test_unclamped_scale_is_std_over_median(self):
        series = pd.Series(_MID_SCALE_VALUES)
        expected = float(series.std()) / float(series.median())
        assert THRESHOLD_SCALE_MIN < expected < THRESHOLD_SCALE_MAX
        result = _compute_market_threshold_scale(_preds(_MID_SCALE_VALUES))
        assert result == pytest.approx(expected)

    def test_negative_diff_ratio_counts_as_absolute(self):
        positive = _compute_market_threshold_scale(_preds(_MID_SCALE_VALUES))
        negative = _compute_market_threshold_scale(_preds([-v for v in _MID_SCALE_VALUES]))
        mixed = _compute_market_threshold_scale(
            _preds([v if i % 2 else -v for i, v in enumerate(_MID_SCALE_VALUES)])
        )
        assert negative == pytest.approx(positive)
        assert mixed == pytest.approx(positive)


class TestBaseThresholdWithReadable:
    def test_unreadable_returns_default_and_false(self):
        with patch(_GET_PARAMS, side_effect=OptimalParamsUnreadableError("broken")):
            assert _base_threshold_with_readable("jp", "6501") == (abs(BUY_THRESHOLD), False)

    def test_negative_threshold_uses_absolute_value(self):
        with patch(_GET_PARAMS, return_value={"threshold": -0.012}):
            assert _base_threshold_with_readable("jp", "6501") == (0.012, True)

    @pytest.mark.parametrize("raw", ["abc", [0.01, 0.02]])
    def test_non_numeric_threshold_uses_default(self, raw):
        with patch(_GET_PARAMS, return_value={"threshold": raw}):
            assert _base_threshold_with_readable("jp", "6501") == (abs(BUY_THRESHOLD), True)

    def test_zero_threshold_uses_default(self):
        with patch(_GET_PARAMS, return_value={"threshold": 0}):
            assert _base_threshold_with_readable("jp", "6501") == (abs(BUY_THRESHOLD), True)

    def test_numeric_string_threshold_is_parsed(self):
        with patch(_GET_PARAMS, return_value={"threshold": "0.01"}):
            assert _base_threshold_with_readable("jp", "6501") == (0.01, True)

    def test_missing_params_uses_default(self):
        with patch(_GET_PARAMS, return_value=None):
            assert _base_threshold_with_readable("jp", "6501") == (abs(BUY_THRESHOLD), True)
