"""hit_rate_lines と _symbol_hit_rate_lines を直に呼ぶテスト（#3583）。"""

from __future__ import annotations

import math
from unittest.mock import patch

import pandas as pd
import pytest

from src.orchestration.jobs.drift_check import _symbol_hit_rate_lines
from src.reporting.drift_thresholds import DriftThresholds, hit_rate_lines

_BASE = 0.30
_MARGIN = 0.20


def _thresholds() -> DriftThresholds:
    return DriftThresholds(hit_rate_relative_margin=_MARGIN)


class TestHitRateLines:
    def test_empty_table_returns_empty_float_series(self) -> None:
        empty = pd.DataFrame({"n_samples": pd.Series([], dtype=int)})
        lines = hit_rate_lines(empty, _thresholds(), _BASE)
        assert len(lines) == 0
        assert lines.dtype == float

    @pytest.mark.parametrize("n", [20, 40])
    def test_reference_or_more_samples_keep_base_line(self, n: int) -> None:
        table = pd.DataFrame({"n_samples": [n]})
        lines = hit_rate_lines(table, _thresholds(), _BASE)
        assert lines.iloc[0] == pytest.approx(_BASE)

    def test_ten_samples_widen_by_sqrt_two(self) -> None:
        table = pd.DataFrame({"n_samples": [10]})
        lines = hit_rate_lines(table, _thresholds(), _BASE)
        expected = _BASE - _MARGIN * (math.sqrt(2.0) - 1.0)
        assert lines.iloc[0] == pytest.approx(expected)

    def test_zero_samples_clipped_to_one(self) -> None:
        table = pd.DataFrame({"n_samples": [0, 1]})
        lines = hit_rate_lines(table, _thresholds(), _BASE)
        assert lines.iloc[0] == pytest.approx(lines.iloc[1])
        assert lines.iloc[0] == pytest.approx(_BASE - _MARGIN * (math.sqrt(20.0) - 1.0))

    def test_index_matches_input(self) -> None:
        table = pd.DataFrame({"n_samples": [10, 20, 5]}, index=[7, 3, 11])
        lines = hit_rate_lines(table, _thresholds(), _BASE)
        assert list(lines.index) == [7, 3, 11]


class TestSymbolHitRateLines:
    def test_returns_line_per_market_symbol(self) -> None:
        triggered = pd.DataFrame(
            {
                "market": ["jp", "us"],
                "symbol": ["7203", "AAPL"],
                "n_samples": [10, 20],
            }
        )
        result = _symbol_hit_rate_lines(triggered, _thresholds(), _BASE)
        assert result is not None
        assert set(result) == {("jp", "7203"), ("us", "AAPL")}
        assert all(isinstance(v, float) for v in result.values())
        assert result[("jp", "7203")] == pytest.approx(_BASE - _MARGIN * (math.sqrt(2.0) - 1.0))
        assert result[("us", "AAPL")] == pytest.approx(_BASE)

    def test_missing_market_column_returns_none_and_logs_error(self) -> None:
        triggered = pd.DataFrame({"symbol": ["AAPL"], "n_samples": [10]})
        with patch("src.orchestration.jobs.drift_check.logger") as mock_logger:
            result = _symbol_hit_rate_lines(triggered, _thresholds(), _BASE)
        assert result is None
        mock_logger.error.assert_called_once()
