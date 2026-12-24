"""domain.threshold_scale のユニットテスト (#3844)

閾値の倍率の式を domain の1つの関数にまとめた後も、バックテストの
_build_threshold_series の値が前の式と全部一致することを確かめる。
"""

import unittest

import numpy as np
import pandas as pd

from src.backtest.task import _build_threshold_series
from src.domain.threshold_scale import latest_threshold_scale, threshold_scale_series


def _legacy_build_threshold_series(
    pred: pd.Series,
    base_threshold: float,
    window: int = 20,
    min_scale: float = 0.5,
    max_scale: float = 2.0,
) -> pd.Series:
    """直す前の backtest.task._build_threshold_series の写し (比べる基準)。"""
    threshold = pd.Series(float(base_threshold), index=pred.index, dtype=float)
    if base_threshold <= 0:
        return threshold
    min_periods = min(window, max(5, window // 2))
    rolling_std = pred.rolling(window=window, min_periods=min_periods).std()
    positive_std = rolling_std.where(rolling_std > 0)
    baseline = positive_std.expanding().median().shift(1)
    scale = (rolling_std / baseline).clip(lower=min_scale, upper=max_scale).fillna(1.0)
    return threshold * scale


def _make_pred_with_regimes() -> pd.Series:
    """静かな期間・荒い期間・平坦な期間を含み、上下限の切りに当たる予想の系列。"""
    rng = np.random.default_rng(3844)
    calm = rng.normal(0.0, 0.001, 60)
    wild = rng.normal(0.0, 0.05, 40)
    tiny = rng.normal(0.0, 0.00001, 40)
    flat = np.zeros(25)
    values = np.concatenate([calm, wild, tiny, flat, calm[:30]])
    idx = pd.date_range("2024-01-01", periods=len(values), freq="B")
    return pd.Series(values, index=idx)


class TestThresholdSeriesMatchesLegacy(unittest.TestCase):
    """直す前と直した後で _build_threshold_series の値が全部一致する"""

    def test_all_values_match_legacy_formula(self):
        pred = _make_pred_with_regimes()
        for base in (0.003, 0.005, 0.01):
            for window in (5, 10, 20):
                expected = _legacy_build_threshold_series(pred, base, window=window)
                actual = _build_threshold_series(pred, base, window=window)
                pd.testing.assert_series_equal(actual, expected)

    def test_case_includes_neutral_and_clipped_values(self):
        pred = _make_pred_with_regimes()
        scale = threshold_scale_series(pred, window=20)
        # 系列の短い所・基準の無い所は 1.0
        self.assertTrue((scale.iloc[:10] == 1.0).all())
        # 上限 2.0 と下限 0.5 で切られた所がある
        self.assertAlmostEqual(float(scale.max()), 2.0)
        self.assertAlmostEqual(float(scale.min()), 0.5)
        self.assertTrue((scale == 2.0).any())
        self.assertTrue((scale == 0.5).any())

    def test_non_positive_base_is_floored(self):
        """基準の閾値 0 以下は本番と同じ床 (abs、0 なら BUY_THRESHOLD) を当てる (#3858)"""
        pred = _make_pred_with_regimes()
        for base, floored in ((0.0, 0.005), (-0.01, 0.01)):
            pd.testing.assert_series_equal(
                _build_threshold_series(pred, base),
                _legacy_build_threshold_series(pred, floored),
            )

    def test_custom_bounds_match_legacy(self):
        pred = _make_pred_with_regimes()
        expected = _legacy_build_threshold_series(pred, 0.005, min_scale=0.8, max_scale=1.5)
        actual = _build_threshold_series(pred, 0.005, min_scale=0.8, max_scale=1.5)
        pd.testing.assert_series_equal(actual, expected)


class TestLatestThresholdScale(unittest.TestCase):
    """latest_threshold_scale は系列の最後の値を返す"""

    def test_returns_last_value_of_series(self):
        pred = _make_pred_with_regimes()
        expected = float(threshold_scale_series(pred).iloc[-1])
        self.assertEqual(latest_threshold_scale(pred), expected)
        self.assertNotEqual(expected, 1.0)

    def test_short_series_returns_one(self):
        pred = pd.Series([0.01, -0.02, 0.005])
        self.assertEqual(latest_threshold_scale(pred), 1.0)

    def test_empty_series_returns_one(self):
        self.assertEqual(latest_threshold_scale(pd.Series([], dtype=float)), 1.0)

    def test_returns_python_float(self):
        pred = _make_pred_with_regimes()
        self.assertIsInstance(latest_threshold_scale(pred), float)


if __name__ == "__main__":
    unittest.main()
