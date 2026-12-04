"""ユニットテスト: ATRベースの予測変化率クリップ（range_clipping.py）"""

from __future__ import annotations

import math
import unittest

from src.prediction.range_clipping import atr_clip_max_ratio, clip_diff_ratio_to_atr_range


class TestClipDiffRatioToAtrRange(unittest.TestCase):
    def test_within_range_is_unchanged(self):
        # max_ratio = 3.0 * (10/1000) = 0.03、diff_ratio=0.01 は範囲内
        result = clip_diff_ratio_to_atr_range(0.01, atr=10.0, current_price=1000.0)
        self.assertAlmostEqual(result, 0.01)

    def test_positive_outlier_is_clipped_to_max(self):
        # max_ratio = 3.0 * (10/1000) = 0.03、diff_ratio=0.50 は外れ値
        result = clip_diff_ratio_to_atr_range(0.50, atr=10.0, current_price=1000.0)
        self.assertAlmostEqual(result, 0.03)

    def test_negative_outlier_is_clipped_to_min(self):
        result = clip_diff_ratio_to_atr_range(-0.50, atr=10.0, current_price=1000.0)
        self.assertAlmostEqual(result, -0.03)

    def test_atr_none_returns_unchanged(self):
        result = clip_diff_ratio_to_atr_range(0.50, atr=None, current_price=1000.0)
        self.assertAlmostEqual(result, 0.50)

    def test_atr_zero_returns_unchanged(self):
        result = clip_diff_ratio_to_atr_range(0.50, atr=0.0, current_price=1000.0)
        self.assertAlmostEqual(result, 0.50)

    def test_atr_negative_returns_unchanged(self):
        result = clip_diff_ratio_to_atr_range(0.50, atr=-5.0, current_price=1000.0)
        self.assertAlmostEqual(result, 0.50)

    def test_current_price_zero_returns_unchanged(self):
        result = clip_diff_ratio_to_atr_range(0.50, atr=10.0, current_price=0.0)
        self.assertAlmostEqual(result, 0.50)

    def test_current_price_negative_returns_unchanged(self):
        result = clip_diff_ratio_to_atr_range(0.50, atr=10.0, current_price=-100.0)
        self.assertAlmostEqual(result, 0.50)

    def test_custom_atr_multiplier_widens_range(self):
        result = clip_diff_ratio_to_atr_range(
            0.50, atr=10.0, current_price=1000.0, atr_multiplier=10.0
        )
        # max_ratio = 10.0 * (10/1000) = 0.10 なのでまだクリップされる
        self.assertAlmostEqual(result, 0.10)

    def test_horizon_scales_range_by_sqrt(self):
        # horizon=1: max_ratio=0.03, horizon=4: max_ratio=0.03*sqrt(4)=0.06
        result_h1 = clip_diff_ratio_to_atr_range(0.50, atr=10.0, current_price=1000.0, horizon=1)
        result_h4 = clip_diff_ratio_to_atr_range(0.50, atr=10.0, current_price=1000.0, horizon=4)
        self.assertAlmostEqual(result_h1, 0.03)
        self.assertAlmostEqual(result_h4, 0.03 * math.sqrt(4))
        self.assertGreater(result_h4, result_h1)

    def test_boundary_value_is_not_clipped(self):
        # diff_ratio がちょうど max_ratio の場合はクリップされない（境界値）
        max_ratio = 3.0 * (10.0 / 1000.0)
        result = clip_diff_ratio_to_atr_range(max_ratio, atr=10.0, current_price=1000.0)
        self.assertAlmostEqual(result, max_ratio)

    def test_zero_diff_ratio_unchanged(self):
        result = clip_diff_ratio_to_atr_range(0.0, atr=10.0, current_price=1000.0)
        self.assertAlmostEqual(result, 0.0)


class TestAtrClipMaxRatio(unittest.TestCase):
    """atr_clip_max_ratio の直接のテスト。

    record_clip が数える上限の幅と、実際に丸める幅が同じ関数から出ることを留める。
    """

    def test_default_value(self):
        # 3.0 * (10/1000) * sqrt(1) = 0.03
        self.assertAlmostEqual(atr_clip_max_ratio(10.0, 1000.0), 0.03)

    def test_returns_none_when_atr_is_none(self):
        self.assertIsNone(atr_clip_max_ratio(None, 1000.0))

    def test_returns_none_when_atr_is_zero(self):
        self.assertIsNone(atr_clip_max_ratio(0.0, 1000.0))

    def test_returns_none_when_atr_is_negative(self):
        self.assertIsNone(atr_clip_max_ratio(-5.0, 1000.0))

    def test_returns_none_when_current_price_is_zero(self):
        self.assertIsNone(atr_clip_max_ratio(10.0, 0.0))

    def test_returns_none_when_current_price_is_negative(self):
        self.assertIsNone(atr_clip_max_ratio(10.0, -100.0))

    def test_returns_none_when_multiplier_is_zero(self):
        self.assertIsNone(atr_clip_max_ratio(10.0, 1000.0, horizon=1, atr_multiplier=0.0))

    def test_zero_multiplier_leaves_diff_ratio_unchanged(self):
        result = clip_diff_ratio_to_atr_range(
            0.50, atr=10.0, current_price=1000.0, atr_multiplier=0.0
        )
        self.assertEqual(result, 0.50)

    def test_horizon_below_one_is_raised_to_one(self):
        h1 = atr_clip_max_ratio(10.0, 1000.0, horizon=1)
        self.assertIsNotNone(h1)
        self.assertEqual(atr_clip_max_ratio(10.0, 1000.0, horizon=0), h1)
        self.assertEqual(atr_clip_max_ratio(10.0, 1000.0, horizon=-3), h1)

    def test_horizon_four_doubles_range(self):
        result = atr_clip_max_ratio(10.0, 1000.0, horizon=4)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result, 3.0 * (10.0 / 1000.0) * 2)

    def test_clipped_value_matches_max_ratio(self):
        cases = [
            (10.0, 1000.0, 1, 3.0),
            (10.0, 1000.0, 4, 3.0),
            (10.0, 1000.0, 0, 3.0),
            (25.0, 3000.0, 5, 10.0),
        ]
        for atr, price, horizon, mult in cases:
            with self.subTest(atr=atr, price=price, horizon=horizon, mult=mult):
                max_ratio = atr_clip_max_ratio(atr, price, horizon, mult)
                self.assertIsNotNone(max_ratio)
                up = clip_diff_ratio_to_atr_range(5.0, atr, price, horizon, mult)
                down = clip_diff_ratio_to_atr_range(-5.0, atr, price, horizon, mult)
                self.assertEqual(up, max_ratio)
                self.assertEqual(down, -max_ratio)


if __name__ == "__main__":
    unittest.main()
