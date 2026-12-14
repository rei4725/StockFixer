"""トレンドのスクリーナーが判定の窓に分割の比の段差がある銘柄を外すテスト（#3266）。"""

import unittest

import numpy as np
from tests.unit.test_trend_screener import _make_df, _screen, _uptrend

from src.screening.trend_screener import _compute_metrics

_N = 300


def _reverse_split_in_window() -> np.ndarray:
    """最後の252本の中に比 0.1 の段差があり、段差を見なければ全部の関門を通る終値。"""
    closes = np.empty(_N)
    closes[:50] = 10.0
    closes[50:] = np.linspace(1.0, 100.0, _N - 50)
    return closes


def _codes(df_map, **kwargs):
    result = _screen(list(df_map), df_map, rel_strength_pct=0.0, **kwargs)
    return [c.symbol for c in result]


class TestTrendScreenerSplitSteps(unittest.TestCase):
    def test_symbol_with_split_step_in_last_252_bars_is_excluded(self):
        """最後の252本に比 0.1 の段差がある銘柄は候補に出ず、外した数がログに出る。"""
        df_map = {
            ("us", "UP"): _uptrend(),
            ("us", "SPL"): _make_df(_reverse_split_in_window()),
        }
        with self.assertLogs("src.screening.trend_screener", level="WARNING") as logs:
            codes = _codes(df_map)
        self.assertEqual(codes, ["UP"])
        output = " ".join(logs.output)
        self.assertIn("分割の比の段差", output)
        self.assertIn("1/2 銘柄", output)
        self.assertIn("SPL", output)

    def test_symbol_with_ratio_10_step_in_window_is_excluded(self):
        """最後の252本に比 10 の段差がある上昇の銘柄も候補に出ない。"""
        closes = np.linspace(10.0, 100.0, _N)
        closes[:200] = closes[:200] / 10.0
        df_map = {("us", "UP"): _uptrend(), ("us", "SPL"): _make_df(closes)}
        self.assertEqual(_codes(df_map), ["UP"])

    def test_split_step_before_last_252_bars_is_kept(self):
        """段差が最後の252本より前にあれば外さない。"""
        closes = np.linspace(10.0, 100.0, _N)
        closes[:40] = closes[:40] / 10.0
        df_map = {("us", "OLD"): _make_df(closes)}
        self.assertEqual(_codes(df_map), ["OLD"])

    def test_price_move_not_near_split_ratio_is_kept(self):
        """比 0.54 の段差（分割の比に近くない値動き）は外さない。"""
        closes = np.empty(_N)
        closes[:50] = 10.0
        closes[50:] = np.linspace(5.4, 100.0, _N - 50)
        df_map = {("us", "MOVE"): _make_df(closes)}
        self.assertEqual(_codes(df_map), ["MOVE"])

    def test_symbol_without_steps_is_unchanged(self):
        """段差の無い銘柄の指標は、段差のある銘柄と並べても今までと同じ。"""
        df_map = {
            ("us", "UP"): _uptrend(),
            ("us", "SPL"): _make_df(_reverse_split_in_window()),
        }
        result = _screen(list(df_map), df_map, rel_strength_pct=0.0)
        expected = _compute_metrics(_uptrend())
        self.assertEqual(len(result), 1)
        up = result[0]
        self.assertEqual(up.close, expected["close"])
        self.assertEqual(up.return_6m, expected["return_6m"])
        self.assertEqual(up.return_12m, expected["return_12m"])
        self.assertEqual(up.dist_from_52w_high, expected["dist_from_52w_high"])


if __name__ == "__main__":
    unittest.main()
