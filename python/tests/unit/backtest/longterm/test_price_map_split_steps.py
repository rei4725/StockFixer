"""長期コホートの価格の読み込みが分割の比の段差より前の足を落とすテスト（#3266）。"""

import unittest
from unittest.mock import patch

import pandas as pd

from src.backtest.longterm import prices as lb_prices

_N = 30
_DATES = pd.date_range("2024-01-01", periods=_N, freq="B")


def _closes_with_steps(steps: dict[int, float], base: float = 100.0) -> list[float]:
    """位置 -> 前日比の段差を入れた終値の列を作る。段差の無い足は同じ値のまま。"""
    closes = []
    price = base
    for i in range(_N):
        if i in steps:
            price = price * steps[i]
        closes.append(price)
    return closes


def _raw(series: dict[str, list[float]]) -> pd.DataFrame:
    frames = [
        pd.DataFrame(
            {
                "symbol": symbol,
                "ts": _DATES,
                "close": closes,
                "volume": [float(1_000 * (i + 1)) for i in range(_N)],
            }
        )
        for symbol, closes in series.items()
    ]
    return pd.concat(frames, ignore_index=True)


def _load(series: dict[str, list[float]]) -> dict[str, pd.DataFrame]:
    with patch.object(lb_prices, "load_raw_closes", return_value=_raw(series)):
        return lb_prices.load_price_map("us", "2024-12-31")


class TestLoadPriceMapSplitSteps(unittest.TestCase):
    def test_bars_before_split_ratio_steps_are_dropped(self):
        """比 0.5 と 10 の段差があれば、最後の段差より前の足を返さない。"""
        closes = _closes_with_steps({10: 0.5, 20: 10.0})
        with self.assertLogs("src.backtest.longterm.prices", level="WARNING") as logs:
            price_map = _load({"SPL": closes})
        df = price_map["SPL"]
        last_step_day = _DATES[20].strftime("%Y-%m-%d")
        self.assertEqual(df["date"].iloc[0], last_step_day)
        self.assertEqual(len(df), _N - 20)
        self.assertEqual(df["Close"].tolist(), closes[20:])
        self.assertTrue(any("SPL" in m and last_step_day in m for m in logs.output))

    def test_avg_volume_is_computed_from_kept_bars(self):
        """落とした足の出来高は、残した足の平均出来高に入らない。"""
        closes = _closes_with_steps({20: 10.0})
        df = _load({"SPL": closes})["SPL"]
        self.assertEqual(df["AvgVolume"].iloc[0], 0.0)
        self.assertEqual(df["AvgVolume"].iloc[1], 21_000.0)

    def test_price_move_not_near_split_ratio_is_kept(self):
        """比 0.54 の段差（分割の比に近くない値動き）の足は残す。"""
        closes = _closes_with_steps({15: 0.54})
        df = _load({"MOVE": closes})["MOVE"]
        self.assertEqual(len(df), _N)
        self.assertEqual(df["Close"].tolist(), closes)

    def test_symbol_without_steps_is_unchanged(self):
        """段差の無い銘柄は、全部の足と今までと同じ平均出来高を返す。"""
        closes = [100.0 + i for i in range(_N)]
        df = _load({"FLAT": closes, "SPL": _closes_with_steps({20: 10.0})})["FLAT"]
        self.assertEqual(len(df), _N)
        self.assertEqual(df["Close"].tolist(), closes)
        volume = pd.Series([float(1_000 * (i + 1)) for i in range(_N)])
        expected = volume.rolling(lb_prices.AVG_VOLUME_WINDOW, min_periods=1).mean().shift(1)
        self.assertEqual(df["AvgVolume"].tolist(), expected.fillna(0.0).tolist())


if __name__ == "__main__":
    unittest.main()
