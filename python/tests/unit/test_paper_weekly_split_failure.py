"""紙の週の成績で、分割の記録の取得の失敗を「分割なし」と分けること（#2702）"""

import unittest
from datetime import date
from unittest.mock import patch

import pandas as pd

from src.trading.paper_equity import compute_weekly_results
from src.trading.paper_equity_loaders import _default_split_loader

_INITIAL = 1_000_000.0
_COLUMNS = ["market", "symbol", "side", "qty", "fill_price", "filled_at"]
_AS_OF = date(2026, 10, 17)
_TICKER = "src.trading.paper_equity_loaders.yf.Ticker"


def _price_loader(market, symbol):
    """前週金曜（2026-10-09）は 100 円、今週の金曜（2026-10-16）は 110 円。"""
    idx = pd.bdate_range("2026-09-28", "2026-10-16")
    prices = pd.Series(100.0, index=idx)
    prices[pd.Timestamp("2026-10-16")] = 110.0
    return prices


def _benchmark_fetcher(ticker, start, end):
    returns = {"1306.T": 0.02, "^GSPC": -0.01}
    return {"ticker": ticker, "total_return": returns[ticker], "start": start, "end": end}


class TestWeeklySplitFetchFailure(unittest.TestCase):
    def setUp(self):
        self.orders = pd.DataFrame(
            [
                ("jp", "7203", 1, 1000, 100.0, pd.Timestamp("2026-10-07")),
                ("jp", "7203", 1, 500, 100.0, pd.Timestamp("2026-10-13")),
            ],
            columns=_COLUMNS,
        )

    def _compute(self):
        return compute_weekly_results(
            self.orders,
            _price_loader,
            _INITIAL,
            _AS_OF,
            _benchmark_fetcher,
            split_loader=_default_split_loader,
        )

    def _assert_defect(self, result):
        jp = result["markets"]["jp"]
        self.assertIsNone(jp["excess_return"])
        self.assertIsNone(jp["weekly_return"])
        self.assertIsNone(jp["max_drawdown"])
        self.assertEqual(jp["split_fetch_failed"], ["7203"])
        # 保有の無い市場は欠けにしない
        us = result["markets"]["us"]
        self.assertEqual(us["excess_return"], 0.0)
        self.assertEqual(us["split_fetch_failed"], [])

    @patch(_TICKER, side_effect=RuntimeError("network"))
    def test_fetch_exception_marks_market_as_defect(self, _mock_ticker):
        self._assert_defect(self._compute())

    @patch(_TICKER)
    def test_empty_fetch_marks_market_as_defect(self, mock_ticker):
        mock_ticker.return_value.splits = pd.Series(dtype=float)
        mock_ticker.return_value.history.return_value = pd.DataFrame()

        self._assert_defect(self._compute())

    @patch(_TICKER, side_effect=RuntimeError("network"))
    def test_sold_out_symbol_does_not_mark_defect(self, _mock_ticker):
        """週の前に売り切った銘柄の取得の失敗では、週を欠けにしない"""
        self.orders = pd.DataFrame(
            [
                ("jp", "7203", 1, 1000, 100.0, pd.Timestamp("2026-10-01")),
                ("jp", "7203", 2, 1000, 100.0, pd.Timestamp("2026-10-05")),
            ],
            columns=_COLUMNS,
        )

        jp = self._compute()["markets"]["jp"]

        self.assertEqual(jp["split_fetch_failed"], [])
        self.assertAlmostEqual(jp["weekly_return"], 0.0)
        self.assertIsNotNone(jp["excess_return"])

    @patch(_TICKER, side_effect=RuntimeError("network"))
    def test_oversold_symbol_does_not_mark_defect(self, _mock_ticker):
        """売り切った後に持ち分を超える SELL がある銘柄でも、週を欠けにしない（#3131）"""
        self.orders = pd.DataFrame(
            [
                ("jp", "8766", 1, 100, 100.0, pd.Timestamp("2026-10-01 01:00")),
                ("jp", "8766", 2, 100, 100.0, pd.Timestamp("2026-10-05 01:00")),
                ("jp", "8766", 2, 100, 100.0, pd.Timestamp("2026-10-05 02:00")),
            ],
            columns=_COLUMNS,
        )

        jp = self._compute()["markets"]["jp"]

        self.assertEqual(jp["split_fetch_failed"], [])
        self.assertAlmostEqual(jp["weekly_return"], 0.0)
        self.assertIsNotNone(jp["excess_return"])

    @patch(_TICKER, side_effect=RuntimeError("network"))
    def test_held_before_week_without_fills_marks_defect(self, _mock_ticker):
        """週の前の引けで本当に持つ銘柄は、週の中に約定が無くても欠けにする（#3131）"""
        self.orders = pd.DataFrame(
            [
                ("jp", "7203", 1, 1000, 100.0, pd.Timestamp("2026-10-01 01:00")),
                ("jp", "7203", 2, 400, 100.0, pd.Timestamp("2026-10-05 01:00")),
            ],
            columns=_COLUMNS,
        )

        jp = self._compute()["markets"]["jp"]

        self.assertEqual(jp["split_fetch_failed"], ["7203"])
        self.assertIsNone(jp["weekly_return"])
        self.assertIsNone(jp["excess_return"])

    @patch(_TICKER)
    def test_no_split_events_keeps_weekly_values(self, mock_ticker):
        """取得が成功し分割が0件の銘柄は、今までどおり直さずに評価する"""
        mock_ticker.return_value.splits = pd.Series(dtype=float)
        mock_ticker.return_value.history.return_value = pd.DataFrame(
            {"Close": [100.0], "Stock Splits": [0.0]},
            index=pd.DatetimeIndex(["2026-10-16"]),
        )

        jp = self._compute()["markets"]["jp"]

        self.assertAlmostEqual(jp["weekly_return"], 0.015)
        self.assertAlmostEqual(jp["exposure"], 0.13)
        self.assertAlmostEqual(jp["excess_return"], 0.015 - 0.13 * 0.02)
        self.assertEqual(jp["split_fetch_failed"], [])


if __name__ == "__main__":
    unittest.main()
