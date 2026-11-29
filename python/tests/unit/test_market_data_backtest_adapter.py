"""BacktestMarketDataAdapter が Protocol を満たし実関数へ委譲すること。"""

import unittest
from unittest.mock import patch

import pandas as pd

from src.backtest.data_port import BacktestDataPort
from src.market_data.backtest_adapter import BacktestMarketDataAdapter


class TestAdapter(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"date": ["2024-01-02"], "Close": [10.0]})
        self.sentinel = object()

    def test_satisfies_protocol(self):
        self.assertIsInstance(BacktestMarketDataAdapter(), BacktestDataPort)

    def test_get_stock_data_delegates_with_same_arguments(self):
        with patch("src.market_data.loader.get_stock_data") as m:
            m.return_value = self.sentinel
            out = BacktestMarketDataAdapter().get_stock_data(
                "us", "AAPL", "2024-01-01", "2024-02-01"
            )
        self.assertIs(out, self.sentinel)
        m.assert_called_once_with("us", "AAPL", "2024-01-01", "2024-02-01")

    def test_get_raw_ohlcv_from_db_delegates_with_same_arguments(self):
        with patch("src.market_data.loader.get_raw_ohlcv_from_db") as m:
            m.return_value = self.sentinel
            out = BacktestMarketDataAdapter().get_raw_ohlcv_from_db(
                "jp", "7203", "2024-01-01", "2024-02-01"
            )
        self.assertIs(out, self.sentinel)
        m.assert_called_once_with("jp", "7203", "2024-01-01", "2024-02-01")

    def test_get_raw_ohlcv_from_db_passes_default_none(self):
        with patch("src.market_data.loader.get_raw_ohlcv_from_db") as m:
            m.return_value = self.sentinel
            out = BacktestMarketDataAdapter().get_raw_ohlcv_from_db("jp", "7203")
        self.assertIs(out, self.sentinel)
        m.assert_called_once_with("jp", "7203", None, None)

    def test_add_technical_indicators_delegates_with_same_arguments(self):
        with patch("src.market_data.technical.add_technical_indicators") as m:
            m.return_value = self.sentinel
            out = BacktestMarketDataAdapter().add_technical_indicators(self.df)
        self.assertIs(out, self.sentinel)
        m.assert_called_once()
        args, kwargs = m.call_args
        self.assertEqual(len(args), 1)
        self.assertIs(args[0], self.df)
        self.assertEqual(kwargs, {})

    def test_create_basic_lag_features_delegates_with_same_arguments(self):
        with patch("src.market_data.technical.create_basic_lag_features") as m:
            m.return_value = self.sentinel
            out = BacktestMarketDataAdapter().create_basic_lag_features(self.df, n_lags=5)
        self.assertIs(out, self.sentinel)
        m.assert_called_once()
        args, kwargs = m.call_args
        self.assertEqual(len(args), 1)
        self.assertIs(args[0], self.df)
        self.assertEqual(kwargs, {"n_lags": 5})

    def test_create_basic_lag_features_passes_default_n_lags(self):
        with patch("src.market_data.technical.create_basic_lag_features") as m:
            m.return_value = self.sentinel
            BacktestMarketDataAdapter().create_basic_lag_features(self.df)
        _, kwargs = m.call_args
        self.assertEqual(kwargs, {"n_lags": 10})

    def test_download_delegates_with_same_arguments(self):
        with patch("src.market_data.yf_client.download") as m:
            m.return_value = self.sentinel
            out = BacktestMarketDataAdapter().download(
                "^GSPC", start="2024-01-01", end="2024-02-01"
            )
        self.assertIs(out, self.sentinel)
        m.assert_called_once_with("^GSPC", start="2024-01-01", end="2024-02-01")

    def test_classify_regime_delegates_with_same_arguments(self):
        with patch("src.market_data.technical.classify_regime") as m:
            m.return_value = self.sentinel
            out = BacktestMarketDataAdapter().classify_regime(self.df, window=20, threshold=0.5)
        self.assertIs(out, self.sentinel)
        m.assert_called_once()
        args, kwargs = m.call_args
        self.assertEqual(len(args), 1)
        self.assertIs(args[0], self.df)
        self.assertEqual(kwargs, {"window": 20, "threshold": 0.5})

    def test_get_market_regime_delegates_with_same_arguments(self):
        with patch("src.market_data.market_regime.get_market_regime") as m:
            m.return_value = self.sentinel
            out = BacktestMarketDataAdapter().get_market_regime(self.df)
        self.assertIs(out, self.sentinel)
        m.assert_called_once()
        args, kwargs = m.call_args
        self.assertEqual(len(args), 1)
        self.assertIs(args[0], self.df)
        self.assertEqual(kwargs, {})


if __name__ == "__main__":
    unittest.main()
