"""レジームレバレッジ戦略の split_factor_reader と _OnceMarketData を直に呼ぶテスト（#3654）

流れの表の行ごとに呼ばれる split_factor_reader が、分割の記録と足を1回だけ読むこと、
取得の失敗を覚えて毎回同じに失敗させること、ほかの読み取りは素通しすることを確かめる。
MarketDataPort は MagicMock で作り、ネットワークに出ない。
"""

import unittest
from unittest.mock import MagicMock

import pandas as pd

from src.domain.ports import MarketDataPort
from src.trading.brokers.paper.split_adjust import _PENDING_SPLIT_PERIOD
from src.trading.regime_leverage_strategy.split_adjust import (
    _OnceMarketData,
    split_factor_reader,
)


def _flat_bars(price=120.0, end="2026-08-31", n=10):
    """段差の無い Close の列"""
    idx = pd.bdate_range(end=end, periods=n)
    return pd.DataFrame({"Close": [price] * n}, index=idx)


def _splits():
    """2025-06-02 に 1:2、2026-03-02 に 1:3 の分割"""
    return pd.Series([2.0, 3.0], index=pd.DatetimeIndex(["2025-06-02", "2026-03-02"]))


def _port():
    return MagicMock(spec=MarketDataPort)


class TestOnceMarketDataCaches(unittest.TestCase):
    def test_get_splits_reads_inner_once_per_symbol(self):
        inner = _port()
        inner.get_splits.return_value = _splits()
        once = _OnceMarketData(inner)

        first = once.get_splits("SPY")
        second = once.get_splits("SPY")

        self.assertIs(first, second)
        inner.get_splits.assert_called_once_with("SPY")

    def test_get_splits_reads_again_for_other_symbol(self):
        inner = _port()
        inner.get_splits.return_value = _splits()
        once = _OnceMarketData(inner)

        once.get_splits("SPY")
        once.get_splits("QQQ")
        once.get_splits("SPY")

        self.assertEqual(inner.get_splits.call_count, 2)

    def test_get_ohlcv_reads_separately_per_symbol_and_period(self):
        inner = _port()
        inner.get_ohlcv.side_effect = lambda symbol, period: _flat_bars()
        once = _OnceMarketData(inner)

        once.get_ohlcv("SPY", "14d")
        once.get_ohlcv("SPY", "14d")
        once.get_ohlcv("SPY", "30d")
        once.get_ohlcv("QQQ", "14d")
        once.get_ohlcv("QQQ", "14d")

        self.assertEqual(inner.get_ohlcv.call_count, 3)
        self.assertEqual(
            [c.args for c in inner.get_ohlcv.call_args_list],
            [("SPY", "14d"), ("SPY", "30d"), ("QQQ", "14d")],
        )

    def test_get_splits_error_is_remembered(self):
        inner = _port()
        error = ConnectionError("down")
        inner.get_splits.side_effect = error
        once = _OnceMarketData(inner)

        with self.assertRaises(ConnectionError) as first:
            once.get_splits("SPY")
        with self.assertRaises(ConnectionError) as second:
            once.get_splits("SPY")

        self.assertIs(first.exception, error)
        self.assertIs(second.exception, error)
        inner.get_splits.assert_called_once_with("SPY")


class TestOnceMarketDataPassThrough(unittest.TestCase):
    def test_get_stock_data_calls_inner_every_time(self):
        inner = _port()
        inner.get_stock_data.return_value = _flat_bars()
        once = _OnceMarketData(inner)

        for _ in range(2):
            result = once.get_stock_data("SPY", "us", "2026-01-01", "2026-02-01")
            self.assertIs(result, inner.get_stock_data.return_value)

        self.assertEqual(inner.get_stock_data.call_count, 2)
        inner.get_stock_data.assert_called_with("SPY", "us", "2026-01-01", "2026-02-01")

    def test_get_forex_data_calls_inner_every_time(self):
        inner = _port()
        inner.get_forex_data.return_value = _flat_bars(145.0)
        once = _OnceMarketData(inner)

        for _ in range(2):
            result = once.get_forex_data("USDJPY", "2026-01-01", "2026-02-01")
            self.assertIs(result, inner.get_forex_data.return_value)

        self.assertEqual(inner.get_forex_data.call_count, 2)
        inner.get_forex_data.assert_called_with("USDJPY", "2026-01-01", "2026-02-01")

    def test_get_latest_price_calls_inner_every_time(self):
        inner = _port()
        inner.get_latest_price.side_effect = [500.0, 501.0]
        once = _OnceMarketData(inner)

        self.assertEqual(once.get_latest_price("SPY"), 500.0)
        self.assertEqual(once.get_latest_price("SPY"), 501.0)
        self.assertEqual(inner.get_latest_price.call_count, 2)


class TestSplitFactorReader(unittest.TestCase):
    def test_two_since_values_read_inner_once_each(self):
        port = _port()
        port.get_splits.return_value = _splits()
        port.get_ohlcv.return_value = _flat_bars()
        read = split_factor_reader(port, "SPY")

        # 2025-01-01 より後: 2.0 × 3.0、2025-12-01 より後: 3.0 だけ
        self.assertEqual(read("2025-01-01"), 6.0)
        self.assertEqual(read("2025-12-01"), 3.0)

        port.get_splits.assert_called_once_with("SPY")
        port.get_ohlcv.assert_called_once_with("SPY", _PENDING_SPLIT_PERIOD)

    def test_get_splits_failure_returns_none_both_times(self):
        port = _port()
        port.get_splits.side_effect = ConnectionError("down")
        port.get_ohlcv.return_value = _flat_bars()
        read = split_factor_reader(port, "SPY")

        self.assertIsNone(read("2025-01-01"))
        self.assertIsNone(read("2025-12-01"))

        port.get_splits.assert_called_once_with("SPY")
        port.get_ohlcv.assert_not_called()


if __name__ == "__main__":
    unittest.main()
