"""paper_split_holdings の _held_in_week・_with_closes・_caching_price_loader を直に確かめる（#3705）。"""

import unittest
from typing import Optional

import pandas as pd

from src.trading.paper_split_holdings import (
    _caching_price_loader,
    _held_in_week,
    _with_closes,
)

_COLUMNS = ["market", "symbol", "side", "qty", "fill_price", "filled_at"]
_BUY = 1
_SELL = 2
_BASE_DAY = pd.Timestamp("2027-04-30")
_WEEK_END = pd.Timestamp("2027-05-07")


def _orders(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=_COLUMNS)


class TestHeldInWeek(unittest.TestCase):
    def test_held_at_base_day_close(self):
        orders = _orders([("jp", "7203", _BUY, 100, 1000.0, pd.Timestamp("2027-04-20"))])
        self.assertEqual(_held_in_week(orders, ["7203"], _BASE_DAY, _WEEK_END), ["7203"])

    def test_sold_out_without_fill_in_week_is_dropped(self):
        orders = _orders(
            [
                ("jp", "7203", _BUY, 100, 1000.0, pd.Timestamp("2027-04-20")),
                ("jp", "7203", _SELL, 100, 1100.0, pd.Timestamp("2027-04-25")),
            ]
        )
        self.assertEqual(_held_in_week(orders, ["7203"], _BASE_DAY, _WEEK_END), [])

    def test_sold_out_with_fill_in_week_is_held(self):
        orders = _orders(
            [
                ("jp", "7203", _BUY, 100, 1000.0, pd.Timestamp("2027-04-20")),
                ("jp", "7203", _SELL, 100, 1100.0, pd.Timestamp("2027-04-25")),
                ("jp", "7203", _BUY, 50, 1050.0, pd.Timestamp("2027-05-06")),
            ]
        )
        self.assertEqual(_held_in_week(orders, ["7203"], _BASE_DAY, _WEEK_END), ["7203"])

    def test_oversized_sell_is_capped_to_zero_holding(self):
        # 切らなければ net は 100 - 300 = -200 で持つとみなされる
        orders = _orders(
            [
                ("jp", "7203", _BUY, 100, 1000.0, pd.Timestamp("2027-04-20")),
                ("jp", "7203", _SELL, 300, 1100.0, pd.Timestamp("2027-04-25")),
            ]
        )
        self.assertEqual(_held_in_week(orders, ["7203"], _BASE_DAY, _WEEK_END), [])


class TestWithCloses(unittest.TestCase):
    def setUp(self):
        self.orders = _orders([("us", "AAPL", _BUY, 10, 150.0, pd.Timestamp("2027-04-20"))])

    def test_with_close_is_kept(self):
        loaded: dict[tuple[str, str], Optional[pd.Series]] = {
            ("us", "AAPL"): pd.Series([150.0], index=pd.DatetimeIndex(["2027-04-20"]))
        }
        self.assertEqual(_with_closes(self.orders, loaded, ["AAPL"]), ["AAPL"])

    def test_none_close_is_dropped(self):
        loaded: dict[tuple[str, str], Optional[pd.Series]] = {("us", "AAPL"): None}
        self.assertEqual(_with_closes(self.orders, loaded, ["AAPL"]), [])

    def test_empty_close_is_dropped(self):
        loaded: dict[tuple[str, str], Optional[pd.Series]] = {
            ("us", "AAPL"): pd.Series(dtype=float)
        }
        self.assertEqual(_with_closes(self.orders, loaded, ["AAPL"]), [])

    def test_two_markets_kept_if_either_has_close(self):
        orders = _orders(
            [
                ("us", "XYZ", _BUY, 10, 10.0, pd.Timestamp("2027-04-20")),
                ("jp", "XYZ", _BUY, 100, 1000.0, pd.Timestamp("2027-04-21")),
            ]
        )
        loaded: dict[tuple[str, str], Optional[pd.Series]] = {
            ("us", "XYZ"): None,
            ("jp", "XYZ"): pd.Series([1000.0], index=pd.DatetimeIndex(["2027-04-21"])),
        }
        self.assertEqual(_with_closes(orders, loaded, ["XYZ"]), ["XYZ"])


class TestCachingPriceLoader(unittest.TestCase):
    def test_second_read_does_not_call_loader(self):
        prices = pd.Series([150.0], index=pd.DatetimeIndex(["2027-04-20"]))
        calls: list[tuple[str, str]] = []

        def loader(market: str, symbol: str) -> Optional[pd.Series]:
            calls.append((market, symbol))
            return prices

        loaded: dict[tuple[str, str], Optional[pd.Series]] = {}
        load = _caching_price_loader(loader, loaded)
        self.assertIs(load("us", "AAPL"), prices)
        self.assertIs(load("us", "AAPL"), prices)
        self.assertEqual(calls, [("us", "AAPL")])
        self.assertIs(loaded[("us", "AAPL")], prices)

    def test_none_is_kept_and_not_reloaded(self):
        calls: list[tuple[str, str]] = []

        def loader(market: str, symbol: str) -> Optional[pd.Series]:
            calls.append((market, symbol))
            return None

        loaded: dict[tuple[str, str], Optional[pd.Series]] = {}
        load = _caching_price_loader(loader, loaded)
        self.assertIsNone(load("jp", "7203"))
        self.assertIsNone(load("jp", "7203"))
        self.assertEqual(calls, [("jp", "7203")])
        self.assertIn(("jp", "7203"), loaded)
        self.assertIsNone(loaded[("jp", "7203")])


if __name__ == "__main__":
    unittest.main()
