"""ユニットテスト: ペーパーの約定の日付の部品（bar_timing）を直に確かめる（#1855）

parse_predicted_date はシグナルを作った日を、bar_date_jst は OHLCV の足の日を JST で返す。
paper_broker はこの2つを比べて約定の可否を決めるため、日付の読み違いが紙の成績を黙ってずらす。
"""

import unittest
from datetime import date

import pandas as pd

from src.trading.brokers.paper import settle_outcome as so
from src.trading.brokers.paper.bar_timing import (
    bar_date_jst,
    choose_settle_bar,
    parse_predicted_date,
)

_LOGGER = "src.trading.brokers.paper.bar_timing"


class TestParsePredictedDate(unittest.TestCase):
    def test_compact_timestamp(self):
        self.assertEqual(parse_predicted_date("20260213_142903"), date(2026, 2, 13))

    def test_iso_timestamp_falls_back(self):
        self.assertEqual(parse_predicted_date("2026-02-13T14:29:03"), date(2026, 2, 13))

    def test_unreadable_returns_none_with_warning(self):
        with self.assertLogs(_LOGGER, level="WARNING") as cm:
            self.assertIsNone(parse_predicted_date("not-a-date"))
        self.assertTrue(any("not-a-date" in line for line in cm.output))

    def test_empty_string_returns_none(self):
        self.assertIsNone(parse_predicted_date(""))

    def test_none_returns_none(self):
        self.assertIsNone(parse_predicted_date(None))


class TestBarDateJst(unittest.TestCase):
    def test_utc_index_crosses_to_next_day_in_jst(self):
        ts = pd.Timestamp("2026-02-12 16:00", tz="UTC")
        self.assertEqual(bar_date_jst(ts), date(2026, 2, 13))

    def test_naive_index_keeps_date(self):
        self.assertEqual(bar_date_jst(pd.Timestamp("2026-02-12 16:00")), date(2026, 2, 12))

    def test_naive_date_string_keeps_date(self):
        self.assertEqual(bar_date_jst("2026-02-12"), date(2026, 2, 12))


def _hist(*days: str) -> pd.DataFrame:
    """JST の日付の足（tz なしの index）を並べた OHLCV"""
    index = pd.DatetimeIndex([pd.Timestamp(d) for d in days])
    return pd.DataFrame({"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0}, index=index)


_NOW = pd.Timestamp("2026-03-17 09:05", tz="Asia/Tokyo").to_pydatetime()
_TODAY = date(2026, 3, 17)
# 2026-03-16 10:00 JST に出た注文（tz なしは UTC とみなす）
_CREATED_16_INTRADAY = "2026-03-16 01:00:00"


class TestChooseSettleBar(unittest.TestCase):
    """settle_pending_orders から移した足の選びと据え置きの3つの枝（#3069）"""

    def _choose(self, hist, market="jp", predicted_at=None, created_at=None, is_limit=False):
        return choose_settle_bar(
            hist, "7203", market, predicted_at, created_at, is_limit, _TODAY, _NOW
        )

    def test_held_limit_uses_previous_closed_bar(self):
        hist = _hist("2026-03-16", "2026-03-17")
        held_pos, bar_date, hold = self._choose(
            hist, predicted_at="20260313_142903", created_at=_CREATED_16_INTRADAY, is_limit=True
        )
        self.assertEqual(held_pos, 0)
        self.assertEqual(bar_date, date(2026, 3, 16))
        self.assertIsNone(hold)

    def test_us_limit_does_not_look_for_closed_bar(self):
        hist = _hist("2026-03-16", "2026-03-17")
        held_pos, bar_date, hold = self._choose(
            hist,
            market="us",
            predicted_at="20260313_142903",
            created_at=_CREATED_16_INTRADAY,
            is_limit=True,
        )
        self.assertIsNone(held_pos)
        self.assertEqual(bar_date, date(2026, 3, 17))
        self.assertIsNone(hold)

    def test_bar_on_or_before_signal_date_holds_no_bar(self):
        hist = _hist("2026-03-16", "2026-03-17")
        held_pos, bar_date, hold = self._choose(hist, predicted_at="20260317_142903")
        self.assertIsNone(held_pos)
        self.assertEqual(bar_date, date(2026, 3, 17))
        self.assertEqual(
            hold,
            (so.HELD_NO_BAR, "当日の行が未取得（最後の行=2026-03-17 シグナル日=2026-03-17）"),
        )

    def test_bar_before_today_holds_no_bar(self):
        hist = _hist("2026-03-13", "2026-03-16")
        held_pos, bar_date, hold = self._choose(hist)
        self.assertIsNone(held_pos)
        self.assertEqual(bar_date, date(2026, 3, 16))
        self.assertEqual(
            hold, (so.HELD_NO_BAR, "今日の行が未取得（最後の行=2026-03-16 今日=2026-03-17）")
        )

    def test_order_after_close_holds_after_close(self):
        hist = _hist("2026-03-16", "2026-03-17")
        created = "2026-03-17 07:30:00"  # 16:30 JST
        held_pos, bar_date, hold = self._choose(hist, created_at=created)
        self.assertIsNone(held_pos)
        self.assertEqual(bar_date, date(2026, 3, 17))
        self.assertEqual(hold, (so.HELD_AFTER_CLOSE, "注文が足の日の引けの後（足=2026-03-17）"))

    def test_us_order_after_close_is_not_held(self):
        hist = _hist("2026-03-16", "2026-03-17")
        _, _, hold = self._choose(hist, market="us", created_at="2026-03-17 07:30:00")
        self.assertIsNone(hold)

    def test_no_branch_uses_last_bar(self):
        hist = _hist("2026-03-16", "2026-03-17")
        held_pos, bar_date, hold = self._choose(
            hist, predicted_at="20260316_142903", created_at="2026-03-16 07:00:00"
        )
        self.assertIsNone(held_pos)
        self.assertEqual(bar_date, date(2026, 3, 17))
        self.assertIsNone(hold)


if __name__ == "__main__":
    unittest.main()
