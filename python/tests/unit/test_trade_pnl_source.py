"""trading/trade_pnl_source.py の5つの関数を直に呼ぶテスト（#3340）

接続はクエリの文で返す行を選ぶ小さな偽物で、DB は使わない。
"""

import unittest
from datetime import datetime, timezone
from typing import Optional
from unittest.mock import MagicMock, patch

from config.settings import MAX_CONSECUTIVE_LOSSES, MAX_POSITIONS
from src.trading import trade_pnl_source
from src.trading.trade_pnl_source import (
    DAILY_LOSS_SOURCE_UNAVAILABLE,
    source_unavailable_status,
    table_exists,
    trade_pnl_consecutive_losses,
    trade_pnl_daily_loss,
)

_BROKER = "test-broker"
_WINDOW_START = datetime(2026, 10, 26, 15, 0, tzinfo=timezone.utc)
_UNSET = object()


class _FakeCon:
    """表の有無の行・損失の合計の行・決済の損益の行をクエリの文で作り分ける"""

    def __init__(
        self,
        exists_row: object = (1,),
        broken: bool = False,
        sum_row: object = _UNSET,
        recent_pnls: Optional[list[float]] = None,
    ) -> None:
        self._exists_row = exists_row
        self._broken = broken
        self._sum_row = (0.0,) if sum_row is _UNSET else sum_row
        self._recent_pnls = recent_pnls or []
        self.queries: list[str] = []

    def execute(self, query: str, params: list) -> MagicMock:
        self.queries.append(query)
        result = MagicMock()
        if "information_schema.tables" in query:
            result.fetchone.return_value = self._exists_row
            return result
        if self._broken:
            raise RuntimeError("trade_pnl を読めない")
        result.fetchone.return_value = self._sum_row
        result.fetchall.return_value = [(pnl,) for pnl in self._recent_pnls]
        return result


class TestTableExists(unittest.TestCase):
    def test_count_one_is_true(self):
        self.assertIs(table_exists(_FakeCon(exists_row=(1,)), "trade_pnl"), True)

    def test_count_zero_is_false(self):
        self.assertIs(table_exists(_FakeCon(exists_row=(0,)), "trade_pnl"), False)

    def test_fetchone_none_is_false(self):
        self.assertIs(table_exists(_FakeCon(exists_row=None), "trade_pnl"), False)


class TestTradePnlDailyLoss(unittest.TestCase):
    def test_missing_table_returns_none_and_warns_once(self):
        con = _FakeCon(exists_row=(0,))
        with patch.object(trade_pnl_source, "logger") as logger:
            self.assertIsNone(trade_pnl_daily_loss(con, _BROKER, _WINDOW_START))
        self.assertEqual(logger.warning.call_count, 1)
        self.assertIn(_BROKER, logger.warning.call_args.args[0])
        # 表が無ければ trade_pnl を読みに行かない
        self.assertEqual(len(con.queries), 1)

    def test_query_raises_returns_none(self):
        with patch.object(trade_pnl_source, "logger") as logger:
            self.assertIsNone(trade_pnl_daily_loss(_FakeCon(broken=True), _BROKER, _WINDOW_START))
        self.assertEqual(logger.error.call_count, 1)

    def test_loss_sum_returned_as_positive(self):
        con = _FakeCon(sum_row=(-1500.0,))
        self.assertEqual(trade_pnl_daily_loss(con, _BROKER, _WINDOW_START), 1500.0)

    def test_fetchone_none_returns_zero(self):
        con = _FakeCon(sum_row=None)
        self.assertEqual(trade_pnl_daily_loss(con, _BROKER, _WINDOW_START), 0.0)


class TestTradePnlConsecutiveLosses(unittest.TestCase):
    def test_missing_table_returns_none(self):
        con = _FakeCon(exists_row=(0,))
        with patch.object(trade_pnl_source, "logger"):
            self.assertIsNone(trade_pnl_consecutive_losses(con, _BROKER, _WINDOW_START, 10))

    def test_reading_rows_raises_returns_none(self):
        con = _FakeCon(broken=True)
        with patch.object(trade_pnl_source, "logger") as logger:
            self.assertIsNone(trade_pnl_consecutive_losses(con, _BROKER, _WINDOW_START, 10))
        self.assertEqual(logger.error.call_count, 1)

    def test_counts_leading_losses(self):
        con = _FakeCon(recent_pnls=[-1.0, -2.0, 3.0])
        self.assertEqual(trade_pnl_consecutive_losses(con, _BROKER, _WINDOW_START, 10), 2)


class TestSourceUnavailableStatus(unittest.TestCase):
    def test_blocking_status_keeps_given_values(self):
        with patch.object(trade_pnl_source, "logger"):
            status = source_unavailable_status(
                DAILY_LOSS_SOURCE_UNAVAILABLE,
                daily_loss=None,
                daily_loss_limit=20_000.0,
                consecutive=1,
                n_positions=3,
            )
        self.assertFalse(status.is_allowed)
        self.assertTrue(status.stop_active)
        self.assertEqual(status.reason_code, DAILY_LOSS_SOURCE_UNAVAILABLE)
        self.assertIn(DAILY_LOSS_SOURCE_UNAVAILABLE, status.reason)
        self.assertIsNone(status.daily_loss)
        self.assertEqual(status.daily_loss_limit, 20_000.0)
        self.assertEqual(status.consecutive_losses, 1)
        self.assertEqual(status.position_count, 3)
        self.assertEqual(status.consecutive_loss_limit, MAX_CONSECUTIVE_LOSSES)
        self.assertEqual(status.max_positions, MAX_POSITIONS)


if __name__ == "__main__":
    unittest.main()
