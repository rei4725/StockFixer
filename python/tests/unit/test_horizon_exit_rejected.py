"""ホライズン決済の送りの答えが断りのとき、決済と数えず失敗の銘柄に入れる (Issue #2313)。"""

import unittest
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

from src.trading.brokers.base import OrderSide
from src.utils.db._connection import _db_connection

_BROKER_PATCH = "src.trading.brokers.paper.paper_broker.PaperBroker"
_LOGGER = "src.orchestration.jobs.horizon_exit"
_REJECTED = {"order_id": None, "status": "rejected", "reason_code": "X", "message": "断り"}
_PENDING = {"order_id": "ORD-OK", "status": "pending"}


class TestHorizonExitRejected(unittest.TestCase):
    def setUp(self):
        with _db_connection() as con:
            con.execute("DELETE FROM paper_orders")

    def _insert_overdue(self, order_id: str, symbol: str, side: OrderSide) -> None:
        overdue = (date.today() - timedelta(days=1)).isoformat()
        with _db_connection() as con:
            con.execute(
                "INSERT INTO paper_orders "
                "(order_id, symbol, side, qty, order_type, status, target_exit_date) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                [order_id, symbol, int(side), 100, 10, "filled", overdue],
            )

    def _completed_count(self, logs: list[str]) -> int:
        lines = [line for line in logs if "ホライズン決済完了" in line]
        self.assertEqual(len(lines), 1)
        return int(lines[0].split("ホライズン決済完了: ")[1].split(" ")[0])

    @patch(_BROKER_PATCH)
    def test_rejected_sell_is_failed_and_not_counted(self, mock_broker_cls):
        from src.orchestration.jobs.horizon_exit import exit_expired_positions

        self._insert_overdue("ORD-2313-1", "7203", OrderSide.BUY)
        broker = MagicMock()
        broker.get_positions.return_value = [{"symbol": "7203", "qty": 100}]
        broker.send_order.return_value = _REJECTED
        mock_broker_cls.return_value = broker

        with self.assertLogs(_LOGGER, level="INFO") as cm:
            self.assertEqual(exit_expired_positions(), ["7203"])
        self.assertEqual(self._completed_count(cm.output), 0)
        self.assertTrue(any(r.levelname == "ERROR" for r in cm.records))
        broker.send_order.assert_called_once_with("7203", OrderSide.SELL, 100)

    @patch(_BROKER_PATCH)
    def test_rejected_short_cover_is_failed_and_not_counted(self, mock_broker_cls):
        from src.orchestration.jobs.horizon_exit import exit_expired_positions

        self._insert_overdue("ORD-2313-2", "9984", OrderSide.SHORT)
        broker = MagicMock()
        broker.get_short_positions.return_value = [{"symbol": "9984", "qty": 200}]
        broker.send_order.return_value = _REJECTED
        mock_broker_cls.return_value = broker

        with self.assertLogs(_LOGGER, level="INFO") as cm:
            self.assertEqual(exit_expired_positions(), ["9984"])
        self.assertEqual(self._completed_count(cm.output), 0)
        self.assertTrue(any(r.levelname == "ERROR" for r in cm.records))
        broker.send_order.assert_called_once_with("9984", OrderSide.SHORT_COVER, 200)

    @patch(_BROKER_PATCH)
    def test_first_rejected_second_still_sent(self, mock_broker_cls):
        from src.orchestration.jobs.horizon_exit import exit_expired_positions

        self._insert_overdue("ORD-2313-3", "7203", OrderSide.BUY)
        self._insert_overdue("ORD-2313-4", "9984", OrderSide.BUY)
        broker = MagicMock()
        broker.get_positions.return_value = [
            {"symbol": "7203", "qty": 100},
            {"symbol": "9984", "qty": 200},
        ]
        broker.send_order.side_effect = [_REJECTED, _PENDING]
        mock_broker_cls.return_value = broker

        with self.assertLogs(_LOGGER, level="INFO") as cm:
            self.assertEqual(exit_expired_positions(), ["7203"])
        self.assertEqual(self._completed_count(cm.output), 1)
        self.assertEqual(broker.send_order.call_count, 2)
        broker.send_order.assert_any_call("9984", OrderSide.SELL, 200)

    @patch(_BROKER_PATCH)
    def test_rejected_fails_job_after_other_exits(self, mock_broker_cls):
        from src.orchestration.scheduler import run_horizon_exit_check

        self._insert_overdue("ORD-2313-5", "7203", OrderSide.BUY)
        self._insert_overdue("ORD-2313-6", "9984", OrderSide.BUY)
        broker = MagicMock()
        broker.get_positions.return_value = [
            {"symbol": "7203", "qty": 100},
            {"symbol": "9984", "qty": 200},
        ]
        broker.send_order.side_effect = [_REJECTED, _PENDING]
        mock_broker_cls.return_value = broker

        with self.assertLogs("src.orchestration.jobs.daily", level="ERROR"):
            with self.assertRaises(RuntimeError):
                run_horizon_exit_check()
        self.assertEqual(broker.send_order.call_count, 2)

    @patch(_BROKER_PATCH)
    def test_pending_answer_counts_as_exit(self, mock_broker_cls):
        from src.orchestration.jobs.horizon_exit import exit_expired_positions

        self._insert_overdue("ORD-2313-7", "7203", OrderSide.BUY)
        self._insert_overdue("ORD-2313-8", "9984", OrderSide.SHORT)
        broker = MagicMock()
        broker.get_positions.return_value = [{"symbol": "7203", "qty": 100}]
        broker.get_short_positions.return_value = [{"symbol": "9984", "qty": 200}]
        broker.send_order.return_value = _PENDING
        mock_broker_cls.return_value = broker

        with self.assertLogs(_LOGGER, level="INFO") as cm:
            self.assertEqual(exit_expired_positions(), [])
        self.assertEqual(self._completed_count(cm.output), 2)
        self.assertFalse(any(r.levelname == "ERROR" for r in cm.records))


if __name__ == "__main__":
    unittest.main()
