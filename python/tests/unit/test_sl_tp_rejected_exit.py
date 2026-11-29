"""SL/TP の決済が答えで断られたら、売ったと数えずに失敗に出す（#2279）"""

import unittest
from unittest.mock import MagicMock, patch

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import BrokerBase
from src.trading.execution import _check_sl_tp_exits
from src.trading.execution.stats import _new_stats

_PARAMS = {"stop_loss_pct": 0.05, "take_profit_pct": 0.10}
_REJECTED = {
    "order_id": None,
    "status": "rejected",
    "reason_code": "X",
    "message": "断られた",
}
_LONG = [{"symbol": "7203", "qty": 100, "avg_price": 1000.0, "current_price": 940.0}]
_SHORT = [{"symbol": "6758", "qty": 100, "avg_short_price": 1000.0, "current_price": 1060.0}]


def _make_broker(answer, positions=None, short_positions=None):
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "paper"
    broker.get_balance.return_value = 1_000_000.0
    broker.get_positions.return_value = positions or []
    broker.get_short_positions.return_value = short_positions or []
    broker.send_order.return_value = answer
    return broker


def _run(broker, stats):
    with patch("src.trading.risk_manager.get_optimal_params", return_value=_PARAMS):
        with patch("src.trading.execution.sl_tp._record_order"):
            return _check_sl_tp_exits(
                broker, "jp", "paper", MagicMock(), stats, InMemoryTradeDiffSink()
            )


class TestSlTpRejectedExit(unittest.TestCase):
    def test_new_stats_has_empty_rejected_list(self):
        self.assertEqual(_new_stats()["sl_tp_rejected_symbols"], [])

    def test_rejected_long_stop_is_not_counted(self):
        broker = _make_broker(_REJECTED, positions=_LONG)
        stats = _new_stats()

        with self.assertLogs("src.trading.execution.sl_tp", level="ERROR"):
            triggered = _run(broker, stats)

        self.assertNotIn("7203", triggered)
        self.assertEqual(stats["errors"], 1)
        self.assertEqual(stats["sell_orders"], 0)
        self.assertEqual(stats["total_turnover"], 0.0)
        self.assertEqual(stats["order_details"], [])
        self.assertEqual(stats["sl_tp_rejected_symbols"], ["7203"])

    def test_rejected_short_cover_is_not_counted(self):
        broker = _make_broker(_REJECTED, short_positions=_SHORT)
        stats = _new_stats()

        with self.assertLogs("src.trading.execution.sl_tp", level="ERROR"):
            triggered = _run(broker, stats)

        self.assertNotIn("6758", triggered)
        self.assertEqual(stats["errors"], 1)
        self.assertEqual(stats["short_orders"], 0)
        self.assertEqual(stats["sell_orders"], 0)
        self.assertEqual(stats["total_turnover"], 0.0)
        self.assertEqual(stats["sl_tp_rejected_symbols"], ["6758"])

    def test_empty_order_id_is_treated_as_rejected(self):
        broker = _make_broker({"order_id": "", "status": "pending"}, positions=_LONG)
        stats = _new_stats()

        with self.assertLogs("src.trading.execution.sl_tp", level="ERROR"):
            triggered = _run(broker, stats)

        self.assertEqual(triggered, set())
        self.assertEqual(stats["errors"], 1)
        self.assertEqual(stats["sell_orders"], 0)
        self.assertEqual(stats["sl_tp_rejected_symbols"], ["7203"])

    def test_one_rejected_does_not_stop_the_next(self):
        positions = _LONG + [
            {"symbol": "9984", "qty": 100, "avg_price": 1000.0, "current_price": 940.0}
        ]
        broker = _make_broker(None, positions=positions)
        broker.send_order.side_effect = [_REJECTED, {"order_id": "ok-1", "status": "pending"}]
        stats = _new_stats()

        with self.assertLogs("src.trading.execution.sl_tp", level="ERROR"):
            triggered = _run(broker, stats)

        self.assertEqual(triggered, {"9984"})
        self.assertEqual(stats["errors"], 1)
        self.assertEqual(stats["sell_orders"], 1)
        self.assertEqual(stats["sl_tp_rejected_symbols"], ["7203"])

    def test_pending_and_accepted_are_counted_as_before(self):
        for status in ("pending", "accepted"):
            with self.subTest(status=status):
                broker = _make_broker({"order_id": "ok-1", "status": status}, positions=_LONG)
                stats = _new_stats()

                triggered = _run(broker, stats)

                self.assertEqual(triggered, {"7203"})
                self.assertEqual(stats["sell_orders"], 1)
                self.assertEqual(stats["errors"], 0)
                self.assertEqual(stats["total_turnover"], 940.0 * 100)
                self.assertEqual(stats["sl_tp_rejected_symbols"], [])

    def test_accepted_short_cover_is_counted_as_before(self):
        broker = _make_broker({"order_id": "ok-1", "status": "accepted"}, short_positions=_SHORT)
        stats = _new_stats()

        triggered = _run(broker, stats)

        self.assertEqual(triggered, {"6758"})
        self.assertEqual(stats["short_orders"], 1)
        self.assertEqual(stats["errors"], 0)
