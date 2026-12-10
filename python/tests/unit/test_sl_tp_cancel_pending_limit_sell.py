"""ユニットテスト: 8:50 の SL/TP が約定待ちの指値の SELL を取り消して成行で決済する（#2969）

前の朝の 8:50 の売りシグナルが出した指値の SELL が下げの日に届かないと、翌朝の 8:50 には
まだ約定待ちで、SL が発動しても飛ばされていた。その指値は直後の 9:05 に失効し、保有は
損切り無しで1日残る。紙の口座で約定待ちの決済が指値の SELL だけなら、取り消してから
成行の SELL を出す。成行の約定待ちがあるとき・取り消しが落ちたときは今までどおり飛ばす。
"""

import unittest
from unittest.mock import MagicMock, patch

from tests.unit.test_pending_exit_no_double import (
    _broker,
    _long,
    _PendingOrdersCase,
    _sides,
    _stats,
)

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import OrderSide, OrderType
from src.trading.brokers.paper.paper_broker import PaperBroker
from src.trading.execution import _check_sl_tp_exits
from src.trading.execution.pending import PendingExits
from src.utils.db._connection import _db_connection


class TestSlTpCancelsPendingLimitSell(_PendingOrdersCase):
    def _insert(self, order_id: str, symbol: str, order_type: OrderType) -> None:
        with _db_connection() as con:
            con.execute(
                "INSERT INTO paper_orders "
                "(order_id, market, symbol, side, qty, price, order_type, status, created_at) "
                "VALUES (%s, 'jp', %s, %s, 100, 790.0, %s, 'pending', CURRENT_TIMESTAMP)",
                [order_id, symbol, int(OrderSide.SELL), int(order_type)],
            )

    def _status(self, order_id: str) -> str:
        with _db_connection() as con:
            row = con.execute(
                "SELECT status FROM paper_orders WHERE order_id = %s", [order_id]
            ).fetchone()
        return str(row[0])

    def _paper_broker(self, positions) -> MagicMock:
        """発注は記録だけ、取り消しは紙の broker の本物で paper_orders を書き換える。"""
        broker = _broker(positions=positions)
        paper = PaperBroker(MagicMock(), InMemoryTradeDiffSink())
        broker.cancel_order.side_effect = paper.cancel_order
        return broker

    def _run(self, broker, stats=None):
        stats = _stats() if stats is None else stats
        with patch("src.trading.execution.sl_tp.RiskManager") as risk:
            risk.return_value.check_sl_tp.return_value = (True, False, "SL")
            with patch("src.trading.execution.sl_tp._record_order"):
                with self.assertLogs("src.trading.execution", level="INFO") as logs:
                    triggered = _check_sl_tp_exits(
                        broker, "jp", "paper", MagicMock(), stats, InMemoryTradeDiffSink()
                    )
        return triggered, stats, logs

    def test_pending_limit_sell_is_cancelled_and_market_sell_is_sent(self):
        """約定待ちが指値の SELL だけなら、取り消して成行の SELL を1本出す"""
        self._insert("lim-9000", "9000", OrderType.LIMIT)
        broker = self._paper_broker([_long("9000")])

        triggered, stats, _ = self._run(broker)

        self.assertEqual(self._status("lim-9000"), "cancelled")
        broker.cancel_order.assert_called_once_with("lim-9000")
        self.assertEqual(_sides(broker, OrderSide.SELL), ["9000"])
        sent = broker.send_order.call_args
        self.assertEqual(sent.kwargs["order_type"], OrderType.MARKET)
        self.assertEqual(sent.args[2], 100)
        self.assertIn("9000", triggered)
        self.assertEqual(stats["pending_exit_skipped_symbols"], [])

    def test_pending_market_sell_still_skips(self):
        """約定待ちが成行の SELL なら、2本目を出さず sl_tp の行で飛ばしに残す"""
        self._insert("mkt-9000", "9000", OrderType.MARKET)
        broker = self._paper_broker([_long("9000")])

        triggered, stats, _ = self._run(broker)

        broker.cancel_order.assert_not_called()
        self.assertEqual(self._status("mkt-9000"), "pending")
        self.assertEqual(_sides(broker, OrderSide.SELL), [])
        self.assertNotIn("9000", triggered)
        self.assertEqual(
            stats["pending_exit_skipped_symbols"], [{"symbol": "9000", "step": "sl_tp"}]
        )

    def test_limit_and_market_pending_sell_still_skips(self):
        """指値と成行の両方が約定待ちなら、取り消さずに飛ばす"""
        self._insert("lim-9000", "9000", OrderType.LIMIT)
        self._insert("mkt-9000", "9000", OrderType.MARKET)
        broker = self._paper_broker([_long("9000")])

        _, stats, _ = self._run(broker)

        broker.cancel_order.assert_not_called()
        self.assertEqual(self._status("lim-9000"), "pending")
        self.assertEqual(_sides(broker, OrderSide.SELL), [])
        self.assertEqual(
            stats["pending_exit_skipped_symbols"], [{"symbol": "9000", "step": "sl_tp"}]
        )

    def test_cancel_error_skips_market_sell_and_logs_error(self):
        """取り消しが例外を出したら成行を出さず、飛ばしと ERROR を残す。次の保有は決済する"""
        self._insert("lim-9000", "9000", OrderType.LIMIT)
        broker = self._paper_broker([_long("9000"), _long("7203")])
        broker.cancel_order.side_effect = RuntimeError("cancel down")

        triggered, stats, logs = self._run(broker)

        self.assertEqual(_sides(broker, OrderSide.SELL), ["7203"])
        self.assertNotIn("9000", triggered)
        self.assertEqual(
            stats["pending_exit_skipped_symbols"], [{"symbol": "9000", "step": "sl_tp"}]
        )
        errors = [line for line in logs.output if line.startswith("ERROR") and "9000" in line]
        self.assertTrue(errors)

    def test_non_paper_broker_keeps_skipping(self):
        """紙でない broker は、指値の約定待ちがあっても今までどおり飛ばす"""
        broker = _broker(positions=[_long("9000")])
        broker.broker_name = "other"
        pending = PendingExits(sells=frozenset({"9000"}), limit_only_sells={"9000": ("lim-9000",)})
        with patch("src.trading.execution.sl_tp._load_pending_exits", return_value=pending):
            _, stats, _ = self._run(broker)

        broker.cancel_order.assert_not_called()
        self.assertEqual(_sides(broker, OrderSide.SELL), [])
        self.assertEqual(
            stats["pending_exit_skipped_symbols"], [{"symbol": "9000", "step": "sl_tp"}]
        )


if __name__ == "__main__":
    unittest.main()
