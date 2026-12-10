"""16:30 のルールの売りは、紙の口座で約定待ちの SELL が指値だけのとき、注文の日の引けた足で
指値に届いたかを見る。届いていなければ取り消してから成行で売る。届いた・成行が混じる・紙でない・
足を読めない・取り消しが落ちるときは今までどおり pending_sell で飛ばす（Issue #2993）。
"""

import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import BrokerBase, OrderSide, OrderType
from src.trading.rule_execution import execute_rule_paper_trades
from src.utils.db._connection import _db_connection

_JST = ZoneInfo("Asia/Tokyo")
_NOW = datetime(2026, 12, 10, 16, 30, tzinfo=_JST)
_NOW_PATCH = "src.trading.execution.limit_reach.now_jst"
# 注文が「今日より前に出たか」を見る時計。差し替えないと実の日付が 12-11 以後で道が変わる
_SL_TP_NOW_PATCH = "src.trading.execution.sl_tp.now_jst"
_SIGNALS = [{"symbol": "7203", "signal": -1, "price": 980.0}]


def _hist(high_today: float) -> pd.DataFrame:
    """前の日と注文の日（2026-12-10）の足。注文の日の足は 16:30 には引けている"""
    return pd.DataFrame(
        {
            "Open": [1000.0, 985.0],
            "High": [1005.0, high_today],
            "Low": [990.0, 970.0],
            "Close": [995.0, 980.0],
        },
        index=pd.DatetimeIndex(["2026-12-09", "2026-12-10"]),
    )


def _broker(name: str = "paper") -> MagicMock:
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = name
    broker.get_positions.return_value = [
        {"symbol": "7203", "qty": 100, "avg_price": 1000.0, "current_price": 980.0}
    ]
    broker.send_order.return_value = {"order_id": "ord-2993", "status": "pending"}
    return broker


def _market_data(high_today: float = 990.0) -> MagicMock:
    port = MagicMock()
    port.get_ohlcv.return_value = _hist(high_today)
    return port


class TestRuleSellCancelUnreachedLimit(unittest.TestCase):
    def setUp(self):
        self._clear()
        self.addCleanup(self._clear)

    @staticmethod
    def _clear():
        with _db_connection() as con:
            con.execute("DELETE FROM paper_orders")

    @staticmethod
    def _pending_sell(order_id: str, order_type: OrderType, price: float = 1000.0) -> None:
        # 前の晩の予想で、その日の 8:50 JST（= 前の日の 23:50 UTC）に出た売り
        with _db_connection() as con:
            con.execute(
                "INSERT INTO paper_orders "
                "(order_id, market, predicted_at, symbol, side, qty, price, order_type, "
                "status, created_at) "
                "VALUES (%s, 'jp', '20261209_200000', '7203', %s, 100, %s, %s, 'pending', "
                "'2026-12-09 23:50:00')",
                [order_id, int(OrderSide.SELL), price, int(order_type)],
            )

    def _run(self, broker: MagicMock, market_data, now: datetime = _NOW):
        risk = MagicMock()
        risk.evaluate_trading_gate.return_value = MagicMock(is_allowed=True, reason=None)
        risk.calc_position_size.return_value = 100
        with (
            patch("src.trading.rule_execution.RiskManager", return_value=risk),
            patch(
                "src.trading.rule_execution.get_ticker",
                side_effect=lambda market, symbol: f"{symbol}.T",
            ),
            patch("src.trading.rule_execution.save_rule_gate_record") as save,
            patch(_NOW_PATCH, return_value=now),
            patch(_SL_TP_NOW_PATCH, return_value=now),
        ):
            result = execute_rule_paper_trades(
                _SIGNALS,
                "jp",
                market_data_port=market_data,
                trade_diff_sink=InMemoryTradeDiffSink(),
                broker=broker,
                record_gate=True,
            )
        return result, save.call_args.args[0]

    def _assert_skipped(self, broker: MagicMock, result: dict, record) -> None:
        broker.send_order.assert_not_called()
        self.assertEqual(result["sell_orders"], 0)
        self.assertEqual(result["skip_reasons"], {"pending_sell": 1})
        self.assertEqual(record.pending_exit_skipped_symbols, ["7203"])

    def test_unreached_limit_is_cancelled_then_market_sell(self):
        self._pending_sell("LIM-1", OrderType.LIMIT)
        broker = _broker()

        with self.assertLogs("src.trading", level="INFO") as logs:
            result, record = self._run(broker, _market_data(high_today=990.0))

        broker.cancel_order.assert_called_once_with("LIM-1")
        broker.send_order.assert_called_once_with(
            symbol="7203.T", side=OrderSide.SELL, qty=100, order_type=OrderType.MARKET
        )
        self.assertEqual(result["sell_orders"], 1)
        self.assertNotIn("pending_sell", result["skip_reasons"])
        self.assertEqual(record.pending_exit_skipped_symbols, [])
        self.assertTrue(any("7203" in line and "取り消した" in line for line in logs.output))

    def test_reached_limit_is_still_skipped(self):
        self._pending_sell("LIM-2", OrderType.LIMIT)
        broker = _broker()

        result, record = self._run(broker, _market_data(high_today=1001.0))

        broker.cancel_order.assert_not_called()
        self._assert_skipped(broker, result, record)

    def test_market_pending_sell_is_still_skipped(self):
        self._pending_sell("LIM-3", OrderType.LIMIT)
        self._pending_sell("MKT-3", OrderType.MARKET, price=0.0)
        broker = _broker()

        result, record = self._run(broker, _market_data())

        broker.cancel_order.assert_not_called()
        self._assert_skipped(broker, result, record)

    def test_non_paper_broker_is_still_skipped(self):
        self._pending_sell("LIM-4", OrderType.LIMIT)
        broker = _broker(name="other")
        broker.get_pending_sell_symbols = MagicMock(return_value=["7203"])

        result, record = self._run(broker, _market_data())

        broker.cancel_order.assert_not_called()
        self._assert_skipped(broker, result, record)

    def test_unreadable_bars_are_still_skipped(self):
        self._pending_sell("LIM-5", OrderType.LIMIT)
        broker = _broker()
        port = MagicMock()
        port.get_ohlcv.side_effect = RuntimeError("yfinance down")

        result, record = self._run(broker, port)

        broker.cancel_order.assert_not_called()
        self._assert_skipped(broker, result, record)

    def test_no_market_data_port_is_still_skipped(self):
        self._pending_sell("LIM-6", OrderType.LIMIT)
        broker = _broker()

        result, record = self._run(broker, None)

        broker.cancel_order.assert_not_called()
        self._assert_skipped(broker, result, record)

    def test_bar_not_closed_yet_is_still_skipped(self):
        self._pending_sell("LIM-7", OrderType.LIMIT)
        broker = _broker()

        result, record = self._run(
            broker, _market_data(), now=datetime(2026, 12, 10, 15, 0, tzinfo=_JST)
        )

        broker.cancel_order.assert_not_called()
        self._assert_skipped(broker, result, record)

    def test_cancel_failure_is_still_skipped(self):
        self._pending_sell("LIM-8", OrderType.LIMIT)
        broker = _broker()
        broker.cancel_order.side_effect = RuntimeError("cancel failed")

        result, record = self._run(broker, _market_data())

        self._assert_skipped(broker, result, record)


if __name__ == "__main__":
    unittest.main()
