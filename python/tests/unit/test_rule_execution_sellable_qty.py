"""ユニットテスト: 16:30 のルールの道の売りの株数が hold_qty を引いた数になる（#2935）

ルールの売りは保有の全数を売りに出し、返済の注文で拘束された hold_qty を引いていなかった。
ほかの売りの道と同じく sellable_long_qty で数を決め、0 以下なら注文を出さず飛ばしに数える。
hold_qty の欄の無い紙の保有は今までどおり全数を売る。
"""

import unittest
from unittest.mock import MagicMock, patch

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import BrokerBase, OrderSide, OrderType
from src.trading.rule_execution import execute_rule_paper_trades


def _broker(positions: list[dict]) -> MagicMock:
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "paper"
    broker.get_positions.return_value = positions
    broker.send_order.return_value = {"order_id": "ord-2935", "status": "pending"}
    return broker


def _run(broker: MagicMock, signals: list[dict]) -> dict:
    risk = MagicMock()
    risk.evaluate_trading_gate.return_value = MagicMock(is_allowed=True, reason=None)
    risk.calc_position_size.return_value = 100
    pending = MagicMock()
    pending.has.return_value = False
    with (
        patch("src.trading.rule_execution.RiskManager", return_value=risk),
        patch("src.trading.rule_execution._load_pending_exits", return_value=pending),
        patch(
            "src.trading.rule_execution.get_ticker",
            side_effect=lambda market, symbol: f"{symbol}.T",
        ),
    ):
        return execute_rule_paper_trades(
            signals, "jp", trade_diff_sink=InMemoryTradeDiffSink(), broker=broker
        )


_SELL = [{"symbol": "7203", "signal": -1, "price": 900.0}]


class TestRuleSellSellableQty(unittest.TestCase):
    def test_sell_excludes_hold_qty(self):
        broker = _broker([{"symbol": "7203", "qty": 300, "hold_qty": 100, "avg_price": 1000.0}])

        result = _run(broker, _SELL)

        broker.send_order.assert_called_once_with(
            symbol="7203.T", side=OrderSide.SELL, qty=200, order_type=OrderType.MARKET
        )
        self.assertEqual(result["sell_orders"], 1)
        self.assertEqual(result["skipped"], 0)

    def test_fully_held_position_is_skipped(self):
        broker = _broker([{"symbol": "7203", "qty": 200, "hold_qty": 200, "avg_price": 1000.0}])

        result = _run(broker, _SELL)

        broker.send_order.assert_not_called()
        self.assertEqual(result["sell_orders"], 0)
        self.assertEqual(result["skipped"], 1)
        self.assertEqual(result["skip_reasons"], {"sell_zero_qty": 1})

    def test_missing_qty_is_not_sold_as_one_share(self):
        broker = _broker([{"symbol": "7203", "avg_price": 1000.0}])

        result = _run(broker, _SELL)

        broker.send_order.assert_not_called()
        self.assertEqual(result["skipped"], 1)
        self.assertEqual(result["skip_reasons"], {"sell_zero_qty": 1})

    def test_paper_position_without_hold_qty_sells_all(self):
        broker = _broker([{"symbol": "7203", "qty": 300, "avg_price": 1000.0}])

        result = _run(broker, _SELL)

        broker.send_order.assert_called_once_with(
            symbol="7203.T", side=OrderSide.SELL, qty=300, order_type=OrderType.MARKET
        )
        self.assertEqual(result["sell_orders"], 1)


if __name__ == "__main__":
    unittest.main()
