"""ユニットテスト: 16:30 のルールの道で断られた注文を数えない（#2298）

broker の send_order が断りを答えで返したとき、BUY・SELL を発注と数えず errors に足し、
断られた買いが保有・1回の発注・業種の上限の枠を使わないことを見る。
"""

import unittest
from unittest.mock import MagicMock, patch

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import BrokerBase, OrderSide
from src.trading.rule_execution import execute_rule_paper_trades

_REJECTED = {"order_id": None, "status": "rejected", "message": "断り"}
_PENDING = {"order_id": "ord-2298", "status": "pending"}
_ACCEPTED = {"order_id": "ord-2298", "status": "accepted"}


def _long(symbol: str) -> dict:
    return {"symbol": symbol, "qty": 100, "avg_price": 1000.0, "current_price": 1000.0}


def _broker(positions: list[dict]) -> MagicMock:
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "mock"
    broker.get_positions.return_value = positions
    broker.send_order.return_value = _PENDING
    return broker


class TestRuleExecutionRejected(unittest.TestCase):
    def _run(
        self,
        broker: MagicMock,
        signals: list[dict],
        *,
        max_positions: int = 10,
        max_orders: int = 10,
        max_sector: int = 10,
        same_sector: bool = False,
    ) -> dict:
        risk = MagicMock()
        risk.evaluate_trading_gate.return_value = MagicMock(is_allowed=True, reason=None)
        risk.calc_position_size.return_value = 100
        corr = MagicMock(return_value=MagicMock(is_allowed=True, reason=None))
        with (
            patch("src.trading.rule_execution.RiskManager", return_value=risk),
            patch("src.trading.rule_execution.evaluate_correlation_gate", corr),
            patch(
                "src.trading.rule_execution.get_symbol_sector",
                side_effect=lambda market, s: "sec" if same_sector else f"sec-{s}",
            ),
            patch("src.trading.rule_execution.MAX_POSITIONS", max_positions),
            patch("src.trading.rule_execution.MAX_SECTOR_POSITIONS", max_sector),
            patch("src.trading.rule_execution.MAX_ORDERS_PER_RUN", max_orders),
            patch(
                "src.trading.rule_execution.get_ticker",
                side_effect=lambda market, symbol: f"{symbol}.T",
            ),
        ):
            return execute_rule_paper_trades(
                signals,
                "jp",
                trade_diff_sink=InMemoryTradeDiffSink(),
                broker=broker,
            )

    def _sent(self, broker: MagicMock) -> list[tuple[str, OrderSide]]:
        return [(c.kwargs["symbol"], c.kwargs["side"]) for c in broker.send_order.call_args_list]

    def test_rejected_buy_is_not_counted_and_is_error(self):
        broker = _broker([])
        broker.send_order.return_value = _REJECTED

        result = self._run(broker, [{"symbol": "3000", "signal": 1, "price": 1000.0}])

        self.assertEqual(self._sent(broker), [("3000.T", OrderSide.BUY)])
        self.assertEqual(result["buy_orders"], 0)
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["skipped"], 0)

    def test_rejected_sell_is_not_counted_and_is_error(self):
        broker = _broker([_long("1000")])
        broker.send_order.return_value = _REJECTED

        result = self._run(broker, [{"symbol": "1000", "signal": -1, "price": 1000.0}])

        self.assertEqual(self._sent(broker), [("1000.T", OrderSide.SELL)])
        self.assertEqual(result["sell_orders"], 0)
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["skipped"], 0)

    def test_rejected_buy_does_not_use_max_positions_slot(self):
        broker = _broker([])
        broker.send_order.side_effect = [_REJECTED, _PENDING]
        signals = [
            {"symbol": "3000", "signal": 1, "price": 1000.0},
            {"symbol": "3001", "signal": 1, "price": 1000.0},
        ]

        result = self._run(broker, signals, max_positions=1)

        self.assertEqual(self._sent(broker), [("3000.T", OrderSide.BUY), ("3001.T", OrderSide.BUY)])
        self.assertEqual(result["buy_orders"], 1)
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["skipped"], 0)

    def test_rejected_buy_does_not_use_max_orders_per_run_slot(self):
        broker = _broker([])
        broker.send_order.side_effect = [_REJECTED, _PENDING]
        signals = [
            {"symbol": "3000", "signal": 1, "price": 1000.0},
            {"symbol": "3001", "signal": 1, "price": 1000.0},
        ]

        result = self._run(broker, signals, max_orders=1)

        self.assertEqual(self._sent(broker), [("3000.T", OrderSide.BUY), ("3001.T", OrderSide.BUY)])
        self.assertEqual(result["buy_orders"], 1)
        self.assertEqual(result["errors"], 1)

    def test_sector_slot_is_decided_before_order_even_if_rejected(self):
        # 業種の枠は発注の前に候補で数える（#2721 で PR 1750 の前の数え方に戻した）。
        # 断られた買いも枠を使い、同じ業種の次の候補は業種の上限で飛ばす
        broker = _broker([])
        broker.send_order.side_effect = [_REJECTED, _PENDING]
        signals = [
            {"symbol": "3000", "signal": 1, "price": 1000.0},
            {"symbol": "3001", "signal": 1, "price": 1000.0},
        ]

        result = self._run(broker, signals, max_sector=1, same_sector=True)

        self.assertEqual(self._sent(broker), [("3000.T", OrderSide.BUY)])
        self.assertEqual(result["buy_orders"], 0)
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["skip_reasons"], {"sector_cap": 1})

    def test_pending_and_accepted_answers_are_counted(self):
        broker = _broker([_long("1000")])
        broker.send_order.side_effect = [_PENDING, _ACCEPTED, _ACCEPTED]
        signals = [
            {"symbol": "3000", "signal": 1, "price": 1000.0},
            {"symbol": "3001", "signal": 1, "price": 1000.0},
            {"symbol": "1000", "signal": -1, "price": 1000.0},
        ]

        result = self._run(broker, signals, max_positions=3)

        self.assertEqual(result["buy_orders"], 2)
        self.assertEqual(result["sell_orders"], 1)
        self.assertEqual(result["errors"], 0)


if __name__ == "__main__":
    unittest.main()
