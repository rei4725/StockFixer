"""ユニットテスト: 16:30 のルールの発注の1銘柄の上限が元手に追従する（#1925）

initial_budget_per_trade を渡さない呼び出しは、固定の額で切らず、calc_position_size の
残高 × MAX_POSITION_RATE の上限だけで株数を決める（8:50 の道の entry_sizing と同じ）。
"""

import unittest
from unittest.mock import MagicMock, patch

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import BrokerBase, OrderSide, OrderType
from src.trading.rule_execution import execute_rule_paper_trades

_MAX_POSITION_RATE = 0.10
_LOT = 100


def _broker() -> MagicMock:
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "mock"
    broker.get_positions.return_value = []
    broker.send_order.return_value = {"order_id": "ord-1925", "status": "pending"}
    return broker


def _risk(balance: float) -> MagicMock:
    """残高 × MAX_POSITION_RATE を単元で切る calc_position_size を持つリスクの代わり。"""
    risk = MagicMock()
    risk.evaluate_trading_gate.return_value = MagicMock(is_allowed=True, reason=None)
    risk.zero_reason = "under_lot"

    def _size(symbol: str, price: float) -> int:
        return (int(balance * _MAX_POSITION_RATE / price) // _LOT) * _LOT

    risk.calc_position_size.side_effect = _size
    return risk


class TestRuleBudgetFollowsBalance(unittest.TestCase):
    def _run(self, balance: float, price: float, **kwargs) -> tuple[MagicMock, dict]:
        broker = _broker()
        corr = MagicMock(return_value=MagicMock(is_allowed=True, reason=None))
        with (
            patch("src.trading.rule_execution.RiskManager", return_value=_risk(balance)),
            patch("src.trading.rule_execution.evaluate_correlation_gate", corr),
            patch(
                "src.trading.rule_execution.get_symbol_sector",
                side_effect=lambda market, s: f"sec-{s}",
            ),
            patch(
                "src.trading.rule_execution.get_ticker",
                side_effect=lambda market, symbol: f"{symbol}.T",
            ),
        ):
            result = execute_rule_paper_trades(
                [{"symbol": "3000", "signal": 1, "price": price}],
                "jp",
                trade_diff_sink=InMemoryTradeDiffSink(),
                broker=broker,
                **kwargs,
            )
        return broker, result

    def test_default_budget_follows_10m_balance(self):
        broker, result = self._run(10_000_000, 3000.0)

        self.assertEqual(result["skip_reasons"].get("zero_qty_budget_cap", 0), 0)
        self.assertEqual(result["buy_orders"], 1)
        qty = broker.send_order.call_args.kwargs["qty"]
        self.assertGreaterEqual(qty, 100)
        self.assertEqual(qty, 300)

    def test_explicit_budget_still_caps(self):
        broker, result = self._run(10_000_000, 3000.0, initial_budget_per_trade=100_000)

        broker.send_order.assert_not_called()
        self.assertEqual(result["skip_reasons"], {"zero_qty_budget_cap": 1})

    def test_1m_balance_qty_unchanged(self):
        broker, result = self._run(1_000_000, 1000.0)

        broker.send_order.assert_called_once_with(
            symbol="3000.T", side=OrderSide.BUY, qty=100, order_type=OrderType.MARKET
        )
        self.assertEqual(result["buy_orders"], 1)

    def test_1m_balance_lot_over_budget_stays_zero(self):
        broker, result = self._run(1_000_000, 3000.0)

        broker.send_order.assert_not_called()
        self.assertEqual(result["buy_orders"], 0)
        self.assertEqual(result["skipped"], 1)


if __name__ == "__main__":
    unittest.main()
