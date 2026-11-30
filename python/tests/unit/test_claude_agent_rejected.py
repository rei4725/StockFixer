"""
ユニットテスト: Claude の発注の道が、送りの答えの断りを出したと数えない（#2299）

send_order が例外でなく status=rejected の答えを返したとき、placed を返さず、
buy_orders・sell_orders・total_turnover・caps の枠に入れず、errors に1つ足す。
"""

import sys
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

if "anthropic" not in sys.modules:
    sys.modules["anthropic"] = MagicMock()

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import BrokerBase, OrderType
from src.trading.claude_order_caps import RunBuyCaps
from src.trading.execution.pending import PendingExits
from src.trading.types import TradingGateStatus

_REJECTED = {
    "order_id": None,
    "status": "rejected",
    "reason_code": "test_reject",
    "message": "テスト用の断り",
}


def _gate() -> TradingGateStatus:
    return TradingGateStatus(
        is_allowed=True,
        stop_active=False,
        reason=None,
        reason_code=None,
        daily_loss=0.0,
        daily_loss_limit=20_000.0,
        consecutive_losses=0,
        position_count=0,
        max_positions=10,
    )


def _predictions() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "market": "jp",
                "symbol": "7200",
                "predicted_at": "20260516_063100",
                "current_price": 1000.0,
                "diff_ratio": 0.02,
                "confidence_ratio": 0.9,
            }
        ]
    )


class TestPlaceOrderRejected(unittest.TestCase):
    def setUp(self):
        self.broker = MagicMock(spec=BrokerBase)
        self.broker.broker_name = "paper"
        self.broker.get_positions.return_value = [
            {"symbol": "7200", "qty": 200, "avg_price": 990.0, "current_price": 1000.0}
        ]
        self.risk = MagicMock()
        self.risk.evaluate_trading_gate.return_value = _gate()
        self.risk.calc_position_size.return_value = 100
        self.record = MagicMock()
        patcher = patch.multiple(
            "src.trading.claude_agent",
            _record_order=self.record,
            _get_held_symbols=MagicMock(return_value=set()),
            _get_pending_buy_symbols=MagicMock(return_value=set()),
            short_held_codes=MagicMock(return_value=set()),
            _resolve_kelly_params=MagicMock(return_value=(0.55, 0.015, 0.008)),
            _choose_order_params=MagicMock(return_value=(OrderType.MARKET, 0.0, "market", "open")),
            _load_pending_exits=MagicMock(return_value=PendingExits()),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.stats = {
            "buy_orders": 0,
            "sell_orders": 0,
            "skipped": 0,
            "errors": 0,
            "total_turnover": 0.0,
        }
        self.caps = RunBuyCaps(position_count=0)

    def _place(self, side_str):
        from src.trading.claude_agent import _place_order_or_error

        return _place_order_or_error(
            symbol="7200",
            side_str=side_str,
            reasoning="テスト用の理由",
            market="jp",
            broker=self.broker,
            risk=self.risk,
            predictions_cache=_predictions(),
            mode="paper",
            stats=self.stats,
            trade_diff_sink=InMemoryTradeDiffSink(),
            caps=self.caps,
        )

    def test_rejected_buy_is_not_placed_nor_counted(self):
        self.broker.send_order.return_value = dict(_REJECTED)

        result = self._place("buy")

        self.assertEqual(result["status"], "rejected")
        self.assertIn("reason", result)
        self.assertEqual(self.stats["buy_orders"], 0)
        self.assertEqual(self.stats["errors"], 1)
        self.assertEqual(self.stats["total_turnover"], 0.0)
        self.assertEqual(self.caps.buy_orders, 0)
        self.assertEqual(self.caps.bought_symbols, set())
        self.assertEqual(self.caps.position_count, 0)

    def test_rejected_sell_is_not_placed_nor_counted(self):
        self.broker.send_order.return_value = dict(_REJECTED)

        result = self._place("sell")

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(self.stats["sell_orders"], 0)
        self.assertEqual(self.stats["errors"], 1)
        self.assertEqual(self.stats["total_turnover"], 0.0)

    def test_accepted_buy_is_placed_as_before(self):
        self.broker.send_order.return_value = {"order_id": "acc-1", "status": "accepted"}

        result = self._place("buy")

        self.assertEqual(result["status"], "placed")
        self.assertEqual(result["order_id"], "acc-1")
        self.assertEqual(self.stats["buy_orders"], 1)
        self.assertEqual(self.stats["errors"], 0)
        self.assertEqual(self.caps.buy_orders, 1)

    def test_pending_sell_is_placed_as_before(self):
        self.broker.send_order.return_value = {"order_id": "p-1", "status": "pending"}

        result = self._place("sell")

        self.assertEqual(result["status"], "placed")
        self.assertEqual(self.stats["sell_orders"], 1)
        self.assertEqual(self.stats["errors"], 0)


if __name__ == "__main__":
    unittest.main()
