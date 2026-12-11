"""ユニットテスト: 8:50 の送りの手順を寄せた _send_recorded（#3000）

断られた注文は記録してから数え（errors・order_rejected_symbols）、None を返す。
発注の数・回転は動かさない。新規だけ record に split_ratio と horizon を渡す。
"""

import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

from src.trading.brokers.base import BrokerBase, OrderSide, OrderType
from src.trading.execution.runner import _send_recorded
from src.trading.execution.stats import _new_stats as new_stats

_PARAMS = (OrderType.LIMIT, 990.0, "limit", "open")
_ROW = pd.Series(
    {"market": "jp", "symbol": "7203", "predicted_at": "2026-12-10", "diff_ratio": 0.02}
)


def _send(result: dict, **extra):
    broker = MagicMock(spec=BrokerBase)
    broker.send_order.return_value = result
    record = MagicMock()
    stats = new_stats()
    with patch("src.trading.execution.runner._choose_order_params", return_value=_PARAMS):
        sent = _send_recorded(
            broker,
            record,
            stats,
            _ROW,
            "7203",
            OrderSide.BUY,
            100,
            1000.0,
            "買い",
            mode="paper",
            market_data=None,
            trade_diff_sink=MagicMock(),
            **extra,
        )
    return sent, broker, record, stats


class TestSendRecorded(unittest.TestCase):
    def test_rejected_returns_none_and_counts_only_the_rejection(self):
        rejected = {"order_id": None, "status": "rejected", "reason_code": "x", "message": "断り"}

        sent, broker, record, stats = _send(rejected)

        self.assertIsNone(sent)
        broker.send_order.assert_called_once_with(
            "7203", OrderSide.BUY, 100, price=990.0, order_type=OrderType.LIMIT
        )
        record.assert_called_once()
        self.assertEqual(stats["errors"], 1)
        self.assertEqual(stats["order_rejected_symbols"], ["7203"])
        self.assertEqual(stats["buy_orders"], 0)
        self.assertEqual(stats["total_turnover"], 0.0)
        self.assertEqual(stats["order_details"], [])

    def test_accepted_returns_params_and_passes_split_only_when_given(self):
        sent, _, record, stats = _send({"order_id": "o1", "status": "pending"})

        self.assertEqual(sent, (OrderType.LIMIT, 990.0, "limit"))
        self.assertEqual(stats["errors"], 0)
        kwargs = record.call_args.kwargs
        self.assertNotIn("split_ratio", kwargs)
        self.assertNotIn("horizon", kwargs)
        self.assertEqual(kwargs["signal_price"], 1000.0)
        self.assertEqual(kwargs["order_session"], "open")

        _, _, record, _ = _send({"order_id": "o2", "status": "pending"}, split_ratio=0.5)

        self.assertEqual(record.call_args.kwargs["split_ratio"], 0.5)
        self.assertEqual(record.call_args.kwargs["horizon"], 1)


if __name__ == "__main__":
    unittest.main()
