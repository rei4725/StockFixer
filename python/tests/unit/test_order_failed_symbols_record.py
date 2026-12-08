"""
ユニットテスト: 発注の記録に、断られた・例外で落ちた注文の銘柄を残す（#2514）

8:50 の記録には stats の sl_tp_rejected_symbols・order_rejected_symbols とその数を写す。
16:30 のルールの記録には failed_symbols（symbol・side・kind）と failed_count を写し、
errors の数と一覧の数がそろう。発注の判定・数え方・errors の値は変えない。
"""

import json
import os
import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

from tests.unit.test_rule_gate_record import _ALLOWED, _CORR_OK, _patches

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import BrokerBase, OrderSide
from src.trading.execution.gate_record import save_order_gate_record
from src.trading.execution.stats import _new_stats
from src.trading.rule_execution import execute_rule_paper_trades
from src.utils.data_path_utils import get_results_dir

_NOW = datetime(2026, 10, 27, 8, 50, tzinfo=ZoneInfo("Asia/Tokyo"))


def _read(*parts: str) -> dict:
    with open(os.path.join(get_results_dir(), "orders", *parts), encoding="utf-8") as f:
        return json.load(f)


class TestMorningRecordRejectedSymbols(unittest.TestCase):
    def _save(self, stats) -> dict:
        with patch("src.trading.execution.gate_record.now_jst", return_value=_NOW):
            path = save_order_gate_record(stats, market="jp", mode="paper")
        self.assertIsNotNone(path)
        return _read("2026-10-27.json")

    def test_rejected_symbols_are_recorded(self):
        """断られた SL/TP の決済と予想の注文の銘柄と数が記録に入る"""
        stats = _new_stats()
        stats["sl_tp_rejected_symbols"] = ["7203"]
        stats["order_rejected_symbols"] = ["6758", "9984"]
        stats["errors"] = 3
        record = self._save(stats)
        self.assertEqual(record["sl_tp_rejected_symbols"], ["7203"])
        self.assertEqual(record["sl_tp_rejected_count"], 1)
        self.assertEqual(record["order_rejected_symbols"], ["6758", "9984"])
        self.assertEqual(record["order_rejected_count"], 2)
        self.assertEqual(record["errors"], 3)

    def test_no_rejection_records_empty_lists_and_zero(self):
        """断りの無い回は空の一覧と数 0 を書き、ほかの鍵は変わらない"""
        stats = _new_stats()
        record = self._save(stats)
        self.assertEqual(record["sl_tp_rejected_symbols"], [])
        self.assertEqual(record["sl_tp_rejected_count"], 0)
        self.assertEqual(record["order_rejected_symbols"], [])
        self.assertEqual(record["order_rejected_count"], 0)
        self.assertEqual(record["errors"], 0)
        # SL/TP を走査していない stats の初期値は null（#2846）
        self.assertIsNone(record["sl_tp_unevaluable_symbols"])
        self.assertIsNone(record["held_without_prediction_symbols"])


# 保有 1000 の売りは断られ、新規の買い 3000 は断られ、新規の買い 7000 は例外で落ちる
_SIGNALS = [
    {"symbol": "1000", "signal": -1, "price": 1000.0},
    {"symbol": "3000", "signal": 1, "price": 1000.0},
    {"symbol": "7000", "signal": 1, "price": 1000.0},
    {"symbol": "4000", "signal": 0, "price": 1000.0},
]


def _send_order(*, symbol, side, qty, order_type):
    if symbol == "7000.T":
        raise RuntimeError("send down")
    if symbol in ("1000.T", "3000.T"):
        return {"order_id": None, "status": "rejected", "reason_code": "x"}
    return {"order_id": "ord-2514", "status": "pending"}


def _broker(send_order) -> MagicMock:
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "mock"
    broker.get_positions.return_value = [
        {"symbol": "1000", "qty": 100, "avg_price": 1000.0, "current_price": 1000.0}
    ]
    broker.get_short_positions = MagicMock(return_value=[])
    broker.send_order.side_effect = send_order
    return broker


def _run_rule(send_order):
    broker = _broker(send_order)
    patches = _patches(_ALLOWED, _CORR_OK)
    for p in patches:
        p.start()
    try:
        result = execute_rule_paper_trades(
            _SIGNALS,
            "jp",
            trade_diff_sink=InMemoryTradeDiffSink(),
            broker=broker,
            record_gate=True,
        )
    finally:
        for p in reversed(patches):
            p.stop()
    return result, broker, _read("rule", "2026-10-27.json")


class TestRuleRecordFailedSymbols(unittest.TestCase):
    def test_rejected_and_exception_symbols_are_recorded(self):
        """断られた BUY と SELL、例外で落ちた銘柄が向きと種類つきで並び、errors と数が一致する"""
        result, _, record = _run_rule(_send_order)
        self.assertEqual(result["errors"], 3)
        self.assertEqual(record["errors"], 3)
        self.assertEqual(
            record["failed_symbols"],
            [
                {"symbol": "1000", "side": "SELL", "kind": "rejected"},
                {"symbol": "3000", "side": "BUY", "kind": "rejected"},
                {"symbol": "7000", "side": "BUY", "kind": "exception"},
            ],
        )
        self.assertEqual(record["failed_count"], 3)
        self.assertEqual(record["failed_count"], record["errors"])
        self.assertEqual(record["buy_orders"], 0)
        self.assertEqual(record["sell_orders"], 0)

    def test_no_failure_records_empty_list_and_zero(self):
        """失敗の無い回は空の一覧と数 0 を書き、注文の数は変わらない"""

        def ok(*, symbol, side, qty, order_type):
            return {"order_id": "ord-2514", "status": "pending"}

        result, broker, record = _run_rule(ok)
        self.assertEqual(record["failed_symbols"], [])
        self.assertEqual(record["failed_count"], 0)
        self.assertEqual(record["errors"], 0)
        self.assertEqual(record["buy_orders"], 2)
        self.assertEqual(record["sell_orders"], 1)
        self.assertEqual(result["errors"], 0)
        sides = [c.kwargs["side"] for c in broker.send_order.call_args_list]
        self.assertEqual(sides, [OrderSide.SELL, OrderSide.BUY, OrderSide.BUY])


if __name__ == "__main__":
    unittest.main()
