"""ユニットテスト: 8:50 の記録に、例外で落ちた注文の銘柄を step つきで残す（#2526）

SL/TP の判定・決済と、予想の売り・新規買い・SHORT_COVER・新規の空売りで例外が出たら、
errors に1つ足すのは今までどおりで、銘柄を order_exception_symbols に step つきで足し、
results/orders/<日付>.json に一覧と数を写す。発注の判定・errors の値は変えない。
"""

import json
import os
import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
from tests.unit.test_runner_rejected_orders import _broker, _long, _row, _RunnerCase, _short

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import BrokerBase
from src.trading.execution import _check_sl_tp_exits
from src.trading.execution.gate_record import save_order_gate_record
from src.trading.execution.stats import _new_stats
from src.utils.data_path_utils import get_results_dir

_NOW = datetime(2026, 12, 4, 8, 50, tzinfo=ZoneInfo("Asia/Tokyo"))


def _read_record() -> dict:
    path = os.path.join(get_results_dir(), "orders", "2026-12-04.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save(stats) -> dict:
    with patch("src.trading.execution.gate_record.now_jst", return_value=_NOW):
        path = save_order_gate_record(stats, market="jp", mode="paper")
    assert path is not None
    return _read_record()


class TestSlTpExceptionSymbols(unittest.TestCase):
    def test_check_and_send_exceptions_are_recorded_with_step(self):
        """判定で落ちた 7203 と決済の send_order で落ちた 9984 が step つきで並ぶ"""
        positions = [
            {"symbol": "7203", "qty": 100, "avg_price": 1000.0, "current_price": 940.0},
            {"symbol": "9984", "qty": 100, "avg_price": 1000.0, "current_price": 940.0},
        ]
        broker = MagicMock(spec=BrokerBase)
        broker.broker_name = "paper"
        broker.get_positions.return_value = positions
        broker.get_short_positions.return_value = []
        broker.send_order.side_effect = RuntimeError("send down")
        stats = _new_stats()

        with patch("src.trading.execution.sl_tp.RiskManager") as risk_cls, patch(
            "src.trading.execution.sl_tp._record_order"
        ), patch("src.trading.execution.sl_tp._load_pending_exits") as pending:
            pending.return_value.has.return_value = False
            risk_cls.return_value.check_sl_tp.side_effect = [
                RuntimeError("check down"),
                (True, False, "SL"),
            ]
            with self.assertLogs("src.trading.execution.sl_tp", level="ERROR"):
                triggered = _check_sl_tp_exits(
                    broker, "jp", "paper", MagicMock(), stats, InMemoryTradeDiffSink()
                )

        self.assertEqual(triggered, set())
        self.assertEqual(stats["errors"], 2)
        record = _save(stats)
        self.assertEqual(
            record["order_exception_symbols"],
            [
                {"symbol": "7203", "step": "sl_tp_check"},
                {"symbol": "9984", "step": "sl_tp_order"},
            ],
        )
        self.assertEqual(record["order_exception_count"], 2)
        self.assertEqual(record["errors"], 2)
        self.assertEqual(record["sl_tp_rejected_symbols"], [])


class TestRunnerExceptionSymbols(_RunnerCase):
    def _run_recorded(self, broker, predictions, **kwargs):
        with patch("src.trading.execution.gate_record.now_jst", return_value=_NOW):
            stats = self._run(broker, predictions, **kwargs)
        return stats, _read_record()

    def test_sell_and_buy_exceptions_are_recorded_with_step(self):
        """予想の売り 7203 と新規買い 7000 の send_order の例外が step つきで並ぶ"""
        broker = _broker(positions=[_long("7203")])
        broker.send_order.side_effect = RuntimeError("send down")
        predictions = pd.DataFrame([_row("7203", -0.05), _row("7000", 0.05)])

        stats, record = self._run_recorded(broker, predictions)

        self.assertEqual(stats["errors"], 2)
        self.assertEqual(stats["sell_orders"], 0)
        self.assertEqual(stats["buy_orders"], 0)
        self.assertEqual(
            record["order_exception_symbols"],
            [{"symbol": "7203", "step": "sell"}, {"symbol": "7000", "step": "buy"}],
        )
        self.assertEqual(record["order_exception_count"], 2)
        self.assertEqual(record["errors"], 2)
        self.assertEqual(record["order_rejected_symbols"], [])

    def test_short_side_exceptions_are_recorded_with_step(self):
        """SHORT_COVER 6758 と新規の空売り 8306 の例外が step つきで並ぶ"""
        broker = _broker(short_positions=[_short("6758")])
        broker.send_order.side_effect = RuntimeError("send down")
        predictions = pd.DataFrame([_row("6758", 0.05), _row("8306", -0.06)])

        stats, record = self._run_recorded(broker, predictions, short_side=True)

        steps = {(r["symbol"], r["step"]) for r in record["order_exception_symbols"]}
        self.assertIn(("6758", "short_cover"), steps)
        self.assertIn(("8306", "short"), steps)
        self.assertEqual(record["order_exception_count"], len(record["order_exception_symbols"]))
        self.assertEqual(record["errors"], stats["errors"])

    def test_no_exception_records_empty_list_and_zero(self):
        """例外の無い回は空の一覧と数 0 を書き、ほかの鍵と errors は変わらない"""
        broker = _broker(positions=[_long("7203")])
        predictions = pd.DataFrame([_row("7203", -0.05), _row("7000", 0.05)])

        stats, record = self._run_recorded(broker, predictions)

        self.assertEqual(record["order_exception_symbols"], [])
        self.assertEqual(record["order_exception_count"], 0)
        self.assertEqual(record["errors"], 0)
        self.assertEqual(record["sell_orders"], 1)
        self.assertEqual(record["buy_orders"], 1)
        self.assertEqual(record["order_rejected_symbols"], [])
        self.assertEqual(record["sl_tp_rejected_symbols"], [])
        self.assertEqual(record["sl_tp_unevaluable_symbols"], [])


if __name__ == "__main__":
    unittest.main()
