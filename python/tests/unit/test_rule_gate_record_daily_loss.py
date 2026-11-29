"""
ユニットテスト: 16:30 のルールの道の記録に、リスクゲートの日次損失と上限・連続損失の数と上限を写す（#2221）

8:50 の記録と同じく daily_loss・daily_loss_limit を持たせ、流れの表の 16:30 の行でも
この2列が欠けないようにする。保有を読めず手前で落ちた日は、ゲートを判定していないので4つとも null。
ゲートの判定・新規買いの止め方・注文は変えない。
"""

import os
import unittest

from tests.unit.test_rule_gate_record import _CORR_OK, _SIGNALS, _broker, _patches, _read

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.reporting.order_gate_trend import (
    ROUTE_RULE,
    build_order_gate_trend,
    load_order_gate_records,
)
from src.trading.rule_execution import execute_rule_paper_trades
from src.trading.types import TradingGateStatus
from src.utils.data_path_utils import get_results_dir

_KEYS = ("daily_loss", "daily_loss_limit", "consecutive_losses", "consecutive_loss_limit")

_LOSS_STOPPED = TradingGateStatus(
    is_allowed=False,
    stop_active=True,
    reason_code="daily_loss_limit",
    reason="日次損失上限に到達: 損失=33575円 / 上限=15630円",
    daily_loss=33_575.0,
    daily_loss_limit=15_630.0,
    consecutive_losses=2,
    consecutive_loss_limit=5,
)
_PASSED = TradingGateStatus(
    is_allowed=True,
    stop_active=False,
    daily_loss=1_200.5,
    daily_loss_limit=197_389.34,
    consecutive_losses=1,
    consecutive_loss_limit=5,
)


def _run(gate, *, positions_error=None):
    broker = _broker()
    if positions_error is not None:
        broker.get_positions.side_effect = positions_error
    patches = _patches(gate, _CORR_OK)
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
    return result, broker


class TestRuleGateDailyLossFields(unittest.TestCase):
    def _assert_gate_values(self, record, gate):
        for key in _KEYS:
            self.assertIn(key, record)
            self.assertEqual(record[key], getattr(gate, key), key)

    def test_daily_loss_stopped_day_records_gate_values(self):
        """日次損失の上限で止まった日は、4つの鍵に gate の値が入る"""
        result, _ = _run(_LOSS_STOPPED)
        record = _read()
        self._assert_gate_values(record, _LOSS_STOPPED)
        self.assertFalse(record["risk_gate_allowed"])
        self.assertEqual(record["risk_gate_reason_code"], "daily_loss_limit")
        self.assertEqual(result["buy_orders"], 0)
        self.assertEqual(result["skip_reasons"], {"risk_gate": 1, "no_signal": 1})

    def test_passed_day_records_gate_values(self):
        """通った日も、4つの鍵に gate の値が入る"""
        result, _ = _run(_PASSED)
        record = _read()
        self._assert_gate_values(record, _PASSED)
        self.assertTrue(record["risk_gate_allowed"])
        self.assertEqual(result["buy_orders"], 1)
        self.assertEqual(result["sell_orders"], 1)

    def test_positions_read_failure_day_records_null(self):
        """保有を読めず手前で落ちた日は、ゲートを判定していないので4つとも null"""
        with self.assertRaisesRegex(RuntimeError, "positions down"):
            _run(_PASSED, positions_error=RuntimeError("positions down"))
        record = _read()
        for key in _KEYS:
            self.assertIn(key, record)
            self.assertIsNone(record[key], key)

    def test_orders_unchanged_by_gate_values(self):
        """値を写しても、同じ判定の日の注文と戻り値は変わらない"""
        bare = TradingGateStatus(is_allowed=True, stop_active=False)
        result_bare, broker_bare = _run(bare)
        result_full, broker_full = _run(_PASSED)
        self.assertEqual(result_full, result_bare)
        self.assertEqual(
            broker_full.send_order.call_args_list, broker_bare.send_order.call_args_list
        )

    def test_trend_rule_row_has_daily_loss_columns(self):
        """流れの表の 16:30 の行の daily_loss・daily_loss_limit の列に値が入る"""
        _run(_LOSS_STOPPED)
        records = load_order_gate_records(os.path.join(get_results_dir(), "orders"))
        df = build_order_gate_trend(records)
        rows = df[(df["date"] == "2026-10-27") & (df["route"] == ROUTE_RULE)]
        self.assertEqual(len(rows), 1)
        row = rows.iloc[0]
        self.assertEqual(row["daily_loss"], 33_575.0)
        self.assertEqual(row["daily_loss_limit"], 15_630.0)


if __name__ == "__main__":
    unittest.main()
