"""
ユニットテスト: 16:30 のルールの道の記録に、相関ゲートの平均相関 avg_correlation を写す（#2241）

8:50 の記録と同じ鍵 avg_correlation を持たせ、流れの表の 16:30 の行でもこの列が欠けないようにする。
相関ゲートを評価しなかった日（リスクゲート不合格・新規買いの候補なし）は null。
ゲートの判定・新規買いの止め方・注文は変えない。
"""

import os
import unittest

from tests.unit.test_rule_gate_record import (
    _CORR_BLOCKED,
    _CORR_OK,
    _SIGNALS,
    _broker,
    _patches,
    _read,
)

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.reporting.order_gate_trend import (
    ROUTE_RULE,
    build_order_gate_trend,
    load_order_gate_records,
)
from src.trading.rule_execution import execute_rule_paper_trades
from src.trading.types import CorrelationGateResult, TradingGateStatus
from src.utils.data_path_utils import get_results_dir

_ALLOWED = TradingGateStatus(is_allowed=True, stop_active=False)
_STOPPED = TradingGateStatus(is_allowed=False, stop_active=True, reason="日次損失上限に到達")
_NO_BUY_SIGNALS = [s for s in _SIGNALS if s["signal"] != 1]


def _run(gate, corr, *, signals=_SIGNALS):
    broker = _broker()
    patches = _patches(gate, corr)
    for p in patches:
        p.start()
    try:
        result = execute_rule_paper_trades(
            signals,
            "jp",
            trade_diff_sink=InMemoryTradeDiffSink(),
            broker=broker,
            record_gate=True,
        )
    finally:
        for p in reversed(patches):
            p.stop()
    return result, broker


class TestRuleGateAvgCorrelation(unittest.TestCase):
    def test_blocked_day_records_avg_correlation(self):
        """相関ゲートで止めた日は、avg_correlation に corr_gate の値が入る"""
        result, _ = _run(_ALLOWED, _CORR_BLOCKED)
        record = _read()
        self.assertIn("avg_correlation", record)
        self.assertEqual(record["avg_correlation"], 0.8)
        self.assertFalse(record["correlation_gate_allowed"])
        self.assertEqual(result["buy_orders"], 0)

    def test_passed_day_records_avg_correlation(self):
        """相関ゲートを通った日も、avg_correlation に corr_gate の値が入る"""
        result, _ = _run(_ALLOWED, _CORR_OK)
        record = _read()
        self.assertEqual(record["avg_correlation"], 0.1)
        self.assertTrue(record["correlation_gate_allowed"])
        self.assertEqual(result["buy_orders"], 1)

    def test_risk_gate_stopped_day_records_null(self):
        """リスクゲート不合格で相関ゲートを評価しなかった日は null"""
        _run(_STOPPED, _CORR_BLOCKED)
        record = _read()
        self.assertIn("avg_correlation", record)
        self.assertIsNone(record["avg_correlation"])
        self.assertIsNone(record["correlation_gate_allowed"])

    def test_no_buy_candidate_day_records_null(self):
        """新規買いの候補が無く相関ゲートを評価しなかった日は null"""
        _run(_ALLOWED, _CORR_BLOCKED, signals=_NO_BUY_SIGNALS)
        record = _read()
        self.assertIn("avg_correlation", record)
        self.assertIsNone(record["avg_correlation"])
        self.assertIsNone(record["correlation_gate_allowed"])

    def test_non_numeric_avg_correlation_records_null(self):
        """数でない値と bool は null にする"""
        for value in (None, True, "0.5"):
            corr = CorrelationGateResult(
                is_allowed=True, enc=3.0, enc_threshold=2.0, avg_correlation=value, n_symbols=2
            )
            _run(_ALLOWED, corr)
            self.assertIsNone(_read()["avg_correlation"], value)

    def test_orders_unchanged_by_avg_correlation(self):
        """平均相関の値が違っても、同じ判定の日の注文と戻り値は変わらない"""
        low = CorrelationGateResult(
            is_allowed=True, enc=3.0, enc_threshold=2.0, avg_correlation=0.05, n_symbols=2
        )
        result_a, broker_a = _run(_ALLOWED, _CORR_OK)
        result_b, broker_b = _run(_ALLOWED, low)
        self.assertEqual(result_a, result_b)
        self.assertEqual(broker_a.send_order.call_args_list, broker_b.send_order.call_args_list)

    def test_trend_rule_row_has_avg_correlation(self):
        """流れの表の 16:30 の行の avg_correlation の列に値が入る"""
        _run(_ALLOWED, _CORR_BLOCKED)
        records = load_order_gate_records(os.path.join(get_results_dir(), "orders"))
        df = build_order_gate_trend(records)
        rows = df[(df["date"] == "2026-10-27") & (df["route"] == ROUTE_RULE)]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows.iloc[0]["avg_correlation"], 0.8)


if __name__ == "__main__":
    unittest.main()
