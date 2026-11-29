"""
ユニットテスト: 16:30 のルールの道の記録に、相関ゲートの銘柄の数 correlation_n_symbols を写す（#2262）

相関ゲートを評価した日は evaluate_correlation_gate に渡した held_codes の数（結果の n_symbols）、
評価しなかった日（リスクゲート不合格・新規買いの候補なし）は null。
流れの表には、どれかの記録に鍵があるときだけ右端に列を置き、8:50 と 16:30 の記録から同じ鍵で読む。
ゲートの判定・新規買いの止め方・注文は変えない。
"""

import os
import unittest
from unittest.mock import patch

import pandas as pd
from tests.unit.test_rule_gate_record import _SIGNALS, _broker, _patches, _read

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.reporting.order_gate_trend import (
    ROUTE_MORNING,
    ROUTE_RULE,
    build_order_gate_trend,
    format_order_gate_csv,
    load_order_gate_records,
)
from src.trading.rule_execution import execute_rule_paper_trades
from src.trading.types import CorrelationGateResult, TradingGateStatus
from src.utils.data_path_utils import get_results_dir

_ALLOWED = TradingGateStatus(is_allowed=True, stop_active=False)
_STOPPED = TradingGateStatus(is_allowed=False, stop_active=True, reason="日次損失上限に到達")
_NO_BUY_SIGNALS = [s for s in _SIGNALS if s["signal"] != 1]
_COLUMN = "correlation_n_symbols"


def _corr_like_real(is_allowed):
    """本物と同じく、渡された held_codes の数を n_symbols に入れて返す"""

    def _evaluate(held_codes, market, **kwargs):
        return CorrelationGateResult(
            is_allowed=is_allowed,
            enc=1.0 if not is_allowed else 3.0,
            enc_threshold=2.0,
            avg_correlation=0.5,
            n_symbols=len(held_codes),
            reason=None if is_allowed else "ENC 1.00 < 2.00",
        )

    return _evaluate


def _run(gate, is_allowed=True, *, signals=_SIGNALS):
    broker = _broker()
    patches = _patches(gate, None)
    corr_patch = patch(
        "src.trading.rule_execution.evaluate_correlation_gate",
        side_effect=_corr_like_real(is_allowed),
    )
    for p in patches:
        p.start()
    corr_mock = corr_patch.start()
    try:
        result = execute_rule_paper_trades(
            signals,
            "jp",
            trade_diff_sink=InMemoryTradeDiffSink(),
            broker=broker,
            record_gate=True,
        )
    finally:
        corr_patch.stop()
        for p in reversed(patches):
            p.stop()
    return result, broker, corr_mock


class TestRuleGateCorrelationNSymbols(unittest.TestCase):
    def test_blocked_day_records_held_codes_count(self):
        """相関ゲートで止めた日は、渡した held_codes の数が入る"""
        result, _, corr_mock = _run(_ALLOWED, is_allowed=False)
        record = _read()
        self.assertEqual(corr_mock.call_count, 1)
        held_codes = corr_mock.call_args.args[0]
        self.assertIn(_COLUMN, record)
        self.assertEqual(record[_COLUMN], len(held_codes))
        self.assertFalse(record["correlation_gate_allowed"])
        self.assertEqual(result["buy_orders"], 0)

    def test_passed_day_records_held_codes_count(self):
        """相関ゲートを通った日も、渡した held_codes の数が入る"""
        result, _, corr_mock = _run(_ALLOWED, is_allowed=True)
        record = _read()
        self.assertEqual(record[_COLUMN], len(corr_mock.call_args.args[0]))
        self.assertTrue(record["correlation_gate_allowed"])
        self.assertEqual(result["buy_orders"], 1)

    def test_risk_gate_stopped_day_records_null(self):
        """リスクゲート不合格で相関ゲートを評価しなかった日は null"""
        _, _, corr_mock = _run(_STOPPED)
        record = _read()
        self.assertEqual(corr_mock.call_count, 0)
        self.assertIn(_COLUMN, record)
        self.assertIsNone(record[_COLUMN])

    def test_no_buy_candidate_day_records_null(self):
        """新規買いの候補が無く相関ゲートを評価しなかった日は null"""
        _, _, corr_mock = _run(_ALLOWED, signals=_NO_BUY_SIGNALS)
        record = _read()
        self.assertEqual(corr_mock.call_count, 0)
        self.assertIn(_COLUMN, record)
        self.assertIsNone(record[_COLUMN])

    def test_trend_rule_row_has_n_symbols(self):
        """流れの表の 16:30 の行の correlation_n_symbols の列に値が入る"""
        _, _, corr_mock = _run(_ALLOWED, is_allowed=False)
        records = load_order_gate_records(os.path.join(get_results_dir(), "orders"))
        df = build_order_gate_trend(records)
        rows = df[(df["date"] == "2026-10-27") & (df["route"] == ROUTE_RULE)]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows.iloc[0][_COLUMN], len(corr_mock.call_args.args[0]))


def _record(day, route, **extra):
    record = {"date": day, "route": route, "market": "jp", "mode": "paper", "buy_orders": 0}
    record.update(extra)
    return record


def _records():
    return [
        # 8:50 の記録に鍵がある場合は手で作る（#2261 で写す）
        _record("2026-11-25", ROUTE_MORNING, correlation_n_symbols=4),
        _record("2026-11-25", ROUTE_RULE, correlation_n_symbols=3),
        _record("2026-11-27", ROUTE_RULE, correlation_n_symbols=2),
        # 古い記録（鍵が無い）
        _record("2026-11-24", ROUTE_MORNING),
        _record("2026-11-24", ROUTE_RULE),
        # 評価しなかった日（null）
        _record("2026-11-26", ROUTE_RULE, correlation_n_symbols=None),
    ]


def _at(df, day, route):
    rows = df[(df["date"] == day) & (df["route"] == route)]
    assert len(rows) == 1
    return rows.iloc[0]


def test_trend_column_at_right_end_and_others_unchanged():
    df = build_order_gate_trend(_records())
    assert df.columns[-1] == _COLUMN
    assert str(df[_COLUMN].dtype) == "Int64"
    without = build_order_gate_trend(
        [{k: v for k, v in r.items() if k != _COLUMN} for r in _records()]
    )
    assert _COLUMN not in without.columns
    assert list(df.columns[:-1]) == list(without.columns)
    pd.testing.assert_frame_equal(df[list(without.columns)], without)


def test_trend_column_after_consecutive_columns():
    records = _records()
    records[1]["consecutive_losses"] = 1
    df = build_order_gate_trend(records)
    assert list(df.columns[-3:]) == [
        "consecutive_losses",
        "consecutive_loss_limit",
        _COLUMN,
    ]


def test_trend_values_and_missing():
    df = build_order_gate_trend(_records())
    assert _at(df, "2026-11-25", ROUTE_MORNING)[_COLUMN] == 4
    assert _at(df, "2026-11-25", ROUTE_RULE)[_COLUMN] == 3
    assert _at(df, "2026-11-27", ROUTE_RULE)[_COLUMN] == 2
    for day, route in (
        ("2026-11-24", ROUTE_MORNING),
        ("2026-11-24", ROUTE_RULE),
        ("2026-11-26", ROUTE_RULE),
    ):
        assert pd.isna(_at(df, day, route)[_COLUMN]), (day, route)

    lines = format_order_gate_csv(df).splitlines()
    header = lines[0].split(",")
    index = header.index(_COLUMN)
    values = {
        (cells[0], cells[1]): cells[index] for cells in (line.split(",") for line in lines[1:])
    }
    assert values[("2026-11-25", ROUTE_RULE)] == "3"
    assert values[("2026-11-24", ROUTE_RULE)] == "null"
    assert values[("2026-11-26", ROUTE_RULE)] == "null"


def test_bool_and_text_values_are_missing():
    df = build_order_gate_trend(
        [
            _record("2026-11-25", ROUTE_RULE, correlation_n_symbols=True),
            _record("2026-11-26", ROUTE_RULE, correlation_n_symbols="3"),
        ]
    )
    assert df[_COLUMN].isna().all()


if __name__ == "__main__":
    unittest.main()
