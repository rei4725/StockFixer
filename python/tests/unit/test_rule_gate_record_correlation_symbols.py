"""
ユニットテスト: 16:30 のルールの道の記録に、相関ゲートが ENC を数えた銘柄 correlation_symbols を写す（#2595）

8:50 の記録（#2594）と同じ鍵。相関ゲートを評価した日は結果の symbols を銘柄の順で入れ、
その数は correlation_n_symbols と一致する。評価しなかった日（リスクゲート不合格・新規買いの候補なし）は null。
ゲートの判定・新規買いの止め方・注文は変えない。
"""

import os
import unittest
from unittest.mock import patch

from tests.unit.test_rule_gate_record import _SIGNALS, _broker, _patches, _read

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.reporting.order_gate_trend import load_order_gate_trend
from src.reporting.rule_zero_qty_trend import load_zero_qty_days
from src.trading.rule_execution import execute_rule_paper_trades
from src.trading.types import CorrelationGateResult, TradingGateStatus
from src.utils.data_path_utils import get_results_dir

_ALLOWED = TradingGateStatus(is_allowed=True, stop_active=False)
_STOPPED = TradingGateStatus(is_allowed=False, stop_active=True, reason="日次損失上限に到達")
_NO_BUY_SIGNALS = [s for s in _SIGNALS if s["signal"] != 1]
_COLUMN = "correlation_symbols"


def _corr_like_real(is_allowed):
    """本物と同じく、ENC を数えた銘柄を symbols に、その数を n_symbols に入れて返す。

    順の写し方を確かめるため、symbols は逆順で返す。
    """

    def _evaluate(held_codes, market, **kwargs):
        symbols = sorted(held_codes, reverse=True)
        return CorrelationGateResult(
            is_allowed=is_allowed,
            enc=1.0 if not is_allowed else 3.0,
            enc_threshold=2.0,
            avg_correlation=0.5,
            n_symbols=len(symbols),
            reason=None if is_allowed else "ENC 1.00 < 2.00",
            symbols=symbols,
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
    return result, corr_mock


class TestRuleGateCorrelationSymbols(unittest.TestCase):
    def test_blocked_day_records_symbols(self):
        """相関ゲートで止めた日は、ENC を数えた銘柄が銘柄の順で入り、数が n_symbols と一致する"""
        result, corr_mock = _run(_ALLOWED, is_allowed=False)
        record = _read()
        self.assertEqual(corr_mock.call_count, 1)
        held_codes = corr_mock.call_args.args[0]
        self.assertIn(_COLUMN, record)
        self.assertEqual(record[_COLUMN], sorted(held_codes))
        self.assertEqual(len(record[_COLUMN]), record["correlation_n_symbols"])
        self.assertFalse(record["correlation_gate_allowed"])
        self.assertEqual(result["buy_orders"], 0)

    def test_passed_day_records_symbols(self):
        """相関ゲートを通った日も銘柄が入り、注文は変わらない"""
        result, corr_mock = _run(_ALLOWED, is_allowed=True)
        record = _read()
        self.assertEqual(record[_COLUMN], sorted(corr_mock.call_args.args[0]))
        self.assertEqual(len(record[_COLUMN]), record["correlation_n_symbols"])
        self.assertTrue(record["correlation_gate_allowed"])
        self.assertEqual(result["buy_orders"], 1)

    def test_risk_gate_stopped_day_records_null(self):
        """リスクゲート不合格で相関ゲートを評価しなかった日は null"""
        _, corr_mock = _run(_STOPPED)
        record = _read()
        self.assertEqual(corr_mock.call_count, 0)
        self.assertIn(_COLUMN, record)
        self.assertIsNone(record[_COLUMN])

    def test_no_buy_candidate_day_records_null(self):
        """新規買いの候補が無く相関ゲートを評価しなかった日は null"""
        _, corr_mock = _run(_ALLOWED, signals=_NO_BUY_SIGNALS)
        record = _read()
        self.assertEqual(corr_mock.call_count, 0)
        self.assertIn(_COLUMN, record)
        self.assertIsNone(record[_COLUMN])

    def test_trend_readers_accept_record_with_new_key(self):
        """run_order_gate_trend と run_rule_zero_qty_trend の読み手が新しい鍵の入った記録で落ちない"""
        # 同じ回に売る保有は相関ゲートで数えない（#3817）ので、売りの無い回で銘柄の入った記録を作る
        _run(_ALLOWED, is_allowed=False, signals=[s for s in _SIGNALS if s["signal"] != -1])
        self.assertTrue(_read()[_COLUMN])
        orders_dir = os.path.join(get_results_dir(), "orders")
        df = load_order_gate_trend(orders_dir)
        self.assertEqual(len(df), 1)
        load_zero_qty_days(os.path.join(orders_dir, "rule"))


if __name__ == "__main__":
    unittest.main()
