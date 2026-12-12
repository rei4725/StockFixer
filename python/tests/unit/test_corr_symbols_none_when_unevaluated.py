"""
ユニットテスト: 相関ゲートを評価しなかった・評価が落ちた朝の銘柄の数と一覧は None（記録は null）（#2835）

予想が無い朝と、_block_entries の組が残る朝（リスクのゲートか相関ゲートの評価が落ちた朝）に、
correlation_n_symbols を 0、correlation_symbols を [] で補って、0銘柄で数えた朝と見分けられなく
しない。評価した朝の値・ゲートの判定（止める・通す）・発注は変えない（#2820 の enc と同じ形）。
"""

import os
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import tests.unit.test_order_gate_record as morning

from src.reporting.order_gate_trend import format_order_gate_markdown, load_order_gate_trend
from src.trading.execution.entry_gates import _block_entries
from src.trading.execution.gate_record import save_order_gate_record
from src.trading.execution.stats import _new_stats
from src.trading.types import TradingGateStatus


class TestUnevaluatedDefaults(unittest.TestCase):
    def test_block_entries_has_no_symbol_count(self):
        """ゲートの評価が落ちた朝の組は、銘柄の数と一覧が None で新規を止める"""
        _, corr = _block_entries(TradingGateStatus(is_allowed=True, stop_active=False))
        self.assertFalse(corr.is_allowed)
        self.assertIsNone(corr.n_symbols)
        self.assertIsNone(corr.symbols)

    def test_new_stats_starts_with_none(self):
        """相関ゲートを評価しなかった朝の集計の初期値は None"""
        stats = _new_stats()
        self.assertIsNone(stats["correlation_n_symbols"])
        self.assertIsNone(stats["correlation_symbols"])


class TestMorningRecordNull(unittest.TestCase):
    def _run(self, corr_gate, **kwargs):
        return morning.TestOrderGateRecord._run(self, morning._ALLOWED, corr_gate, **kwargs)

    def setUp(self):
        if os.path.exists(morning._record_path()):
            os.remove(morning._record_path())

    def _assert_null(self):
        record = morning.TestOrderGateRecord._read()
        self.assertIsNone(record["correlation_n_symbols"])
        self.assertIsNone(record["correlation_symbols"])
        return record

    def test_no_predictions_morning_writes_null(self):
        """予想が無い朝の 8:50 の記録は、銘柄の数と一覧が null"""
        self._run(morning._CORR_OK, predictions=pd.DataFrame())
        self._assert_null()

    def test_risk_gate_error_morning_writes_null(self):
        """リスクのゲートの評価が落ちた朝は null で、新規は止めたまま"""
        failing = patch(
            "src.trading.execution.RiskManager.update_peak_balance",
            side_effect=RuntimeError("risk down"),
        )
        with self.assertRaises(RuntimeError):
            self._run(morning._CORR_OK, extra_patches=(failing,))
        record = self._assert_null()
        self.assertIsNone(record["correlation_blocked"])  # 評価しなかった朝（#3100）
        self.assertEqual(record["buy_orders"], 0)

    def test_correlation_gate_error_morning_writes_null(self):
        """相関ゲートの評価が落ちた朝は null で、新規は止めたまま"""
        failing = patch(
            "src.trading.execution.runner.evaluate_correlation_gate",
            side_effect=RuntimeError("corr down"),
        )
        with self.assertRaises(RuntimeError):
            self._run(morning._CORR_OK, extra_patches=(failing,))
        record = self._assert_null()
        self.assertIsNone(record["correlation_blocked"])  # 評価しなかった朝（#3100）
        self.assertEqual(record["buy_orders"], 0)

    def test_evaluated_morning_keeps_values(self):
        """評価した朝は今と同じく数が入る"""
        self._run(morning._CORR_OK)
        record = morning.TestOrderGateRecord._read()
        self.assertEqual(record["correlation_n_symbols"], 2)
        self.assertEqual(record["correlation_symbols"], [])


class TestTrendReadsNull(unittest.TestCase):
    def test_order_gate_trend_reads_null_record_as_missing(self):
        """流れの表の読み手は null の 8:50 の記録を欠けとして読み、落ちない"""
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch("src.trading.execution.gate_record.get_results_dir", return_value=tmp),
                patch("src.trading.execution.gate_record.now_jst", return_value=morning._NOW),
            ):
                path = save_order_gate_record(_new_stats(), market="jp", mode="paper")
            self.assertIsNotNone(path)
            df = load_order_gate_trend(os.path.join(tmp, "orders"))
            self.assertEqual(len(df), 1)
            self.assertTrue(pd.isna(df.iloc[0]["correlation_n_symbols"]))
            self.assertTrue(pd.isna(df.iloc[0]["correlation_symbols"]))
            self.assertIn("2026-10-28", format_order_gate_markdown(df))


if __name__ == "__main__":
    unittest.main()
