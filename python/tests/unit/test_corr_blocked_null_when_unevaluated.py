"""
ユニットテスト: 相関ゲートを評価しなかった朝の correlation_blocked は None（記録は null）（#3100）

リスクのゲートの評価か約定待ちの BUY の読みが例外で落ちた朝は、_block_entries の代わりの値
（n_symbols が None）が残り、相関ゲートは評価されていない。その朝を correlation_blocked=true と
書くと、月報の「相関の門で止めた日数」に数え、相関リスク警告も送ってしまう。評価した朝は
今と同じく true か false。新規を止める判定と出す注文は変えない。
"""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import tests.unit.test_order_gate_record as morning

from src.orchestration.jobs.auto_order_notify import notify_correlation_blocked
from src.reporting.monthly_order_gate import order_gate_lines
from src.reporting.order_gate_trend import ROUTE_MORNING
from src.trading.execution.stats import _new_stats

_ALERT = "src.reporting.discord.discord_utils.send_correlation_alert"


class TestCorrelationBlockedNullWhenUnevaluated(unittest.TestCase):
    def setUp(self):
        if os.path.exists(morning._record_path()):
            os.remove(morning._record_path())

    def _run_failing(self, failing):
        with self.assertRaises(RuntimeError):
            morning.TestOrderGateRecord._run(
                self, morning._ALLOWED, morning._CORR_OK, extra_patches=(failing,)
            )
        return morning.TestOrderGateRecord._read()

    def _assert_not_counted(self, record):
        self.assertIn("correlation_blocked", record)
        self.assertIsNone(record["correlation_blocked"])
        self.assertEqual(record["buy_orders"], 0)  # 新規は今と同じく止める
        with patch(_ALERT) as alert:
            notify_correlation_blocked(record)
        alert.assert_not_called()
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "2026-10-28.json"), "w", encoding="utf-8") as f:
                json.dump(record, f)
            lines = order_gate_lines(tmp, "2026-10")
        row = next(line for line in lines if line.startswith(f"| {ROUTE_MORNING} |"))
        self.assertEqual(row.split("|")[4].strip(), "0", lines)  # 相関の門で止めた日数

    def test_risk_gate_error_morning_is_null(self):
        """リスクのゲートの評価が落ちた朝は null で、警告も月報の数も無い"""
        failing = patch(
            "src.trading.execution.RiskManager.update_peak_balance",
            side_effect=RuntimeError("risk down"),
        )
        self._assert_not_counted(self._run_failing(failing))

    def test_pending_buy_read_error_morning_is_null(self):
        """約定待ちの BUY の読みが落ちた朝は null で、警告も月報の数も無い"""
        failing = patch(
            "src.trading.execution.runner._get_pending_buy_symbols",
            side_effect=RuntimeError("pending down"),
        )
        self._assert_not_counted(self._run_failing(failing))

    def test_evaluated_blocked_morning_stays_true(self):
        """評価して止めた朝は今と同じく true"""
        morning.TestOrderGateRecord._run(self, morning._ALLOWED, morning._CORR_BLOCKED)
        self.assertTrue(morning.TestOrderGateRecord._read()["correlation_blocked"])

    def test_evaluated_allowed_morning_stays_false(self):
        """評価して通した朝は今と同じく false"""
        morning.TestOrderGateRecord._run(self, morning._ALLOWED, morning._CORR_OK)
        self.assertIs(morning.TestOrderGateRecord._read()["correlation_blocked"], False)

    def test_new_stats_starts_with_none(self):
        """note_gate_values を通らない朝の初期値は None"""
        self.assertIsNone(_new_stats()["correlation_blocked"])


if __name__ == "__main__":
    unittest.main()
