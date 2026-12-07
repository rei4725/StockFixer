"""
ユニットテスト: 相関ゲートを測れなかった朝の ENC と平均相関は None（記録は null）にする（#2820）

DB を読めない・リターンが足りない・評価が落ちた・評価しなかった朝に、銘柄数や 0.0 で補った値を
測った値として警告と記録に出さない。ゲートの判定（止める・通す）は変えない。
"""

import os
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd
import tests.unit.test_order_gate_record as morning
import tests.unit.test_rule_gate_record as rule

from src.reporting.discord.discord_utils import send_correlation_alert
from src.trading.correlation_risk import CorrelationDataUnavailable, evaluate_correlation_gate
from src.trading.execution.entry_gates import _block_entries
from src.trading.execution.stats import _new_stats
from src.trading.types import CorrelationGateResult, TradingGateStatus

_LOADER = "src.trading.correlation_risk._load_recent_returns"


def _unreadable_gate() -> CorrelationGateResult:
    with patch(_LOADER, side_effect=CorrelationDataUnavailable("boom")):
        return evaluate_correlation_gate(["A", "B", "C"], "jp", window=20, enc_threshold=2.0)


class TestEvaluateGateUnmeasured(unittest.TestCase):
    def test_db_unreadable_returns_none_and_blocks(self):
        """DB を読めない朝は ENC・平均相関が None で、新規は今と同じく止める"""
        result = _unreadable_gate()
        self.assertIsNone(result.enc)
        self.assertIsNone(result.avg_correlation)
        self.assertFalse(result.is_allowed)
        self.assertEqual(result.n_symbols, 3)
        self.assertIn("boom", result.reason or "")

    def test_short_returns_returns_none_and_allows(self):
        """リターンが足りない朝は ENC・平均相関が None で、ゲートは今と同じく通す"""
        with patch(_LOADER, return_value=pd.DataFrame()):
            result = evaluate_correlation_gate(["A", "B"], "jp", window=20, enc_threshold=2.0)
        self.assertIsNone(result.enc)
        self.assertIsNone(result.avg_correlation)
        self.assertTrue(result.is_allowed)
        self.assertEqual(result.reason, "リターンデータ不足のためスキップ")


class TestUnevaluatedDefaults(unittest.TestCase):
    def test_block_entries_has_no_measured_values(self):
        """ゲートの評価が落ちた朝の組は、ENC・平均相関が None で新規を止める"""
        _, corr = _block_entries(TradingGateStatus(is_allowed=True, stop_active=False))
        self.assertFalse(corr.is_allowed)
        self.assertIsNone(corr.enc)
        self.assertIsNone(corr.avg_correlation)

    def test_new_stats_starts_with_none(self):
        """相関ゲートを評価しなかった朝の集計の初期値は None"""
        stats = _new_stats()
        self.assertIsNone(stats["enc"])
        self.assertIsNone(stats["avg_correlation"])


class TestMorningRecordNull(unittest.TestCase):
    def _run(self, corr_gate, **kwargs):
        return morning.TestOrderGateRecord._run(self, morning._ALLOWED, corr_gate, **kwargs)

    def setUp(self):
        if os.path.exists(morning._record_path()):
            os.remove(morning._record_path())

    def test_no_predictions_morning_writes_null(self):
        """予想が無い朝の 8:50 の記録は enc・avg_correlation が null"""
        self._run(morning._CORR_OK, predictions=pd.DataFrame())
        record = morning.TestOrderGateRecord._read()
        self.assertIsNone(record["enc"])
        self.assertIsNone(record["avg_correlation"])

    def test_db_unreadable_morning_writes_null(self):
        """DB を読めずに止めた朝の 8:50 の記録は enc・avg_correlation が null で、止めたまま"""
        stats, _ = self._run(_unreadable_gate())
        record = morning.TestOrderGateRecord._read()
        self.assertTrue(record["correlation_blocked"])
        self.assertIsNone(record["enc"])
        self.assertIsNone(record["avg_correlation"])
        self.assertEqual(record["buy_orders"], 0)
        self.assertIsNone(stats["enc"])

    def test_measured_morning_keeps_values(self):
        """測れた朝は今と同じく数が入る"""
        self._run(morning._CORR_BLOCKED)
        record = morning.TestOrderGateRecord._read()
        self.assertEqual(record["enc"], 1.2)
        self.assertEqual(record["avg_correlation"], 0.8)


class TestRuleRecordNull(unittest.TestCase):
    def test_db_unreadable_rule_day_writes_null(self):
        """16:30 の記録も、測れなかった ENC・平均相関を null に写す"""
        rule.TestRuleGateRecord._run(self, rule._ALLOWED, _unreadable_gate())
        record = rule._read()
        self.assertFalse(record["correlation_gate_allowed"])
        self.assertIsNone(record["enc"])
        self.assertIsNone(record["avg_correlation"])
        self.assertEqual(record["correlation_n_symbols"], 3)


@patch("src.reporting.discord.notifications_drift.symbol_name_suffix", return_value="")
@patch(
    "src.reporting.discord.webhook_sender._rate_limiter.check_and_record",
    return_value=(True, None),
)
@patch("src.reporting.discord.webhook_sender._post_webhook")
class TestUnmeasuredAlertBody(unittest.TestCase):
    def test_unmeasured_alert_says_not_measured(self, mock_post, _mock_rl, _mock_name):
        """ENC が None の警告は ENC と平均相関の行を出さず、測れず止めたと書く"""
        mock_post.return_value = MagicMock(raise_for_status=MagicMock(return_value=None))

        result = send_correlation_alert(None, 2.0, None, 3, ["7203", "6758", "9984"])

        self.assertTrue(result)
        embed = mock_post.call_args.kwargs["json_payload"]["embeds"][0]
        lines = embed["description"].split("\n")
        self.assertEqual(lines[1], "相関を測れず新規を止めた（閾値=2.00）")
        self.assertFalse(any("ENC=" in line for line in lines))
        self.assertFalse(any(line.startswith("平均相関係数") for line in lines))
        self.assertEqual(lines[2], "保有銘柄数: 3")
        self.assertEqual(lines[3], "保有銘柄: `7203`, `6758`, `9984`")


if __name__ == "__main__":
    unittest.main()
