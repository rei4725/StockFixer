"""ユニットテスト: 日次ルールシグナルの知らせの後の失敗の投げ方（daily.py から移した, #3181）

移す前の daily.py と同じ例外の型・文と、呼び手の logger で出す ERROR の文を確かめる。
"""

from __future__ import annotations

import unittest

from src.orchestration.job_errors import NonRetryableJobError
from src.orchestration.jobs.unavailable_gates import (
    _raise_if_rule_signals_mostly_unavailable,
    raise_rule_signal_failures_after_notify,
)
from src.rule_engine.types import RuleSignalBatch, UnavailableRuleSymbol
from src.utils.logger import get_logger

_DAILY = "src.orchestration.jobs.daily"
_GATES = "src.orchestration.jobs.unavailable_gates"


def _batch(n_ok: int, n_unavailable: int) -> RuleSignalBatch:
    signals = [
        {"symbol": f"OK{i}", "rule": "rsi_contrarian", "signal": -1, "price": 100.0}
        for i in range(n_ok)
    ]
    unavailable = [
        UnavailableRuleSymbol(symbol=f"NG{i}", rule="rsi_contrarian", reason="データ不足")
        for i in range(n_unavailable)
    ]
    return RuleSignalBatch(signals=signals, unavailable=unavailable, total=n_ok + n_unavailable)


def _unavailable_message(batch: RuleSignalBatch) -> str:
    try:
        _raise_if_rule_signals_mostly_unavailable(batch)
    except RuntimeError as e:
        return str(e)
    raise AssertionError("線を超えていない")


class TestRaiseRuleSignalFailuresAfterNotify(unittest.TestCase):
    def setUp(self) -> None:
        self.log = get_logger(_DAILY)

    def test_order_errors_raise_runtime_error_and_log_on_caller_logger(self):
        with (
            self.assertLogs(_DAILY, level="ERROR") as logs,
            self.assertRaises(RuntimeError) as ctx,
        ):
            raise_rule_signal_failures_after_notify(_batch(2, 0), {"errors": 2}, False, self.log)
        self.assertIs(type(ctx.exception), RuntimeError)
        self.assertEqual(str(ctx.exception), "日次ルールシグナルで注文の失敗が 2 件あった")
        self.assertEqual(
            logs.output, [f"ERROR:{_DAILY}:日次ルールシグナルで注文の失敗が 2 件あった"]
        )

    def test_buy_step_error_is_reraised_first(self):
        step_error = ValueError("gate down")
        stats = {"errors": 1, "buy_step_error": step_error}
        with (
            self.assertLogs(_DAILY, level="ERROR") as logs,
            self.assertRaises(ValueError) as ctx,
        ):
            raise_rule_signal_failures_after_notify(_batch(1, 2), stats, True, self.log)
        self.assertIs(ctx.exception, step_error)
        self.assertEqual(
            logs.output, [f"ERROR:{_DAILY}:日次ルールシグナルで注文の失敗が 1 件あった"]
        )

    def test_mostly_unavailable_raises_with_base_message(self):
        batch = _batch(1, 2)
        base = _unavailable_message(batch)
        with (
            self.assertLogs(_DAILY, level="ERROR") as logs,
            self.assertRaises(RuntimeError) as ctx,
        ):
            raise_rule_signal_failures_after_notify(batch, {"errors": 0}, True, self.log)
        self.assertIs(type(ctx.exception), RuntimeError)
        self.assertEqual(str(ctx.exception), base)
        self.assertIsInstance(ctx.exception.__cause__, RuntimeError)
        self.assertEqual(logs.output, [f"ERROR:{_DAILY}:日次ルールシグナル失敗: {base}"])

    def test_mostly_unavailable_with_order_errors_appends_count(self):
        batch = _batch(1, 2)
        message = f"{_unavailable_message(batch)}。日次ルールシグナルで注文の失敗が 3 件あった"
        with (
            self.assertLogs(_DAILY, level="ERROR") as logs,
            self.assertRaises(RuntimeError) as ctx,
        ):
            raise_rule_signal_failures_after_notify(batch, {"errors": 3}, True, self.log)
        self.assertEqual(str(ctx.exception), message)
        self.assertEqual(
            logs.output,
            [
                f"ERROR:{_DAILY}:日次ルールシグナルで注文の失敗が 3 件あった",
                f"ERROR:{_DAILY}:日次ルールシグナル失敗: {message}",
            ],
        )

    def test_no_effective_rules_raises_non_retryable_on_gates_logger(self):
        with (
            self.assertNoLogs(_DAILY, level="ERROR"),
            self.assertLogs(_GATES, level="ERROR") as logs,
            self.assertRaises(NonRetryableJobError) as ctx,
        ):
            raise_rule_signal_failures_after_notify(RuleSignalBatch(), {}, False, self.log)
        message = "有効ルールが0銘柄のため、保有の SELL も含めて判定できなかった"
        self.assertEqual(str(ctx.exception), message)
        self.assertEqual(logs.output, [f"ERROR:{_GATES}:日次ルールシグナル: {message}"])

    def test_nothing_to_raise_returns_without_error_logs(self):
        with self.assertNoLogs(_DAILY, level="ERROR"), self.assertNoLogs(_GATES, level="ERROR"):
            raise_rule_signal_failures_after_notify(_batch(2, 0), {"errors": 0}, False, self.log)


if __name__ == "__main__":
    unittest.main()
