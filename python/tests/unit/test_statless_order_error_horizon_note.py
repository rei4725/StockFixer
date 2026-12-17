"""
ユニットテスト: 8:50 の自動発注で stats を持たない例外が出た朝も、ホライズン決済の失敗を
投げる例外に書き添える（#3530）

run_daily_orders の外側（引数の組み立てや read_prediction_saved_day など）で落ちた朝は、
stats が無いので知らせ（完了・相関）を出さずに投げる。同じ朝にホライズン決済も落ちていれば、
stats を持つ枝（#3121）と同じく、その事実を例外の __notes__ に残す。
"""

import unittest
from contextlib import ExitStack
from unittest.mock import patch

_NOTE = "ホライズン決済チェックも失敗"


class TestStatlessOrderErrorHorizonNote(unittest.TestCase):
    def setUp(self):
        from src.orchestration.jobs import daily

        self.daily = daily
        stack = ExitStack()
        self.addCleanup(stack.close)
        for target in (
            "src.trading.brokers.account.factory.make_order_broker",
            "src.infrastructure.yfinance_market_data_adapter.YFinanceMarketDataAdapter",
            "src.infrastructure.discord_notification_adapter.DiscordNotificationAdapter",
            "src.infrastructure.persistence.order_run_repository.PostgresOrderRunSink",
            "src.infrastructure.persistence.trade_diff_repository.PostgresTradeDiffSink",
            "src.infrastructure.persistence.prediction_result_repository."
            "PostgresPredictionResultRepository",
        ):
            stack.enter_context(patch(target))
        self.run_orders = stack.enter_context(patch("src.trading.execution.run_daily_orders"))
        self.error = RuntimeError("予想の保存日が読めない")
        stack.enter_context(
            patch.object(daily, "read_prediction_saved_day", side_effect=self.error)
        )
        self.horizon_exit = stack.enter_context(patch.object(daily, "run_horizon_exit_check"))
        self.streak = stack.enter_context(patch.object(daily, "record_loss_limit_streak"))
        self.completion = stack.enter_context(patch.object(daily, "notify_auto_order_completion"))
        self.stale = stack.enter_context(patch.object(daily, "notify_stale_prediction"))
        self.correlation = stack.enter_context(patch.object(daily, "notify_correlation_blocked"))

    def _run(self) -> RuntimeError:
        with self.assertLogs("src.orchestration.jobs.daily", level="ERROR"):
            with self.assertRaises(RuntimeError) as cm:
                self.daily.run_daily_auto_order()
        self.assertIs(cm.exception, self.error)
        self.run_orders.assert_not_called()
        # stats が無い朝は知らせを出さない今の動きのまま
        self.streak.assert_not_called()
        self.completion.assert_not_called()
        self.stale.assert_not_called()
        self.correlation.assert_not_called()
        return cm.exception

    def test_horizon_exit_failure_noted_on_statless_error(self):
        self.horizon_exit.side_effect = RuntimeError("ホライズンの DB が落ちた")

        error = self._run()

        notes = "\n".join(getattr(error, "__notes__", []))
        self.assertIn(_NOTE, notes)
        self.assertIn("ホライズンの DB が落ちた", notes)

    def test_statless_error_alone_has_no_note(self):
        error = self._run()

        self.assertEqual(getattr(error, "__notes__", []), [])
        self.horizon_exit.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
