"""8:50 の自動発注の例外の道を直に確かめるテスト（#3513）。

- order_run_stats: 属性の無い例外は None。run_daily_orders が投げ直す例外からはその回の stats
- run_daily_auto_order: stats を持たない例外は、連続回数と知らせの前にそのまま投げる
- record_failed_run: 書き済みの stats では書かず、書いていない stats では1回だけ書く
"""

import unittest
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

from src.trading.execution import order_run_stats, run_daily_orders
from src.trading.execution.gate_record import record_failed_run
from src.trading.execution.stats import _new_stats


class TestOrderRunStats(unittest.TestCase):
    def test_error_without_stats_returns_none(self):
        self.assertIsNone(order_run_stats(RuntimeError("stats を持たない")))

    def test_run_daily_orders_attaches_stats_and_records_once(self):
        error = RuntimeError("手順が落ちた")
        with (
            patch("src.trading.execution.order_run.run_order_steps", side_effect=error) as steps,
            patch("src.trading.execution.order_run.record_failed_run") as record,
        ):
            with self.assertRaises(RuntimeError) as cm:
                run_daily_orders(
                    MagicMock(),
                    order_run_sink=MagicMock(),
                    trade_diff_sink=MagicMock(),
                    prediction_repo=MagicMock(),
                )

        self.assertIs(cm.exception, error)
        stats = order_run_stats(cm.exception)
        self.assertIsInstance(stats, dict)
        assert stats is not None
        self.assertEqual(set(stats), set(_new_stats()))
        # 手順に渡した stats と同じものを例外に持たせる
        self.assertIs(steps.call_args.args[0], stats)
        record.assert_called_once_with(stats, error, market="jp", mode="paper")


class TestAutoOrderErrorWithoutStats(unittest.TestCase):
    def setUp(self):
        from src.orchestration.jobs import daily

        self.daily = daily
        self.error = RuntimeError("stats を持たない例外")
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.run_orders = stack.enter_context(
            patch("src.trading.execution.run_daily_orders", side_effect=self.error)
        )
        stack.enter_context(patch("src.trading.brokers.account.factory.make_order_broker"))
        for target in (
            "src.infrastructure.yfinance_market_data_adapter.YFinanceMarketDataAdapter",
            "src.infrastructure.discord_notification_adapter.DiscordNotificationAdapter",
            "src.infrastructure.persistence.order_run_repository.PostgresOrderRunSink",
            "src.infrastructure.persistence.trade_diff_repository.PostgresTradeDiffSink",
            "src.infrastructure.persistence.prediction_result_repository."
            "PostgresPredictionResultRepository",
        ):
            stack.enter_context(patch(target))
        stack.enter_context(patch.object(daily, "_skip_if_jp_market_closed", return_value=False))
        stack.enter_context(patch.object(daily, "read_prediction_saved_day", return_value=None))
        self.streak = stack.enter_context(patch.object(daily, "record_loss_limit_streak"))
        self.completion = stack.enter_context(patch.object(daily, "notify_auto_order_completion"))
        self.stale = stack.enter_context(patch.object(daily, "notify_stale_prediction"))
        self.correlation = stack.enter_context(patch.object(daily, "notify_correlation_blocked"))
        self.horizon_exit = stack.enter_context(patch.object(daily, "run_horizon_exit_check"))

    def _assert_nothing_notified(self) -> None:
        self.run_orders.assert_called_once()
        self.streak.assert_not_called()
        self.completion.assert_not_called()
        self.stale.assert_not_called()
        self.correlation.assert_not_called()

    def test_raises_same_error_without_notifying(self):
        with self.assertLogs("src.orchestration.jobs.daily", level="ERROR") as logs:
            with self.assertRaises(RuntimeError) as cm:
                self.daily.run_daily_auto_order()

        self.assertIs(cm.exception, self.error)
        self.assertIn("stats を持たない例外", "\n".join(logs.output))
        self._assert_nothing_notified()

    def test_horizon_exit_failure_is_logged_as_error(self):
        self.horizon_exit.side_effect = RuntimeError("ホライズンの DB が落ちた")

        with self.assertLogs("src.orchestration.jobs.daily", level="ERROR") as logs:
            with self.assertRaises(RuntimeError) as cm:
                self.daily.run_daily_auto_order()

        self.assertIs(cm.exception, self.error)
        errors = [r.getMessage() for r in logs.records if r.levelname == "ERROR"]
        self.assertTrue(any("ホライズンの DB が落ちた" in m for m in errors))
        self.horizon_exit.assert_called_once_with()
        self._assert_nothing_notified()


class TestRecordFailedRun(unittest.TestCase):
    def test_already_written_does_not_save(self):
        stats = _new_stats()
        stats["order_record_written"] = True
        with patch("src.trading.execution.gate_record.save_order_gate_record") as save:
            record_failed_run(stats, RuntimeError("落ちた"), market="jp", mode="paper")

        save.assert_not_called()
        self.assertTrue(stats["order_record_written"])

    def test_not_written_saves_once_with_entry_error(self):
        stats = _new_stats()
        error = RuntimeError("落ちた")
        with patch("src.trading.execution.gate_record.save_order_gate_record") as save:
            with self.assertLogs("src.trading.execution.gate_record", level="ERROR"):
                record_failed_run(stats, error, market="jp", mode="paper")

        self.assertTrue(stats["order_record_written"])
        save.assert_called_once_with(stats, market="jp", mode="paper", entry_error=error)


if __name__ == "__main__":
    unittest.main()
