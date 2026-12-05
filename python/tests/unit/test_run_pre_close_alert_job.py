"""引け前アラートの日次ジョブ run_pre_close_alert の枝を固めるテスト（Issue #2626）。

- 評価の行を改行でつなぎ、PRE_CLOSE_ALERT の題と色で送る
- 評価の失敗はジョブの失敗として外へ投げ、送信しない
- 送信の失敗はログに残すだけで投げない
"""

import unittest
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

from src.reporting.discord.discord_notification_specs import PRE_CLOSE_ALERT


class TestRunPreCloseAlertJob(unittest.TestCase):
    def _run(self, alerts_side_effect=None, alerts_return=None, send_side_effect=None):
        """外の依存を差し替えて run_pre_close_alert を流し、送信の mock を返す。"""
        from src.orchestration.jobs import daily

        send_mock = MagicMock(side_effect=send_side_effect)
        get_alerts_mock = MagicMock(side_effect=alerts_side_effect, return_value=alerts_return)
        with ExitStack() as stack:
            stack.enter_context(
                patch(
                    "src.trading.pre_close_alert_service.get_pre_close_alerts",
                    get_alerts_mock,
                )
            )
            stack.enter_context(
                patch("src.infrastructure.yfinance_market_data_adapter.YFinanceMarketDataAdapter")
            )
            stack.enter_context(
                patch("src.infrastructure.persistence.trade_diff_repository.PostgresTradeDiffSink")
            )
            stack.enter_context(
                patch(
                    "src.infrastructure.persistence.prediction_result_repository."
                    "PostgresPredictionResultRepository"
                )
            )
            stack.enter_context(
                patch("src.reporting.discord.discord_utils.send_webhook_notification", send_mock)
            )
            stack.enter_context(patch.dict("os.environ", {"AUTO_TRADE_MODE": "paper"}))
            daily.run_pre_close_alert()
        return send_mock, get_alerts_mock

    def test_sends_joined_lines_with_pre_close_alert_title_and_color(self):
        send_mock, get_alerts_mock = self._run(alerts_return=["a", "b"])

        get_alerts_mock.assert_called_once()
        send_mock.assert_called_once_with(
            PRE_CLOSE_ALERT.title, "a\nb", color=PRE_CLOSE_ALERT.color
        )

    def test_evaluation_failure_is_reraised_and_nothing_is_sent(self):
        from src.orchestration.jobs import daily

        error = RuntimeError("評価失敗")
        send_mock = MagicMock()
        with patch(
            "src.trading.pre_close_alert_service.get_pre_close_alerts",
            side_effect=error,
        ), patch(
            "src.infrastructure.yfinance_market_data_adapter.YFinanceMarketDataAdapter"
        ), patch(
            "src.infrastructure.persistence.trade_diff_repository.PostgresTradeDiffSink"
        ), patch(
            "src.infrastructure.persistence.prediction_result_repository."
            "PostgresPredictionResultRepository"
        ), patch(
            "src.reporting.discord.discord_utils.send_webhook_notification", send_mock
        ), patch.dict(
            "os.environ", {"AUTO_TRADE_MODE": "paper"}
        ):
            with self.assertRaises(RuntimeError) as ctx:
                daily.run_pre_close_alert()

        self.assertIs(ctx.exception, error)
        send_mock.assert_not_called()

    def test_send_failure_is_swallowed(self):
        # 例外が外へ出れば、このテストはエラーで落ちる
        send_mock, _ = self._run(alerts_return=["a"], send_side_effect=RuntimeError("送信失敗"))

        send_mock.assert_called_once()


if __name__ == "__main__":
    unittest.main()
