"""run_daily_paper_trade_report の失敗の枝の今の動きを留めるテスト (#2671)。

読み出し（get_positions・get_pnl_summary）や送り（send_paper_trade_position_report）が
例外を出しても、関数は例外を外へ出さず、logger.error に1行残して戻る。
"""

import unittest
from unittest.mock import MagicMock, patch

from src.orchestration.jobs import daily

_FAIL_MSG = "ペーパートレードレポート送信失敗: %s"


class TestRunDailyPaperTradeReportFailure(unittest.TestCase):
    def _run(self, broker: MagicMock, send: MagicMock) -> MagicMock:
        with patch(
            "src.trading.brokers.paper.paper_broker.PaperBroker",
            return_value=broker,
        ), patch(
            "src.infrastructure.yfinance_market_data_adapter.YFinanceMarketDataAdapter"
        ), patch(
            "src.infrastructure.persistence.trade_diff_repository.PostgresTradeDiffSink"
        ), patch(
            "src.reporting.discord.discord_utils.send_paper_trade_position_report",
            send,
        ), patch.dict(
            "os.environ", {"AUTO_TRADE_MODE": "paper"}
        ), patch.object(
            daily, "logger"
        ) as mock_logger:
            result = daily.run_daily_paper_trade_report()
        self.assertIsNone(result)
        return mock_logger

    def _assert_one_failure_log(self, mock_logger: MagicMock, exc: Exception) -> None:
        mock_logger.error.assert_called_once()
        args, kwargs = mock_logger.error.call_args
        self.assertEqual(args[0], _FAIL_MSG)
        self.assertIs(args[1], exc)
        self.assertTrue(kwargs.get("exc_info"))

    def test_get_positions_error_is_logged_and_not_sent(self):
        exc = RuntimeError("db down")
        broker = MagicMock()
        broker.get_positions.side_effect = exc
        send = MagicMock()

        mock_logger = self._run(broker, send)

        self._assert_one_failure_log(mock_logger, exc)
        broker.get_pnl_summary.assert_not_called()
        send.assert_not_called()

    def test_get_pnl_summary_error_is_logged_and_not_sent(self):
        exc = RuntimeError("pnl failed")
        broker = MagicMock()
        broker.get_positions.return_value = []
        broker.get_pnl_summary.side_effect = exc
        send = MagicMock()

        mock_logger = self._run(broker, send)

        self._assert_one_failure_log(mock_logger, exc)
        send.assert_not_called()

    def test_send_error_is_logged_and_swallowed(self):
        exc = RuntimeError("discord down")
        broker = MagicMock()
        broker.get_positions.return_value = []
        broker.get_pnl_summary.return_value = {"total_pnl": 0.0}
        send = MagicMock(side_effect=exc)

        mock_logger = self._run(broker, send)

        self._assert_one_failure_log(mock_logger, exc)
        send.assert_called_once_with([], {"total_pnl": 0.0})
        info_msgs = [c.args[0] for c in mock_logger.info.call_args_list]
        self.assertNotIn("=== ペーパートレード損益レポート送信完了 ===", info_msgs)


if __name__ == "__main__":
    unittest.main()
