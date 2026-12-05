"""ユニットテスト: discord_bot の on_message の振り分けと handle_status_command"""

import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.reporting.discord import discord_bot
from src.reporting.discord.discord_bot import handle_status_command, on_message
from src.utils.scheduler_types import SchedulerJobStatus

_MODULE = "src.reporting.discord.discord_bot"

_HANDLERS = (
    "handle_forecast_command",
    "handle_watchnext_command",
    "handle_signal_command",
    "handle_status_command",
    "handle_monthlyreport_command",
    "handle_drift_threshold_command",
)


def _make_message(content: str, *, is_bot: bool = False):
    message = MagicMock()
    message.content = content
    message.author = MagicMock()
    message.author.bot = is_bot
    message.channel = MagicMock()
    message.channel.send = AsyncMock()
    return message


class TestOnMessageRouting(unittest.TestCase):
    def setUp(self):
        self.mocks = {}
        for name in _HANDLERS:
            patcher = patch(f"{_MODULE}.{name}", new_callable=AsyncMock)
            self.mocks[name] = patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(discord_bot.bot, "process_commands", new_callable=AsyncMock)
        self.process_commands = patcher.start()
        self.addCleanup(patcher.stop)

    def _assert_only_called(self, expected: str) -> None:
        for name, mock in self.mocks.items():
            if name == expected:
                mock.assert_awaited_once()
            else:
                mock.assert_not_awaited()

    def test_forecast_routes_to_handler(self):
        message = _make_message("/forecast")
        asyncio.run(on_message(message))
        self._assert_only_called("handle_forecast_command")
        self.mocks["handle_forecast_command"].assert_awaited_once_with(message)
        self.process_commands.assert_awaited_once_with(message)

    def test_watchnext_routes_to_handler(self):
        message = _make_message("/WatchNext")
        asyncio.run(on_message(message))
        self._assert_only_called("handle_watchnext_command")
        self.mocks["handle_watchnext_command"].assert_awaited_once_with(message)

    def test_signal_routes_to_handler_with_parts(self):
        message = _make_message("/signal AAPL us --explain")
        asyncio.run(on_message(message))
        self._assert_only_called("handle_signal_command")
        self.mocks["handle_signal_command"].assert_awaited_once_with(
            message, ["/signal", "AAPL", "us", "--explain"]
        )

    def test_status_routes_to_handler(self):
        message = _make_message("/status")
        asyncio.run(on_message(message))
        self._assert_only_called("handle_status_command")
        self.mocks["handle_status_command"].assert_awaited_once_with(message)

    def test_monthlyreport_routes_to_handler(self):
        message = _make_message("/monthlyreport 2026-03")
        asyncio.run(on_message(message))
        self._assert_only_called("handle_monthlyreport_command")
        self.mocks["handle_monthlyreport_command"].assert_awaited_once_with(message)

    def test_drift_threshold_routes_to_handler_with_parts(self):
        message = _make_message("/drift_threshold show")
        asyncio.run(on_message(message))
        self._assert_only_called("handle_drift_threshold_command")
        self.mocks["handle_drift_threshold_command"].assert_awaited_once_with(
            message, ["/drift_threshold", "show"]
        )

    def test_bot_author_is_ignored(self):
        message = _make_message("/forecast", is_bot=True)
        asyncio.run(on_message(message))
        self._assert_only_called("")
        message.channel.send.assert_not_called()
        self.process_commands.assert_not_awaited()

    def test_unknown_command_echoes_received(self):
        message = _make_message("hello")
        asyncio.run(on_message(message))
        self._assert_only_called("")
        message.channel.send.assert_awaited_once()
        self.assertIn("受信: hello", str(message.channel.send.call_args))
        self.process_commands.assert_awaited_once_with(message)

    def test_handler_exception_sends_error_reply(self):
        self.mocks["handle_status_command"].side_effect = RuntimeError("boom")
        message = _make_message("/status")
        with patch(f"{_MODULE}.logger") as mock_logger:
            asyncio.run(on_message(message))
        message.channel.send.assert_awaited_once()
        self.assertIn("エラーが発生しました", str(message.channel.send.call_args))
        mock_logger.error.assert_called_once()
        self.process_commands.assert_not_awaited()


class TestHandleStatusCommand(unittest.TestCase):
    @pytest.fixture(autouse=True)
    def _inject_tmp_path(self, tmp_path):
        self.tmp_path = tmp_path

    def setUp(self):
        patcher = patch("src.utils.data_path_utils.get_results_dir", return_value="")
        self.get_results_dir = patcher.start()
        self.addCleanup(patcher.stop)

    def _point_results_dir(self) -> None:
        self.get_results_dir.return_value = str(self.tmp_path)

    def _write_state_file(self) -> None:
        (self.tmp_path / "scheduler_queue_state.json").write_text("{}", encoding="utf-8")

    def test_missing_state_file_reports_not_found(self):
        self._point_results_dir()
        message = _make_message("/status")
        asyncio.run(handle_status_command(message))
        message.channel.send.assert_awaited_once()
        self.assertIn(
            "スケジューラ状態ファイルが見つかりません", str(message.channel.send.call_args)
        )

    @patch(f"{_MODULE}.get_scheduler_job_statuses", side_effect=ValueError("broken"))
    def test_unreadable_state_file_reports_failure(self, _mock):
        self._point_results_dir()
        self._write_state_file()
        message = _make_message("/status")
        asyncio.run(handle_status_command(message))
        message.channel.send.assert_awaited_once()
        sent = str(message.channel.send.call_args)
        self.assertIn("状態ファイルの読み込みに失敗しました", sent)
        self.assertIn("broken", sent)

    @patch(f"{_MODULE}.get_scheduler_job_statuses")
    def test_readable_state_file_sends_status_lines(self, mock_get):
        self._point_results_dir()
        self._write_state_file()
        mock_get.return_value = [
            SchedulerJobStatus(
                job_id="daily_pipeline",
                label="日次 (daily_pipeline)",
                last_run_at="2026-04-06T00:30:00+00:00",
                status="success",
            )
        ]
        message = _make_message("/status")
        asyncio.run(handle_status_command(message))
        mock_get.assert_called_once_with(str(self.tmp_path / "scheduler_queue_state.json"))
        message.channel.send.assert_awaited_once()
        sent = message.channel.send.call_args.args[0]
        self.assertTrue(sent.startswith("```text\n"))
        self.assertIn("=== スケジューラ状態 ===", sent)
        self.assertIn("日次 (daily_pipeline)", sent)
        self.assertIn("2026-04-06 09:30:00 JST", sent)
        self.assertIn("[状態: success]", sent)


if __name__ == "__main__":
    unittest.main()
