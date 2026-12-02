"""send_walk_forward_report_completion の本文の送信の成否が戻り値に出ることを固定する（#2431）。

markdown_path があると、サマリーの embed の後に比較レポートの本文を
send_text_file_chunked で送る。本文の送信が False か例外なら戻り値を False にする。
"""

from unittest.mock import patch

import pytest

from src.reporting.discord.notifications_report import send_walk_forward_report_completion

_MODULE = "src.reporting.discord.notifications_report"
_MARKDOWN_PATH = "results/walk_forward/comparison_20261130.md"


def _result(markdown_path=_MARKDOWN_PATH) -> dict:
    return {
        "success": 3,
        "failed": 0,
        "total": 3,
        "markdown_path": markdown_path,
        "previous_path": None,
    }


class TestWalkForwardReportBodySend:
    def test_body_sent_returns_true(self):
        with (
            patch(f"{_MODULE}.send_status_fields", return_value=True),
            patch(f"{_MODULE}.send_text_file_chunked", return_value=True) as body,
        ):
            assert send_walk_forward_report_completion(_result()) is True
        body.assert_called_once_with(_MARKDOWN_PATH, preserve_lines=False)

    def test_body_send_false_returns_false(self):
        with (
            patch(f"{_MODULE}.send_status_fields", return_value=True),
            patch(f"{_MODULE}.send_text_file_chunked", return_value=False) as body,
        ):
            assert send_walk_forward_report_completion(_result()) is False
        body.assert_called_once()

    def test_body_send_exception_returns_false_without_raising(self, caplog):
        with (
            patch(f"{_MODULE}.send_status_fields", return_value=True),
            patch(f"{_MODULE}.send_text_file_chunked", side_effect=OSError("boom")),
            caplog.at_level("ERROR", logger=_MODULE),
        ):
            assert send_walk_forward_report_completion(_result()) is False
        assert "Walk-Forwardレポートテキスト送信失敗" in caplog.text

    def test_embed_failure_stays_false_even_if_body_sent(self):
        with (
            patch(f"{_MODULE}.send_status_fields", return_value=False),
            patch(f"{_MODULE}.send_text_file_chunked", return_value=True) as body,
        ):
            assert send_walk_forward_report_completion(_result()) is False
        body.assert_called_once()

    @pytest.mark.parametrize("markdown_path", [None, ""])
    def test_no_markdown_path_skips_body_send(self, markdown_path):
        with (
            patch(f"{_MODULE}.send_status_fields", return_value=True),
            patch(f"{_MODULE}.send_text_file_chunked") as body,
        ):
            assert send_walk_forward_report_completion(_result(markdown_path)) is True
        body.assert_not_called()
