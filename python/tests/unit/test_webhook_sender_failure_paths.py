"""ユニットテスト: webhook_sender の送信の失敗の枝（#2717）

抑止サマリーの送信失敗・ファイル送信の HTTP エラー・応答の無い例外の3つを固める。
ログの確かめは logger.error の引数だけを見て、exc_info の中身は見ない。
"""

from unittest.mock import MagicMock, patch

import requests

from src.reporting.discord import webhook_sender

_FAKE_URL = "https://example.invalid/hook"


def _bad_request() -> requests.Response:
    response = requests.Response()
    response.status_code = 400
    response.reason = "Bad Request"
    response.url = _FAKE_URL
    response._content = b'{"message": "Invalid Form Body", "code": 50035}'
    return response


def _logged_args(mock_error: MagicMock) -> str:
    return " ".join(str(a) for c in mock_error.call_args_list for a in c.args)


class TestSuppressionSummaryFailure:
    @patch("src.reporting.discord.webhook_sender._post_webhook")
    @patch(
        "src.reporting.discord.webhook_sender._rate_limiter.check_and_record",
        return_value=(True, "抑止した通知: 3件"),
    )
    def test_summary_failure_still_sends_body(self, _mock_check, mock_post):
        """抑止サマリーの送信が落ちても、ログに書いて本文を送り True を返す"""
        mock_post.side_effect = [
            requests.exceptions.ConnectionError("down"),
            MagicMock(),
        ]
        with patch.object(webhook_sender.logger, "error") as mock_error:
            assert webhook_sender.send_webhook_notification("title", "message") is True
        assert mock_post.call_count == 2
        assert "抑止サマリー送信失敗" in _logged_args(mock_error)
        assert "embeds" in mock_post.call_args_list[1].kwargs["json_payload"]


class TestFileHttpError:
    @patch("src.reporting.discord.webhook_sender._rate_limiter.apply_rate_limit")
    @patch("src.reporting.discord.webhook_sender._get_webhook_url", return_value=_FAKE_URL)
    @patch("src.reporting.discord.webhook_sender.requests.post")
    def test_file_http_error_returns_false_without_url(
        self, mock_post, _mock_url, _mock_rate, tmp_path
    ):
        """ファイル送信が 400 を返すと False を返し、状態コードを書き URL は書かない"""
        file_path = tmp_path / "report.png"
        file_path.write_bytes(b"dummy")
        mock_post.return_value = _bad_request()
        with patch.object(webhook_sender.logger, "error") as mock_error:
            assert webhook_sender.send_webhook_file(str(file_path), title="t") is False
        logged = _logged_args(mock_error)
        assert "400" in logged
        assert _FAKE_URL not in logged


class TestTextNoResponseError:
    @patch("src.reporting.discord.webhook_sender._rate_limiter.apply_rate_limit")
    @patch("src.reporting.discord.webhook_sender._get_webhook_url", return_value=_FAKE_URL)
    @patch("src.reporting.discord.webhook_sender.requests.post")
    def test_connection_error_logs_type_name(self, mock_post, _mock_url, _mock_rate):
        """応答の無い例外は、型の名前をログに書いて False を返す"""
        mock_post.side_effect = requests.exceptions.ConnectionError("down")
        with patch.object(webhook_sender.logger, "error") as mock_error:
            assert webhook_sender.send_webhook_text("hello") is False
        logged = _logged_args(mock_error)
        assert "ConnectionError" in logged
        assert _FAKE_URL not in logged
