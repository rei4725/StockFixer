"""ユニットテスト: webhook の送信の失敗のログに webhook の URL を残さない（#2715）"""

import logging
from unittest.mock import patch

import pytest
import requests

from src.reporting.discord import webhook_sender

_FAKE_URL = "https://example.invalid/api/webhooks/000/dummy-token"
_LOGGER_NAME = webhook_sender.__name__


def _bad_request() -> requests.Response:
    response = requests.Response()
    response.status_code = 400
    response.reason = "Bad Request"
    response.url = _FAKE_URL
    response._content = b'{"message": "Invalid Form Body", "code": 50035}'
    return response


def _ok() -> requests.Response:
    response = requests.Response()
    response.status_code = 204
    response.url = _FAKE_URL
    response._content = b""
    return response


def _assert_no_url(records: list[logging.LogRecord]) -> None:
    errors = [r for r in records if r.levelno >= logging.ERROR]
    assert errors, "失敗のログが出ていない"
    formatter = logging.Formatter()
    for record in errors:
        assert _FAKE_URL not in record.getMessage()
        assert record.exc_info is None or not any(record.exc_info)
        assert _FAKE_URL not in (record.exc_text or "")
        assert _FAKE_URL not in formatter.format(record)


@pytest.fixture(autouse=True)
def _fake_url_and_no_rate_limit():
    with (
        patch(
            "src.reporting.discord.webhook_sender._get_webhook_url",
            return_value=_FAKE_URL,
        ),
        patch("src.reporting.discord.webhook_sender._rate_limiter.apply_rate_limit"),
        patch(
            "src.reporting.discord.webhook_sender._rate_limiter.check_and_record",
            return_value=(True, None),
        ),
    ):
        yield


@patch("src.reporting.discord.webhook_sender.requests.post")
def test_text_failure_log_has_no_url(mock_post, caplog):
    mock_post.return_value = _bad_request()
    with caplog.at_level(logging.ERROR, logger=_LOGGER_NAME):
        assert webhook_sender.send_webhook_text("hello") is False
    _assert_no_url(caplog.records)
    assert "Invalid Form Body" in caplog.text


@patch("src.reporting.discord.webhook_sender.requests.post")
def test_embed_failure_log_has_no_url(mock_post, caplog):
    mock_post.return_value = _bad_request()
    with caplog.at_level(logging.ERROR, logger=_LOGGER_NAME):
        assert webhook_sender.send_webhook_notification("title", "message") is False
    _assert_no_url(caplog.records)
    assert "Invalid Form Body" in caplog.text


@patch("src.reporting.discord.webhook_sender.requests.post")
def test_suppression_summary_failure_log_has_no_url(mock_post, caplog):
    """抑止サマリーの送信だけが失敗し、本体の通知は届く"""
    mock_post.side_effect = [_bad_request(), _ok()]
    with (
        patch(
            "src.reporting.discord.webhook_sender._rate_limiter.check_and_record",
            return_value=(True, "抑止した通知: 3件"),
        ),
        caplog.at_level(logging.ERROR, logger=_LOGGER_NAME),
    ):
        assert webhook_sender.send_webhook_notification("title", "message") is True
    _assert_no_url(caplog.records)
    assert "抑止サマリー送信失敗" in caplog.text


@patch("src.reporting.discord.webhook_sender.requests.post")
def test_file_failure_log_has_no_url(mock_post, caplog, tmp_path):
    path = tmp_path / "chart.png"
    path.write_bytes(b"\x89PNG")
    mock_post.return_value = _bad_request()
    with caplog.at_level(logging.ERROR, logger=_LOGGER_NAME):
        assert webhook_sender.send_webhook_file(str(path), "title") is False
    _assert_no_url(caplog.records)
