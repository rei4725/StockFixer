"""DiscordNotificationAdapter 本体のテスト (#2321)

本当の送りは出さない。requests.post と send_webhook_notification は必ず patch する。
"""

from unittest.mock import MagicMock, patch

import pytest
import requests

from src.domain.ports import AlertLevel, NotificationPort
from src.infrastructure.discord_notification_adapter import DiscordNotificationAdapter

_POST = "src.infrastructure.discord_notification_adapter.requests.post"
_SEND_WEBHOOK = "src.reporting.discord.discord_utils.send_webhook_notification"


@pytest.fixture(autouse=True)
def _no_env_webhook(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)


def test_satisfies_notification_port() -> None:
    adapter = DiscordNotificationAdapter(default_webhook_url="https://example.invalid/a")
    assert isinstance(adapter, NotificationPort)


def test_send_message_without_url_returns_false_and_does_not_post() -> None:
    adapter = DiscordNotificationAdapter()
    with patch(_POST) as mock_post:
        assert adapter.send_message("hello") is False
    mock_post.assert_not_called()


def test_send_message_uses_env_url_when_no_argument(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://example.invalid/env")
    adapter = DiscordNotificationAdapter()
    with patch(_POST) as mock_post:
        assert adapter.send_message("hi") is True
    mock_post.assert_called_once_with(
        "https://example.invalid/env", json={"content": "hi"}, timeout=10
    )


def test_constructor_url_takes_precedence_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://example.invalid/env")
    adapter = DiscordNotificationAdapter(default_webhook_url="https://example.invalid/arg")
    with patch(_POST) as mock_post:
        assert adapter.send_message("msg") is True
    mock_post.assert_called_once_with(
        "https://example.invalid/arg", json={"content": "msg"}, timeout=10
    )
    mock_post.return_value.raise_for_status.assert_called_once_with()


def test_send_message_url_argument_takes_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://example.invalid/env")
    adapter = DiscordNotificationAdapter(default_webhook_url="https://example.invalid/default")
    with patch(_POST) as mock_post:
        assert adapter.send_message("msg", webhook_url="https://example.invalid/call") is True
    mock_post.assert_called_once_with(
        "https://example.invalid/call", json={"content": "msg"}, timeout=10
    )


def test_send_message_raise_for_status_error_returns_false() -> None:
    adapter = DiscordNotificationAdapter(default_webhook_url="https://example.invalid/a")
    response = MagicMock()
    response.raise_for_status.side_effect = requests.HTTPError("500")
    with patch(_POST, return_value=response) as mock_post:
        assert adapter.send_message("x") is False
    mock_post.assert_called_once()


def test_send_message_post_exception_returns_false() -> None:
    adapter = DiscordNotificationAdapter(default_webhook_url="https://example.invalid/a")
    with patch(_POST, side_effect=requests.ConnectionError("down")):
        assert adapter.send_message("x") is False


@pytest.mark.parametrize(
    ("level", "color"),
    [
        (AlertLevel.INFO, 0x00FF00),
        (AlertLevel.WARNING, 0xFFAA00),
        (AlertLevel.ERROR, 0xFF0000),
    ],
)
def test_send_alert_maps_level_to_color(level: AlertLevel, color: int) -> None:
    adapter = DiscordNotificationAdapter()
    with patch(_SEND_WEBHOOK, return_value=True) as mock_send:
        assert adapter.send_alert("title", "body", level=level) is True
    mock_send.assert_called_once_with("title", "body", color=color)


def test_send_alert_default_level_is_info_color() -> None:
    adapter = DiscordNotificationAdapter()
    with patch(_SEND_WEBHOOK, return_value=False) as mock_send:
        assert adapter.send_alert("t", "m") is False
    mock_send.assert_called_once_with("t", "m", color=0x00FF00)
