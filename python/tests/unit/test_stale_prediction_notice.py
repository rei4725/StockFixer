"""今日の予想が無いため新規を止めた日の知らせ（stale_prediction_notice）の直のテスト（#2542）。"""

from unittest.mock import patch

import pytest

from src.domain.ports import AlertLevel
from src.orchestration.jobs.stale_prediction_notice import notify_stale_prediction

_ADAPTER = "src.infrastructure.discord_notification_adapter.DiscordNotificationAdapter"
_LOGGER = "src.orchestration.jobs.stale_prediction_notice.logger"


@pytest.mark.parametrize(
    "stats",
    [
        {},
        {"stale_prediction_reason": ""},
        {"stale_prediction_reason": None},
    ],
)
def test_no_reason_sends_nothing(stats):
    with patch(_ADAPTER) as adapter:
        notify_stale_prediction(stats)
    adapter.assert_not_called()
    adapter.return_value.send_alert.assert_not_called()


def test_send_failure_does_not_raise_and_logs_error():
    stats = {"stale_prediction_reason": "今日の予想が無い"}
    with patch(_ADAPTER) as adapter, patch(_LOGGER) as logger:
        adapter.return_value.send_alert.side_effect = RuntimeError("boom")
        notify_stale_prediction(stats)
    adapter.return_value.send_alert.assert_called_once()
    logger.error.assert_called_once()


@pytest.mark.parametrize(
    "stats,sell,skipped",
    [
        ({"stale_prediction_reason": "理由の文", "sell_orders": 2, "skipped": 5}, 2, 5),
        ({"stale_prediction_reason": "理由の文"}, 0, 0),
    ],
)
def test_reason_sends_title_body_and_warning(stats, sell, skipped):
    with patch(_ADAPTER) as adapter:
        notify_stale_prediction(stats)
    send = adapter.return_value.send_alert
    send.assert_called_once()
    title, body = send.call_args.args
    assert title == "自動発注: 今日の予想が無いため新規を止めた"
    assert "理由の文" in body
    assert f"売り={sell} 件" in body
    assert f"スキップ={skipped} 件" in body
    assert send.call_args.kwargs == {"level": AlertLevel.WARNING}
