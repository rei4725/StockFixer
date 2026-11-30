"""settle_notify の notify_settle_result と raise_if_settle_errors の枝のテスト（#2323）"""

from unittest.mock import patch

import pytest

from src.orchestration.job_errors import NonRetryableJobError
from src.orchestration.jobs.settle_notify import notify_settle_result, raise_if_settle_errors

_COMPLETION = "src.reporting.discord.discord_utils.send_daily_settle_completion"
_WEBHOOK = "src.reporting.discord.discord_utils.send_webhook_notification"


class TestNotifySettleResult:
    def test_retry_with_none_sends_nothing(self):
        with patch(_COMPLETION) as completion, patch(_WEBHOOK) as webhook:
            result = notify_settle_result(0, 0, False)
        assert result == 0
        completion.assert_not_called()
        webhook.assert_not_called()

    def test_retry_with_settled_sends_completion(self):
        with patch(_COMPLETION) as completion, patch(_WEBHOOK) as webhook:
            result = notify_settle_result(1, 0, False)
        assert result == 0
        completion.assert_called_once_with(settled_count=1, details=None)
        webhook.assert_not_called()

    def test_errors_send_completion_and_error(self):
        with patch(_COMPLETION) as completion, patch(_WEBHOOK) as webhook:
            result = notify_settle_result(0, 2, True)
        assert result == 2
        completion.assert_called_once_with(settled_count=0, details=None)
        webhook.assert_called_once()
        title, message = webhook.call_args.args
        assert "エラー" in title
        assert "2 件" in message
        assert webhook.call_args.kwargs == {"color": 0xFF0000}

    def test_notification_failures_are_swallowed(self):
        completion_error = RuntimeError("completion down")
        webhook_error = RuntimeError("webhook down")
        with patch(_COMPLETION, side_effect=completion_error) as completion:
            with patch(_WEBHOOK, side_effect=webhook_error) as webhook:
                result = notify_settle_result(1, 3, True)
        assert result == 3
        completion.assert_called_once()
        webhook.assert_called_once()


class TestRaiseIfSettleErrors:
    def test_zero_does_not_raise(self):
        raise_if_settle_errors(0)

    def test_positive_raises_non_retryable(self):
        with pytest.raises(NonRetryableJobError, match="1 件"):
            raise_if_settle_errors(1)
