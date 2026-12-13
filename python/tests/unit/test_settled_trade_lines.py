"""trade_lines.safe_settled_trade_lines と、notify_settle_result が約定の行を明細にして渡す枝のテスト（#3214）"""

import logging
from unittest.mock import patch

import pytest

from src.orchestration.jobs.settle_notify import notify_settle_result
from src.orchestration.jobs.trade_lines import safe_settled_trade_lines
from src.reporting.discord.trade_details import TradeLine

_COMPLETION = "src.reporting.discord.discord_utils.send_daily_settle_completion"
_WEBHOOK = "src.reporting.discord.discord_utils.send_webhook_notification"
_LOGGER = "src.orchestration.jobs.trade_lines"

_GOOD_ROWS = [
    {"order_id": "a", "symbol": "7203", "side": 1, "fill_price": 2850.0, "qty": 100},
    {"order_id": "b", "symbol": "6758", "side": 2, "fill_price": 3000.5, "qty": 200},
]
_GOOD_LINES = [
    TradeLine(symbol="7203", side=1, qty=100, price=2850.0),
    TradeLine(symbol="6758", side=2, qty=200, price=3000.5),
]
_BROKEN_ROWS = [
    {"order_id": "a", "symbol": "7203", "side": 1, "fill_price": 2850.0, "qty": 100},
    {"order_id": "b", "symbol": "6758", "side": 2, "qty": 200},
]


class TestSafeSettledTradeLines:
    @pytest.mark.parametrize("settled", [None, []])
    def test_no_rows_is_none(self, settled, caplog):
        with caplog.at_level(logging.ERROR, logger=_LOGGER):
            assert safe_settled_trade_lines(settled) is None
        assert not [r for r in caplog.records if r.name == _LOGGER]

    def test_row_without_fill_price_is_none_and_logs_error(self, caplog):
        with caplog.at_level(logging.ERROR, logger=_LOGGER):
            assert safe_settled_trade_lines(_BROKEN_ROWS) is None
        errors = [r for r in caplog.records if r.name == _LOGGER and r.levelno == logging.ERROR]
        assert len(errors) == 1
        assert errors[0].exc_info is not None

    def test_good_rows_become_trade_lines(self):
        assert safe_settled_trade_lines(_GOOD_ROWS) == _GOOD_LINES


class TestNotifySettleResultDetails:
    def test_good_rows_are_passed_as_details(self):
        with patch(_COMPLETION) as completion, patch(_WEBHOOK) as webhook:
            result = notify_settle_result(2, 0, False, settled=_GOOD_ROWS)
        assert result == 0
        completion.assert_called_once_with(settled_count=2, details=_GOOD_LINES)
        webhook.assert_not_called()

    def test_broken_rows_send_count_only(self):
        with patch(_COMPLETION) as completion, patch(_WEBHOOK) as webhook:
            result = notify_settle_result(2, 0, False, settled=_BROKEN_ROWS)
        assert result == 0
        completion.assert_called_once_with(settled_count=2, details=None)
        webhook.assert_not_called()
