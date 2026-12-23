"""日次損失の上限を総資産で測る（#2023）。

上限は現金ではなく総資産（現金 + 保有の時価 + 空売りの含み損益）× MAX_DAILY_LOSS_RATE で決める。
株に振り向けた割合で上限が揺れないことと、総資産を読めないときに今の現金で切ることを固定する。
"""

import math
from unittest.mock import MagicMock, patch

import pytest

from src.trading.brokers.base import BrokerBase
from src.trading.risk_manager import RiskManager

_ENV = {"MAX_DAILY_LOSS_RATE": "0.02", "DISABLE_DAILY_LOSS_GUARD": ""}


def _broker(cash: float, market_value: float) -> MagicMock:
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "paper"
    broker.get_balance.return_value = cash
    positions = []
    if market_value > 0:
        positions = [{"symbol": "7203", "qty": 1000, "current_price": market_value / 1000}]
    broker.get_positions.return_value = positions
    broker.get_short_positions.return_value = []
    return broker


def _gate(broker: MagicMock, daily_loss: float = 0.0, risk: RiskManager | None = None):
    risk = risk or RiskManager(broker)
    risk._get_daily_realized_loss = MagicMock(return_value=daily_loss)
    risk._get_consecutive_losses = MagicMock(return_value=0)
    with patch.dict("os.environ", _ENV, clear=False):
        return risk.evaluate_trading_gate()


def test_limit_is_two_percent_of_total_equity():
    status = _gate(_broker(cash=1_000_000.0, market_value=9_000_000.0))
    assert status.daily_loss_limit == pytest.approx(200_000.0)


@pytest.mark.parametrize(
    "cash,market_value",
    [(10_000_000.0, 0.0), (5_000_000.0, 5_000_000.0), (100_000.0, 9_900_000.0)],
)
def test_limit_does_not_move_with_cash_share(cash, market_value):
    status = _gate(_broker(cash=cash, market_value=market_value))
    assert status.daily_loss_limit == pytest.approx(200_000.0)


def test_small_loss_on_full_day_does_not_stop():
    """現金がほぼ0の満杯の日でも、総資産の2%に届かない損では止めない。"""
    status = _gate(_broker(cash=10_000.0, market_value=9_990_000.0), daily_loss=10_800.0)
    assert status.is_allowed
    assert status.daily_loss_limit == pytest.approx(200_000.0)


def test_loss_at_total_equity_limit_stops():
    status = _gate(_broker(cash=1_000_000.0, market_value=9_000_000.0), daily_loss=200_000.0)
    assert not status.is_allowed
    assert status.reason_code == "daily_loss_limit"


def test_short_unrealized_loss_lowers_limit():
    broker = _broker(cash=10_000_000.0, market_value=0.0)
    broker.get_short_positions.return_value = [
        {"symbol": "6758", "qty": 100, "unrealized_pnl": -1_000_000.0}
    ]
    status = _gate(broker)
    assert status.daily_loss_limit == pytest.approx(180_000.0)


def test_unreadable_total_equity_falls_back_to_cash():
    """総資産を読めない（例外）ときは、上限を大きくせず今の現金で切る。"""
    broker = _broker(cash=1_000_000.0, market_value=9_000_000.0)
    risk = RiskManager(broker)
    risk.get_total_equity = MagicMock(side_effect=RuntimeError("読めない"))
    with patch("src.trading.risk_manager.logger") as mock_logger:
        status = _gate(broker, daily_loss=20_000.0, risk=risk)
    assert status.daily_loss_limit == pytest.approx(20_000.0)
    assert not status.is_allowed
    assert status.reason_code == "daily_loss_limit"
    assert mock_logger.warning.called


@pytest.mark.parametrize("bad", [None, math.nan, math.inf])
def test_missing_or_non_finite_total_equity_falls_back_to_cash(bad):
    broker = _broker(cash=1_000_000.0, market_value=9_000_000.0)
    risk = RiskManager(broker)
    risk.get_total_equity = MagicMock(return_value=bad)
    status = _gate(broker, risk=risk)
    assert status.daily_loss_limit == pytest.approx(20_000.0)


def test_disable_guard_skips_total_equity():
    broker = _broker(cash=1_000_000.0, market_value=9_000_000.0)
    risk = RiskManager(broker)
    risk.get_total_equity = MagicMock(return_value=10_000_000.0)
    risk._get_daily_realized_loss = MagicMock(return_value=1e9)
    risk._get_consecutive_losses = MagicMock(return_value=0)
    with patch.dict("os.environ", {"DISABLE_DAILY_LOSS_GUARD": "1"}, clear=False):
        status = risk.evaluate_trading_gate()
    assert status.is_allowed
    assert status.daily_loss_limit is None
    risk.get_total_equity.assert_not_called()
