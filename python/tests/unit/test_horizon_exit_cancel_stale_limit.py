"""ホライズン決済は、前の朝の指値の SELL だけが約定待ちの買い持ちを、紙の口座で取り消してから
成行で売る。成行が混じる・取り消しが落ちる・紙でないときは今までどおり飛ばす (Issue #2980)。
"""

from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pytest

from src.trading.brokers.base import OrderSide, OrderType
from src.utils.db._connection import _db_connection

_BROKER_PATCH = "src.trading.brokers.paper.paper_broker.PaperBroker"
_RECORD_PATCH = "src.orchestration.jobs.horizon_exit.write_horizon_exit_record"
_SENT = {"order_id": "ORD-NEW", "status": "pending"}


@pytest.fixture(autouse=True)
def _clean_orders():
    with _db_connection() as con:
        con.execute("DELETE FROM paper_orders")
    yield
    with _db_connection() as con:
        con.execute("DELETE FROM paper_orders")


def _insert(order_id: str, symbol: str, side: OrderSide, order_type: OrderType, status: str):
    overdue = (date.today() - timedelta(days=1)).isoformat()
    exit_date = overdue if side in (OrderSide.BUY, OrderSide.SHORT) else None
    with _db_connection() as con:
        con.execute(
            "INSERT INTO paper_orders "
            "(order_id, symbol, side, qty, order_type, status, target_exit_date) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s)",
            [order_id, symbol, int(side), 100, int(order_type), status, exit_date],
        )


def _broker(name: str = "paper") -> MagicMock:
    broker = MagicMock()
    broker.broker_name = name
    broker.get_positions.return_value = [{"symbol": "7203", "qty": 100}]
    broker.get_short_positions.return_value = [{"symbol": "6758", "qty": 100}]
    broker.send_order.return_value = _SENT
    return broker


def _skipped(mock_record: MagicMock) -> list[str]:
    return mock_record.call_args.args[5]


@patch(_RECORD_PATCH)
@patch(_BROKER_PATCH)
def test_limit_only_pending_sell_is_cancelled_then_market_sell(mock_broker_cls, mock_record):
    from src.orchestration.jobs.horizon_exit import exit_expired_positions

    _insert("BUY-1", "7203", OrderSide.BUY, OrderType.MARKET, "filled")
    _insert("LIM-1", "7203", OrderSide.SELL, OrderType.LIMIT, "pending")
    broker = _broker()
    mock_broker_cls.return_value = broker

    assert exit_expired_positions() == []
    broker.cancel_order.assert_called_once_with("LIM-1")
    broker.send_order.assert_called_once_with("7203", OrderSide.SELL, 100)
    assert mock_record.call_args.args[2] == ["7203"]
    assert _skipped(mock_record) == []


@patch(_RECORD_PATCH)
@patch(_BROKER_PATCH)
def test_market_pending_sell_still_skipped(mock_broker_cls, mock_record):
    from src.orchestration.jobs.horizon_exit import exit_expired_positions

    _insert("BUY-2", "7203", OrderSide.BUY, OrderType.MARKET, "filled")
    _insert("LIM-2", "7203", OrderSide.SELL, OrderType.LIMIT, "pending")
    _insert("MKT-2", "7203", OrderSide.SELL, OrderType.MARKET, "pending")
    broker = _broker()
    mock_broker_cls.return_value = broker

    assert exit_expired_positions() == []
    broker.cancel_order.assert_not_called()
    broker.send_order.assert_not_called()
    assert _skipped(mock_record) == ["7203"]


@patch(_RECORD_PATCH)
@patch(_BROKER_PATCH)
def test_cancel_failure_still_skipped(mock_broker_cls, mock_record):
    from src.orchestration.jobs.horizon_exit import exit_expired_positions

    _insert("BUY-3", "7203", OrderSide.BUY, OrderType.MARKET, "filled")
    _insert("LIM-3", "7203", OrderSide.SELL, OrderType.LIMIT, "pending")
    broker = _broker()
    broker.cancel_order.side_effect = RuntimeError("cancel failed")
    mock_broker_cls.return_value = broker

    assert exit_expired_positions() == []
    broker.send_order.assert_not_called()
    assert _skipped(mock_record) == ["7203"]


@patch(_RECORD_PATCH)
@patch(_BROKER_PATCH)
def test_non_paper_broker_does_not_cancel(mock_broker_cls, mock_record):
    from src.orchestration.jobs.horizon_exit import exit_expired_positions

    _insert("BUY-4", "7203", OrderSide.BUY, OrderType.MARKET, "filled")
    _insert("LIM-4", "7203", OrderSide.SELL, OrderType.LIMIT, "pending")
    broker = _broker(name="other")
    mock_broker_cls.return_value = broker

    assert exit_expired_positions() == []
    broker.cancel_order.assert_not_called()
    broker.send_order.assert_not_called()
    assert _skipped(mock_record) == ["7203"]


@patch(_RECORD_PATCH)
@patch(_BROKER_PATCH)
def test_short_cover_pending_still_skipped_without_cancel(mock_broker_cls, mock_record):
    from src.orchestration.jobs.horizon_exit import exit_expired_positions

    _insert("SHORT-5", "6758", OrderSide.SHORT, OrderType.MARKET, "filled")
    _insert("COVER-5", "6758", OrderSide.SHORT_COVER, OrderType.LIMIT, "pending")
    broker = _broker()
    mock_broker_cls.return_value = broker

    assert exit_expired_positions() == []
    broker.cancel_order.assert_not_called()
    broker.send_order.assert_not_called()
    assert _skipped(mock_record) == ["6758"]
