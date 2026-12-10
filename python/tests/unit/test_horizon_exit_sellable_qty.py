"""ホライズン決済の買い持ちの売りは hold_qty を引いた株数で出す (Issue #2949)。"""

from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pytest

from src.trading.brokers.base import OrderSide
from src.utils.db._connection import _db_connection

_BROKER_PATCH = "src.trading.brokers.paper.paper_broker.PaperBroker"
_RECORD_PATCH = "src.orchestration.jobs.horizon_exit.write_horizon_exit_record"
_PENDING = {"order_id": "ORD-OK", "status": "pending"}


@pytest.fixture(autouse=True)
def _clean_orders():
    with _db_connection() as con:
        con.execute("DELETE FROM paper_orders")
    yield
    with _db_connection() as con:
        con.execute("DELETE FROM paper_orders")


def _insert_overdue_buy(order_id: str, symbol: str) -> None:
    overdue = (date.today() - timedelta(days=1)).isoformat()
    with _db_connection() as con:
        con.execute(
            "INSERT INTO paper_orders "
            "(order_id, symbol, side, qty, order_type, status, target_exit_date) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s)",
            [order_id, symbol, int(OrderSide.BUY), 300, 10, "filled", overdue],
        )


def _broker(positions: list[dict]) -> MagicMock:
    broker = MagicMock()
    broker.get_positions.return_value = positions
    broker.get_short_positions.return_value = []
    broker.send_order.return_value = _PENDING
    return broker


@patch(_RECORD_PATCH)
@patch(_BROKER_PATCH)
def test_long_exit_subtracts_hold_qty(mock_broker_cls, mock_record):
    from src.orchestration.jobs.horizon_exit import exit_expired_positions

    _insert_overdue_buy("ORD-2949-1", "7203")
    broker = _broker([{"symbol": "7203", "qty": 300, "hold_qty": 100}])
    mock_broker_cls.return_value = broker

    assert exit_expired_positions() == []
    broker.send_order.assert_called_once_with("7203", OrderSide.SELL, 200)
    exited = mock_record.call_args.args[2]
    zero_qty = mock_record.call_args.args[4]
    assert exited == ["7203"]
    assert zero_qty == []


@patch(_RECORD_PATCH)
@patch(_BROKER_PATCH)
def test_long_exit_fully_held_goes_to_zero_qty(mock_broker_cls, mock_record):
    from src.orchestration.jobs.horizon_exit import exit_expired_positions

    _insert_overdue_buy("ORD-2949-2", "7203")
    broker = _broker([{"symbol": "7203", "qty": 200, "hold_qty": 200}])
    mock_broker_cls.return_value = broker

    assert exit_expired_positions() == []
    broker.send_order.assert_not_called()
    exited = mock_record.call_args.args[2]
    zero_qty = mock_record.call_args.args[4]
    assert exited == []
    assert zero_qty == ["7203"]


@patch(_RECORD_PATCH)
@patch(_BROKER_PATCH)
def test_long_exit_without_hold_qty_sells_all(mock_broker_cls, mock_record):
    from src.orchestration.jobs.horizon_exit import exit_expired_positions

    _insert_overdue_buy("ORD-2949-3", "7203")
    broker = _broker([{"symbol": "7203", "qty": 300}])
    mock_broker_cls.return_value = broker

    assert exit_expired_positions() == []
    broker.send_order.assert_called_once_with("7203", OrderSide.SELL, 300)
