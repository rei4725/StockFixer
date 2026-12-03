"""ホライズン決済の最後のログに、決済と飛ばした件数の内訳を出す (Issue #2491)。"""

import logging
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pytest

from src.trading.brokers.base import OrderSide
from src.utils.db._connection import _db_connection

_BROKER_PATCH = "src.trading.brokers.paper.paper_broker.PaperBroker"
_LOGGER = "src.orchestration.jobs.horizon_exit"
_PENDING = {"order_id": "ORD-OK", "status": "pending"}


@pytest.fixture(autouse=True)
def _clean_orders():
    with _db_connection() as con:
        con.execute("DELETE FROM paper_orders")
    yield
    with _db_connection() as con:
        con.execute("DELETE FROM paper_orders")


def _insert(order_id: str, symbol: str, side: OrderSide, status: str, exit_date) -> None:
    with _db_connection() as con:
        con.execute(
            "INSERT INTO paper_orders "
            "(order_id, symbol, side, qty, order_type, status, target_exit_date) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s)",
            [order_id, symbol, int(side), 100, 10, status, exit_date],
        )


def _setup_orders() -> None:
    overdue = (date.today() - timedelta(days=1)).isoformat()
    # 保有あり（決済する）
    _insert("ORD-2491-1", "7203", OrderSide.BUY, "filled", overdue)
    # 保有なし（先に閉じた）
    _insert("ORD-2491-2", "6758", OrderSide.BUY, "filled", overdue)
    # 株数0
    _insert("ORD-2491-3", "9432", OrderSide.BUY, "filled", overdue)
    # 約定待ちの SELL がある
    _insert("ORD-2491-4", "8306", OrderSide.BUY, "filled", overdue)
    _insert("ORD-2491-5", "8306", OrderSide.SELL, "pending", None)
    # 空売りの保有なし
    _insert("ORD-2491-6", "9984", OrderSide.SHORT, "filled", overdue)


def _broker() -> MagicMock:
    broker = MagicMock()
    broker.get_positions.return_value = [
        {"symbol": "7203", "qty": 100},
        {"symbol": "8306", "qty": 300},
        {"symbol": "9432", "qty": 0},
    ]
    broker.get_short_positions.return_value = []
    broker.send_order.return_value = _PENDING
    return broker


@patch(_BROKER_PATCH)
def test_completed_log_has_skip_breakdown(mock_broker_cls, caplog):
    from src.orchestration.jobs.horizon_exit import exit_expired_positions

    _setup_orders()
    mock_broker_cls.return_value = _broker()

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        exit_expired_positions()

    lines = [r.getMessage() for r in caplog.records if "ホライズン決済完了" in r.getMessage()]
    assert len(lines) == 1
    line = lines[0]
    assert "ホライズン決済完了: 1 件" in line
    assert "保有なし 2 件" in line
    assert "株数0 1 件" in line
    assert "約定待ち 1 件" in line


@patch(_BROKER_PATCH)
def test_orders_and_return_unchanged(mock_broker_cls):
    from src.orchestration.jobs.horizon_exit import exit_expired_positions

    _setup_orders()
    broker = _broker()
    mock_broker_cls.return_value = broker

    assert exit_expired_positions() == []
    broker.send_order.assert_called_once_with("7203", OrderSide.SELL, 100)
