"""ホライズン決済の内訳を results/horizon_exit に1回1件の JSON で残す (Issue #2675)。"""

import json
import os
from datetime import date, datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from src.trading.brokers.base import OrderSide
from src.utils.db._connection import _db_connection

_BROKER_PATCH = "src.trading.brokers.paper.paper_broker.PaperBroker"
_PENDING = {"order_id": "ORD-OK", "status": "pending"}


@pytest.fixture(autouse=True)
def _clean_orders():
    with _db_connection() as con:
        con.execute("DELETE FROM paper_orders")
    yield
    with _db_connection() as con:
        con.execute("DELETE FROM paper_orders")


@pytest.fixture
def record_dir(tmp_path, monkeypatch):
    results = tmp_path / "results"
    monkeypatch.setenv("STOCKFIXER_RESULTS_DIR", str(results))
    return results / "horizon_exit"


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
    _insert("ORD-2675-1", "7203", OrderSide.BUY, "filled", overdue)
    _insert("ORD-2675-2", "6758", OrderSide.BUY, "filled", overdue)
    _insert("ORD-2675-3", "9432", OrderSide.BUY, "filled", overdue)
    _insert("ORD-2675-4", "8306", OrderSide.BUY, "filled", overdue)
    _insert("ORD-2675-5", "8306", OrderSide.SELL, "pending", None)
    _insert("ORD-2675-6", "9984", OrderSide.SHORT, "filled", overdue)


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


def _read_records(record_dir) -> list[dict]:
    files = sorted(os.listdir(record_dir))
    out = []
    for name in files:
        with open(os.path.join(record_dir, name), encoding="utf-8") as f:
            out.append(json.load(f))
    return out


@patch(_BROKER_PATCH)
def test_record_has_breakdown_with_symbols(mock_broker_cls, record_dir):
    from src.orchestration.jobs.horizon_exit import exit_expired_positions

    _setup_orders()
    mock_broker_cls.return_value = _broker()

    exit_expired_positions()

    records = _read_records(record_dir)
    assert len(records) == 1
    rec = records[0]
    assert rec["targets"] == {"long": ["6758", "7203", "8306", "9432"], "short": ["9984"]}
    assert rec["counts"] == {
        "exited": 1,
        "no_position": 2,
        "zero_qty": 1,
        "pending": 1,
        "failed": 0,
    }
    assert rec["exited"] == ["7203"]
    assert sorted(rec["no_position"]) == ["6758", "9984"]
    assert rec["zero_qty"] == ["9432"]
    assert rec["pending"] == ["8306"]
    assert rec["failed"] == []


@patch(_BROKER_PATCH)
def test_record_written_when_no_targets(mock_broker_cls, record_dir):
    from src.orchestration.jobs.horizon_exit import exit_expired_positions

    assert exit_expired_positions() == []

    records = _read_records(record_dir)
    assert len(records) == 1
    rec = records[0]
    assert rec["targets"] == {"long": [], "short": []}
    assert rec["counts"] == {
        "exited": 0,
        "no_position": 0,
        "zero_qty": 0,
        "pending": 0,
        "failed": 0,
    }
    mock_broker_cls.assert_not_called()


@patch(_BROKER_PATCH)
def test_record_failure_does_not_change_orders_or_return(mock_broker_cls, record_dir):
    from src.orchestration.jobs.horizon_exit import exit_expired_positions

    _setup_orders()
    broker = _broker()
    mock_broker_cls.return_value = broker

    with patch(
        "src.orchestration.jobs.horizon_exit_record.write_json_atomic",
        side_effect=OSError("disk full"),
    ):
        assert exit_expired_positions() == []
    broker.send_order.assert_called_once_with("7203", OrderSide.SELL, 100)
    assert not record_dir.exists() or os.listdir(record_dir) == []


def test_same_day_second_run_keeps_first(tmp_path):
    from src.orchestration.jobs.horizon_exit_record import write_horizon_exit_record

    first = datetime(2026, 12, 6, 23, 50, tzinfo=timezone.utc)
    second = first + timedelta(minutes=10)
    kwargs = dict(
        long_symbols=["7203"],
        short_symbols=[],
        exited=["7203"],
        no_position=[],
        zero_qty=[],
        pending=[],
        failed=[],
        out_dir=str(tmp_path),
    )
    p1 = write_horizon_exit_record(now=first, **kwargs)
    p2 = write_horizon_exit_record(now=second, **kwargs)
    assert p1 is not None and p2 is not None
    assert p1 != p2
    assert len(os.listdir(tmp_path)) == 2
    with open(p1, encoding="utf-8") as f:
        rec = json.load(f)
    assert rec["date"] == "2026-12-07"
