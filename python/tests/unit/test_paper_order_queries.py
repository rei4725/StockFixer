"""ユニットテスト: 紙の注文の照会の部品（#2480）

実 Postgres（tests/unit/conftest.py の autouse `_isolate_db` によるロールバック分離）の
paper_orders に行を入れ、PaperBroker から出した照会が今と同じ値を返すことを確かめる。
"""

from datetime import date, datetime

import pytest

from src.trading.brokers.base import OrderSide
from src.trading.brokers.paper.order_queries import (
    read_pending_buy_symbols,
    read_realized_pnl,
    read_rule_buy_symbols_placed,
    read_today_orders,
)
from src.utils.db._connection import _db_connection

_TODAY = date(2026, 3, 16)


def _insert(con, order_id, symbol, side, status, **cols):
    names = ["order_id", "market", "symbol", "side", "qty", "price", "order_type", "status"]
    values = [order_id, "jp", symbol, int(side), 100, 0.0, 1, status]
    for name, value in cols.items():
        names.append(name)
        values.append(value)
    marks = ", ".join(["%s"] * len(values))
    con.execute(f"INSERT INTO paper_orders ({', '.join(names)}) VALUES ({marks})", values)


@pytest.fixture
def con():
    with _db_connection() as c:
        c.execute("DELETE FROM paper_orders")
        yield c


def test_pending_buy_symbols_strips_suffix_and_skips_others(con):
    _insert(con, "o1", "7203", OrderSide.BUY, "pending")
    _insert(con, "o2", "6758.T", OrderSide.BUY, "pending")
    _insert(con, "o3", "7203", OrderSide.BUY, "pending")
    _insert(con, "o4", "9984", OrderSide.BUY, "filled")
    _insert(con, "o5", "8306", OrderSide.SELL, "pending")
    assert read_pending_buy_symbols(con) == {"7203", "6758"}


def test_pending_buy_symbols_empty(con):
    assert read_pending_buy_symbols(con) == set()


def test_rule_buy_symbols_filters_with_given_predicate(con):
    after = datetime(2026, 3, 16, 16, 30)
    before = datetime(2026, 3, 16, 8, 50)
    _insert(con, "o1", "7203", OrderSide.BUY, "pending", created_at=after)
    _insert(con, "o2", "6758.T", OrderSide.BUY, "pending", created_at=after)
    _insert(con, "o3", "9984", OrderSide.BUY, "pending", created_at=before)
    # predicted_at を持つ注文（8:50 の道）は入らない
    _insert(
        con, "o4", "8306", OrderSide.BUY, "pending", created_at=after, predicted_at="2026-03-16"
    )
    _insert(con, "o5", "4063", OrderSide.SELL, "pending", created_at=after)
    _insert(con, "o6", "6501", OrderSide.BUY, "filled", created_at=after)

    seen = []

    def after_close(created_at, today):
        seen.append(today)
        return created_at.hour >= 15

    assert read_rule_buy_symbols_placed(con, _TODAY, after_close) == {"7203", "6758"}
    assert seen and all(t == _TODAY for t in seen)


def test_realized_pnl_sums_closing_fills(con):
    first = datetime(2026, 3, 2, 9, 5)
    _insert(
        con,
        "o1",
        "7203",
        OrderSide.SELL,
        "filled",
        realized_pnl=1500.0,
        filled_at=first,
    )
    _insert(
        con,
        "o2",
        "6758",
        OrderSide.SHORT_COVER,
        "filled",
        realized_pnl=-500.0,
        filled_at=datetime(2026, 3, 3, 9, 5),
    )
    # 買いの約定・損益の無い行・約定していない行は数えない
    _insert(con, "o3", "9984", OrderSide.BUY, "filled", realized_pnl=999.0, filled_at=first)
    _insert(con, "o4", "8306", OrderSide.SELL, "filled", filled_at=first)
    _insert(con, "o5", "4063", OrderSide.SELL, "pending", realized_pnl=777.0)

    pnl, count, started_at = read_realized_pnl(con)
    assert pnl == pytest.approx(1000.0)
    assert count == 2
    assert started_at is not None and started_at.startswith("2026-03-02 09:05")


def test_realized_pnl_without_fills(con):
    assert read_realized_pnl(con) == (0.0, 0, None)


def test_today_orders_newest_first_as_dicts(con):
    con.execute(
        "INSERT INTO paper_orders "
        "(order_id, market, symbol, side, qty, price, order_type, status, created_at) "
        "VALUES ('old', 'jp', '7203', %s, 100, 0.0, 1, 'filled', "
        "CURRENT_TIMESTAMP - INTERVAL '2 days')",
        [int(OrderSide.BUY)],
    )
    con.execute(
        "INSERT INTO paper_orders "
        "(order_id, market, symbol, side, qty, price, order_type, status, created_at) "
        "VALUES ('a', 'jp', '6758', %s, 200, 0.0, 1, 'pending', "
        "CURRENT_TIMESTAMP - INTERVAL '1 second')",
        [int(OrderSide.BUY)],
    )
    con.execute(
        "INSERT INTO paper_orders "
        "(order_id, market, symbol, side, qty, price, order_type, status, created_at) "
        "VALUES ('b', 'jp', '9984', %s, 300, 1234.5, 2, 'pending', CURRENT_TIMESTAMP)",
        [int(OrderSide.SELL)],
    )
    orders = read_today_orders(con)
    assert [o["order_id"] for o in orders] == ["b", "a"]
    assert orders[0] == {
        "order_id": "b",
        "symbol": "9984",
        "side": int(OrderSide.SELL),
        "qty": 300,
        "price": pytest.approx(1234.5),
        "status": "pending",
    }
    assert set(orders[1]) == {"order_id", "symbol", "side", "qty", "price", "status"}
