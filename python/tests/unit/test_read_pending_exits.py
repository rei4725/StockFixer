"""pending._read_pending_exits と _limit_only_sells の直のテスト（#3297）。

paper_orders の pending の SELL・SHORT_COVER の行から PendingExits を組む読み取りを、
偽の接続で確かめる。本物の DuckDB のファイルは使わない。
"""

from contextlib import contextmanager
from datetime import datetime
from typing import Any
from unittest.mock import patch

from src.trading.brokers.base import OrderSide, OrderType
from src.trading.execution import pending
from src.trading.execution.pending import (
    PendingExits,
    PendingLimitSell,
    _limit_only_sells,
    _read_pending_exits,
    note_pending_skips,
)
from src.trading.execution.stats import _new_stats

_SELL = int(OrderSide.SELL)
_COVER = int(OrderSide.SHORT_COVER)
_LIMIT = int(OrderType.LIMIT)
_MARKET = int(OrderType.MARKET)
_PRED = datetime(2026, 12, 11, 7, 0)
_CREATED = datetime(2026, 12, 11, 23, 50)


class _Result:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows


class _FakeConnection:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows
        self.calls: list[tuple[str, Any]] = []

    def execute(self, sql: str, params: Any = None) -> _Result:
        self.calls.append((sql, params))
        return _Result(self._rows)


def _read(rows: list[tuple[Any, ...]]) -> tuple[PendingExits, _FakeConnection]:
    fake = _FakeConnection(rows)

    @contextmanager
    def _cm():
        yield fake

    with patch.object(pending, "db_connection", _cm):
        return _read_pending_exits(), fake


def _row(
    symbol: str,
    side: int,
    order_id: str,
    order_type: int | None,
    market: str | None = "jp",
    price: float | None = 1000.0,
) -> tuple[Any, ...]:
    return (symbol, side, order_id, order_type, market, _PRED, _CREATED, price)


def test_sell_and_cover_rows_split_into_sells_and_covers():
    exits, fake = _read([_row("7203", _SELL, "o1", _MARKET), _row("6758", _COVER, "o2", _MARKET)])
    assert exits.sells == frozenset({"7203"})
    assert exits.covers == frozenset({"6758"})
    sql, params = fake.calls[0]
    assert "status = 'pending'" in sql
    assert params == [_SELL, _COVER]


def test_limit_only_sell_kept_with_order_values():
    exits, _ = _read(
        [
            _row("7203", _SELL, "o1", _LIMIT, price=2500.5),
            _row("7203", _SELL, "o2", _LIMIT, price=2400.0),
        ]
    )
    assert exits.limit_only_sells == {"7203": ("o1", "o2")}
    assert exits.limit_sell_orders["o1"] == PendingLimitSell(
        order_id="o1", market="jp", predicted_at=_PRED, created_at=_CREATED, limit_price=2500.5
    )
    assert exits.limit_sell_order("o2").limit_price == 2400.0
    assert exits.limit_sell_order("missing") is None


def test_market_or_untyped_sell_drops_symbol_from_limit_only():
    exits, _ = _read(
        [
            _row("7203", _SELL, "o1", _LIMIT),
            _row("7203", _SELL, "o2", _MARKET),
            _row("6758", _SELL, "o3", _LIMIT),
            _row("6758", _SELL, "o4", None),
            _row("9984", _SELL, "o5", _LIMIT),
        ]
    )
    assert exits.limit_only_sells == {"9984": ("o5",)}
    assert set(exits.limit_sell_orders) == {"o5"}
    assert exits.sells == frozenset({"7203", "6758", "9984"})


def test_market_sell_qty_sums_market_sells_only():
    """成行の SELL の株数だけを銘柄ごとに足す。指値・型の無い行・SHORT_COVER は数えない（#3831）"""
    exits, fake = _read(
        [
            (*_row("7203", _SELL, "o1", _MARKET), 100),
            (*_row("7203", _SELL, "o2", _MARKET), 50),
            (*_row("6758", _SELL, "o3", _LIMIT), 100),
            (*_row("8306", _SELL, "o4", None), 100),
            (*_row("9984", _COVER, "o5", _MARKET), 100),
            _row("4502", _SELL, "o6", _MARKET),
        ]
    )
    assert exits.market_sell_qty == {"7203": 150}
    assert "qty FROM paper_orders" in fake.calls[0][0]


def test_short_cover_limit_not_in_limit_only():
    exits, _ = _read([_row("6758", _COVER, "c1", _LIMIT)])
    assert exits.covers == frozenset({"6758"})
    assert exits.limit_only_sells == {}
    assert exits.limit_sell_orders == {}


def test_none_price_and_market_become_zero_and_none():
    exits, _ = _read([_row("7203", _SELL, "o1", _LIMIT, market=None, price=None)])
    order = exits.limit_sell_orders["o1"]
    assert order.limit_price == 0.0
    assert order.market is None


def test_connection_error_returns_empty_pending_exits():
    @contextmanager
    def _boom():
        raise RuntimeError("db down")
        yield  # pragma: no cover

    with patch.object(pending, "db_connection", _boom):
        exits = _read_pending_exits()
    assert exits == PendingExits()
    assert exits.limit_only_sells == {}
    assert exits.limit_sell_orders == {}


def test_limit_only_sells_direct_ignores_cover_and_excludes_mixed():
    rows = [
        ("7203", _SELL, 11, _LIMIT, "jp"),
        ("7203", _SELL, 12, _LIMIT),
        ("6758", _COVER, 13, _LIMIT),
        ("8306", _SELL, 14, None),
        ("8306", _SELL, 15, _LIMIT),
    ]
    assert _limit_only_sells(rows) == {"7203": ("11", "12")}


def test_has_and_limit_sell_ids_strip_dot_t():
    exits = PendingExits(
        sells=frozenset({"7203"}),
        covers=frozenset({"6758"}),
        limit_only_sells={"7203": ("o1",)},
    )
    assert exits.has("7203.T", OrderSide.SELL)
    assert exits.has("7203", OrderSide.SELL)
    assert not exits.has("7203.T", OrderSide.SHORT_COVER)
    assert exits.has("6758.T", OrderSide.SHORT_COVER)
    assert exits.limit_sell_ids("7203.T") == ("o1",)
    assert exits.limit_sell_ids("7203") == ("o1",)
    assert exits.limit_sell_ids("6758.T") == ()


def test_note_pending_skips_empty_sets_list_and_extends_with_step():
    stats = _new_stats()
    assert stats["pending_exit_skipped_symbols"] is None
    note_pending_skips(stats, "sell", "predict_sell", [])
    assert stats["pending_exit_skipped_symbols"] == []
    note_pending_skips(stats, "sl_tp", "sl_tp", ["7203", "6758"])
    assert stats["pending_exit_skipped_symbols"] == [
        {"symbol": "7203", "step": "sl_tp"},
        {"symbol": "6758", "step": "sl_tp"},
    ]
