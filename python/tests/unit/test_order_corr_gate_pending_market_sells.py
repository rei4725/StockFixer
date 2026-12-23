"""
ユニットテスト: 8:50 の相関ゲートが、約定待ちの成行 SELL が全株に付いた保有を数えない（#3831）

8:50 の前に出た同じ朝のホライズン決済と前の晩の 16:30 のルールの売りは、成行の SELL として
9:05 まで約定待ちで残る。16:30 の道（#3817）と同じく、翌朝に手放すこれらの紙の保有を外して
相関を測る。指値だけの約定待ち・一部の株だけの約定待ち・紙でない broker は今までどおり数える。
"""

import unittest
from contextlib import contextmanager
from datetime import datetime
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd

from src.trading.brokers.base import OrderSide, OrderType
from src.trading.execution.pending import PendingExits

from .test_order_corr_gate_pending import _CORR_OK, _make_broker, _row, _run, _sent

_SELL = int(OrderSide.SELL)
_MARKET = int(OrderType.MARKET)
_LIMIT = int(OrderType.LIMIT)
_AT = datetime(2026, 12, 22, 23, 50)


def _order(symbol: str, order_id: str, order_type: int, qty: int) -> tuple[Any, ...]:
    """paper_orders の約定待ちの SELL の行（_read_pending_exits の SELECT の並び）"""
    return (symbol, _SELL, order_id, order_type, "jp", "20261222_163000", _AT, 0.0, qty)


class _Result:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows


class _Conn:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def execute(self, sql: str, params: Any = None) -> _Result:
        return _Result(self._rows)


def _pending_rows(rows: list[tuple[Any, ...]]):
    """約定待ちの決済の読み取りに、偽の paper_orders の行を返させる"""

    @contextmanager
    def _cm():
        yield _Conn(rows)

    return patch("src.trading.execution.pending.db_connection", _cm)


def _positions(*symbols: str) -> list[dict[str, Any]]:
    return [
        {"symbol": s, "qty": 100, "avg_price": 1000.0, "current_price": 1000.0} for s in symbols
    ]


def _first_gate_symbols(broker, rows, extra=None) -> list[str]:
    """8:50 の回を流し、保有で測った1回目の相関ゲートに渡した銘柄を返す"""
    gate = MagicMock(return_value=_CORR_OK)
    predictions = pd.DataFrame([_row("7200", 0.03)])
    patches = [_pending_rows(rows), *(extra or [])]
    for p in patches:
        p.start()
    try:
        _run(
            broker,
            predictions,
            patch("src.trading.execution.runner.evaluate_correlation_gate", gate),
        )
    finally:
        for p in patches:
            p.stop()
    return list(gate.call_args_list[0].args[0])


class TestCorrGateSkipsPendingMarketSells(unittest.TestCase):
    def test_horizon_exit_market_sell_not_counted(self):
        """同じ朝のホライズン決済で全株の成行 SELL を出した 9000 は数えない"""
        broker = _make_broker(_positions("9000", "9001"))
        rows = [_order("9000", "h1", _MARKET, 100)]
        self.assertEqual(_first_gate_symbols(broker, rows), ["9001"])

    def test_prior_evening_rule_market_sell_not_counted(self):
        """前の晩の 16:30 のルールの成行 SELL が約定待ちの 9001 も、ホライズン決済の 9000 も数えない"""
        broker = _make_broker(_positions("9000", "9001", "9002"))
        rows = [_order("9000", "h1", _MARKET, 100), _order("9001", "r1", _MARKET, 100)]
        self.assertEqual(_first_gate_symbols(broker, rows), ["9002"])

    def test_limit_only_pending_sell_still_counted(self):
        """約定待ちの SELL が指値だけの保有は今までどおり数える"""
        broker = _make_broker(_positions("9000", "9001"))
        rows = [_order("9000", "l1", _LIMIT, 100)]
        self.assertEqual(_first_gate_symbols(broker, rows), ["9000", "9001"])

    def test_partial_market_sell_still_counted(self):
        """一部の株にだけ成行 SELL が付いた保有は今までどおり数える"""
        broker = _make_broker(_positions("9000", "9001"))
        rows = [_order("9000", "p1", _MARKET, 50)]
        self.assertEqual(_first_gate_symbols(broker, rows), ["9000", "9001"])

    def test_non_paper_broker_still_counted(self):
        """紙でない broker は、成行の約定待ちの株数があっても今までどおり数える"""
        broker = _make_broker(_positions("9000", "9001"))
        broker.broker_name = "other"
        pending = PendingExits(sells=frozenset({"9000"}), market_sell_qty={"9000": 100})
        load = patch("src.trading.execution.runner._load_pending_exits", return_value=pending)
        self.assertEqual(_first_gate_symbols(broker, [], [load]), ["9000", "9001"])

    def test_corr_failure_still_blocks_new_buys(self):
        """約定待ちの成行 SELL があっても、相関を測れない朝は新規を止めて失敗にする"""
        broker = _make_broker(_positions("9000", "9001"))
        err = RuntimeError("returns down")
        gate = patch("src.trading.execution.runner.evaluate_correlation_gate", side_effect=err)
        pending = _pending_rows([_order("9000", "h1", _MARKET, 100)])
        pending.start()
        try:
            with self.assertRaises(RuntimeError) as ctx:
                _run(broker, pd.DataFrame([_row("7200", 0.03)]), gate)
        finally:
            pending.stop()
        self.assertIs(ctx.exception, err)
        self.assertNotIn(("7200", OrderSide.BUY), _sent(broker))

    def test_pending_buy_read_failure_still_blocks_new_buys(self):
        """約定待ちの成行 SELL があっても、約定待ちの BUY を読めない朝は新規を止める"""
        broker = _make_broker(_positions("9000", "9001"))
        err = RuntimeError("db down")
        broker.get_pending_buy_symbols = MagicMock(side_effect=err)
        pending = _pending_rows([_order("9000", "h1", _MARKET, 100)])
        pending.start()
        try:
            with self.assertRaises(RuntimeError) as ctx:
                _run(
                    broker,
                    pd.DataFrame([_row("7200", 0.03)]),
                    patch(
                        "src.trading.execution.runner.evaluate_correlation_gate",
                        MagicMock(return_value=_CORR_OK),
                    ),
                )
        finally:
            pending.stop()
        self.assertIs(ctx.exception, err)
        self.assertNotIn(("7200", OrderSide.BUY), _sent(broker))


if __name__ == "__main__":
    unittest.main()
