"""paper_cash_events の _is_missing_table と _factor_for を直に確かめる（#3626）。"""

from __future__ import annotations

from typing import Callable, Optional

import pandas as pd

from src.trading.paper_cash_events import _factor_for, _is_missing_table


class _SqlStateError(Exception):
    """sqlstate を持つ DB の例外の代わり。"""

    def __init__(self, sqlstate: Optional[str]) -> None:
        super().__init__(f"sqlstate={sqlstate}")
        self.sqlstate = sqlstate


class _CountingLoader:
    """呼ばれた引数を数える split_loader。"""

    def __init__(self, result: Optional[pd.Series]) -> None:
        self.calls: list[tuple[str, str]] = []
        self._result = result

    def __call__(self, market: str, symbol: str) -> Optional[pd.Series]:
        self.calls.append((market, symbol))
        return self._result


DAY = pd.Timestamp("2024-01-10")


def test_is_missing_table_true_for_exception_itself() -> None:
    assert _is_missing_table(_SqlStateError("42P01")) is True


def test_is_missing_table_true_through_context_only() -> None:
    try:
        try:
            raise _SqlStateError("42P01")
        except _SqlStateError:
            raise RuntimeError("wrapped")  # noqa: B904  __context__ だけを残す
    except RuntimeError as exc:
        assert exc.__cause__ is None
        assert exc.__context__ is not None
        assert _is_missing_table(exc) is True


def test_is_missing_table_true_through_two_level_cause() -> None:
    root = _SqlStateError("42P01")
    middle = RuntimeError("middle")
    middle.__cause__ = root
    top = RuntimeError("top")
    top.__cause__ = middle
    assert _is_missing_table(top) is True


def test_is_missing_table_false_for_other_sqlstate() -> None:
    assert _is_missing_table(_SqlStateError("08006")) is False


def test_is_missing_table_false_without_sqlstate() -> None:
    assert _is_missing_table(RuntimeError("no sqlstate")) is False


def test_is_missing_table_false_and_stops_on_cycle() -> None:
    a = RuntimeError("a")
    b = RuntimeError("b")
    a.__cause__ = b
    b.__cause__ = a
    assert _is_missing_table(a) is False


def test_factor_for_without_loader_returns_one() -> None:
    factors: dict[str, Callable[[pd.Timestamp], float]] = {}
    factor = _factor_for(factors, "jp/7203", None)
    assert factor(DAY) == 1.0
    assert "jp/7203" in factors


def test_factor_for_calls_loader_once_per_key() -> None:
    splits = pd.Series([2.0], index=[pd.Timestamp("2024-06-01")])
    loader = _CountingLoader(splits)
    factors: dict[str, Callable[[pd.Timestamp], float]] = {}
    first = _factor_for(factors, "jp/7203", loader)
    second = _factor_for(factors, "jp/7203", loader)
    assert loader.calls == [("jp", "7203")]
    assert first is second
    assert first(DAY) == 2.0


def test_factor_for_loader_returning_none_gives_one() -> None:
    loader = _CountingLoader(None)
    factors: dict[str, Callable[[pd.Timestamp], float]] = {}
    factor = _factor_for(factors, "us/AAPL", loader)
    assert loader.calls == [("us", "AAPL")]
    assert factor(DAY) == 1.0


def test_factor_for_calls_loader_separately_for_other_key() -> None:
    loader = _CountingLoader(None)
    factors: dict[str, Callable[[pd.Timestamp], float]] = {}
    _factor_for(factors, "jp/7203", loader)
    _factor_for(factors, "jp/6758", loader)
    assert loader.calls == [("jp", "7203"), ("jp", "6758")]
    assert set(factors) == {"jp/7203", "jp/6758"}
