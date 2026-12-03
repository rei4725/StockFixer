"""watchlist BC の types.py が共有型を domain から再公開していることのテスト。"""

from __future__ import annotations

from src.domain import types as domain_types
from src.watchlist import types as watchlist_types


def test_symbol_task_is_domain_symbol_task() -> None:
    """src.watchlist.types.SymbolTask は src.domain.types.SymbolTask と同じ class。"""
    assert watchlist_types.SymbolTask is domain_types.SymbolTask


def test_watchlist_symbol_task_passes_domain_isinstance() -> None:
    """watchlist 側から作った SymbolTask が domain の isinstance に当たる。"""
    task = watchlist_types.SymbolTask(market="us", symbol="AAPL")
    assert isinstance(task, domain_types.SymbolTask)
    assert task.horizon == 1


def test_batch_types_are_reexported() -> None:
    """BatchFailure・BatchResult も domain から再公開されている。"""
    assert watchlist_types.BatchFailure is domain_types.BatchFailure
    assert watchlist_types.BatchResult is domain_types.BatchResult
