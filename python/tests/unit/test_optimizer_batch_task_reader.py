"""batch.py の task から (market, symbol) を読むヘルパーのテスト（#2494）。"""

import pytest

from src.backtest.optimizer.batch import _task_market_symbol
from src.domain.types import SymbolTask


def test_symbol_task_returns_market_and_symbol() -> None:
    assert _task_market_symbol(SymbolTask(market="jp", symbol="7203.T")) == ("jp", "7203.T")


def test_dict_returns_same_as_symbol_task() -> None:
    task = {"market": "us", "symbol": "AAPL"}
    assert _task_market_symbol(task) == ("us", "AAPL")
    assert _task_market_symbol(task) == _task_market_symbol(SymbolTask(market="us", symbol="AAPL"))


def test_dict_without_market_raises_key_error() -> None:
    with pytest.raises(KeyError, match="market"):
        _task_market_symbol({"symbol": "AAPL"})


def test_dict_without_symbol_raises_key_error() -> None:
    with pytest.raises(KeyError, match="symbol"):
        _task_market_symbol({"market": "us"})


def test_dict_without_both_keys_raises_key_error_on_market_first() -> None:
    with pytest.raises(KeyError, match="market"):
        _task_market_symbol({})
