"""ユニットテスト: get_splits が「分割なし」と「記録が分からない」を見分ける（#2716）

yfinance は一時の失敗で例外を出さずに空を返すことがある。分割も値動きも空なら None
（記録が分からない）を返し、紙の約定の歯止め（looks_like_split_gap）を効かせる。
yfinance はモックで、ネットにつながない。約定の確かめは実 Postgres（conftest の
`_isolate_db` でロールバック分離）を使う。
"""

from unittest.mock import MagicMock, patch

import pandas as pd

from src.infrastructure.yfinance_market_data_adapter import YFinanceMarketDataAdapter
from src.trading.brokers.base import OrderSide
from src.trading.brokers.paper import split_adjust as sa
from src.utils.db._connection import _db_connection

_TICKER = "yfinance.Ticker"


def _adapter() -> YFinanceMarketDataAdapter:
    with patch("src.infrastructure.yfinance_market_data_adapter.YFinanceDataSource"):
        return YFinanceMarketDataAdapter()


def _ticker(history: pd.DataFrame) -> MagicMock:
    ticker = MagicMock()
    ticker.splits = pd.Series(dtype=float, name="Stock Splits")
    ticker.history.return_value = history
    return ticker


def test_empty_splits_and_empty_history_returns_none():
    ticker = _ticker(pd.DataFrame())
    with patch(_TICKER, return_value=ticker):
        assert _adapter().get_splits("7203.T") is None
    ticker.history.assert_called_once_with(period="max", actions=True)


def test_empty_splits_with_history_returns_empty_series():
    history = pd.DataFrame(
        {"Close": [1000.0], "Stock Splits": [0.0]},
        index=pd.DatetimeIndex(["2026-03-09"]),
    )
    with patch(_TICKER, return_value=_ticker(history)):
        result = _adapter().get_splits("7203.T")
    assert isinstance(result, pd.Series)
    assert result.empty


def test_history_error_returns_none():
    ticker = _ticker(pd.DataFrame())
    ticker.history.side_effect = RuntimeError("network")
    with patch(_TICKER, return_value=ticker):
        assert _adapter().get_splits("7203.T") is None


def test_unknown_splits_with_split_like_gap_skips_fill():
    """分割も値動きも空のとき、始値が分割の比ほど違う注文は約定させない"""
    with _db_connection() as con:
        con.execute("DELETE FROM paper_positions WHERE symbol='7203'")
    order = (int(OrderSide.SELL), 100, 0.0, 2100.0, "2026-03-09 07:30:00")
    with patch(_TICKER, return_value=_ticker(pd.DataFrame())):
        assert sa.adjust_order_for_splits(_adapter(), "7203", order, 1050.0) is None
