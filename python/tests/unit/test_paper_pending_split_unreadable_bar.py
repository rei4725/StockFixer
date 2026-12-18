"""ユニットテスト: 記録待ちの分割の段差を見る足を読めない回を、段差なしと分ける（#3565）

段差を見る足の取得が例外か空のときは、分割の記録が取れないときと同じく値段の比で確かめる。
比が分割の比ほど違えば、保有を評価せず・約定させず・取り消しの判定をしない。
DB は MagicMock で差し替え、ネットにも DB にもつながない。
"""

import math
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.trading.brokers.base import OrderSide
from src.trading.brokers.paper import split_adjust
from src.trading.brokers.paper.held_limit import (
    HeldLimitBarUnreadableError,
    split_adjusted_limit,
)
from src.trading.brokers.paper.position_rows import long_position_row, short_position_row
from src.trading.brokers.paper.split_adjust import adjust_order_for_splits, pending_split_after

_HELD_AT = "2026-11-20 01:00:00"
_DAYS = pd.bdate_range("2026-12-01", "2026-12-10", tz="Asia/Tokyo")


def _no_split() -> pd.Series:
    """分割の記録は取れて、保有の後の分割は無い"""
    return pd.Series([2.0], index=pd.DatetimeIndex(["2020-04-01"]), name="Stock Splits")


def _market_data(unreadable: str) -> MagicMock:
    market_data = MagicMock()
    market_data.get_splits.return_value = _no_split()
    if unreadable == "error":
        market_data.get_ohlcv.side_effect = RuntimeError("down")
    else:
        market_data.get_ohlcv.return_value = pd.DataFrame()
    return market_data


def _db(row: Any) -> MagicMock:
    con = MagicMock()
    con.execute.return_value.fetchone.return_value = row
    cm = MagicMock()
    cm.__enter__.return_value = con
    return cm


def _hist(last_close: float) -> pd.DataFrame:
    closes = [last_close] * len(_DAYS)
    return pd.DataFrame({"Open": closes, "Close": closes}, index=_DAYS)


_KINDS = ["error", "empty"]


@pytest.mark.parametrize("kind", _KINDS)
def test_pending_split_after_unreadable_is_none(kind: str) -> None:
    assert pending_split_after(_market_data(kind), "7203", _HELD_AT) is None


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("price,is_nan", [(510.0, True), (990.0, False)])
def test_long_row_unreadable_bar(kind: str, price: float, is_nan: bool) -> None:
    with patch.object(split_adjust, "_db_connection", return_value=_db(None)):
        row = long_position_row(
            _market_data(kind), lambda _sym: price, ("7203", 100, 1000.0, _HELD_AT)
        )
    assert math.isnan(row["current_price"]) is is_nan
    if not is_nan:
        assert row["current_price"] == price


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("price,is_nan", [(510.0, True), (990.0, False)])
def test_short_row_unreadable_bar(kind: str, price: float, is_nan: bool) -> None:
    with patch.object(split_adjust, "_db_connection", return_value=_db(None)):
        row = short_position_row(
            _market_data(kind), lambda _sym: price, ("7203", 100, 1000.0, _HELD_AT), None
        )
    assert math.isnan(row["current_price"]) is is_nan
    if not is_nan:
        assert row["current_price"] == price


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("open_price,held", [(505.0, True), (995.0, False)])
def test_order_unreadable_bar(kind: str, open_price: float, held: bool) -> None:
    order = (int(OrderSide.SELL), 100, 0.0, 1000.0, _HELD_AT)
    with patch.object(split_adjust, "_db_connection", return_value=_db(None)):
        result = adjust_order_for_splits(_market_data(kind), "7203", order, open_price)
    if held:
        assert result is None
    else:
        assert result == (100, 0.0, 1000.0)


@pytest.mark.parametrize("kind", _KINDS)
def test_limit_unreadable_bar_with_split_gap_raises(kind: str) -> None:
    with pytest.raises(HeldLimitBarUnreadableError):
        split_adjusted_limit(_market_data(kind), "7203.T", 1000.0, _HELD_AT, _hist(510.0))


@pytest.mark.parametrize("kind", _KINDS)
def test_limit_unreadable_bar_without_gap_keeps_limit(kind: str) -> None:
    limit = split_adjusted_limit(_market_data(kind), "7203.T", 1000.0, _HELD_AT, _hist(990.0))
    assert limit == 1000.0
