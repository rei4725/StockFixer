"""ユニットテスト: 紙の保有と約定が、記録待ちの分割の段差を見る（#3316）

yfinance は分割の記録を数日遅れて入れる。記録が取れて新しい分割がまだ載っていない間、
直近の足に分割の比の段差があれば、保有を評価せず（current_price を NaN）、注文を約定させない。
DB は MagicMock で差し替え、ネットにも DB にもつながない。
"""

import math
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd

from src.trading.brokers.base import OrderSide
from src.trading.brokers.paper import split_adjust
from src.trading.brokers.paper.position_rows import long_position_row, short_position_row
from src.trading.brokers.paper.split_adjust import adjust_order_for_splits

_DAYS = pd.bdate_range("2026-11-24", "2026-12-10", tz="Asia/Tokyo")
_HELD_AT = "2026-11-20 01:00:00"
_RECENT_STEP = "2026-12-09"
_OLD_STEP = "2026-12-01"


def _bars(step_day: str) -> pd.DataFrame:
    """step_day の足から終値が半分になる足（最後の足は 510）"""
    closes = [1000.0 if day.strftime("%Y-%m-%d") < step_day else 500.0 for day in _DAYS]
    closes[-1] = 510.0
    return pd.DataFrame({"Open": closes, "Close": closes}, index=_DAYS)


def _market_data(step_day: str, splits: pd.Series) -> MagicMock:
    market_data = MagicMock()
    market_data.get_splits.return_value = splits
    market_data.get_ohlcv.return_value = _bars(step_day)
    return market_data


def _no_split() -> pd.Series:
    return pd.Series([2.0], index=pd.DatetimeIndex(["2020-04-01"]), name="Stock Splits")


def _recorded(day: str) -> pd.Series:
    return pd.Series([2.0], index=pd.DatetimeIndex([day]), name="Stock Splits")


def _db(row: Any) -> MagicMock:
    con = MagicMock()
    con.execute.return_value.fetchone.return_value = row
    cm = MagicMock()
    cm.__enter__.return_value = con
    return cm


def _long(market_data: MagicMock, db_row: Any = None) -> dict[str, Any]:
    with patch.object(split_adjust, "_db_connection", return_value=_db(db_row)):
        return long_position_row(market_data, lambda _sym: 510.0, ("7203", 100, 1000.0, _HELD_AT))


def _short(market_data: MagicMock) -> dict[str, Any]:
    with patch.object(split_adjust, "_db_connection", return_value=_db(None)):
        return short_position_row(
            market_data, lambda _sym: 510.0, ("7203", 100, 1000.0, _HELD_AT), None
        )


def _order(market_data: MagicMock, created_at: str = _HELD_AT, pos: Any = None) -> object:
    order = (int(OrderSide.SELL), 100, 0.0, 1000.0, created_at)
    with patch.object(split_adjust, "_db_connection", return_value=_db(pos)):
        return adjust_order_for_splits(market_data, "7203", order, 505.0)


class TestPendingSplitHolding:
    def test_long_with_pending_step_is_nan(self) -> None:
        row = _long(_market_data(_RECENT_STEP, _no_split()))
        assert math.isnan(row["current_price"])
        assert math.isnan(row["unrealized_pnl"])
        assert (row["qty"], row["avg_price"]) == (100, 1000.0)

    def test_long_with_empty_record_and_pending_step_is_nan(self) -> None:
        row = _long(_market_data(_RECENT_STEP, pd.Series(dtype=float)))
        assert math.isnan(row["current_price"])
        assert math.isnan(row["unrealized_pnl"])

    def test_short_with_pending_step_is_nan(self) -> None:
        row = _short(_market_data(_RECENT_STEP, _no_split()))
        assert math.isnan(row["current_price"])
        assert math.isnan(row["unrealized_pnl"])

    def test_long_with_old_step_is_real_move(self) -> None:
        row = _long(_market_data(_OLD_STEP, _no_split()))
        assert row["current_price"] == 510.0
        assert row["unrealized_pnl"] == (510.0 - 1000.0) * 100

    def test_short_with_old_step_is_real_move(self) -> None:
        row = _short(_market_data(_OLD_STEP, _no_split()))
        assert row["current_price"] == 510.0
        assert row["unrealized_pnl"] == (1000.0 - 510.0) * 100

    def test_long_with_recorded_split_is_adjusted_and_evaluated(self) -> None:
        market_data = _market_data(_RECENT_STEP, _recorded(_RECENT_STEP))
        row = _long(market_data, db_row=(100, 1000.0, _HELD_AT))
        assert (row["qty"], row["avg_price"]) == (200, 500.0)
        assert row["current_price"] == 510.0
        assert row["unrealized_pnl"] == (510.0 - 500.0) * 200

    def test_step_before_holding_is_evaluated(self) -> None:
        market_data = _market_data(_RECENT_STEP, _no_split())
        with patch.object(split_adjust, "_db_connection", return_value=_db(None)):
            row = long_position_row(
                market_data, lambda _sym: 510.0, ("7203", 100, 500.0, "2026-12-09 01:00:00")
            )
        assert row["current_price"] == 510.0


class TestPendingSplitOrder:
    def test_order_with_pending_step_is_held(self) -> None:
        assert _order(_market_data(_RECENT_STEP, _no_split())) is None

    def test_order_with_empty_record_and_pending_step_is_held(self) -> None:
        assert _order(_market_data(_RECENT_STEP, pd.Series(dtype=float))) is None

    def test_order_with_old_step_fills(self) -> None:
        assert _order(_market_data(_OLD_STEP, _no_split())) == (100, 0.0, 1000.0)

    def test_order_with_recorded_split_fills_adjusted(self) -> None:
        result = _order(_market_data(_RECENT_STEP, _recorded(_RECENT_STEP)))
        assert result == (200, 0.0, 500.0)

    def test_order_created_after_step_without_holding_fills(self) -> None:
        market_data = _market_data(_RECENT_STEP, _no_split())
        assert _order(market_data, created_at="2026-12-10 01:00:00") == (100, 0.0, 1000.0)

    def test_order_after_step_on_holding_before_step_is_held(self) -> None:
        market_data = _market_data(_RECENT_STEP, _no_split())
        pos = (100, 1000.0, _HELD_AT)
        assert _order(market_data, created_at="2026-12-10 01:00:00", pos=pos) is None
