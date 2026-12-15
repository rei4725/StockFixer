"""据え置いた指値の届いたかの判定は、9:05 の約定と同じく注文の後の分割で指値を直す（Issue #3361）。

8:50 の道（PaperBroker.held_limit_reached）と 16:30 の道（limit_reach._all_unreached）が、
記録のある分割では直した指値で判定し、記録待ちの段差では判定できない（取り消さない）とする。
"""

from datetime import date, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.trading.brokers.base import OrderSide, OrderType
from src.trading.brokers.paper import paper_broker as pb
from src.trading.brokers.paper.held_limit import HeldLimitBarUnreadableError
from src.trading.execution import limit_reach, selection, sl_tp

_JST = ZoneInfo("Asia/Tokyo")
_NOW_1630 = datetime(2026, 12, 10, 16, 30, tzinfo=_JST)
_NOW_0850 = datetime(2026, 12, 11, 8, 50, tzinfo=_JST)
_PREDICTED = "20261209_200000"
_CREATED = "2026-12-09 23:50:00"  # 12-10 の 8:50 JST に出した注文（tz 無しの UTC）
_ROW = ("LIM-1", _PREDICTED, 1000.0, _CREATED)
_INDEX = pd.DatetimeIndex(["2026-12-09", "2026-12-10"])


def _split_after_bars() -> pd.DataFrame:
    """12-10 に権利落ちした 1:2 の分割で調整し直した足（指値 1000 は 500 の水準）"""
    return pd.DataFrame(
        {
            "Open": [500.0, 492.0],
            "High": [503.0, 505.0],
            "Low": [495.0, 485.0],
            "Close": [497.5, 490.0],
        },
        index=_INDEX,
    )


def _pending_step_bars() -> pd.DataFrame:
    """分割の記録がまだ無く、12-10 の足だけが分割の後の値段の足"""
    return pd.DataFrame(
        {
            "Open": [1000.0, 492.0],
            "High": [1005.0, 505.0],
            "Low": [990.0, 485.0],
            "Close": [995.0, 490.0],
        },
        index=_INDEX,
    )


def _recorded_split() -> pd.Series:
    return pd.Series([2.0], index=pd.DatetimeIndex([pd.Timestamp("2026-12-10", tz=_JST)]))


def _port(hist: pd.DataFrame, splits: object) -> MagicMock:
    port = MagicMock()
    port.get_ohlcv.return_value = hist
    if isinstance(splits, Exception):
        port.get_splits.side_effect = splits
    else:
        port.get_splits.return_value = splits
    return port


def _all_unreached(port: MagicMock) -> bool:
    with (
        patch.object(limit_reach, "_read_orders", return_value=[_ROW]),
        patch.object(limit_reach, "now_jst", return_value=_NOW_1630),
    ):
        return limit_reach._all_unreached("7203", ["LIM-1"], port)


def _held_limit_reached(port: MagicMock, side: int, limit_price: float) -> bool:
    broker = pb.PaperBroker(port, MagicMock())
    with patch.object(pb, "_now_jst", return_value=_NOW_0850):
        return broker.held_limit_reached(
            "7203",
            side,
            limit_price,
            "jp",
            _PREDICTED,
            _CREATED,
            require_closed_bar=True,
            today=date(2026, 12, 11),
        )


# --- 記録のある 1:2 の分割: 直した指値（P/2）で届いたかを見る ---


def test_recorded_split_sell_reaches_adjusted_limit_at_1630():
    assert _all_unreached(_port(_split_after_bars(), _recorded_split())) is False


def test_recorded_split_sell_reaches_adjusted_limit_at_0850():
    port = _port(_split_after_bars(), _recorded_split())
    assert _held_limit_reached(port, int(OrderSide.SELL), 1000.0) is True


def test_recorded_split_buy_unreached_after_adjust_at_0850():
    # 分割の前の BUY の指値 960 は 480 に直り、安値 485 には届かない（直さなければ届いたと読む）
    port = _port(_split_after_bars(), _recorded_split())
    assert _held_limit_reached(port, int(OrderSide.BUY), 960.0) is False


def test_recorded_split_sell_unreached_after_adjust_at_1630():
    # 直した指値 500 より高値が下なら、今までどおり届かない
    hist = _split_after_bars()
    hist.loc[hist.index[-1], "High"] = 499.0
    assert _all_unreached(_port(hist, _recorded_split())) is True


# --- 記録待ちの段差・記録が取れず値段の比が分割ほど違う: 判定できない（取り消さない） ---


@pytest.mark.parametrize(
    "hist, splits",
    [
        (_pending_step_bars(), pd.Series([], dtype=float)),
        (_split_after_bars(), RuntimeError("splits down")),
    ],
)
def test_unknown_split_is_unreadable_at_0850(hist, splits):
    for side, price in ((int(OrderSide.SELL), 1000.0), (int(OrderSide.BUY), 960.0)):
        with pytest.raises(HeldLimitBarUnreadableError):
            _held_limit_reached(_port(hist, splits), side, price)


def test_pending_step_keeps_sell_at_1630():
    assert _all_unreached(_port(_pending_step_bars(), pd.Series([], dtype=float))) is False


def test_pending_step_keeps_sell_at_0850():
    broker = pb.PaperBroker(_port(_pending_step_bars(), pd.Series([], dtype=float)), MagicMock())
    pending = MagicMock()
    pending.limit_sell_order.return_value = SimpleNamespace(
        created_at=_CREATED, predicted_at=_PREDICTED, limit_price=1000.0, market="jp"
    )
    with (
        patch.object(pb, "_now_jst", return_value=_NOW_0850),
        patch.object(pb, "_today_jst", return_value=_NOW_0850.date()),
        patch.object(sl_tp, "now_jst", return_value=_NOW_0850),
    ):
        # True は「9:05 に約定しうるので取り消さない」
        assert sl_tp._held_limit_may_fill(broker, "7203", pending, "LIM-1", "SL/TP") is True


def test_pending_step_keeps_buy_at_0850():
    broker = pb.PaperBroker(_port(_pending_step_bars(), pd.Series([], dtype=float)), MagicMock())
    orders = [("BUY-1", "7203", int(OrderType.LIMIT), "jp", _PREDICTED, _CREATED, 960.0)]
    with patch.object(pb, "_now_jst", return_value=_NOW_0850):
        unreached = selection._all_held_buys_unreached(
            broker.held_limit_reached, "7203", orders, date(2026, 12, 11)
        )
    assert unreached is False
