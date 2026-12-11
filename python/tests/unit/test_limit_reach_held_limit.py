"""16:30 の取り消しの前の確かめは、8:50 と同じ closed_bar_reaches_limit で届いたかを見る。
NaN の足・引けていない足は、held_limit 側の例外を呼び手で受けて「飛ばす」にする（Issue #3009）。
"""

from datetime import date, datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.trading.brokers.base import OrderSide
from src.trading.brokers.paper.held_limit import (
    HeldLimitBarNotClosedError,
    closed_bar_reaches_limit,
)
from src.trading.execution import limit_reach

_JST = ZoneInfo("Asia/Tokyo")
_NOW = datetime(2026, 12, 10, 16, 30, tzinfo=_JST)
_ROW = ("LIM-1", "20261209_200000", 1000.0, "2026-12-09 23:50:00")


def _hist(high_today: float = 990.0, low_today: float = 970.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Open": [1000.0, 985.0],
            "High": [1005.0, high_today],
            "Low": [990.0, low_today],
            "Close": [995.0, 980.0],
        },
        index=pd.DatetimeIndex(["2026-12-09", "2026-12-10"]),
    )


def _all_unreached(hist: pd.DataFrame, now: datetime = _NOW) -> bool:
    port = MagicMock()
    port.get_ohlcv.return_value = hist
    with (
        patch.object(limit_reach, "_read_orders", return_value=[_ROW]),
        patch.object(limit_reach, "now_jst", return_value=now),
    ):
        return limit_reach._all_unreached("7203", ["LIM-1"], port)


def test_unreached_closed_bar_is_unreached():
    assert _all_unreached(_hist(high_today=990.0)) is True


def test_reached_closed_bar_is_not_unreached():
    assert _all_unreached(_hist(high_today=1001.0)) is False


def test_nan_bar_is_skipped_not_cancelled():
    # held_limit は NaN で例外を投げる。16:30 の側はそれを受けて取り消さない
    assert _all_unreached(_hist(high_today=float("nan"))) is False


def test_bar_not_closed_yet_is_skipped():
    assert _all_unreached(_hist(), now=datetime(2026, 12, 10, 15, 0, tzinfo=_JST)) is False


def test_empty_bars_are_skipped():
    assert _all_unreached(_hist().iloc[0:0]) is False


def test_closed_bar_reaches_limit_default_keeps_false_without_closed_bar():
    # 8:50 の側（既定）は、引けた足がまだ無い注文に今までどおり False を返す
    args = (_hist(), "jp", int(OrderSide.SELL), 1000.0, _ROW[1], _ROW[3], date(2026, 12, 10), _NOW)
    assert closed_bar_reaches_limit(*args) is False
    with pytest.raises(HeldLimitBarNotClosedError):
        closed_bar_reaches_limit(*args, require_closed_bar=True)
