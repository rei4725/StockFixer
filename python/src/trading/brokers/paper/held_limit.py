"""据え置いた指値が、注文が有効だった日の引けた足で届いたかを見る（#2992）

9:05 の約定（paper_broker.settle_pending_orders）と同じ held_limit_bar_position と
limit_fill_price で判定する。8:50 の取り消しの前の確かめが使い、16:30 の道からも呼べる。
"""

import math
from datetime import date, datetime
from typing import Any

import pandas as pd

from src.trading.brokers.paper.bar_timing import held_limit_bar_position, parse_predicted_date
from src.trading.brokers.paper.fill import limit_fill_price


class HeldLimitBarUnreadableError(ValueError):
    """引けた足を読めず、指値に届いたかを判定できない。"""


def closed_bar_reaches_limit(
    hist: pd.DataFrame,
    market: str | None,
    side: int,
    limit_price: float,
    predicted_at: Any,
    created_at: Any,
    today: date,
    now: datetime,
) -> bool:
    """注文が有効だった日の引けた足で指値に届いていれば True を返す。

    引けた足がまだ無い注文（今日の足で判定する注文）と us の注文は False を返す。
    足が空、または引けた足の高値・安値・始値が NaN のときは HeldLimitBarUnreadableError を投げる。
    """
    if market == "us":
        return False
    if hist.empty:
        raise HeldLimitBarUnreadableError("足が空")
    pos = held_limit_bar_position(hist, parse_predicted_date(predicted_at), created_at, today, now)
    if pos is None:
        return False
    row = hist.iloc[pos]
    open_price, high_price, low_price = (float(row[c]) for c in ("Open", "High", "Low"))
    if any(math.isnan(p) for p in (open_price, high_price, low_price)):
        raise HeldLimitBarUnreadableError("引けた足の OHLC が NaN")
    return limit_fill_price(side, float(limit_price), open_price, high_price, low_price) is not None
