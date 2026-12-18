"""据え置いた指値が、注文が有効だった日の引けた足で届いたかを見る（#2992）

9:05 の約定（paper_broker.settle_pending_orders）と同じ held_limit_bar_position と
limit_fill_price で判定する。8:50 の取り消しの前の確かめが使い、16:30 の道からも呼べる。
判定に渡す指値は、両方の道とも split_adjusted_limit で注文の後の分割に直す（#3361）。
"""

import math
from datetime import date, datetime
from typing import Any

import pandas as pd

from src.domain.ports import MarketDataPort
from src.trading.brokers.paper import split_adjust as sa
from src.trading.brokers.paper.bar_timing import held_limit_bar_position, parse_predicted_date
from src.trading.brokers.paper.fill import limit_fill_price
from src.utils.logger import get_logger

logger = get_logger(__name__)


class HeldLimitBarUnreadableError(ValueError):
    """引けた足を読めず、指値に届いたかを判定できない。"""


class HeldLimitBarNotClosedError(HeldLimitBarUnreadableError):
    """判定に使う引けた足がまだ無い（require_closed_bar のときだけ投げる）。"""


def closed_bar_reaches_limit(
    hist: pd.DataFrame,
    market: str | None,
    side: int,
    limit_price: float,
    predicted_at: Any,
    created_at: Any,
    today: date,
    now: datetime,
    *,
    require_closed_bar: bool = False,
) -> bool:
    """注文が有効だった日の引けた足で指値に届いていれば True を返す。

    引けた足がまだ無い注文（今日の足で判定する注文）と us の注文は False を返す。
    require_closed_bar のときは、引けた足がまだ無い注文に HeldLimitBarNotClosedError を投げる
    （16:30 の取り消しの前の確かめが、届かないと読み違えて取り消さないため。#3009）。
    足が空、または引けた足の高値・安値・始値が NaN のときは HeldLimitBarUnreadableError を投げる。
    """
    if market == "us":
        return False
    if hist.empty:
        raise HeldLimitBarUnreadableError("足が空")
    pos = held_limit_bar_position(hist, parse_predicted_date(predicted_at), created_at, today, now)
    if pos is None:
        if require_closed_bar:
            raise HeldLimitBarNotClosedError("引けた足がまだ無い")
        return False
    row = hist.iloc[pos]
    open_price, high_price, low_price = (float(row[c]) for c in ("Open", "High", "Low"))
    if any(math.isnan(p) for p in (open_price, high_price, low_price)):
        raise HeldLimitBarUnreadableError("引けた足の OHLC が NaN")
    return limit_fill_price(side, float(limit_price), open_price, high_price, low_price) is not None


def split_adjusted_limit(
    market_data: MarketDataPort,
    symbol: str,
    limit_price: float,
    created_at: Any,
    hist: pd.DataFrame,
) -> float:
    """判定に渡す指値を、9:05 の約定と同じく注文の後に権利落ちした分割の比で直す（#3361）。

    split_adjust の adjust_order_for_splits と同じ順で見る。分割の記録か段差を見る足が取れず、指値と
    足の最後の終値の比が分割の比ほど違うとき、または注文の後に記録待ちの分割の段差があるときは
    HeldLimitBarUnreadableError を投げ、呼び手の「判定できない」（取り消さない）の枝に寄せる。
    """
    sym = symbol.replace(".T", "")
    splits = sa.fetch_splits(market_data, sym)
    factor = sa.split_factor_since(splits, created_at)
    if factor == 1.0:
        steps = sa.pending_split_after(market_data, sym, created_at, splits)
        if steps:
            raise HeldLimitBarUnreadableError(f"注文の後に記録待ちの分割の段差がある: {steps}")
        if steps is not None:
            return float(limit_price)
    if factor is None or factor == 1.0:
        # 分割の記録が取れないか、段差を見る足を読めない（#3565）
        ref = _last_close(hist)
        if ref is not None and sa.looks_like_split_gap(float(limit_price), ref):
            logger.warning(
                f"[paper] {sym}: 分割の記録か段差を見る足が取れず、指値と足の最後の終値の比が"
                "分割の比ほど違うため判定しない"
            )
            raise HeldLimitBarUnreadableError(
                "分割の記録か段差を見る足が取れず、指値と足の比が分割の比ほど違う"
            )
        return float(limit_price)
    return float(limit_price) / factor


def _last_close(hist: pd.DataFrame) -> float | None:
    """足の最後の NaN でない終値。読めなければ None"""
    if hist.empty or "Close" not in hist.columns:
        return None
    closes = pd.to_numeric(hist["Close"], errors="coerce").dropna()
    return None if closes.empty else float(closes.iloc[-1])
