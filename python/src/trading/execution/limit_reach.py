"""16:30 のルールの売りの前に、届かなかった朝の指値の SELL を取り消す（#2993）。

紙の 9:05 は場中の足で指値に届かなければ pending に据え置き、翌営業日の 9:05 に注文の日の
引けた足で判定して、届かなければ失効させる（#2108）。16:30 には注文の日の足が引けているので、
翌朝の判定と同じ足と同じ値で届いたかを先に見て、届いていなければ取り消してルールの売りを出す。
"""

from collections.abc import Sequence
from datetime import timedelta
from typing import Any

from src.trading.brokers.base import BrokerBase, OrderSide
from src.trading.brokers.paper.held_limit import (
    HeldLimitBarUnreadableError,
    closed_bar_reaches_limit,
    split_adjusted_limit,
)
from src.utils.db import db_connection
from src.utils.japan_time import now_jst
from src.utils.logger import get_logger

from .pending import PendingExits
from .sl_tp import _cancel_pending_limit_sells

logger = get_logger(__name__)

_RULE_SELL_LABEL = "ルールの売り"


def cancel_unreached_limit_sells(
    broker: BrokerBase,
    symbol: str,
    pending: PendingExits,
    market: str,
    market_data: Any,
) -> bool:
    """約定待ちの SELL が指値だけで、どれも注文の日の引けた足で届いていなければ取り消す。

    取り消せたら True を返す。紙でない・us・成行が混じる・足を読めない・足が引けていない・
    どれかが届いた・取り消しが落ちたときは False で、呼び手は今までどおり飛ばす。
    """
    if broker.broker_name != "paper" or market == "us" or market_data is None:
        return False
    order_ids = pending.limit_sell_ids(symbol)
    if not order_ids:
        return False
    code = symbol.replace(".T", "")
    try:
        if not _all_unreached(code, order_ids, market_data):
            return False
    except Exception:
        logger.error(
            "[exec] %s: 指値の SELL が引けた足で届いたかを見られない。%sを飛ばす",
            code,
            _RULE_SELL_LABEL,
            exc_info=True,
        )
        return False
    logger.info(
        "[exec] %s: 約定待ちの指値の SELL は注文の日の引けた足で届いていない: %s",
        code,
        list(order_ids),
    )
    return _cancel_pending_limit_sells(broker, code, pending, label=_RULE_SELL_LABEL)


def _all_unreached(code: str, order_ids: Sequence[str], market_data: Any) -> bool:
    """注文ごとに、翌朝の約定の回が使う引けた足で指値に届かないかを見る。"""
    rows = _read_orders(order_ids)
    if len(rows) != len(order_ids):
        return False
    hist = market_data.get_ohlcv(f"{code}.T", "2d")
    if hist is None or hist.empty:
        return False
    now = now_jst()
    # 翌営業日の 9:05 の判定と同じく、今日より前の日として今日の引けた足を選ばせる
    next_day = now.date() + timedelta(days=1)
    for order_id, predicted_at, limit_price, created_at in rows:
        if limit_price is None:
            return False
        try:
            # 8:50 と 9:05 と同じく、指値を注文の後の分割で直す（#3361）
            adjusted = split_adjusted_limit(market_data, code, float(limit_price), created_at, hist)
            reached = closed_bar_reaches_limit(
                hist,
                None,
                int(OrderSide.SELL),
                adjusted,
                predicted_at,
                created_at,
                next_day,
                now,
                require_closed_bar=True,
            )
        except HeldLimitBarUnreadableError as exc:
            # 足が引けていない・NaN の足・直せない分割は届かないと見えるため、
            # 判定できないとして飛ばす（#3009、#3361）
            logger.info("[exec] %s: 注文 %s は引けた足で判定できない: %s", code, order_id, exc)
            return False
        if reached:
            return False
    return True


def _read_orders(order_ids: Sequence[str]) -> list[tuple[Any, ...]]:
    """約定待ちの指値の注文の行（注文番号・予想の時刻・指値・出した時刻）を読む。"""
    with db_connection() as con:
        rows = con.execute(
            "SELECT order_id, predicted_at, price, created_at FROM paper_orders "
            "WHERE status = 'pending' AND order_id = ANY(%s)",
            [list(order_ids)],
        ).fetchall()
    return [tuple(r) for r in rows]
