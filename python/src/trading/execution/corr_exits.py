"""
相関ゲートで、同じ回に全株を売る保有を外す部品（#3816・#2396）

8:50 の道（runner.py）が使い、16:30 の道（#3817）も使える。線の値と窓の日数はここで決めない。
"""

from typing import Any, Collection

from src.trading.position_valuation import sellable_long_qty
from src.utils.logger import get_logger

from .pending import PendingExits

logger = get_logger(__name__)


def exclude_exiting(held: Collection[str], exiting: Collection[str]) -> list[str]:
    """保有（約定待ちの BUY を含む）から、同じ回に全株の売りを出した銘柄を外して並べて返す。"""
    exiting_set = set(exiting)
    return sorted(s for s in set(held) if s not in exiting_set)


def pending_market_exits(broker: Any, pending: Any) -> set[str]:
    """紙の口座で、拘束の無い全株に約定待ちの成行 SELL が付いた保有の銘柄コードを返す（#3831）。

    8:50 より前に出た同じ朝のホライズン決済と前の晩の 16:30 のルールの売りは、9:05 に
    約定する。指値だけ・一部の株だけの約定待ちと、紙でない口座の保有は外さない。
    保有を読めないときは何も外さない（今までどおり数える）。
    """
    if getattr(broker, "broker_name", None) != "paper" or not isinstance(pending, PendingExits):
        return set()
    if not pending.market_sell_qty:
        return set()
    try:
        positions = broker.get_positions()
    except Exception:
        logger.error("[exec] 保有を読めない。約定待ちの成行 SELL の保有も数える", exc_info=True)
        return set()
    codes: set[str] = set()
    for pos in positions:
        code = str(pos.get("symbol", "")).replace(".T", "")
        qty = sellable_long_qty(pos)
        if qty > 0 and pending.market_sell_qty.get(code, 0) >= qty:
            codes.add(code)
    return codes
