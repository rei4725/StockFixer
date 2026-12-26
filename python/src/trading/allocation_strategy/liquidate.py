"""配分戦略(TQQQ/短期債)の紙の持ち高を1回だけ手放して現金にする（#3880）。

割合 0.2〜0.8 のどれでも最大の落ち込みが物差しの線（−35% 前後）を超えるため、核から外す。
手放した行は action="liquidate" で、TQQQ と短期債の株数を 0、現金を手放した時の評価額にする。
最新の行が手放した行（または株数が両方 0）なら何もしないので、2度流しても行は増えない。
値段か分割の記録が取れない回は手放さず None を返し、次の回に回す。
"""

import math
from dataclasses import asdict
from typing import Optional

from src.domain.ports import MarketDataPort
from src.trading.allocation_strategy.repository import insert_snapshot
from src.trading.allocation_strategy.split_check import holding_split_factor
from src.trading.allocation_strategy.types import AllocationSnapshot, RebalanceOutcome
from src.utils.logger import get_logger

logger = get_logger(__name__)

LIQUIDATE_ACTION = "liquidate"


def is_liquidated(snapshot: AllocationSnapshot) -> bool:
    """手放した後の行（action が liquidate か、株数が両方 0）なら True。"""
    return snapshot.action == LIQUIDATE_ACTION or (
        snapshot.tqqq_qty_after == 0 and snapshot.shy_qty_after == 0
    )


def _valid_price(price: float) -> bool:
    return math.isfinite(price) and price > 0


def liquidate_allocation(
    market_data_port: MarketDataPort,
    latest: Optional[AllocationSnapshot],
    tqqq_symbol: str,
    bond_symbol: str,
) -> Optional[RebalanceOutcome]:
    """最新の行の持ち高を、今の値段で全部手放した行を1行足す。手放さなかったら None。

    latest が None（建てていない）か、もう手放した後なら、値段を取らずに None を返す。
    株数は前の行の後に権利落ちした分割の比で直してから評価する（#3346 と同じ）。
    """
    if latest is None:
        logger.info("配分戦略: 記録が無いため手放すものは無い（建てもしない）")
        return None
    if is_liquidated(latest):
        logger.info("配分戦略: 手放し済み（%s）のため何もしない", latest.executed_at)
        return None

    tqqq_price = market_data_port.get_latest_price(tqqq_symbol)
    shy_price = market_data_port.get_latest_price(bond_symbol)
    if not _valid_price(tqqq_price) or not _valid_price(shy_price):
        logger.warning(
            "配分戦略: 価格取得失敗のため手放しを次の回に回す（tqqq_price=%s, shy_price=%s）",
            tqqq_price,
            shy_price,
        )
        return None

    tqqq_factor = holding_split_factor(market_data_port, tqqq_symbol, latest.executed_at)
    shy_factor = holding_split_factor(market_data_port, bond_symbol, latest.executed_at)
    if tqqq_factor is None or shy_factor is None:
        logger.warning("配分戦略: 分割の記録が取れないため手放しを次の回に回す")
        return None

    tqqq_qty_before = latest.tqqq_qty_after * tqqq_factor
    shy_qty_before = latest.shy_qty_after * shy_factor
    cash_before = latest.cash_after
    total_value = tqqq_qty_before * tqqq_price + shy_qty_before * shy_price + cash_before

    outcome = RebalanceOutcome(
        action=LIQUIDATE_ACTION,
        tqqq_price=tqqq_price,
        shy_price=shy_price,
        tqqq_qty_before=tqqq_qty_before,
        shy_qty_before=shy_qty_before,
        cash_before=cash_before,
        tqqq_qty_after=0.0,
        shy_qty_after=0.0,
        cash_after=total_value,
    )
    insert_snapshot(**asdict(outcome))
    logger.info("配分戦略: 持ち高を手放して現金にした（評価額 %.2f）", total_value)
    return outcome
