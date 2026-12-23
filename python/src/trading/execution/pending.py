"""約定待ちの決済の確かめ — 同じ銘柄に2本目の決済を出さない（#1117）。

get_positions は約定前の SELL を引かないため、前の回（16:30 のルールの道など）の
約定待ちを見ずに売ると二重の決済になる。ホライズン決済も同じ読み取りを使う（#1168）。
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from src.trading.brokers.base import BrokerBase, OrderSide, OrderType
from src.utils.db import db_connection
from src.utils.logger import get_logger

from .stats import OrderExecutionStats

logger = get_logger(__name__)


@dataclass(frozen=True)
class PendingLimitSell:
    """約定待ちの指値の SELL の、引けた足での判定に使う値（#2992）。"""

    order_id: str
    market: str | None
    predicted_at: Any
    created_at: Any
    limit_price: float


@dataclass(frozen=True)
class PendingExits:
    """約定待ちの SELL と SHORT_COVER がある銘柄コード。"""

    sells: frozenset[str] = field(default_factory=frozenset)
    covers: frozenset[str] = field(default_factory=frozenset)
    # 約定待ちの SELL が指値だけの銘柄と、その注文番号（紙だけが埋める。#2969）
    limit_only_sells: Mapping[str, tuple[str, ...]] = field(default_factory=dict, hash=False)
    # 指値だけの SELL の注文番号ごとの値（紙だけが埋める。#2992）
    limit_sell_orders: Mapping[str, PendingLimitSell] = field(default_factory=dict, hash=False)
    # 約定待ちの成行の SELL の株数の合計（紙だけが埋める。相関ゲートで外す保有に使う、#3831）
    market_sell_qty: Mapping[str, int] = field(default_factory=dict, hash=False)

    def has(self, symbol: str, side: OrderSide) -> bool:
        symbols = self.covers if side == OrderSide.SHORT_COVER else self.sells
        return symbol.replace(".T", "") in symbols

    def limit_sell_ids(self, symbol: str) -> tuple[str, ...]:
        """約定待ちの SELL が指値だけなら、その注文番号を返す。成行が混じれば空を返す。"""
        return tuple(self.limit_only_sells.get(symbol.replace(".T", ""), ()))

    def limit_sell_order(self, order_id: str) -> PendingLimitSell | None:
        """指値の SELL の判定に使う値を返す。読んでいなければ None。"""
        return self.limit_sell_orders.get(order_id)


def _load_pending_exits(broker: BrokerBase) -> PendingExits:
    """約定待ちの決済の銘柄を読む。

    紙は paper_orders から読む。ほかの Broker は get_pending_sell_symbols を持てば
    それで約定待ちの SELL を読み（#1521）、持たなければ空を返す。読めないときは
    紙と同じく重ねの確かめなしで続け、決済は出す。
    """
    if broker.broker_name == "paper":
        return _read_pending_exits()
    reader = getattr(broker, "get_pending_sell_symbols", None)
    if reader is None:
        return PendingExits()
    try:
        sells = frozenset(str(s).replace(".T", "") for s in reader())
    except Exception:
        logger.error("[exec] 約定待ちの決済を読めない（重ねの確かめなしで続ける）", exc_info=True)
        return PendingExits()
    return PendingExits(sells=sells)


def _read_pending_exits() -> PendingExits:
    """paper_orders から約定待ちの決済の銘柄を読む（紙の保有だけを扱う道が直接呼ぶ。#1168）。"""
    try:
        with db_connection() as con:
            rows = con.execute(
                "SELECT symbol, side, order_id, order_type, market, predicted_at, created_at, "
                "price, qty FROM paper_orders WHERE status = 'pending' AND side IN (%s, %s)",
                [int(OrderSide.SELL), int(OrderSide.SHORT_COVER)],
            ).fetchall()
    except Exception:
        logger.error("[exec] 約定待ちの決済を読めない（重ねの確かめなしで続ける）", exc_info=True)
        return PendingExits()
    sells = frozenset(str(r[0]) for r in rows if int(r[1]) == int(OrderSide.SELL))
    covers = frozenset(str(r[0]) for r in rows if int(r[1]) == int(OrderSide.SHORT_COVER))
    limit_only = _limit_only_sells(rows)
    limit_ids = {order_id for ids in limit_only.values() for order_id in ids}
    orders = {
        str(r[2]): PendingLimitSell(
            order_id=str(r[2]),
            market=None if r[4] is None else str(r[4]),
            predicted_at=r[5],
            created_at=r[6],
            limit_price=float(r[7] or 0.0),
        )
        for r in rows
        if str(r[2]) in limit_ids
    }
    return PendingExits(
        sells=sells,
        covers=covers,
        limit_only_sells=limit_only,
        limit_sell_orders=orders,
        market_sell_qty=_market_sell_qty(rows),
    )


def _market_sell_qty(rows: Sequence[Sequence[Any]]) -> dict[str, int]:
    """約定待ちの成行の SELL の株数を銘柄ごとに足す。型か株数の無い行は数えない（#3831）。"""
    totals: dict[str, int] = {}
    for row in rows:
        if len(row) < 9 or int(row[1]) != int(OrderSide.SELL):
            continue
        if row[3] is None or int(row[3]) != int(OrderType.MARKET):
            continue
        symbol = str(row[0])
        totals[symbol] = totals.get(symbol, 0) + int(row[8] or 0)
    return totals


def _limit_only_sells(rows: Sequence[Sequence[Any]]) -> dict[str, tuple[str, ...]]:
    """約定待ちの SELL が指値だけの銘柄の注文番号を集める。成行や型の無い行が混じる銘柄は除く。"""
    limit_ids: dict[str, list[str]] = {}
    other: set[str] = set()
    for symbol, side, order_id, order_type, *_ in rows:
        if int(side) != int(OrderSide.SELL):
            continue
        if order_type is not None and int(order_type) == int(OrderType.LIMIT):
            limit_ids.setdefault(str(symbol), []).append(str(order_id))
        else:
            other.add(str(symbol))
    return {s: tuple(ids) for s, ids in limit_ids.items() if s not in other}


def note_pending_skips(
    stats: OrderExecutionStats, label: str, step: str, skipped: list[str]
) -> None:
    """8:50 の道で約定待ちのため飛ばした決済をログに出し、step つきで stats に積む（#2888）。

    走査に入った道が呼ぶので、飛ばしが無くても空の一覧を置き、走査に入らなかった朝の
    None と分ける。判定と数（skipped・errors）には使わない。
    """
    _log_pending_skips(label, skipped)
    rows = stats.get("pending_exit_skipped_symbols")
    if rows is None:
        rows = []
        stats["pending_exit_skipped_symbols"] = rows
    rows.extend({"symbol": str(symbol), "step": step} for symbol in skipped)


def _log_pending_skips(label: str, skipped: list[str]) -> None:
    """約定待ちのため決済を飛ばした件数を出す。"""
    if skipped:
        logger.info(
            "[exec] %s: 約定待ちの決済があるため %d 件をスキップ: %s",
            label,
            len(skipped),
            skipped,
        )
