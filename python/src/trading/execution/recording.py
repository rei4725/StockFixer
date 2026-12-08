"""注文結果の記録と live 約定差分の同期。"""

import uuid
from collections.abc import Callable
from datetime import date, timedelta
from typing import Any

from config.settings import MIN_CHANGE_RATIO
from src.domain.jp_market_holidays import is_jp_business_day
from src.domain.ports import OrderRunSink, TradeDiffSink
from src.domain.types import OrderRunSummary, TradeDiffRecord
from src.trading.brokers.base import BrokerBase, OrderSide, OrderType
from src.utils.db import db_connection
from src.utils.japan_time import now_jst
from src.utils.logger import get_logger

from .rejection import _is_rejected
from .stats import OrderExecutionStats, note_exception

logger = get_logger(__name__)


class OrderCancelledAfterRecordError(RuntimeError):
    """期限を書けず、出した新規の注文を取り消したことを示す（#2535）。原因は __cause__ に持つ。"""


def _nth_business_day(order_day: date, horizon: int) -> date:
    """発注日を1日目として horizon 番目の東証の営業日を返す（horizon 1 は発注日）。

    発注日が休場日なら、約定する次の営業日を1日目にする (#1131)。
    """
    day = order_day
    while not is_jp_business_day(day):
        day += timedelta(days=1)
    for _ in range(horizon - 1):
        day += timedelta(days=1)
        while not is_jp_business_day(day):
            day += timedelta(days=1)
    return day


def _link_paper_order_metadata(
    order_id: str,
    market: str,
    predicted_at: str,
    signal_price: float,
    horizon: int | None = None,
    target_exit_date: str | None = None,
) -> None:
    with db_connection() as con:
        con.execute(
            """
            UPDATE paper_orders
            SET market = %s, predicted_at = %s, signal_price = %s,
                horizon = %s, target_exit_date = %s
            WHERE order_id = %s
            """,
            [market, predicted_at, signal_price, horizon, target_exit_date, order_id],
        )


def _sync_live_execution_diffs(broker: BrokerBase, trade_diff_sink: TradeDiffSink) -> None:
    """約定済みで約定値のある注文だけ、約定値を paper_real_diff に書く。

    get_orders の price は注文の値段なので使わず、fill_price（約定の明細から
    数量で加重した約定値）を書く。未約定・取消で約定の無い注文は書かない (#952)。
    発注の直後と約定の後に何度も呼ばれるので、行にもう実口座の約定値 real_price が
    あれば書き直さず、約定値を1回だけ書く (#1758)。
    """
    for order in broker.get_orders():
        order_id = str(order.get("order_id") or "")
        fill_price = order.get("fill_price")
        if not order_id or order.get("filled") is not True or fill_price in (None, ""):
            continue
        try:
            actual_price = float(fill_price)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if actual_price <= 0:
            continue

        with db_connection() as con:
            row = con.execute(
                """
                SELECT market, symbol, predicted_at, side, signal_price, real_price
                FROM paper_real_diff
                WHERE real_order_id = %s
                """,
                [order_id],
            ).fetchone()
        if row is None or row[5] is not None:
            continue

        trade_diff_sink.record(
            TradeDiffRecord(
                market=str(row[0]),
                symbol=str(row[1]),
                predicted_at=str(row[2]),
                side=int(row[3]),
                signal_price=float(row[4] or 0.0),
                mode="live",
                order_id=order_id,
                actual_price=actual_price,
            )
        )


def _record_order(
    market: str,
    predicted_at: str,
    symbol: str,
    side: OrderSide,
    qty: int,
    signal_price: float,
    order_price: float,
    order_type: OrderType,
    order_result: dict[str, Any],
    broker: BrokerBase,
    mode: str,
    *,
    trade_diff_sink: TradeDiffSink,
    order_session: str = "open",
    split_ratio: float = 1.0,
    horizon: int | None = None,
) -> None:
    """注文結果に付随するメタデータ（paper_orders 補完・paper/real diff）を記録する。

    実際の注文行そのものは broker.send_order() が記録する
    （PaperBroker は paper_orders、KabuBroker は Kabu Station 側）。
    ここでは PaperBroker が書いた paper_orders 行に predicted_at/signal_price/
    horizon/target_exit_date を補完し（mode=="paper" のみ）、paper/real 価格差分
    （paper_real_diff）を記録する（#586: かつて存在しない `orders` テーブルへの
    INSERT がここにあり、例外で以下の処理全体が握りつぶされていた）。
    """
    if _is_rejected(order_result):
        # 断りは約定の差にも追跡件数にも入れず、同じ鍵の前の注文番号を上書きしない (#2333)
        logger.warning(
            "[exec] 断られた注文は記録しない (%s): status=%s order_id=%s",
            symbol,
            order_result.get("status"),
            order_result.get("order_id"),
        )
        return
    order_id = str(order_result.get("order_id", ""))
    if mode == "paper" and order_id:
        target_exit_date: str | None = None
        if horizon is not None and side in (OrderSide.BUY, OrderSide.SHORT):
            # 保有の最後の JST の日（発注日を1日目とする horizon 番目の東証の営業日。
            # 休場日の発注は次の営業日を1日目にする）。決済はその次の日の朝 (#949, #1119, #1131)
            target_exit_date = _nth_business_day(now_jst().date(), horizon).isoformat()
        try:
            _link_paper_order_metadata(
                order_id, market, predicted_at, signal_price, horizon, target_exit_date
            )
        except Exception as exc:
            if side in (OrderSide.BUY, OrderSide.SHORT):
                # 期限の無い保有を残さないよう、期限を書けない新規の注文は取り消す (#1104)
                logger.error("[exec] 注文の期限を書けず取り消す: order_id=%s", order_id)
                broker.cancel_order(order_id)
                raise OrderCancelledAfterRecordError(order_id) from exc
            raise

    fill_price_raw = order_result.get("fill_price")
    fill_price = float(fill_price_raw) if isinstance(fill_price_raw, (int, float)) else None

    trade_diff_sink.record(
        TradeDiffRecord(
            market=market,
            symbol=symbol,
            predicted_at=predicted_at,
            side=int(side),
            signal_price=signal_price,
            mode=mode,
            order_id=order_id,
            actual_price=fill_price,
            order_session=order_session,
            split_ratio=split_ratio,
        )
    )


def _recorder(record: Callable[..., None], stats: OrderExecutionStats) -> Callable[..., None]:
    """send_order が通った後の付帯の記録を、失敗しても数えを止めない形で包む（#1104）。

    注文はもう出ているため、記録の失敗で呼び出し元の数え（保有の上限・SL/TP の除外）を
    止めない。失敗は order_id を添えて ERROR に出し、errors に数え、銘柄を
    order_exception_symbols に step つきで残す（#2535）。
    record は呼び出し元のモジュールの _record_order（テストが差し替える名前）を渡す。
    """

    def _record_after_send(**kwargs: Any) -> None:
        try:
            record(**kwargs)
        except Exception as exc:
            logger.error(
                "[exec] 注文は出たが付帯の記録に失敗 (%s order_id=%s)",
                kwargs["symbol"],
                kwargs["order_result"].get("order_id", ""),
                exc_info=True,
            )
            stats["errors"] += 1
            # 銘柄を results/orders に残す。取り消した新規は別の step にする (#2535)
            cancelled = isinstance(exc, OrderCancelledAfterRecordError)
            step = "record_cancelled" if cancelled else "record_after_send"
            note_exception(stats, kwargs["symbol"], step)

    return _record_after_send


def save_order_run_summary(
    order_run_sink: OrderRunSink, stats: OrderExecutionStats, *, market: str, mode: str
) -> None:
    """発注サマリーを保存する（R-214。#2859 で runner から移した）。落ちても ERROR を出して続ける。"""
    try:
        order_run_sink.save(
            OrderRunSummary(
                run_id=str(uuid.uuid4())[:12],
                market=market,
                mode=mode,
                buy_orders=stats["buy_orders"],
                sell_orders=stats["sell_orders"],
                short_orders=stats["short_orders"],
                skipped=stats["skipped"],
                skipped_min_change=stats["skipped_min_change"],
                total_turnover=stats["total_turnover"],
                min_change_ratio=MIN_CHANGE_RATIO,
            )
        )
    except Exception:
        logger.error("[exec] order_run_summary 保存失敗", exc_info=True)
