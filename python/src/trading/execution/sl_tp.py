"""SL/TP トリガーによる保有ポジションの強制クローズ。"""

import math
from typing import Any

import pandas as pd

from config.settings import DEFAULT_STOP_LOSS_PCT
from src.domain.ports import MarketDataPort, TradeDiffSink
from src.trading.brokers.base import BrokerBase, OrderSide, OrderType
from src.trading.brokers.paper.held_limit import HeldLimitBarNotClosedError
from src.trading.position_valuation import (
    coverable_short_qty,
    is_failed_short_row,
    sellable_long_qty,
)
from src.trading.risk_manager import RiskManager
from src.trading.types import TradingGateStatus
from src.utils.japan_time import now_jst
from src.utils.logger import get_logger
from src.utils.optimal_params_loader import OptimalParamsUnreadableError

from .held_bar_due import held_bar_should_be_closed
from .pending import PendingExits, _load_pending_exits, note_pending_skips
from .recording import _record_order, _recorder
from .rejection import _is_rejected
from .stats import (
    SL_TP_PARAMS_DEFAULT_STEP,
    OrderExecutionStats,
    note_exception,
    note_order,
    note_zero_qty_exit,
    start_zero_qty_exits,
)

logger = get_logger(__name__)


def _sl_tp_risk(
    broker: BrokerBase, market: str, symbol: str, stats: OrderExecutionStats
) -> RiskManager:
    """銘柄ごとの SL/TP の線を持つ RiskManager を返す。

    optimal_params.json が読めない日は、既定の損切りの線（#880 と同じ線）で SL だけ判定する（#1192）。
    """
    try:
        return RiskManager(broker, market, symbol)
    except OptimalParamsUnreadableError:
        logger.error(
            "[exec] %s: optimal_params.json が読めない。既定の損切りの線 %.2f%% で SL を判定する",
            symbol,
            DEFAULT_STOP_LOSS_PCT * 100,
            exc_info=True,
        )
        stats["errors"] += 1
        # どの保有を既定の線で判定したかを、記録で注文の失敗と見分けられるよう残す（#2548）
        note_exception(stats, symbol, SL_TP_PARAMS_DEFAULT_STEP)
        risk = RiskManager(broker, market)
        if DEFAULT_STOP_LOSS_PCT > 0:
            risk.stop_loss_pct = float(DEFAULT_STOP_LOSS_PCT)
        return risk


def _created_before_today(created_at: Any) -> bool:
    """注文が今日（JST）より前に出たか。今日の注文には引けた足がまだ無い（#2992）。"""
    if created_at is None:
        return False
    ts = pd.Timestamp(created_at)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")  # created_at の列は tz 無しの UTC
    return bool(ts.tz_convert("Asia/Tokyo").date() < now_jst().date())


def _held_limit_may_fill(
    broker: BrokerBase, symbol: str, pending: PendingExits, order_id: str, label: str
) -> bool:
    """指値の SELL が引けた足で届いていて 9:05 に約定しうるか。読めないときも True（#2992）。

    判定は紙の broker の held_limit_reached（9:05 の約定と同じ足と判定）に任せる。
    """
    order = pending.limit_sell_order(order_id)
    if order is None or not _created_before_today(order.created_at):
        return False
    # 有効な日の引けた足があるはずの注文は、足の欠けを届かないと読まない（#3029）
    require_closed_bar = held_bar_should_be_closed(
        order.predicted_at, order.created_at, now_jst().date()
    )
    try:
        reached = bool(
            getattr(broker, "held_limit_reached")(
                symbol,
                int(OrderSide.SELL),
                order.limit_price,
                order.market,
                order.predicted_at,
                order.created_at,
                require_closed_bar=require_closed_bar,
            )
        )
    except HeldLimitBarNotClosedError:
        logger.warning(
            "[exec] %s: 約定待ちの指値の SELL（%s）の有効な日の引けた足が足に無い。"
            "判定できないので取り消さず%sを飛ばす",
            symbol,
            order_id,
            label,
        )
        return True
    except Exception:
        logger.error(
            "[exec] %s: 約定待ちの指値の SELL（%s）が引けた足で届いたかを読めない。%sを飛ばす",
            symbol,
            order_id,
            label,
            exc_info=True,
        )
        return True
    if reached:
        logger.info(
            "[exec] %s: 約定待ちの指値の SELL（%s）は引けた足で届いており 9:05 に約定する。"
            "取り消さず%sを飛ばす",
            symbol,
            order_id,
            label,
        )
    return reached


def _cancel_pending_limit_sells(
    broker: BrokerBase, symbol: str, pending: PendingExits, label: str = "SL/TP の決済"
) -> bool:
    """紙の口座で約定待ちの SELL が指値だけなら取り消す。取り消せたら True を返す（#2969）。

    前の朝の指値の SELL は届かなければ 9:05 に失効するため、8:50 の損切りを飛ばすと保有が
    1日残る。成行が混じるとき・紙でないとき・取り消しが落ちたときは False で今までどおり飛ばす。
    予想の売りの道も同じ形で使う（#2981）。label はログに出す道の名前。
    注文が有効だった日の引けた足で指値に届いていれば、9:05 にその指値で約定するため
    取り消さず、足を読めないときも取り消さずに False で飛ばす（#2992）。
    """
    if broker.broker_name != "paper":
        return False
    order_ids = pending.limit_sell_ids(symbol)
    if not order_ids:
        return False
    if any(
        _held_limit_may_fill(broker, symbol, pending, order_id, label) for order_id in order_ids
    ):
        return False
    try:
        for order_id in order_ids:
            broker.cancel_order(order_id)
    except Exception:
        logger.error(
            "[exec] %s: 約定待ちの指値の SELL を取り消せない。%sを飛ばす",
            symbol,
            label,
            exc_info=True,
        )
        return False
    logger.info(
        "[exec] %s: %sのため約定待ちの指値の SELL を取り消した: %s",
        symbol,
        label,
        list(order_ids),
    )
    return True


def _check_sl_tp_exits(
    broker: BrokerBase,
    market: str,
    mode: str,
    market_data: MarketDataPort | None,
    stats: OrderExecutionStats,
    trade_diff_sink: TradeDiffSink,
) -> set[str]:
    """保有ポジションを走査し SL/TP トリガーで成行の決済を発行する。

    買い持ちは成行売り、空売りは SHORT_COVER の成行で返済する（#1120）。

    Returns:
        SL/TP が発動して決済の注文を出した銘柄コードのセット。
        呼び出し元は prediction ベースの売りシグナルから除外する。
    """
    triggered: set[str] = set()
    record = _recorder(_record_order, stats)  # 記録の失敗でも売りは出たものとして除外する (#1104)
    # 空売りの保有を読めない日は0件として黙って進めず、買い持ちを決済した後に上へ出す（#1451・#1567）
    short_positions: list[dict[str, Any]] = []
    short_read_error: Exception | None = None
    try:
        short_positions = broker.get_short_positions()
    except Exception as exc:
        logger.error("[exec] 空売りの保有を読めない。買い持ちの判定の後に失敗にする", exc_info=True)
        short_read_error = exc
    exits = [(pos, False) for pos in broker.get_positions()]
    exits += [(pos, True) for pos in short_positions]
    # 保有の一覧を読めた後に空の一覧を置く。読めずに落ちた朝は None のまま（#2846）
    unevaluable = stats.get("sl_tp_unevaluable_symbols")
    if unevaluable is None:
        unevaluable = []
        stats["sl_tp_unevaluable_symbols"] = unevaluable
    start_zero_qty_exits(stats)  # 保有を読めた朝だけ [] にする（#2901）
    pending = _load_pending_exits(broker)
    pending_skipped: list[str] = []
    for pos, is_short in exits:
        symbol = str(pos.get("symbol", "")).replace(".T", "")
        try:
            # 空売りは約定待ちの SHORT（仮登録）の分を返済しない（#1225）
            # 買い持ちは返済の注文で拘束された分を売らない（#1764）
            qty = coverable_short_qty(pos) if is_short else sellable_long_qty(pos)
            avg_price = float(pos.get("avg_short_price" if is_short else "avg_price") or 0.0)
            current_price = float(pos.get("current_price") or 0.0)
            if is_short and is_failed_short_row(pos):
                # 返済は出さないが、約定待ちだけの空売りと違い判定できない保有として知らせる（#1601）
                logger.warning("[exec] %s: 空売りの行の処理が落ち SL/TP を評価できない", symbol)
                unevaluable.append(symbol)
                continue
            if qty <= 0:
                # 全株が注文で拘束された保有を記録に残す（#2901）
                note_zero_qty_exit(stats, symbol, "sl_tp", pos, is_short=is_short)
                continue
            if not all(math.isfinite(p) and p > 0 for p in (avg_price, current_price)):
                # 現在値か買値が取れない保有を損益0として素通りさせない（#844・#1380）
                logger.warning(
                    "[exec] %s: 現在値か買値が取れず SL/TP を評価できない（%d株）", symbol, qty
                )
                # 売らずに飛ばすが、完了の知らせで分かるように数と銘柄を残す（#1296）
                unevaluable.append(symbol)
                continue

            risk = _sl_tp_risk(broker, market, symbol, stats)
            if is_short:
                sl_triggered, tp_triggered, reason = risk.check_sl_tp(
                    avg_price, current_price, is_short=True
                )
            else:
                sl_triggered, tp_triggered, reason = risk.check_sl_tp(avg_price, current_price)
            if not sl_triggered and not tp_triggered:
                continue

            side = OrderSide.SHORT_COVER if is_short else OrderSide.SELL
            if pending.has(symbol, side) and (
                is_short or not _cancel_pending_limit_sells(broker, symbol, pending)
            ):
                pending_skipped.append(symbol)
                continue
        except Exception:
            # 1銘柄の失敗で残りの保有の損切りを止めない（#1567）
            logger.error("[exec] %s: SL/TP の判定に失敗。次の保有へ進む", symbol, exc_info=True)
            stats["errors"] += 1
            note_exception(stats, symbol, "sl_tp_check")
            continue
        try:
            # 損失の止めは約定を優先する。流動性の判定による指値は窓を開けた日に失効するため使わない（#881）
            order_type, order_price, order_session = OrderType.MARKET, 0.0, "open"
            result = broker.send_order(
                symbol,
                side,
                qty,
                price=order_price,
                order_type=order_type,
            )
            record(
                market=market,
                predicted_at="",
                symbol=symbol,
                side=side,
                qty=qty,
                signal_price=current_price,
                order_price=order_price,
                order_type=order_type,
                order_result=result,
                broker=broker,
                mode=mode,
                order_session=order_session,
                trade_diff_sink=trade_diff_sink,
            )
            if _is_rejected(result):
                # 断られた損切りを売ったと数えず、予想の売りの候補にも残す（#2279）
                logger.error(
                    "[exec] SL/TP の決済が断られた (%s): status=%s reason_code=%s message=%s",
                    symbol,
                    result.get("status"),
                    result.get("reason_code"),
                    result.get("message"),
                )
                stats["errors"] += 1
                stats.setdefault("sl_tp_rejected_symbols", []).append(symbol)
                continue
            logger.info(
                "[exec] SL/TP発動 → %s: %s %d株 @ %.1f (%s)",
                "成行の空売り返済" if is_short else "成行売り",
                symbol,
                qty,
                current_price,
                reason,
            )
            note_order(stats, symbol, side, qty, order_type, order_price)
            stats["total_turnover"] += current_price * qty
            triggered.add(symbol)
        except Exception:
            logger.error("[exec] SL/TP売り注文エラー (%s)", symbol, exc_info=True)
            stats["errors"] += 1
            note_exception(stats, symbol, "sl_tp_order")

    note_pending_skips(stats, "SL/TP", "sl_tp", pending_skipped)
    if short_read_error is not None:
        raise short_read_error
    return triggered


def _sl_tp_exits_only(
    broker: BrokerBase,
    market: str,
    mode: str,
    market_data: MarketDataPort | None,
    stats: OrderExecutionStats,
    trade_diff_sink: TradeDiffSink,
    gate_status: TradingGateStatus,
) -> None:
    """予測を使えない日に、当日の損失を stats に載せて SL/TP の決済だけ行う（#1049・#932）。"""
    stats.update(
        {
            "daily_loss": gate_status.daily_loss,
            "daily_loss_limit": gate_status.daily_loss_limit,
        }
    )
    _check_sl_tp_exits(broker, market, mode, market_data, stats, trade_diff_sink)
