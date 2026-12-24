"""
run_order_steps の段（決済シグナル・新規買い・ショートサイド）の本体（#3813）

runner.py の run_order_steps から、動きを変えずに段ごとに移した。テストが runner の名前を
差し替える読み込み（設定の値・予測の読み・約定待ちの読みなど）は runner に残し、ここへは値で渡す。
"""

from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

from src.trading.brokers.base import BrokerBase, OrderSide, OrderType
from src.trading.position_valuation import coverable_short_qty, sellable_long_qty
from src.trading.risk_manager import RiskManager
from src.trading.types import CorrelationGateResult, TradingGateStatus
from src.utils.logger import get_logger

from .corr_exits import exclude_exiting
from .entry_gates import _stopped_buy_key
from .entry_sizing import _sized_entry_qty, _skip_small_change
from .params import _SPLIT_LOW_CONFIDENCE, _calc_split_ratio
from .pending import PendingExits, note_pending_skips
from .selection import _cap_per_run, _compute_ml_exit_signals, _select_buy_signals
from .sl_tp import _cancel_pending_limit_sells
from .stats import (
    OrderExecutionStats,
    count_skip,
    note_exception,
    note_order,
    note_stopped_buy,
    note_zero_qty_exit,
    start_stopped_buys,
    start_zero_qty,
    start_zero_qty_exits,
)

# 段のログは移す前と同じく runner の名で出す（ログの logger の名を変えない、#3813）
logger = get_logger("src.trading.execution.runner")

SendFn = Callable[..., Any]


@dataclass
class OrderRunInputs:
    """SL/TP より前の手順で読んだ、段の間で渡す値。"""

    predictions: pd.DataFrame
    held_symbols: set[str]
    held_or_pending: set[str]
    gate_status: TradingGateStatus
    corr_gate: CorrelationGateResult
    risk: RiskManager
    lot: int
    risk_allowed: bool
    entry_error: Exception | None


def run_exit_sells(
    inputs: OrderRunInputs,
    broker: BrokerBase,
    stats: OrderExecutionStats,
    send: SendFn,
    sl_tp_triggered: set[str],
    exit_model: Any,
    load_pending: Callable[[], PendingExits],
    exited: set[str],
) -> PendingExits:
    """保有株で売りシグナル・ML エグジットのシグナルが出ているものをクローズし、約定待ちを返す。

    成行で全株の売りを出した銘柄を exited に足す（相関ゲートで数えない、#2396）。
    指値の売りは届かず残りうるので足さない（#3862）。
    """
    predictions, held_symbols = inputs.predictions, inputs.held_symbols
    held_predictions = predictions[predictions["symbol"].isin(held_symbols)]
    ml_exit_symbols: set[str] = (
        _compute_ml_exit_signals(held_predictions, exit_model) if exit_model is not None else set()
    )

    sell_signals = predictions[
        (predictions["symbol"].isin(held_symbols))
        & (~predictions["symbol"].isin(sl_tp_triggered))
        & (
            (predictions["multi_horizon_score"] <= predictions["effective_sell_threshold"])
            | (predictions["symbol"].isin(ml_exit_symbols))
        )
    ]
    sell_positions: list[dict] | None = None
    pending = load_pending()  # 約定待ちの決済がある銘柄には2本目を出さない（#1117）
    pending_skipped: list[str] = []
    for _, row in sell_signals.iterrows():
        symbol = row["symbol"]
        # 前の朝の指値だけが残る保有は、紙なら取り消して今日の売りを出す（#2981）
        if pending.has(symbol, OrderSide.SELL) and not _cancel_pending_limit_sells(
            broker, symbol, pending, "予想の売り"
        ):
            pending_skipped.append(symbol)
            continue
        if _skip_small_change(row, symbol, stats, "sell_min_change", "スキップ"):
            continue
        try:
            # 保有全数を成行売り。保有の一覧は銘柄によらず同じなので1回だけ読む（#1095）
            if sell_positions is None:
                sell_positions = broker.get_positions()
                start_zero_qty_exits(stats)  # 保有を読めた朝だけ [] にする（#2901）
            pos = next((p for p in sell_positions if p["symbol"].replace(".T", "") == symbol), None)
            # 返済の注文で拘束された分は売らない（#1764）
            qty = sellable_long_qty(pos) if pos is not None else 0
            if qty <= 0:
                if pos is not None:  # 全株が拘束された保有を記録に残す（#2901）
                    note_zero_qty_exit(stats, symbol, "sell", pos, is_short=False)
                continue
            price = float(row.get("current_price") or 0.0)
            sent = send(row, symbol, OrderSide.SELL, qty, price, "売り")
            if sent is None:
                continue
            order_type, order_price, order_reason = sent
            logger.info(
                f"[exec] 売り発注: {symbol} {qty}株 @ {order_type.name}({order_reason}) "
                f"(1d変化率={row['diff_ratio']:.3%}, 統合スコア={row['multi_horizon_score']:.3%}, "
                f"閾値={row['effective_sell_threshold']:.3%})"
            )
            note_order(stats, symbol, OrderSide.SELL, qty, order_type, order_price)
            stats["total_turnover"] += float(row.get("current_price") or 0.0) * qty
            if order_type == OrderType.MARKET:
                exited.add(symbol)  # 拘束の無い全株を売った（拘束分は既に決済の注文がある）
            else:  # 届かず残りうる（pending_market_exits とそろえる、#3862）
                logger.info("[exec] %s: 指値の売りなので相関と業種の数えに残す", symbol)
        except Exception as e:
            logger.error(f"[exec] 売り注文エラー ({symbol}): {e}", exc_info=True)
            stats["errors"] += 1
            note_exception(stats, symbol, "sell")
    note_pending_skips(stats, "売りシグナル", "sell", pending_skipped)
    return pending


def run_new_buys(
    inputs: OrderRunInputs,
    stats: OrderExecutionStats,
    send: SendFn,
    short_held_symbols: set[str],
    market: str,
    max_positions: int,
    kept: list[str],
    corr_allows: Callable[[list[str]], bool],
) -> int:
    """新規買いを出し、ラン内で数えた建玉数を返す（前の回の約定待ちの BUY も数える、#1137）。

    kept は同じ回に手放す保有を外した保有。業種の枠の初めの数もこれで数える（#3824）。候補を足して corr_allows で測り直し、線を割る候補
    だけ飛ばし、買った銘柄は kept に足して次の候補で数える（#3599）。
    """
    predictions, held_or_pending = inputs.predictions, inputs.held_or_pending
    gate_status, corr_gate = inputs.gate_status, inputs.corr_gate
    buy_candidates = predictions[
        (~predictions["symbol"].isin(held_or_pending))
        & (~predictions["symbol"].isin(short_held_symbols))
        & (predictions["multi_horizon_score"] >= predictions["effective_buy_threshold"])
    ]
    start_stopped_buys(stats)  # 止めた候補が無い朝は [] で残す（#3821）
    if gate_status.is_allowed and corr_gate.is_allowed:
        start_zero_qty(stats)  # 新規買いの走査に入る朝だけ測る（#2870）
        # 業種の枠も、同じ回に手放す保有を外した kept で数える（#3824。相関ゲートと同じ集合）
        buy_signals = _select_buy_signals(buy_candidates, list(kept), market, stats)
    else:
        logger.warning(
            "[exec] リスク・相関ゲートにより新規買いをスキップ: %s",
            gate_status.reason or corr_gate.reason or "ENC閾値未満",
        )
        # 止めた候補も 16:30 と同じ鍵で数え、候補の無い朝と見分ける（#2248）
        stopped_key = _stopped_buy_key(stats, inputs.risk_allowed, inputs.entry_error)
        # 止めた銘柄も 16:30 の stopped_buy_symbols と同じ行で残す（#3821）
        for symbol in buy_candidates["symbol"]:
            note_stopped_buy(stats, symbol, stopped_key)
        buy_signals = predictions.iloc[0:0]  # 空 DataFrame

    # 1ラン内で増える建玉数を数え、ラン途中でも MAX_POSITIONS を超えないようにする（ゲートは
    # ラン開始時の一度きりで、head だけでは上限を超えうるため）。空売りの保有も数える（#1146）
    position_count = len(held_or_pending) + len(short_held_symbols)

    for _, row in buy_signals.iterrows():
        symbol = row["symbol"]
        current_price = float(row.get("current_price") or 0)

        if position_count >= max_positions:
            logger.info("[exec] 保有上限 %d 到達のため以降の新規買いをスキップ", max_positions)
            count_skip(stats, "max_positions")
            continue

        if _skip_small_change(row, symbol, stats, "min_change", "スキップ"):
            continue

        if current_price <= 0:
            logger.warning(f"[exec] {symbol}: 現在値が取得できないためスキップ")
            count_skip(stats, "no_price")
            continue

        # 残る保有とこの回に買った銘柄に足して測り直し、線を割る候補だけ飛ばす（#3599）
        if kept and not corr_allows(exclude_exiting([*kept, symbol], ())):
            logger.info("[exec] %s: 足すと相関ゲートの線を割るためスキップ", symbol)
            note_stopped_buy(stats, symbol, "correlation_gate")
            continue

        confidence = float(row.get("confidence_ratio") or 1.0)
        split_ratio = _calc_split_ratio(confidence)
        if split_ratio == 0.0:
            logger.info(
                "[exec] %s: confidence_ratio=%.3f < %.2f → 見送り (R-308)",
                symbol,
                confidence,
                _SPLIT_LOW_CONFIDENCE,
            )
            count_skip(stats, "low_confidence")
            continue

        try:
            words = ("スキップ", "発注")
            qty = _sized_entry_qty(
                inputs.risk,
                row,
                symbol,
                current_price,
                confidence,
                split_ratio,
                inputs.lot,
                stats,
                words,
            )
            if qty <= 0:
                continue
            sent = send(row, symbol, OrderSide.BUY, qty, current_price, "買い", split_ratio)
            if sent is None:
                continue  # 断り: 保有の上限の枠を使わず、後ろの候補を送る
            order_type, order_price, order_reason = sent
            logger.info(
                f"[exec] 買い発注: {symbol} {qty}株 @ {order_type.name}({order_reason}) "
                f"(1d変化率={row['diff_ratio']:.3%}, 統合スコア={row['multi_horizon_score']:.3%}, "
                f"閾値={row['effective_buy_threshold']:.3%}, sector={row.get('sector', 'N/A')}, "
                f"split={split_ratio:.0%})"
            )
            note_order(stats, symbol, OrderSide.BUY, qty, order_type, order_price)
            stats["total_turnover"] += current_price * qty
            position_count += 1
            kept.append(symbol)  # 次の候補はこの銘柄も数えて測る（#3599）
        except Exception as e:
            logger.error(f"[exec] 買い注文エラー ({symbol}): {e}", exc_info=True)
            stats["errors"] += 1
            note_exception(stats, symbol, "buy")
    return position_count


def run_short_covers(
    inputs: OrderRunInputs,
    stats: OrderExecutionStats,
    send: SendFn,
    pending: PendingExits,
    short_positions: list[dict],
    short_held_symbols: set[str],
) -> None:
    """ショートポジション保有銘柄で買いシグナルが出ていれば SHORT_COVER を出す（R-215）。"""
    predictions = inputs.predictions
    cover_signals = predictions[
        (predictions["symbol"].isin(short_held_symbols))
        & (predictions["multi_horizon_score"] >= predictions["effective_buy_threshold"])
    ]
    cover_skipped: list[str] = []
    for _, row in cover_signals.iterrows():
        symbol = row["symbol"]
        if pending.has(symbol, OrderSide.SHORT_COVER):
            cover_skipped.append(symbol)
            continue
        try:
            pos = next((p for p in short_positions if p["symbol"] == symbol), None)
            qty = coverable_short_qty(pos) if pos is not None else 0  # 約定待ちを除く
            if qty <= 0:
                if pos is not None:  # 全株が約定待ちの空売りを記録に残す（#2901）
                    note_zero_qty_exit(stats, symbol, "short_cover", pos, is_short=True)
                continue
            current_price = float(row.get("current_price") or 0.0)
            sent = send(row, symbol, OrderSide.SHORT_COVER, qty, current_price, "SHORT_COVER")
            if sent is None:
                continue
            order_type, order_price, order_reason = sent
            logger.info(
                f"[exec] SHORT_COVER発注: {symbol} {qty}株 @ {order_type.name}({order_reason}) "
                f"(統合スコア={row['multi_horizon_score']:.3%})"
            )
            note_order(stats, symbol, OrderSide.SHORT_COVER, qty, order_type, order_price)
            stats["total_turnover"] += current_price * qty
        except Exception as e:
            logger.error(f"[exec] SHORT_COVER注文エラー ({symbol}): {e}", exc_info=True)
            stats["errors"] += 1
            note_exception(stats, symbol, "short_cover")
    note_pending_skips(stats, "SHORT_COVER", "short_cover", cover_skipped)


def run_short_entries(
    inputs: OrderRunInputs,
    stats: OrderExecutionStats,
    send: SendFn,
    short_held_symbols: set[str],
    position_count: int,
    max_positions: int,
) -> None:
    """非保有（約定待ちの BUY を含む、#1333）かつ売りシグナルの銘柄に新規ショートを出す。

    ゲート不合格は 0 件、下げの見込みの大きい順（#1383）。
    """
    predictions, gate_status = inputs.predictions, inputs.gate_status
    short_entry_candidates = predictions[
        (~predictions["symbol"].isin(inputs.held_or_pending))
        & (~predictions["symbol"].isin(short_held_symbols))
        & (predictions["multi_horizon_score"] <= predictions["effective_sell_threshold"])
    ].sort_values("multi_horizon_score", kind="stable")
    short_entry_candidates = _cap_per_run(short_entry_candidates, stats, gate_status.is_allowed)
    if gate_status.is_allowed:
        start_zero_qty(stats)  # 新規ショートの走査に入る朝だけ測る（#2870）

    for _, row in short_entry_candidates.iterrows():
        symbol = row["symbol"]
        current_price = float(row.get("current_price") or 0)

        if position_count >= max_positions:
            logger.info("[exec] 保有上限 %d 到達で新規ショートをスキップ", max_positions)
            count_skip(stats, "max_positions")
            continue

        if _skip_small_change(row, symbol, stats, "min_change", "ショートスキップ"):
            continue

        if current_price <= 0:
            logger.warning(f"[exec] {symbol}: 現在値が取得できないためショートスキップ")
            count_skip(stats, "no_price")
            continue

        confidence = float(row.get("confidence_ratio") or 1.0)
        short_split_ratio = _calc_split_ratio(confidence)
        if short_split_ratio == 0.0:
            logger.info(
                "[exec] %s: confidence_ratio=%.3f < %.2f → ショート見送り (R-308)",
                symbol,
                confidence,
                _SPLIT_LOW_CONFIDENCE,
            )
            count_skip(stats, "low_confidence")
            continue

        try:
            words = ("ショートせず", "ショート発注")
            qty = _sized_entry_qty(
                inputs.risk,
                row,
                symbol,
                current_price,
                confidence,
                short_split_ratio,
                inputs.lot,
                stats,
                words,
                side="short",
            )
            if qty <= 0:
                continue
            sent = send(
                row, symbol, OrderSide.SHORT, qty, current_price, "ショート", short_split_ratio
            )
            if sent is None:
                continue
            order_type, order_price, order_reason = sent
            logger.info(
                f"[exec] ショート発注: {symbol} {qty}株 @ {order_type.name}({order_reason}) "
                f"(1d変化率={row['diff_ratio']:.3%}, 統合スコア={row['multi_horizon_score']:.3%}, "
                f"閾値={row['effective_sell_threshold']:.3%}, split={short_split_ratio:.0%})"
            )
            note_order(stats, symbol, OrderSide.SHORT, qty, order_type, order_price)
            stats["total_turnover"] += current_price * qty
            position_count += 1
        except Exception as e:
            logger.error(f"[exec] ショート注文エラー ({symbol}): {e}", exc_info=True)
            stats["errors"] += 1
            note_exception(stats, symbol, "short")
