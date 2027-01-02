"""
run_order_steps — 自動発注の手順（入口の run_daily_orders は order_run.py）

DuckDB の最新予測結果を読み込み、RiskManager のゲートチェックを通過した
銘柄に対して Broker 経由で成行注文を発注する。

取引フロー:
    1. prediction_results から当日予測 Top N シグナルを取得
    2. RiskManager.evaluate_trading_gate() で当日の新規発注の可否を確認（不合格でも決済は行う）
    3. 保有済みポジションを確認し重複買いを回避
    4. RiskManager.calc_position_size() で発注株数を算出
    5. broker.send_order() で成行注文（paper_orders への記録は broker 側の責務）
    6. paper_orders への predicted_at/signal_price/horizon 等の補完・paper_real_diff 記録
"""

from functools import partial
from typing import Any, Callable

import pandas as pd

from config.settings import (
    CORRELATION_ENC_THRESHOLD,
    CORRELATION_WINDOW_DAYS,
    ENABLE_SHORT_SIDE,
    MAX_POSITIONS,
)
from src.domain.ports import (
    AlertLevel,
    MarketDataPort,
    NotificationPort,
    OrderRunSink,
    PredictionResultRepository,
    TradeDiffSink,
)
from src.domain.trading_rules import get_lot_size
from src.trading.brokers.base import BrokerBase, BrokerError, OrderSide, OrderType
from src.trading.correlation_risk import evaluate_correlation_gate
from src.trading.position_valuation import read_short_positions
from src.trading.risk_manager import RiskManager
from src.trading.signal_generator import apply_multi_horizon_score_column
from src.utils.logger import get_logger

from .corr_exits import exclude_exiting, pending_market_exits
from .entry_gates import _block_entries, _evaluate_entry_gate
from .freshness import _block_new_if_stale, _note_no_predictions
from .gate_record import (
    finish_order_run,
    note_corr_excluded,
    note_corr_values,
    note_gate_values,
)
from .order_stages import (
    OrderRunInputs,
    run_exit_sells,
    run_new_buys,
    run_short_covers,
    run_short_entries,
)
from .params import (
    _attach_dynamic_thresholds,
    _attach_threshold_scale,
    _block_new_if_params_unreadable,
    _choose_order_params,
    _load_scale_history,
    threshold_scale_summary,
)
from .pending import _load_pending_exits
from .recording import (
    _record_order,
    _recorder,
    _sync_live_execution_diffs,
    save_order_run_summary,
)
from .rejected import note_if_rejected
from .selection import (
    _determine_entry_horizon,
    _drop_unreached_held_buys,
    _get_held_symbols,
    _get_pending_buy_symbols,
    _load_exit_model,
)
from .sl_tp import _check_sl_tp_exits, _sl_tp_exits_only
from .stats import OrderExecutionStats

logger = get_logger(__name__)


def run_order_steps(
    stats: OrderExecutionStats,
    broker: BrokerBase,
    *,
    order_run_sink: OrderRunSink,
    trade_diff_sink: TradeDiffSink,
    prediction_repo: PredictionResultRepository,
    market: str = "jp",
    mode: str = "paper",
    market_data: MarketDataPort | None = None,
    notifier: NotificationPort | None = None,
    prediction_saved_day: str | None = None,  # [3/6] の保存の終わりの JST の日付（#1394）
) -> OrderExecutionStats:
    """
    日次自動発注の手順を流し、stats に集計を書く（入口は order_run.py の run_daily_orders）。

    Args:
        broker: BrokerBase 実装（KabuBroker or PaperBroker）
        market: 対象マーケット（"jp" = 東証）
        mode: "paper" or "live"
        trade_diff_sink: 約定乖離の記録先（TradeDiffSink 実装。合成ルートが必ず渡す）
        prediction_repo: 予測結果の読み取り元（PredictionResultRepository 実装。合成ルートが必ず渡す）
    """
    logger.info(f"=== 自動発注開始: market={market} mode={mode} broker={broker.broker_name} ===")

    record = _recorder(_record_order, stats)  # 記録の失敗でも注文は出たものとして数える (#1104)
    send = partial(  # 4つの向きの、値段の決め・送り・記録・断りの確かめ（#3000）
        _send_recorded,
        broker,
        record,
        stats,
        mode=mode,
        market_data=market_data,
        trade_diff_sink=trade_diff_sink,
    )
    try:
        broker.check_order_ready()  # パスワードの欠けは回の始めに1回だけ確かめる（#1757）
        broker.get_token()
    except BrokerError as e:
        logger.error("[exec] トークン・設定の不備。本日の発注をスキップ: %s", e, exc_info=True)
        stats["errors"] += 1  # SL/TP も止まる日をジョブの失敗にする（#1523）
        if notifier is not None:
            notifier.send_alert(
                "kabu API トークン・設定エラー",
                f"トークン取得か注文の設定の確かめに失敗したため本日の発注をスキップします。\n{e}",
                level=AlertLevel.ERROR,
            )
        return finish_order_run(stats, market=market, mode=mode, token_error=e)  # #1533

    inputs = _read_inputs(
        stats,
        broker,
        prediction_repo=prediction_repo,
        trade_diff_sink=trade_diff_sink,
        market=market,
        mode=mode,
        market_data=market_data,
        prediction_saved_day=prediction_saved_day,
    )
    if not isinstance(inputs, OrderRunInputs):
        return inputs  # 予測・保有が読めない日は SL/TP の決済だけ行い、終えてある
    entry_error = inputs.entry_error

    # --- SL/TP チェック: 含み損益が閾値を超えたポジションを強制クローズ ---
    sl_tp_error: Exception | None = None  # 落ちても予想の売りまで出し、新規の前に投げ直す（#1731）
    try:
        sl_tp_triggered = _check_sl_tp_exits(
            broker, market, mode, market_data, stats, trade_diff_sink
        )
    except Exception as exc:  # 出した SL/TP の売りの2本目は、約定待ちの確かめで止める（#1117）
        logger.error("[exec] SL/TP の手順が落ちた。新規は止め予想の売りは出す", exc_info=True)
        sl_tp_triggered, sl_tp_error = set(), exc

    # --- 決済シグナル: 保有株で売りシグナル・ML エグジットのシグナルが出ているものを先にクローズ ---
    exit_model = _load_exit_model(market)
    load_pending = partial(_load_pending_exits, broker)
    exited = set(sl_tp_triggered)  # 同じ回に全株の売りを出した保有（#2396）
    pending = run_exit_sells(
        inputs, broker, stats, send, sl_tp_triggered, exit_model, load_pending, exited
    )
    if sl_tp_error is not None:
        raise sl_tp_error  # 新規（買い・ショート）は出さない（#1281・#1548 と同じ形）

    # 同じ回に全株の売りを出した保有を外して相関を測る（#2396）。読めない日は今までどおり止める。
    # 紙では全株に約定待ちの成行 SELL が付いた保有も外す（16:30 の道 #3817 とそろえる、#3831）
    pending_exits = pending_market_exits(broker, pending)
    kept = exclude_exiting(inputs.held_or_pending, exited | pending_exits)
    if entry_error is None:
        try:
            inputs.corr_gate = evaluate_correlation_gate(
                list(kept),
                market,
                window=CORRELATION_WINDOW_DAYS,
                enc_threshold=CORRELATION_ENC_THRESHOLD,
            )
            note_corr_excluded(stats, inputs.held_or_pending, exited, pending_exits)  # #3945
        except Exception as exc:
            logger.error("[exec] 相関ゲートに失敗。新規を止める", exc_info=True)
            entry_error = inputs.entry_error = exc
            inputs.gate_status = _block_entries(inputs.gate_status)[0]
    note_corr_values(stats, inputs.corr_gate)

    # 空売りの保有（約定待ちの SHORT の仮登録を含む）。新規買いの候補から外す（#1348）
    short_positions = read_short_positions(broker)
    short_held_symbols = {p["symbol"] for p in short_positions if p.get("qty", 0) > 0}

    # --- 新規買いシグナル（前の回の約定待ちの BUY も保有と業種の上限に数える、#1137） ---
    corr_allows = partial(_corr_allows, market=market)  # 候補ごとの測り直し（#3599）
    position_count = run_new_buys(
        inputs, stats, send, short_held_symbols, market, MAX_POSITIONS, kept, corr_allows
    )

    # --- ショートサイド処理（R-215）: ENABLE_SHORT_SIDE=True かつ PaperBroker のみ ---
    if ENABLE_SHORT_SIDE and broker.broker_name == "paper":
        run_short_covers(inputs, stats, send, pending, short_positions, short_held_symbols)
        run_short_entries(inputs, stats, send, short_held_symbols, position_count, MAX_POSITIONS)

    logger.info(
        f"=== 自動発注完了: 買い={stats['buy_orders']} 売り={stats['sell_orders']} "
        f"ショート={stats['short_orders']} スキップ={stats['skipped']} エラー={stats['errors']} ==="
    )
    if mode == "live":
        _sync_live_execution_diffs(broker, trade_diff_sink)
    save_order_run_summary(order_run_sink, stats, market=market, mode=mode)  # R-214
    return finish_order_run(stats, market=market, mode=mode, entry_error=entry_error)


def _send_recorded(
    broker: BrokerBase,
    record: Callable[..., None],
    stats: OrderExecutionStats,
    row: pd.Series,
    symbol: str,
    side: OrderSide,
    qty: int,
    signal_price: float,
    label: str,
    split_ratio: float | None = None,
    *,
    mode: str,
    market_data: MarketDataPort | None,
    trade_diff_sink: TradeDiffSink,
) -> tuple[OrderType, float, str] | None:
    """値段を決めて送り、付帯を記録する。断りなら数えて None、通れば (種類, 値段, 理由) を返す。

    split_ratio を渡す新規（買い・ショート）だけ、record に split_ratio と horizon を渡す。
    ログ・note_order・回転・保有の数は呼び手が持つ（#3000）。
    """
    order_type, order_price, order_reason, order_session = _choose_order_params(
        market=str(row["market"]),
        symbol=symbol,
        side=side,
        current_price=signal_price,
        market_data=market_data,
    )
    result = broker.send_order(symbol, side, qty, price=order_price, order_type=order_type)
    kwargs: dict[str, Any] = {
        "market": str(row["market"]),
        "predicted_at": str(row["predicted_at"]),
        "symbol": symbol,
        "side": side,
        "qty": qty,
        "signal_price": signal_price,
        "order_price": order_price,
        "order_type": order_type,
        "order_result": result,
        "broker": broker,
        "mode": mode,
        "order_session": order_session,
    }
    if split_ratio is not None:
        kwargs["split_ratio"] = split_ratio
        kwargs["horizon"] = _determine_entry_horizon(row)
    record(**kwargs, trade_diff_sink=trade_diff_sink)
    if note_if_rejected(stats, symbol, label, result):
        return None
    return order_type, order_price, order_reason


def _corr_allows(symbols: list[str], *, market: str) -> bool:
    """symbols で相関ゲートを測り、線を割らなければ True（候補ごとの測り直し、#3599）。

    設定の値と評価の関数は、テストが runner の名前を差し替えるので、呼ぶときに runner から読む。
    """
    return evaluate_correlation_gate(
        symbols,
        market,
        window=CORRELATION_WINDOW_DAYS,
        enc_threshold=CORRELATION_ENC_THRESHOLD,
    ).is_allowed


def _read_inputs(
    stats: OrderExecutionStats,
    broker: BrokerBase,
    *,
    prediction_repo: PredictionResultRepository,
    trade_diff_sink: TradeDiffSink,
    market: str,
    mode: str,
    market_data: MarketDataPort | None,
    prediction_saved_day: str | None,
) -> OrderRunInputs | OrderExecutionStats:
    """SL/TP より前の手順（ゲート・予測・保有）を流し、段に渡す値を返す。

    相関ゲートは決済を出した後に run_order_steps で測る（#2396）。ここでは不合格の値を置く。

    予測・保有が読めない日は、SL/TP の決済だけ行って回を終えた stats を返す（#932・#1049・#1179）。
    """
    risk = RiskManager(broker, market=market)
    lot = get_lot_size(market)
    # 新規にだけ使う手順が落ちたら、新規は止め決済は出してから投げ直す（#1281。#1221 と同じ形）
    gate_status, entry_error = _evaluate_entry_gate(risk, stats)
    risk_allowed = gate_status.is_allowed  # 後の止めで上書きする前の、リスクのゲートの判定
    held_symbols: set[str] | None = None  # 予測が空の日は None のまま（#1049）
    # 予測・保有が読めなければ、新規は止め SL/TP の決済だけ行い、ジョブは失敗にする（#932・#1179）
    try:
        predictions = prediction_repo.get_latest_by_market(market)
        if not predictions.empty:
            if "predicted_at" not in predictions.columns:
                predictions = predictions.assign(predicted_at="")
            # 閾値の倍率は銘柄ごとの予想の系列から、バックテストと同じ式で出す（#3854）
            history = _load_scale_history(prediction_repo, market)
            predictions = _attach_dynamic_thresholds(_attach_threshold_scale(predictions, history))
            predictions = apply_multi_horizon_score_column(predictions)
            held_symbols = _get_held_symbols(broker)
    except Exception as exc:
        logger.error("[exec] SL/TP より前の手順に失敗。SL/TP の決済だけ行う", exc_info=True)
        _sl_tp_exits_only(broker, market, mode, market_data, stats, trade_diff_sink, gate_status)
        return finish_order_run(stats, market=market, mode=mode, entry_error=exc)
    if held_symbols is None:
        # SL/TP は予測を使わないので決済だけは走らせ、新規と売りシグナルの決済は飛ばす（#1049）
        _note_no_predictions(market, stats)
        _sl_tp_exits_only(broker, market, mode, market_data, stats, trade_diff_sink, gate_status)
        return finish_order_run(stats, market=market, mode=mode, entry_error=entry_error)
    held_or_pending = held_symbols  # 約定待ちの BUY を読めない日は新規を止める（#1465）
    # 相関ゲートを評価しない・評価が落ちた日も corr_gate に不合格の値が入るよう先に置く
    blocked_status, corr_gate = _block_entries(gate_status)
    if entry_error is None:
        try:
            # 前の回の約定待ちの BUY も、相関ゲート・保有・業種の上限に数える（#1137・#1320）
            pending_buys = _get_pending_buy_symbols(broker)  # 届かない指値は消す（#3008）
            held_or_pending = held_symbols | _drop_unreached_held_buys(broker, pending_buys)
        except Exception as exc:
            logger.error("[exec] 約定待ちの BUY を読めない。新規を止め決済は出す", exc_info=True)
            entry_error = exc
    if entry_error is not None:
        gate_status = blocked_status
    gate_status = _block_new_if_params_unreadable(predictions, gate_status, stats)
    gate_status = _block_new_if_stale(predictions, gate_status, prediction_saved_day, stats)
    logger.info(
        "[exec] 動的閾値適用: scale=%.3f buy_range=%.3f%%-%.3f%%",
        threshold_scale_summary(predictions),
        predictions["effective_buy_threshold"].min() * 100,
        predictions["effective_buy_threshold"].max() * 100,
    )
    note_gate_values(stats, gate_status, corr_gate, predictions, held_symbols)
    return OrderRunInputs(
        predictions=predictions,
        held_symbols=held_symbols,
        held_or_pending=held_or_pending,
        gate_status=gate_status,
        corr_gate=corr_gate,
        risk=risk,
        lot=lot,
        risk_allowed=risk_allowed,
        entry_error=entry_error,
    )
