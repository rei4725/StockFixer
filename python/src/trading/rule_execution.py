"""ルールシグナルに基づくペーパートレード実行"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from config.settings import (
    CORRELATION_ENC_THRESHOLD,
    CORRELATION_WINDOW_DAYS,
    MAX_ORDERS_PER_RUN,
    MAX_POSITIONS,
    MAX_SECTOR_POSITIONS,
)
from src.domain.ports import TradeDiffSink
from src.domain.sector_cap import filter_by_sector_cap
from src.domain.trading_rules import get_lot_size
from src.trading.brokers.base import BrokerBase, OrderSide, OrderType
from src.trading.brokers.paper.paper_broker import PaperBroker
from src.trading.correlation_risk import evaluate_correlation_gate
from src.trading.execution.corr_exits import exclude_exiting, pending_market_exits
from src.trading.execution.entry_gates import _dd_values, _vix_values
from src.trading.execution.gate_record import (
    RuleGateRecord,
    UnavailableSymbol,
    _float_or_none,
    _int_or_none,
    save_rule_gate_record,
)
from src.trading.execution.horizon_held import due_horizon_exit_codes
from src.trading.execution.limit_reach import cancel_unreached_limit_sells
from src.trading.execution.pending import (
    PendingExits,
    _load_pending_exits,
    _log_pending_skips,
)
from src.trading.execution.rejection import _is_rejected
from src.trading.execution.selection import (
    _drop_unreached_held_buys,
    _get_pending_buy_symbols,
    _get_rule_buy_symbols_placed_today,
)
from src.trading.position_size_reason import ZERO_QTY_BUDGET_CAP, zero_qty_skip_key
from src.trading.position_valuation import (
    count_short_positions,
    sellable_long_qty,
    short_held_codes,
)
from src.trading.risk_manager import RiskManager
from src.trading.rule_buy_checks import _stopped_buy_reason, _str_or_none, corr_blocks_candidate
from src.utils.data_path_utils import get_ticker
from src.utils.logger import get_logger
from src.utils.sector_constraints import get_symbol_sector

logger = get_logger(__name__)

# 例外で落ちた注文の向き。シグナルの値から決める（#2514）
_SIGNAL_SIDES = {1: "BUY", -1: "SELL"}


@dataclass
class _RuleRun:
    """1回のルールの発注の途中の状態。段の関数が順に読み書きする（#3812）。"""

    broker: BrokerBase
    risk: RiskManager
    market: str
    lot: int
    record: RuleGateRecord
    positions: list[dict[str, Any]]
    held_symbols: set[str]
    held_or_pending: set[str]
    budget_per_trade: float | None
    market_data_port: Any
    allow_new_buys: bool
    short_codes: set[str] = field(default_factory=set)
    sector_allowed: set[str] = field(default_factory=set)
    buys_allowed: bool = False
    position_count: int = 0
    buy_orders_this_run: int = 0
    buy_step_error: Exception | None = None
    buy_orders: int = 0
    sell_orders: int = 0
    skipped: int = 0
    errors: int = 0
    skip_reasons: Counter[str] = field(default_factory=Counter)
    pending_skipped: list[str] = field(default_factory=list)
    # 同じ回に全株の売りを出した保有の銘柄コード（相関ゲートで数えない、#2752）
    exited: set[str] = field(default_factory=set)
    # 回の初めに読んだ約定待ちの決済（相関ゲートで成行の売りの保有を外す、#3836）
    pending: PendingExits | None = None
    # 相関ゲートに渡した残る保有と、この回に買った銘柄。候補ごとの測り直しに使う（#3845）
    corr_kept: list[str] = field(default_factory=list)


def _read_positions(
    broker: BrokerBase,
    record: RuleGateRecord,
    *,
    record_gate: bool,
    unavailable_symbols: Sequence[UnavailableSymbol],
    signals: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """保有を読む。読めなければ記録を残して同じ例外を投げ直す（#1549）。"""
    # 保有を読めないまま空の保有で進めると、保有の数え直し・同じ銘柄の重ね買い・
    # 保有中の売りの取りこぼしが起きるため、注文を出さずにジョブを失敗させる。
    # その日も判定の記録は残し、保有の欄は null にしてから同じ例外を投げ直す（#1549）。
    try:
        return broker.get_positions()
    except Exception as exc:
        logger.error("[rule] 保有の読み込みに失敗したため発注を中止する", exc_info=True)
        if record_gate:
            record.new_buy_step_error = repr(exc)
            save_rule_gate_record(
                record,
                unavailable_symbols=unavailable_symbols,
                held_symbols=None,
                signals=signals,
            )
        raise


def _apply_risk_gate(run: _RuleRun) -> bool:
    """リスクゲートを評価して記録に写し、合否を返す。"""
    risk = run.risk
    record = run.record
    # ML 経路（execution.run_daily_orders）と同等のリスク制御を適用する。
    # R-307: DD 基準値を発注前に更新し、当日発注可否ゲート（日次損失・連続損失・
    # 保有上限）を評価する。不合格時は新規買いを停止するが、決済（SELL）は許可する。
    risk.update_peak_balance()
    gate = risk.evaluate_trading_gate()
    record.risk_gate_allowed = bool(gate.is_allowed)
    record.risk_gate_reason = _str_or_none(gate.reason)
    record.risk_gate_reason_code = _str_or_none(getattr(gate, "reason_code", None))
    # 日次損失と上限・連続損失の数と上限を記録に写す（#2221）。判定には使わない
    record.daily_loss = _float_or_none(getattr(gate, "daily_loss", None))
    record.daily_loss_limit = _float_or_none(getattr(gate, "daily_loss_limit", None))
    record.consecutive_losses = _int_or_none(getattr(gate, "consecutive_losses", None))
    record.consecutive_loss_limit = _int_or_none(getattr(gate, "consecutive_loss_limit", None))
    # DD 適応縮小の率と倍率を 8:50 と同じ読み方で記録に写す（#3374）。判定には使わない
    record.dd_ratio, record.dd_scale = _dd_values(risk)
    if gate.is_allowed and run.allow_new_buys:
        # VIX と縮めの倍率を 8:50 と同じ読み方で写す（#3382）。止めた日は取りに行かない
        record.vix, record.vix_scale = _vix_values(risk)
    if not gate.is_allowed:
        logger.warning(
            "[rule] リスクゲート不合格のため新規買いを停止: %s",
            gate.reason or "理由未設定",
        )
    return bool(gate.is_allowed)


def _apply_correlation_gate(run: _RuleRun, buy_candidates: list[dict[str, Any]]) -> None:
    """相関ゲートを評価して記録に写し、合格なら業種の枠で新規買いの候補を選ぶ。"""
    record = run.record
    market = run.market
    held_codes = sorted({s.replace(".T", "") for s in run.held_or_pending})
    # 同じ回に全株を売る保有と翌朝のホライズン決済で手放す紙の保有を外して測る（#3817）。
    # 業種の枠の初めの数は 8:50 の道（#3824）と同じく、同じ回に全株を売る保有だけを外す
    horizon = due_horizon_exit_codes(run.broker) & set(held_codes)
    sold = run.exited & set(held_codes)
    # 全株に約定待ちの成行 SELL が付いた紙の保有も外す（#3836。8:50 の #3831 と同じ選び方）
    pending_sells = pending_market_exits(run.broker, run.pending) & set(held_codes)
    record.correlation_excluded_sells = sorted(sold)
    record.correlation_excluded_horizon_exits = sorted(horizon)
    record.correlation_excluded_pending_sells = sorted(pending_sells)
    if sold or horizon or pending_sells:
        logger.info(
            "[rule] 相関ゲートから外す保有: 売り=%s 翌朝の決済=%s 約定待ちの成行の売り=%s",
            sorted(sold),
            sorted(horizon),
            sorted(pending_sells),
        )
    kept = exclude_exiting(held_codes, sold | horizon | pending_sells)
    corr_gate = evaluate_correlation_gate(
        kept,
        market,
        window=CORRELATION_WINDOW_DAYS,
        enc_threshold=CORRELATION_ENC_THRESHOLD,
    )
    record.correlation_gate_allowed = bool(corr_gate.is_allowed)
    record.correlation_gate_reason = _str_or_none(corr_gate.reason)
    enc = getattr(corr_gate, "enc", None)
    record.enc = float(enc) if isinstance(enc, (int, float)) else None
    # 平均相関を記録に写す（#2241）。判定には使わない
    record.avg_correlation = _float_or_none(getattr(corr_gate, "avg_correlation", None))
    # ENC を数えた銘柄の数を記録に写す（#2262）。判定には使わない
    record.correlation_n_symbols = _int_or_none(getattr(corr_gate, "n_symbols", None))
    # ENC を数えた銘柄を銘柄の順で記録に写す（#2595）。判定には使わない
    record.correlation_symbols = sorted(str(s) for s in (getattr(corr_gate, "symbols", None) or []))
    if corr_gate.is_allowed:
        # 業種の枠は株数を決める前の候補で数える（#2721。S-001 の PR 1750 を戻した）
        selected = filter_by_sector_cap(
            buy_candidates,
            max_sector_positions=MAX_SECTOR_POSITIONS,
            sector_getter=lambda it: get_symbol_sector(market, str(it["symbol"])),
            initial_counts=Counter(
                get_symbol_sector(market, s) for s in exclude_exiting(held_codes, sold)
            ),
        )
        run.sector_allowed = {str(it["symbol"]) for it in selected}
        run.corr_kept = list(kept)
    else:
        logger.warning(
            "[rule] 相関ゲート不合格のため新規買いを停止: %s",
            corr_gate.reason or "ENC閾値未満",
        )


def _prepare_new_buys(run: _RuleRun, signals: list[dict[str, Any]]) -> None:
    """新規買いにだけ使う手順を流し、新規買いを出せるかと枠を run に書く。

    落ちたら新規は止め保有の SELL だけ出してから、同じ例外を投げ直してジョブを
    失敗にする（#1221。8:50 の道の #1179 と同じ形）。途中まで書いた値は残す。
    """
    broker = run.broker
    try:
        run.held_or_pending |= _drop_unreached_held_buys(
            broker, _get_pending_buy_symbols(broker), after_close=True
        )
        run.position_count = len(run.held_or_pending)
        # 消えた回の流し直しでも1日の新規買いが上限に収まるよう、今日の回の分から数える（#1660）
        run.buy_orders_this_run = len(_get_rule_buy_symbols_placed_today(broker))

        gate_allowed = _apply_risk_gate(run)

        # 8:50 の道（execution.runner）と同じく、相関ゲート不合格なら新規買いだけ止め、
        # 同一業種の上限は保有中の銘柄の業種も含めて数える（#1138）。
        run.short_codes = short_held_codes(broker)
        buy_candidates = [
            item
            for item in signals
            if item["signal"] == 1
            and item["symbol"] not in run.held_or_pending
            and str(item["symbol"]).replace(".T", "") not in run.short_codes
        ]
        if gate_allowed and run.allow_new_buys and buy_candidates:
            _apply_correlation_gate(run, buy_candidates)

        # 1ラン内で増える建玉数を追跡し MAX_POSITIONS を厳守。空売りの建玉も数える（#1210）
        run.position_count += count_short_positions(broker)
        run.buys_allowed = gate_allowed and run.allow_new_buys
    except Exception as exc:
        logger.error("[rule] 新規買いの判定の手順に失敗。保有の SELL だけ出す", exc_info=True)
        run.buy_step_error = exc
        run.record.new_buy_step_error = repr(exc)
        run.sector_allowed = set()


def _skip_buy(run: _RuleRun, symbol: str, reason: str) -> None:
    """新規買いを飛ばした理由を数えて記録に写す。"""
    run.skip_reasons[reason] += 1
    run.record.add_stopped_buy(str(symbol), reason)
    run.skipped += 1


def _buy_blocked_reason(run: _RuleRun, symbol: str) -> str | None:
    """新規買いを株数の計算の前に止める理由。止めないなら None。"""
    record = run.record
    if not run.buys_allowed:
        return _stopped_buy_reason(record)
    if str(symbol).replace(".T", "") in run.short_codes:
        logger.info("[rule] %s: 空売り中のため新規買いスキップ", symbol)
        return "short_held"
    if symbol not in run.sector_allowed:
        logger.info("[rule] %s: 相関ゲートか同一業種の上限で新規買いスキップ", symbol)
        corr_blocked = record.correlation_gate_allowed is False
        return "correlation_gate" if corr_blocked else "sector_cap"
    if run.position_count >= MAX_POSITIONS:
        logger.info("[rule] %s: 保有上限 %d 到達のため新規買いスキップ", symbol, MAX_POSITIONS)
        return "max_positions"
    if run.buy_orders_this_run >= MAX_ORDERS_PER_RUN:
        logger.info(
            "[rule] %s: 1ラン発注上限 %d 到達のため新規買いスキップ",
            symbol,
            MAX_ORDERS_PER_RUN,
        )
        return "max_orders_per_run"
    # 残る保有とこの回に買った銘柄に足して測り直し、線を割る候補だけ飛ばす（#3845。8:50 の #3599）
    if corr_blocks_candidate(run.corr_kept, symbol, run.market, evaluate_correlation_gate):
        logger.info("[rule] %s: 足すと相関ゲートの線を割るため新規買いスキップ", symbol)
        return "correlation_gate"
    return None


def _place_buy(run: _RuleRun, symbol: str, price: float) -> None:
    """新規買いの1銘柄を判定し、通れば株数を決めて発注する。"""
    blocked = _buy_blocked_reason(run, symbol)
    if blocked is not None:
        _skip_buy(run, symbol, blocked)
        return

    risk = run.risk
    lot = run.lot
    budget = run.budget_per_trade
    # 残高連動のハーフ Kelly 基準で株数を算出（残高不足時は 0 株 → スキップ）。
    # initial_budget_per_trade を渡したときだけ 1 銘柄あたりの投資上限として併用する（保守側）。
    # 渡さないときは calc_position_size の 残高 × MAX_POSITION_RATE だけで切り、元手に追従する（#1925）
    qty = risk.calc_position_size(symbol, price)
    sized_qty = qty
    budget_cap: int | None = None
    if budget is not None and price > 0 and budget > 0:
        budget_cap = (int(budget / price) // lot) * lot
        qty = min(qty, budget_cap)
    if qty <= 0:
        # 株数0の理由を分けて数える（#1748）
        if sized_qty > 0 and budget is not None:
            zero_key = ZERO_QTY_BUDGET_CAP
            zero_text = (
                f"1銘柄の予算の上限 予算={budget:.0f} "
                f"1単元の代金={price * lot:.0f} 算出株数={sized_qty}"
            )
        else:
            zero_key = zero_qty_skip_key(risk.zero_reason)
            zero_text = str(risk.zero_reason)
        logger.info("[rule] %s: 発注株数 0 → スキップ（%s）", symbol, zero_text)
        run.skip_reasons[zero_key] += 1
        run.record.add_zero_qty(
            str(symbol),
            zero_key,
            price=price,
            lot=lot,
            sized_qty=sized_qty,
            budget=budget,
        )
        run.skipped += 1
        return

    ticker = get_ticker(run.market, symbol)
    result = run.broker.send_order(
        symbol=ticker,
        side=OrderSide.BUY,
        qty=qty,
        order_type=OrderType.MARKET,
    )
    # 断られた買いは発注と数えず、保有・1回の上限の枠も使わない（#2298）。
    # 業種の枠は発注の前に候補で数え終えている（#2721）
    if _is_rejected(result):
        logger.error("  %s BUY 注文が断られた: %s", symbol, result)
        run.errors += 1
        run.record.add_failed(str(symbol), "BUY", "rejected")
        return
    run.buy_orders += 1
    run.buy_orders_this_run += 1
    run.position_count += 1
    run.corr_kept.append(str(symbol).replace(".T", ""))  # 次の候補はこの銘柄も数えて測る（#3845）
    # 株数を縮めと予算の上限のどれが決めたかを記録に写す（#3396）。判定には使わない
    run.record.add_placed_buy(
        str(symbol),
        price=price,
        sized_qty=sized_qty,
        budget_cap_qty=budget_cap,
        qty=qty,
    )
    logger.info(f"  BUY 注文: {symbol}  {qty}株  現在値={price:.0f}円")


def _place_sell(run: _RuleRun, symbol: str, price: float, pending: PendingExits) -> bool:
    """保有の1銘柄の売りを出す。約定待ちの売りや売れる株数0なら飛ばす。

    拘束の無い全株の売りを出して断られなかったときだけ True を返す（#2752）。
    """
    broker = run.broker
    # 紙で引けた足に届かなかった朝の指値だけなら取り消して売る（#2993）
    if pending.has(symbol, OrderSide.SELL) and not cancel_unreached_limit_sells(
        broker, str(symbol), pending, run.market, run.market_data_port
    ):
        run.pending_skipped.append(symbol)
        run.skip_reasons["pending_sell"] += 1
        run.skipped += 1
        return False
    pos = next((p for p in run.positions if p["symbol"] == symbol), None)
    # 返済の注文で拘束された分は売らない（#2935。ほかの売りの道の #1764 と同じ）
    qty = sellable_long_qty(pos) if pos is not None else 0
    if qty <= 0:
        logger.info("[rule] %s: 売れる株数 0 → 売りスキップ", symbol)
        run.skip_reasons["sell_zero_qty"] += 1
        run.skipped += 1
        return False
    ticker = get_ticker(run.market, symbol)
    result = broker.send_order(
        symbol=ticker,
        side=OrderSide.SELL,
        qty=qty,
        order_type=OrderType.MARKET,
    )
    if _is_rejected(result):
        logger.error("  %s SELL 注文が断られた: %s", symbol, result)
        run.errors += 1
        run.record.add_failed(str(symbol), "SELL", "rejected")
        return False
    run.sell_orders += 1
    logger.info(f"  SELL 注文: {symbol}  {qty}株  現在値={price:.0f}円")
    return True


def _process_signals(
    run: _RuleRun, signals: list[dict[str, Any]], pending: PendingExits, *, sells: bool
) -> None:
    """シグナルを順に見る。sells=True は保有の売りだけ、False は新規買いと飛ばしだけを扱う。

    売りを新規買いの判定より先に出し、全株を売った保有を相関ゲートで数えない（#2752）。
    """
    for item in signals:
        symbol = item["symbol"]
        signal = item["signal"]
        price = item.get("price") or 0.0
        is_sell = signal == -1 and symbol in run.held_symbols
        if is_sell != sells:
            continue

        try:
            if is_sell:
                if _place_sell(run, symbol, price, pending):
                    run.exited.add(str(symbol).replace(".T", ""))
            elif signal == 1 and symbol not in run.held_or_pending:
                _place_buy(run, symbol, price)
            else:
                # 保有中の BUY・保有の無い SELL は止めた理由と分け、シグナルの無い銘柄とも分ける
                if signal == 1:
                    run.skip_reasons["already_held"] += 1
                elif signal == -1:
                    run.skip_reasons["sell_not_held"] += 1
                else:
                    run.skip_reasons["no_signal"] += 1
                run.skipped += 1

        except Exception as exc:
            # 失敗はスキップと分けて数え、呼び出し元がジョブを失敗にできるようにする（#1075）。
            # ほかの銘柄の注文は止めない。
            logger.error(f"  {symbol} 注文失敗: {exc}", exc_info=True)
            run.errors += 1
            run.record.add_failed(str(symbol), _SIGNAL_SIDES.get(signal), "exception")


def _finish_run(
    run: _RuleRun,
    *,
    record_gate: bool,
    unavailable_symbols: Sequence[UnavailableSymbol],
    signals: list[dict[str, Any]],
    defer_buy_step_error: bool,
) -> dict[str, Any]:
    """結果をログと記録に書き、戻り値を組む。新規買いの手順の例外はここで投げ直す。"""
    record = run.record
    _log_pending_skips("ルールの売りシグナル", run.pending_skipped)
    # 約定待ちのため飛ばした売りを記録に写す（#2900）。判定と数には使わない
    record.pending_exit_skipped_symbols = [str(s) for s in run.pending_skipped]
    logger.info(
        f"ペーパートレード実行: BUY={run.buy_orders}  SELL={run.sell_orders}  "
        f"スキップ={run.skipped}  失敗={run.errors}"
    )
    if record_gate:
        # 新規買いの判定の手順の例外を投げ直す日も、投げる前に書く（#1514）
        record.skip_reasons = dict(run.skip_reasons)
        record.buy_orders = run.buy_orders
        record.sell_orders = run.sell_orders
        record.skipped = run.skipped
        record.errors = run.errors
        save_rule_gate_record(
            record,
            unavailable_symbols=unavailable_symbols,
            held_symbols=run.held_symbols,
            signals=signals,
        )
    if run.buy_step_error is not None and not defer_buy_step_error:
        raise run.buy_step_error
    stats: dict[str, Any] = {
        "buy_orders": run.buy_orders,
        "sell_orders": run.sell_orders,
        "skipped": run.skipped,
        "errors": run.errors,
        # 知らせに理由ごとの数を出すため、記録と同じ数を返す（#2114）
        "skip_reasons": dict(run.skip_reasons),
    }
    if unavailable_symbols:
        # 知らせに保有のうち判定できなかった銘柄を出すため、記録と同じ保有で返す（#3138）
        stats["unavailable_held_symbols"] = sorted(
            {str(u.symbol) for u in unavailable_symbols} & run.held_symbols
        )
    if run.buy_step_error is not None:
        # 呼び出し元が知らせの後に投げる（#3122）
        stats["buy_step_error"] = run.buy_step_error
    return stats


def execute_rule_paper_trades(
    signals: list[dict[str, Any]],
    market: str,
    initial_budget_per_trade: float | None = None,
    market_data_port=None,
    *,
    trade_diff_sink: TradeDiffSink,
    broker: BrokerBase | None = None,
    allow_new_buys: bool = True,
    record_gate: bool = False,
    unavailable_symbols: Sequence[UnavailableSymbol] = (),
    defer_buy_step_error: bool = False,
) -> dict[str, Any]:
    """
    シグナルに基づきペーパートレードを実行する。

    - BUY signal  → ポジション未保有の場合のみ買い注文
    - SELL signal → ポジション保有中の場合のみ売り注文

    Args:
        signals: run_rule_signal_pipeline の返り値
        market: マーケット識別子
        initial_budget_per_trade: 1銘柄あたりの最大投資額（概算）。None（既定）なら固定の額で
            切らず、calc_position_size の 残高 × MAX_POSITION_RATE の上限だけで切る（#1925）
        market_data_port: MarketDataPort 実装（呼び出し元から注入）
        trade_diff_sink: 約定乖離の記録先（TradeDiffSink 実装。合成ルートが必ず渡す）
        broker: 注文を出す先（省略時は PaperBroker。影の運用では ShadowBroker）
        allow_new_buys: False なら新規の BUY だけ止めて skipped に数え、保有の SELL は出す
            （シグナルを出せなかった銘柄が多すぎる日。#1191）
        record_gate: True なら新規買いを止めた判定と止めた理由ごとの数を
            results/orders/rule/<JST の日付>.json に書く（16:30 のジョブ。#1514）。
            書き込みの失敗は ERROR のログだけで、注文と戻り値は変えない。
            保有を読めず発注を中止する日も書く（#1549）
        unavailable_symbols: シグナルを出せなかった銘柄（RuleSignalBatch.unavailable）。
            record_gate=True のとき、そのまま記録に写し、保有中の銘柄を別の一覧にも写す
            （#1520）。判定と注文には使わない。保有のうち signals にも unavailable_symbols にも
            入らない銘柄は、判定の対象に入らなかった保有として記録に写す（#1527）
        defer_buy_step_error: True なら新規買いの判定の手順の例外を投げずに、戻り値の
            "buy_step_error" に入れて返す。呼び出し元が知らせの後に投げる（16:00 のジョブ。#3122）

    Returns:
        {"buy_orders": int, "sell_orders": int, "skipped": int, "errors": int,
        "skip_reasons": dict[str, int]}
        errors は注文（株数の計算を含む）が例外で落ちた銘柄と、送りの答えが断りだった
        銘柄（#2298）の数で、skipped に含めない。
        skip_reasons は skipped の理由ごとの数で、和は skipped と同じ（#2114）。
    """
    if broker is None:
        broker = PaperBroker(
            market_data_port=market_data_port,
            trade_diff_sink=trade_diff_sink,
        )
    risk = RiskManager(broker, market=market)
    lot = get_lot_size(market)
    record = RuleGateRecord(market=market, allow_new_buys=allow_new_buys)
    positions = _read_positions(
        broker,
        record,
        record_gate=record_gate,
        unavailable_symbols=unavailable_symbols,
        signals=signals,
    )
    held_symbols = {p["symbol"] for p in positions}
    # 約定待ちの BUY は朝の約定まで get_positions に出ないため、新規買いの数えに足す（#1176）。
    # SELL の分かれ道は約定済みの保有（held_symbols）だけを見る。読み込みは新規買いの手順の
    # 中で行い、読めない日は新規を止め保有の SELL を出してからジョブを失敗にする（#1465・#1539）
    # 空売り中の銘柄へ逆向きの新規買いを重ねない（#1349）。読めなければ新規買いの手順で止まる
    run = _RuleRun(
        broker=broker,
        risk=risk,
        market=market,
        lot=lot,
        record=record,
        positions=positions,
        held_symbols=held_symbols,
        held_or_pending=set(held_symbols),
        budget_per_trade=initial_budget_per_trade,
        market_data_port=market_data_port,
        allow_new_buys=allow_new_buys,
        position_count=len(held_symbols),
    )

    if not allow_new_buys:
        logger.warning("[rule] 呼び出し元の指定で新規買いを停止し、保有の決済だけ出す")
    # 朝の約定で据え置かれた SELL がある銘柄には2本目を出さない（#1169。8:50 の道と同じ確かめ）
    pending = run.pending = _load_pending_exits(broker)
    # 保有の売りを先に出し、全株を売った保有を相関ゲートで数えない（#2752。8:50 の #2396 と同じ順）
    _process_signals(run, signals, pending, sells=True)
    _prepare_new_buys(run, signals)
    # 株数の計算に入る日だけ株数0の一覧を [] で始め、止めた日の null と分ける（#2858）
    if run.buys_allowed and record.correlation_gate_allowed is not False:
        record.zero_qty_symbols = []
        record.placed_buy_symbols = []

    _process_signals(run, signals, pending, sells=False)
    return _finish_run(
        run,
        record_gate=record_gate,
        unavailable_symbols=unavailable_symbols,
        signals=signals,
        defer_buy_step_error=defer_buy_step_error,
    )
