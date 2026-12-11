"""買い候補の選別と保有銘柄・エグジットシグナルの判定。"""

import os
from collections import Counter
from datetime import date, timedelta
from typing import Any, Iterable

import pandas as pd

from config.settings import MAX_ORDERS_PER_RUN, MAX_SECTOR_POSITIONS
from src.domain.sector_cap import filter_by_sector_cap
from src.domain.trading_rules import ML_EXIT_PROB_THRESHOLD as _ML_EXIT_PROB_THRESHOLD
from src.trading.brokers.base import BrokerBase, OrderSide, OrderType
from src.trading.models.exit_model import ExitModel
from src.utils.db import db_connection
from src.utils.japan_time import now_jst
from src.utils.logger import get_logger
from src.utils.sector_constraints import get_symbol_sector

from .sl_tp import _created_before_today
from .stats import OrderExecutionStats, count_skip

logger = get_logger(__name__)


def _count_dropped(stats: OrderExecutionStats, n_dropped: int, reason: str, label: str) -> None:
    """落とした候補を reason の鍵で skipped と skip_reasons に数え、件数をログに出す（#1770）。"""
    if n_dropped <= 0:
        return
    logger.info("[exec] %s で候補 %d 件を落とした（%s）", label, n_dropped, reason)
    for _ in range(n_dropped):
        count_skip(stats, reason)


def _cap_per_run(
    candidates: pd.DataFrame, stats: OrderExecutionStats, allowed: bool = True
) -> pd.DataFrame:
    """1回の発注の上限（MAX_ORDERS_PER_RUN）で先頭から切り、落とした候補を数える（#1770）。

    鍵は 16:30 の RuleGateRecord とそろえて max_orders_per_run。allowed が偽（リスクのゲートで
    新規を止めた回）は 0 件を返し、上限で落としたとは数えない。
    """
    if not allowed:
        return candidates.head(0)
    kept = candidates.head(MAX_ORDERS_PER_RUN)
    _count_dropped(stats, len(candidates) - len(kept), "max_orders_per_run", "1回の発注の上限")
    return kept


def _select_buy_signals(
    candidates: pd.DataFrame,
    held_symbols: Iterable[str],
    market: str,
    stats: OrderExecutionStats,
) -> pd.DataFrame:
    """新規買いの候補に業種の上限と1回の発注の上限を当てる。選び方と順は変えない（#1770）。

    業種の上限で落とした候補は sector_cap、head で落とした候補は max_orders_per_run に数える
    （鍵は 16:30 の RuleGateRecord とそろえる）。業種の上限で落とした候補の業種ごとの数は
    sector_cap_by_sector に足す（#1908）。ここに入った朝だけ {} から数える（#2870）。
    """
    dropped_by_sector = stats.get("sector_cap_by_sector")
    if dropped_by_sector is None:
        dropped_by_sector = {}
        stats["sector_cap_by_sector"] = dropped_by_sector
    limited = _apply_buy_sector_limit(
        candidates,
        held_symbols=held_symbols,
        market=market,
        dropped_by_sector=dropped_by_sector,
    )
    _count_dropped(stats, len(candidates) - len(limited), "sector_cap", "業種の上限")
    return _cap_per_run(limited, stats)


def _apply_buy_sector_limit(
    predictions: pd.DataFrame,
    max_sector_positions: int = MAX_SECTOR_POSITIONS,
    held_symbols: Iterable[str] = (),
    market: str = "jp",
    dropped_by_sector: dict[str, int] | None = None,
) -> pd.DataFrame:
    """買い候補に同一セクター上限を適用する。

    held_symbols を渡すと、保有中の銘柄の業種の数と候補の数の和で上限を判定する（#908）。
    dropped_by_sector を渡すと、上限で落とした候補の業種ごとの数を足す。業種は判定で
    引いたものを使い、引き直さない（#1908）。
    """
    if predictions.empty or max_sector_positions <= 0:
        return predictions.copy()

    held_sector_counts = Counter(get_symbol_sector(market, s) for s in sorted(held_symbols))

    score_col = (
        "multi_horizon_score" if "multi_horizon_score" in predictions.columns else "diff_ratio"
    )
    ordered_rows = list(predictions.sort_values(score_col, ascending=False).iterrows())
    sector_cache: dict[int, str] = {}

    def _sector_getter(item: tuple[int, pd.Series]) -> str:
        idx, row = item
        if idx not in sector_cache:
            sector_cache[idx] = get_symbol_sector(str(row["market"]), str(row["symbol"]))
        return sector_cache[idx]

    selected_rows = filter_by_sector_cap(
        ordered_rows,
        max_sector_positions=max_sector_positions,
        sector_getter=_sector_getter,
        initial_counts=held_sector_counts,
    )
    if dropped_by_sector is not None:
        kept_ids = {id(item) for item in selected_rows}
        for item in ordered_rows:
            if id(item) not in kept_ids:
                sector = sector_cache[item[0]]
                dropped_by_sector[sector] = dropped_by_sector.get(sector, 0) + 1
    if not selected_rows:
        return predictions.iloc[0:0].copy()

    selected_index = [idx for idx, _ in selected_rows]
    limited = predictions.loc[selected_index].copy()
    limited["sector"] = [sector_cache[idx] for idx, _ in selected_rows]
    return limited


def _get_held_symbols(broker: BrokerBase) -> set[str]:
    """保有中の銘柄コードセットを返す"""
    positions = broker.get_positions()
    return {p["symbol"].replace(".T", "") for p in positions if p.get("qty", 0) > 0}


def _get_pending_buy_symbols(broker: BrokerBase) -> set[str]:
    """約定待ちの BUY の銘柄コードを返す。読む関数が無い Broker は空（#1137）。

    読めない日を0件と取り違えると上限が甘くなるため、例外は上へ出す（#1465）。
    """
    reader = getattr(broker, "get_pending_buy_symbols", None)
    if reader is None:
        return set()
    try:
        return {str(s).replace(".T", "") for s in reader()}
    except Exception:
        logger.error("[exec] 約定待ちの BUY を読めない（新規は止める）", exc_info=True)
        raise


def _drop_unreached_held_buys(
    broker: BrokerBase, symbols: set[str], after_close: bool = False
) -> set[str]:
    """約定待ちの BUY の銘柄から、届かなかった前の日の指値を取り消した銘柄を除いて返す（#3008）。

    前の朝の場中の足で据え置いた指値の BUY は、9:05 に前の日の引けた足で判定され、届かなければ
    失効する。8:50 には足が引けているので、届かなかった銘柄は取り消して今朝の買いの候補に戻し、
    保有の上限にも数えない。symbols は _get_pending_buy_symbols が読んだ銘柄。紙でなければそのまま返す。
    after_close は 16:30 の道が使い、判定の日を翌日にして今朝の注文も今日の引けた足で見る（#3049）。
    """
    if not symbols or broker.broker_name != "paper":
        return symbols
    judge_day = now_jst().date() + timedelta(days=1) if after_close else None
    return symbols - _cancel_unreached_held_buys(broker, symbols, judge_day)


def _created_before(created_at: Any, judge_day: date | None) -> bool:
    """注文が判定の日（None なら今日）より前に出たか。"""
    if judge_day is None:
        return _created_before_today(created_at)
    if created_at is None:
        return False
    ts = pd.Timestamp(created_at)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")  # created_at の列は tz 無しの UTC
    return bool(ts.tz_convert("Asia/Tokyo").date() < judge_day)


def _cancel_unreached_held_buys(
    broker: BrokerBase, symbols: set[str], judge_day: date | None = None
) -> set[str]:
    """約定待ちの BUY がどれも判定の日より前の指値で、引けた足で届いていない銘柄を取り消して返す。

    成行が混じる・判定の日の注文・足を読めない・引けた足がまだ無い・届いた・取り消しが落ちた
    銘柄は返さず、今までどおり約定待ちと数える。判定を持たない broker は空を返す。
    """
    judge = getattr(broker, "held_limit_reached", None)
    if judge is None:
        return set()
    try:
        rows = _read_pending_buy_orders()
    except Exception:
        logger.error("[exec] 約定待ちの BUY の注文を読めない（取り消さずに数える）", exc_info=True)
        return set()
    by_symbol: dict[str, list[tuple[Any, ...]]] = {}
    for row in rows:
        code = str(row[1]).replace(".T", "")
        if code in symbols:
            by_symbol.setdefault(code, []).append(row)
    cancelled: set[str] = set()
    for code, orders in sorted(by_symbol.items()):
        if _all_held_buys_unreached(judge, code, orders, judge_day) and _cancel_buys(
            broker, code, orders
        ):
            cancelled.add(code)
    return cancelled


def _read_pending_buy_orders() -> list[tuple[Any, ...]]:
    """paper_orders から約定待ちの BUY の行を読む（注文番号・銘柄・型・市場・予想の時刻・出した時刻・指値）。"""
    with db_connection() as con:
        rows = con.execute(
            "SELECT order_id, symbol, order_type, market, predicted_at, created_at, price "
            "FROM paper_orders WHERE status = 'pending' AND side = %s",
            [int(OrderSide.BUY)],
        ).fetchall()
    return [tuple(r) for r in rows]


def _all_held_buys_unreached(
    judge: Any, code: str, orders: list[tuple[Any, ...]], judge_day: date | None = None
) -> bool:
    """銘柄の約定待ちの BUY がどれも、判定の日より前の引けた足で届かなかった指値か。"""
    extra: dict[str, Any] = {} if judge_day is None else {"today": judge_day}
    for order_id, _, order_type, market, predicted_at, created_at, price in orders:
        if order_type is None or int(order_type) != int(OrderType.LIMIT):
            return False
        if market == "us" or price is None or not _created_before(created_at, judge_day):
            return False
        try:
            reached = bool(
                judge(
                    code,
                    int(OrderSide.BUY),
                    float(price),
                    market,
                    predicted_at,
                    created_at,
                    require_closed_bar=True,
                    **extra,
                )
            )
        except Exception:
            logger.info(
                "[exec] %s: 約定待ちの指値の BUY（%s）が引けた足で届いたかを読めない。約定待ちと数える",
                code,
                order_id,
                exc_info=True,
            )
            return False
        if reached:
            return False
    return True


def _cancel_buys(broker: BrokerBase, code: str, orders: list[tuple[Any, ...]]) -> bool:
    """届かなかった指値の BUY を取り消す。落ちたら False で、約定待ちと数える。"""
    order_ids = [str(row[0]) for row in orders]
    try:
        for order_id in order_ids:
            broker.cancel_order(order_id)
    except Exception:
        logger.error(
            "[exec] %s: 届かなかった指値の BUY を取り消せない。約定待ちと数える",
            code,
            exc_info=True,
        )
        return False
    logger.info(
        "[exec] %s: 約定待ちの指値の BUY は前の日の引けた足で届かず 9:05 に失効するため取り消した: %s",
        code,
        order_ids,
    )
    return True


def _get_rule_buy_symbols_placed_today(broker: BrokerBase) -> set[str]:
    """今日のルールの回が出した約定待ちの BUY の銘柄コードを返す。読む関数が無い Broker は空（#1660）

    読めない日の扱いは _get_pending_buy_symbols と同じで、例外は上へ出す。
    """
    reader = getattr(broker, "get_rule_buy_symbols_placed_today", None)
    if reader is None:
        return set()
    try:
        return {str(s).replace(".T", "") for s in reader()}
    except Exception:
        logger.error("[exec] 今日のルールの回の BUY を読めない（新規は止める）", exc_info=True)
        raise


def _load_exit_model(market: str) -> ExitModel | None:
    """
    保存済みの ExitModel を models/ から読み込む。

    モデルファイルが存在しない場合は None を返し、固定閾値ロジックにフォールバックする。
    モデルパス: {models_dir}/{market}_ExitModel.joblib
    """
    from src.utils.data_path_utils import get_models_dir

    model_path = os.path.join(get_models_dir(), f"{market}_ExitModel.joblib")
    if not os.path.exists(model_path):
        logger.debug("[exit_model] 学習済み ExitModel が見つかりません: %s", model_path)
        return None
    try:
        exit_model = ExitModel(model_name="ExitModel")
        exit_model.load_model(model_path)
        logger.info("[exit_model] ExitModel をロードしました: %s", model_path)
        return exit_model
    except Exception:
        logger.error("[exit_model] ExitModel のロードに失敗しました: %s", model_path, exc_info=True)
        return None


def _compute_ml_exit_signals(
    held_predictions: pd.DataFrame,
    exit_model: ExitModel,
    threshold: float = _ML_EXIT_PROB_THRESHOLD,
) -> set[str]:
    """
    ML モデルで保有銘柄のエグジット確率を計算し、閾値超の銘柄セットを返す。

    Args:
        held_predictions: 保有中銘柄の予測 DataFrame（symbol 列を含む）
        exit_model: 学習済み ExitModel
        threshold: エグジット判定の確率閾値

    Returns:
        ML エグジットシグナルが発火した銘柄コードのセット
    """
    if held_predictions.empty:
        return set()
    try:
        X = ExitModel.prepare_features(held_predictions)
        proba = exit_model.predict(X)
        exit_mask = proba >= threshold
        triggered = set(held_predictions.loc[exit_mask.values, "symbol"].astype(str))
        if triggered:
            logger.info(
                "[exit_model] ML エグジットシグナル発火: %s (threshold=%.2f)",
                sorted(triggered),
                threshold,
            )
        return triggered
    except Exception:
        logger.error("[exit_model] ML エグジット確率計算でエラー", exc_info=True)
        return set()


def _determine_entry_horizon(row: pd.Series) -> int:
    """予測行の中で最大絶対変化率を持つホライズン（日数）を返す。"""
    candidates: dict[int, float] = {1: abs(float(row.get("diff_ratio") or 0.0))}
    for h, col in [(3, "diff_ratio_3d"), (5, "diff_ratio_5d"), (10, "diff_ratio_10d")]:
        if col in row.index:
            v = row[col]
            if v is not None and not (isinstance(v, float) and pd.isna(v)):
                try:
                    candidates[h] = abs(float(v))
                except (TypeError, ValueError):
                    pass
    return max(candidates, key=lambda k: candidates[k])
