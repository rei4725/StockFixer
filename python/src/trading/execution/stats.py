"""OrderExecutionPipeline の集計型定義。"""

from collections.abc import Mapping
from typing import Any, TypedDict

from src.trading.brokers.base import OrderSide, OrderType


class OrderDetail(TypedDict):
    """出した注文の1件（自動発注の知らせの明細、#1876）。price は指値。成行は is_market"""

    symbol: str
    side: int
    qty: int
    price: float
    is_market: bool


class OrderExecutionStats(TypedDict):
    buy_orders: int
    sell_orders: int
    short_orders: int
    skipped: int
    skipped_min_change: int
    skip_reasons: dict[str, int]  # skipped の理由ごとの数。和は skipped と一致する（#1765）
    # 業種の上限で落とした新規買いの候補の業種ごとの数。和は skip_reasons の sector_cap（#1908）
    # 業種の上限を当てなかった朝は None（#2870）
    sector_cap_by_sector: dict[str, int] | None
    # 株数0で飛ばした新規の候補。行は symbol・side（buy か short）・reason・price・lot_cost（#2610）
    # 新規の候補の走査に入らなかった朝は None（#2870）
    zero_qty_symbols: list[dict[str, Any]] | None
    # ゲートで止めた新規買いの候補。行は symbol・reason（skip_reasons の鍵）。16:30 の
    # stopped_buy_symbols（#2829）と同じ形。新規買いの段に入らなかった朝は None（#3821）
    stopped_buy_symbols: list[dict[str, str]] | None
    errors: int
    trading_stopped: bool
    stop_reason: str | None
    reason_code: str | None
    daily_loss: float | None
    daily_loss_limit: float | None
    total_turnover: float
    # 相関ゲートで新規買いを止めたか。評価しなかった朝は None（#3100）
    correlation_blocked: bool | None
    # 相関ゲートの ENC と平均相関。測れなかった・評価しなかった朝は None（#2820）
    enc: float | None
    avg_correlation: float | None
    # 相関ゲートの ENC を数えた銘柄の数（保有と約定待ちの BUY、#2261）。評価しなかった朝は None（#2835）
    correlation_n_symbols: int | None
    # 相関ゲートの ENC を数えた銘柄（銘柄の順、#2594）。評価しなかった朝は None（#2835）
    correlation_symbols: list[str] | None
    # 相関ゲートと業種の枠から外した保有（銘柄の順、#3945。16:30 と同じ鍵）。同じ回に成行で全株を
    # 売った保有と、その前から全株に約定待ちの成行 SELL が付いた紙の保有。評価しなかった朝は None
    correlation_excluded_sells: list[str] | None
    correlation_excluded_pending_sells: list[str] | None
    n_held_symbols: int
    held_symbols_list: list[str]
    # SL/TP を評価できなかった保有。走査に入らなかった朝は None（#2846）
    sl_tp_unevaluable_symbols: list[str] | None
    # 売れる・返せる株数が0で飛ばした決済。行は symbol・step（sl_tp・sell・short_cover）・qty と
    # hold_qty か pending_qty。どの決済の走査にも入らなかった朝は None（#2901）
    zero_qty_exit_skipped_symbols: list[dict[str, Any]] | None
    # 約定待ちの決済のため飛ばした決済。行は symbol と step（sl_tp・sell・short_cover）。
    # どの道の走査にも入らなかった朝は None（#2888）
    pending_exit_skipped_symbols: list[dict[str, str]] | None
    sl_tp_rejected_symbols: list[str]  # SL/TP の決済を送ったが断られた銘柄（#2279）
    order_rejected_symbols: list[str]  # 予想の売り・新規・SHORT_COVER を送ったが断られた（#2297）
    # 例外で落ちた注文の銘柄。行は symbol と step（sl_tp_check・sell・buy など。#2526）
    order_exception_symbols: list[dict[str, str]]
    held_without_prediction_symbols: list[str] | None  # 判定をしなかった日は None（#1530）
    stale_prediction_reason: str | None
    # optimal_params.json が読めず新規を止めた朝の理由。読めた朝は None（#2191）
    params_unreadable_reason: str | None
    threshold_scale: float | None
    # 銘柄ごとの倍率の最小・最大・床と天井の銘柄の数・数えた数。数えられない朝は None（#3861）
    threshold_scale_min: float | None
    threshold_scale_max: float | None
    threshold_scale_at_floor_count: int | None
    threshold_scale_at_cap_count: int | None
    threshold_scale_n: int | None
    order_record_written: bool  # その回の記録を書きに行ったか。二重に書かない（#1548）
    order_details: list[OrderDetail]  # 出した注文の明細（#1876）
    # リスクゲートの連続損失の数と上限。ゲートを評価できなかった朝は None（#2239）
    consecutive_losses: int | None
    consecutive_loss_limit: int | None
    # DD の率と新規の株数を縮める倍率。測れなかった朝は None（#3349）
    dd_ratio: float | None
    dd_scale: float | None
    # VIX と新規の株数を縮める倍率。新規を止めた・読めなかった朝は None（#3382）
    vix: float | None
    vix_scale: float | None


def _new_stats() -> OrderExecutionStats:
    """run_daily_orders の集計の初期値を返す。"""
    return {
        "buy_orders": 0,
        "sell_orders": 0,
        "short_orders": 0,
        "skipped": 0,
        "skipped_min_change": 0,
        "skip_reasons": {},
        "sector_cap_by_sector": None,  # 業種の上限を当てた朝だけ {} から数える（#2870）
        "zero_qty_symbols": None,  # 新規の候補の走査に入った朝だけ [] から足す（#2870）
        "stopped_buy_symbols": None,  # 新規買いの段に入った朝だけ [] から足す（#3821）
        "errors": 0,
        "trading_stopped": False,
        "stop_reason": None,
        "reason_code": None,
        "daily_loss": None,  # ゲートを評価できなかった朝は None（#2825）
        "daily_loss_limit": None,
        "total_turnover": 0.0,
        "correlation_blocked": None,  # 相関ゲートを評価した朝だけ true か false（#3100）
        "enc": None,
        "avg_correlation": None,
        "correlation_n_symbols": None,
        "correlation_symbols": None,
        "correlation_excluded_sells": None,  # 相関ゲートを評価した朝だけ一覧にする（#3945）
        "correlation_excluded_pending_sells": None,
        "n_held_symbols": 0,
        "held_symbols_list": [],
        "sl_tp_unevaluable_symbols": None,
        "zero_qty_exit_skipped_symbols": None,  # 決済の走査に入った朝だけ [] から足す（#2901）
        "pending_exit_skipped_symbols": None,
        "sl_tp_rejected_symbols": [],
        "order_rejected_symbols": [],
        "order_exception_symbols": [],
        "held_without_prediction_symbols": None,
        "stale_prediction_reason": None,
        "params_unreadable_reason": None,
        "threshold_scale": None,
        "threshold_scale_min": None,
        "threshold_scale_max": None,
        "threshold_scale_at_floor_count": None,
        "threshold_scale_at_cap_count": None,
        "threshold_scale_n": None,
        "order_record_written": False,
        "order_details": [],
        "consecutive_losses": None,
        "consecutive_loss_limit": None,
        "dd_ratio": None,
        "dd_scale": None,
        "vix": None,
        "vix_scale": None,
    }


def note_order(
    stats: OrderExecutionStats,
    symbol: str,
    side: OrderSide,
    qty: int,
    order_type: OrderType,
    order_price: float,
) -> None:
    """出した注文を向きの件数に1つ数え、知らせの明細に1件足す（#1876）

    BUY は buy_orders、SELL は sell_orders、SHORT・SHORT_COVER は short_orders に数える。
    """
    if side == OrderSide.BUY:
        stats["buy_orders"] += 1
    elif side == OrderSide.SELL:
        stats["sell_orders"] += 1
    else:
        stats["short_orders"] += 1
    stats.setdefault("order_details", []).append(
        {
            "symbol": str(symbol),
            "side": int(side),
            "qty": int(qty),
            "price": float(order_price or 0.0),
            "is_market": order_type == OrderType.MARKET,
        }
    )


# SL/TP の判定で optimal_params.json が読めず、既定の損切りの線にした保有の段（#2548）
SL_TP_PARAMS_DEFAULT_STEP = "sl_tp_params_default"


def count_params_default_holdings(stats: Mapping[str, Any]) -> int:
    """order_exception_symbols のうち、SL/TP を既定の損切りの線で判定した保有の数（#2548）。"""
    rows = stats.get("order_exception_symbols") or []
    return sum(1 for row in rows if row.get("step") == SL_TP_PARAMS_DEFAULT_STEP)


def count_params_gate(stats: Mapping[str, Any]) -> int:
    """optimal_params.json が読めず新規を止めた日は1（#2191）。"""
    return 1 if stats.get("params_unreadable_reason") else 0


def order_failure_count(stats: Mapping[str, Any]) -> int:
    """errors から params の門の1件と既定の線の保有を引いた、注文の失敗の数（#2570）。

    完了の知らせ・ジョブの失敗の文（orchestration の auto_order_notify）と 8:50 の記録
    （gate_record）が同じ数を出すよう、ここの1か所で数える（#2583）。
    """
    errors = int(stats.get("errors", 0))
    return errors - count_params_gate(stats) - count_params_default_holdings(stats)


def start_zero_qty(stats: OrderExecutionStats) -> list[dict[str, Any]]:
    """株数の計算に入る朝に zero_qty_symbols を [] で始め、その一覧を返す（#2870）。

    入らなかった朝は None のまま残し、記録で null にして、測って0件だった朝と分ける。
    """
    rows = stats.get("zero_qty_symbols")
    if rows is None:
        rows = []
        stats["zero_qty_symbols"] = rows
    return rows


def note_zero_qty(
    stats: OrderExecutionStats, symbol: str, side: str, reason: str, price: float, lot: int
) -> None:
    """株数0で飛ばした新規の候補を1行足す（#2610）。数は count_skip が数え、判定には使わない。

    行の形は 16:30 の RuleGateRecord.zero_qty_symbols（#1997）にそろえ、side（buy か short）を足す。
    """
    start_zero_qty(stats).append(
        {
            "symbol": str(symbol),
            "side": side,
            "reason": reason,
            "price": float(price),
            "lot_cost": float(price * lot),
        }
    )


def start_stopped_buys(stats: OrderExecutionStats) -> list[dict[str, str]]:
    """新規買いの段に入る朝に stopped_buy_symbols を [] で始め、その一覧を返す（#3821）。"""
    rows = stats.get("stopped_buy_symbols")
    if rows is None:
        rows = []
        stats["stopped_buy_symbols"] = rows
    return rows


def note_stopped_buy(stats: OrderExecutionStats, symbol: str, reason: str) -> None:
    """ゲートで止めた新規買いの候補を数え、銘柄を1行足す（#3821。16:30 の add_stopped_buy の形）。"""
    count_skip(stats, reason)
    start_stopped_buys(stats).append({"symbol": str(symbol), "reason": reason})


def start_zero_qty_exits(stats: OrderExecutionStats) -> list[dict[str, Any]]:
    """決済の走査に入る朝に zero_qty_exit_skipped_symbols を [] で始め、その一覧を返す（#2901）。

    入らなかった朝（保有を読めずに落ちた朝）は None のまま残し、記録で null にする。
    """
    rows = stats.get("zero_qty_exit_skipped_symbols")
    if rows is None:
        rows = []
        stats["zero_qty_exit_skipped_symbols"] = rows
    return rows


def note_zero_qty_exit(
    stats: OrderExecutionStats, symbol: str, step: str, pos: Mapping[str, Any], *, is_short: bool
) -> None:
    """売れる・返せる株数が0で飛ばした決済を1行足す（#2901）。判定と数には使わない。

    買い持ちは返済の注文で拘束された hold_qty、空売りは約定待ちの pending_qty を写す。
    """
    locked_key = "pending_qty" if is_short else "hold_qty"
    start_zero_qty_exits(stats).append(
        {
            "symbol": str(symbol),
            "step": step,
            "qty": int(pos.get("qty") or 0),
            locked_key: int(pos.get(locked_key) or 0),
        }
    )


def note_exception(stats: OrderExecutionStats, symbol: str, step: str) -> None:
    """例外で落ちた注文の銘柄を step つきで1行足す（#2526）。errors は呼び出し元が数える。"""
    stats.setdefault("order_exception_symbols", []).append({"symbol": str(symbol), "step": step})


_MIN_CHANGE_KEYS = ("min_change", "sell_min_change")


def count_skip(stats: OrderExecutionStats, reason: str) -> None:
    """飛ばした候補を skipped と理由ごとの skip_reasons に1つ数える（#1765）。

    鍵は 16:30 の記録（RuleGateRecord）とそろえる。max_positions は保有上限、min_change は
    変動の小ささ（R-214）、sell_min_change は売りシグナルの変動の小ささ、no_price は現在値なし、
    low_confidence は確信度の見送り（R-308）、株数0は zero_qty_skip_key の鍵（#1748）。
    変動の小ささは従来どおり skipped_min_change にも数える。
    """
    stats["skipped"] += 1
    reasons = stats["skip_reasons"]
    reasons[reason] = reasons.get(reason, 0) + 1
    if reason in _MIN_CHANGE_KEYS:
        stats["skipped_min_change"] += 1
