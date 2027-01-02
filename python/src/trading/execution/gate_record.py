"""発注の回ごとに、新規を止めた判定を JST の日付の JSON に書く（8:50 は #1511、16:30 は #1514）。

置き場: 8:50 は results/orders/<JST の日付>.json、16:30 のルールの道は
results/orders/rule/<JST の日付>.json（8:50 の記録を上書きしない。同じ道のやり直しは上書きする）。
ゲートの判定はそのまま写す。skipped の理由ごとの数 skip_reasons も写す（#1765）。
8:50 の記録には SL/TP を評価できなかった保有の銘柄と数も写す（#1516）。
断られた SL/TP の決済と予想の注文の銘柄と数も写し、16:30 は errors に数えた注文の銘柄を写す（#2514）。
8:50 の記録には例外で落ちた SL/TP と予想の注文の銘柄も step つきで写す（#2526）。
売れる・返せる株数が0で飛ばした SL/TP・予想の売り・SHORT_COVER も step と株数つきで写す（#2901）。
8:50 の記録には約定待ちの決済のため飛ばした決済の銘柄も step つきで写す（#2888）。
売りの判定に使える予想が無かった保有の銘柄と数も写し、判定をしなかった日は null にする（#1530）。
16:30 の記録にはシグナルを出せなかった銘柄と、そのうち保有中の銘柄の一覧と数も写す（#1520）。
その日のルールの判定の対象に入らなかった保有の一覧と数も写す（#1527）。
16:30 に保有を読めなかった日は、保有で分ける一覧と数を null にする（#1549）。
16:30 の記録には約定待ちの SELL のため飛ばした保有の売りの銘柄と数も写す（#2900）。
8:50 にトークンを取れなかった朝は、その失敗を token_error に写す（#1533）。
手順が例外で途中で落ちた朝は、その例外を entry_error に写す（#1548）。
8:50 の errors は注文の失敗に、params が読めず新規を止めた門の1件（#2191）と SL/TP を既定の
損切りの線で判定した保有（#2548）を足した数のまま残す。それらを引いた注文の失敗の数は
order_failure_count に写す（#2583。数え方は stats.order_failure_count の1か所）。
8:50 の記録には出した注文の明細 placed_orders とその数も写す（#3436）。
8:50 の記録には銘柄ごとの閾値の倍率の最小・最大・床と天井に張り付いた数・数えた数も写す（#3861）。
8:50 の記録には相関ゲートと業種の枠から外した保有も 16:30 と同じ鍵で写す（#3945）。
書き込みの失敗は ERROR のログで知らせ、発注は止めない。
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol

import pandas as pd

from src.trading.types import CorrelationGateResult, TradingGateStatus
from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import get_results_dir
from src.utils.japan_time import now_jst
from src.utils.logger import get_logger

from .params import threshold_scale_spread, threshold_scale_summary
from .stats import OrderExecutionStats, order_failure_count

logger = get_logger(__name__)

_GATE_KEYS = (
    "trading_stopped",
    "stop_reason",
    "reason_code",
    "daily_loss",
    "daily_loss_limit",
    "correlation_blocked",
    "enc",
    "avg_correlation",
    "correlation_n_symbols",  # ENC を数えた銘柄の数（#2261。16:30 の #2262 と同じ鍵）
    "stale_prediction_reason",
    "params_unreadable_reason",
    "threshold_scale",
    "threshold_scale_min",  # 銘柄ごとの倍率の散らばり（#3861）。数えられない朝は null
    "threshold_scale_max",
    "threshold_scale_at_floor_count",
    "threshold_scale_at_cap_count",
    "threshold_scale_n",
    "buy_orders",
    "sell_orders",
    "short_orders",
    "skipped",
    "skipped_min_change",
    "errors",
    "consecutive_losses",  # リスクゲートの連続損失の数と上限（#2239。16:30 の #2221 と同じ鍵）
    "consecutive_loss_limit",
    "dd_ratio",  # DD の率と、それで新規の株数を縮める倍率（#3349）。測れなかった朝は null
    "dd_scale",
    "vix",  # VIX と、それで新規の株数を縮める倍率（#3382）。新規を止めた・読めない朝は null
    "vix_scale",
)


def _float_or_none(value: Any) -> float | None:
    """ゲートの数の値を記録に写す。数でない値（未設定など）は None にする。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _int_or_none(value: Any) -> int | None:
    """ゲートの回数の値を記録に写す。整数でない値（未設定など）は None にする。"""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def _write_record(dest: Path, payload: dict[str, Any]) -> None:
    write_json_atomic(dest, payload)


def held_without_prediction(predictions: pd.DataFrame, held_symbols: Collection[str]) -> list[str]:
    """統合スコアのある予想の行が無い保有を銘柄の順に返し、WARNING に出す（#1530）。

    行の無い保有と統合スコアが NaN の保有は、売りシグナルの比べが成り立たない。
    """
    scored = predictions.loc[predictions["multi_horizon_score"].notna(), "symbol"]
    missing = sorted(set(held_symbols) - set(scored))
    if missing:
        logger.warning(
            "[exec] 予想の行が無いか統合スコアが NaN で売りの判定ができない保有が %d件: %s",
            len(missing),
            missing,
        )
    return missing


def note_gate_values(
    stats: OrderExecutionStats,
    gate_status: TradingGateStatus,
    corr_gate: CorrelationGateResult,
    predictions: pd.DataFrame,
    held_symbols: Collection[str],
) -> None:
    """ゲートの値を記録のために stats に写す（#2859 で runner から移した）。判定には使わない。"""
    stats.update(
        {
            "daily_loss": gate_status.daily_loss,
            "daily_loss_limit": gate_status.daily_loss_limit,
            "n_held_symbols": len(held_symbols),
            "held_symbols_list": sorted(held_symbols),
            "held_without_prediction_symbols": held_without_prediction(predictions, held_symbols),
            # 銘柄ごとの倍率の中央値（#3854）
            "threshold_scale": threshold_scale_summary(predictions),
        }
    )
    # 倍率の散らばり（#3861）。判定には使わない
    spread = threshold_scale_spread(predictions)
    stats["threshold_scale_min"] = _float_or_none(spread["threshold_scale_min"])
    stats["threshold_scale_max"] = _float_or_none(spread["threshold_scale_max"])
    stats["threshold_scale_at_floor_count"] = _int_or_none(spread["threshold_scale_at_floor_count"])
    stats["threshold_scale_at_cap_count"] = _int_or_none(spread["threshold_scale_at_cap_count"])
    stats["threshold_scale_n"] = _int_or_none(spread["threshold_scale_n"])
    note_corr_values(stats, corr_gate)


def note_corr_values(stats: OrderExecutionStats, corr_gate: CorrelationGateResult) -> None:
    """相関ゲートの値だけを stats に写す（決済の後に測り直した値で上書きする、#3816）。"""
    stats.update(
        {
            # 評価しなかった朝（_block_entries の組、n_symbols が None）は None（#3100）
            "correlation_blocked": (
                None if corr_gate.n_symbols is None else not corr_gate.is_allowed
            ),
            "enc": corr_gate.enc,
            "avg_correlation": corr_gate.avg_correlation,
            "correlation_n_symbols": corr_gate.n_symbols,  # 約定待ちの BUY も数える（#2261）
            # 記録に写すだけ（#2594）。評価しなかった朝は None（#2835）
            "correlation_symbols": (
                list(corr_gate.symbols) if corr_gate.symbols is not None else None
            ),
        }
    )


def note_corr_excluded(
    stats: OrderExecutionStats,
    held_or_pending: Collection[str],
    exited: Collection[str],
    pending_exits: Collection[str],
) -> None:
    """相関ゲートと業種の枠から外した保有を stats とログに写す（#3945）。判定には使わない。

    相関ゲートを評価できた朝だけ呼ぶ。この回に出した SL/TP の売りは約定待ちの読み取りにも
    現れるので、exited に入る銘柄は約定待ちの欄に重ねて載せない。
    """
    held = set(held_or_pending)
    sold = sorted(held & set(exited))
    pending_sells = sorted((held & set(pending_exits)) - set(exited))
    stats["correlation_excluded_sells"] = sold
    stats["correlation_excluded_pending_sells"] = pending_sells
    if sold or pending_sells:
        logger.info(
            "[exec] 相関ゲートから外す保有: 売り=%s 約定待ちの成行の売り=%s", sold, pending_sells
        )


def save_order_gate_record(
    stats: OrderExecutionStats,
    *,
    market: str,
    mode: str,
    entry_error: Optional[Exception] = None,
    token_error: Optional[Exception] = None,
) -> Optional[str]:
    """stats のゲートの判定を書き、ファイルのパスを返す。書けなければ None を返す。

    token_error が入った朝は SL/TP も評価していないので、SL/TP の評価できない一覧と数は
    null になる（#1533・#2846）。
    """
    try:
        now = now_jst()
        day = now.date().isoformat()
        dest = Path(get_results_dir()) / "orders" / f"{day}.json"
        payload: dict[str, Any] = {
            "date": day,
            "written_at": now.isoformat(),
            "market": market,
            "mode": mode,
            "entry_error": repr(entry_error) if entry_error is not None else None,
            "token_error": repr(token_error) if token_error is not None else None,
        }
        for key in _GATE_KEYS:
            payload[key] = stats.get(key)
        # errors には params の門の1件と既定の線の保有も入る。それらを引いた注文の失敗の数（#2583）
        payload["order_failure_count"] = order_failure_count(stats)
        # 相関ゲートが ENC を数えた銘柄（#2594。16:30 の #2595 と同じ鍵）。評価しなかった朝は null（#2835）
        corr_symbols = stats.get("correlation_symbols")
        payload["correlation_symbols"] = list(corr_symbols) if corr_symbols is not None else None
        # 相関ゲートと業種の枠から外した保有（#3945。16:30 の #3817・#3836 と同じ鍵）。
        # 評価しなかった朝は null にし、外さなかった朝の [] と分ける
        payload["correlation_excluded_sells"] = stats.get("correlation_excluded_sells")
        payload["correlation_excluded_pending_sells"] = stats.get(
            "correlation_excluded_pending_sells"
        )
        # skipped の理由ごとの数（#1765）。鍵は 16:30 の RuleGateRecord とそろえる。
        # 売りと新規の走査に入らなかった朝は3つを null にし、飛ばし0件の朝と分ける（#2908）
        unscanned = token_error is not None or stats.get("held_without_prediction_symbols") is None
        payload["skip_reasons"] = None if unscanned else dict(stats.get("skip_reasons") or {})
        if unscanned:
            payload["skipped"] = None
            payload["skipped_min_change"] = None
        # 業種の上限で落とした候補の業種ごとの数（#1908）。和は skip_reasons の sector_cap。
        # 業種の上限を当てなかった朝は null にし、当てて0件だった朝の {} と分ける（#2870）
        by_sector = stats.get("sector_cap_by_sector")
        payload["sector_cap_by_sector"] = dict(by_sector) if by_sector is not None else None
        # 株数0で飛ばした新規の候補（#2610。行の形は 16:30 の #1997 に side を足したもの）。
        # 新規の候補の走査に入らなかった朝は一覧と数を null にする（#2870。16:30 の #2858 と同じ形）
        zero_rows = stats.get("zero_qty_symbols")
        zero_qty = [dict(row) for row in zero_rows] if zero_rows is not None else None
        payload["zero_qty_symbols"] = zero_qty
        payload["zero_qty_count"] = None if zero_qty is None else len(zero_qty)
        # ゲートで止めた新規買いの候補（#3821。16:30 の #2829 と同じ鍵と行の形）。
        # 走査に入らなかった朝は一覧と数を null にする（skip_reasons の #2908 と同じ朝）
        stopped_rows = None if unscanned else stats.get("stopped_buy_symbols")
        stopped = [dict(row) for row in stopped_rows] if stopped_rows is not None else None
        payload["stopped_buy_symbols"] = stopped
        payload["stopped_buy_count"] = None if stopped is None else len(stopped)
        # SL/TP を評価できずに飛ばした保有（#1516）。判定はせず stats を写すだけ。
        # 走査に入らなかった朝は null にし、全部評価できた朝の [] と 0 と分ける（#2846）
        unevaluable = stats.get("sl_tp_unevaluable_symbols")
        payload["sl_tp_unevaluable_symbols"] = (
            list(unevaluable) if unevaluable is not None else None
        )
        payload["sl_tp_unevaluable_count"] = None if unevaluable is None else len(unevaluable)
        # 売れる・返せる株数が0で飛ばした決済を step と株数つきで（#2901）。stats を写すだけ。
        # どの決済の走査にも入らなかった朝は null にし、飛ばしの無かった朝の [] と 0 と分ける
        zero_exit_rows = stats.get("zero_qty_exit_skipped_symbols")
        zero_exits = [dict(row) for row in zero_exit_rows] if zero_exit_rows is not None else None
        payload["zero_qty_exit_skipped_symbols"] = zero_exits
        payload["zero_qty_exit_skipped_count"] = None if zero_exits is None else len(zero_exits)
        # 約定待ちの決済のため飛ばした SL/TP・売り・SHORT_COVER を step つきで（#2888）。
        # どの道の走査にも入らなかった朝は null（#2846 と同じ形）
        pending_skips = stats.get("pending_exit_skipped_symbols")
        payload["pending_exit_skipped_symbols"] = (
            None if pending_skips is None else [dict(row) for row in pending_skips]
        )
        payload["pending_exit_skipped_count"] = (
            None if pending_skips is None else len(pending_skips)
        )
        # 断られた SL/TP の決済と予想の注文の銘柄（#2514）。stats を写すだけ
        sl_tp_rejected = list(stats.get("sl_tp_rejected_symbols") or [])
        payload["sl_tp_rejected_symbols"] = sl_tp_rejected
        payload["sl_tp_rejected_count"] = len(sl_tp_rejected)
        order_rejected = list(stats.get("order_rejected_symbols") or [])
        payload["order_rejected_symbols"] = order_rejected
        payload["order_rejected_count"] = len(order_rejected)
        # 例外で落ちた SL/TP と予想の注文の銘柄を step つきで（#2526）。stats を写すだけ
        exceptions = [dict(row) for row in stats.get("order_exception_symbols") or []]
        payload["order_exception_symbols"] = exceptions
        payload["order_exception_count"] = len(exceptions)
        # 出した注文の明細（#3436）。stats の order_details を写すだけ。side は OrderSide の int
        placed = [dict(row) for row in stats.get("order_details") or []]
        payload["placed_orders"] = placed
        payload["placed_order_count"] = len(placed)
        no_prediction = stats.get("held_without_prediction_symbols")
        payload["held_without_prediction_symbols"] = no_prediction
        payload["held_without_prediction_count"] = (
            None if no_prediction is None else len(no_prediction)
        )
        _write_record(dest, payload)
    except Exception:
        logger.error("[exec] 新規を止めた判定の記録に失敗（発注は続ける）", exc_info=True)
        return None
    logger.info("[exec] 新規を止めた判定の記録を保存: %s", dest)
    return str(dest)


@dataclass
class RuleGateRecord:
    """16:30 のルールの道で新規買いを止めた判定（#1514）。

    risk_gate_allowed・correlation_gate_allowed は判定しなかったとき None。
    daily_loss・daily_loss_limit・consecutive_losses・consecutive_loss_limit はリスクゲートの
    日次損失と上限・連続損失の数と上限で、ゲートを判定しなかったとき None（#2221）。
    skip_reasons は skipped に数えた銘柄の理由ごとの数で、シグナルの無い銘柄は no_signal に分ける。
    株数0の新規買いは理由で分ける（#1748）。zero_qty_budget_cap は calc_position_size が
    0 でない株数を出したのに 1銘柄の予算の上限（initial_budget_per_trade）で 0 になったもの。
    calc_position_size が 0 を返したものは risk.zero_reason で分け、zero_qty_price は価格<=0、
    zero_qty_kelly は Kelly 比率<=0、zero_qty_under_lot は投資額が1単元に届かない、
    zero_qty_scaled は縮小（confidence・dd・vix）で単元を割ったもの。理由が分からないものは zero_qty。
    zero_qty_symbols は株数0で飛ばした新規買いの銘柄ごとの行（symbol・reason は skip_reasons の鍵・
    price・lot_cost は price×lot・sized_qty は calc_position_size の株数・budget は
    initial_budget_per_trade）で、記録の zero_qty_count はその数（#1997）。株数の計算に入らなかった
    日（新規買いを止めた・保有を読めない・判定の手順が落ちた）は両方 None で書く（#2858）。
    stopped_buy_symbols は株数を決める前に止めた新規買いの銘柄ごとの行（symbol・reason は
    skip_reasons の鍵）で、記録の stopped_buy_count はその数（#2829）。株数0の分は入れない。
    保有を読めなかった日は、記録の skip_reasons・skipped・stopped_buy_symbols・
    stopped_buy_count を null で書く（#2894。save_rule_gate_record の held_symbols=None）。
    """

    market: str
    allow_new_buys: bool
    risk_gate_allowed: Optional[bool] = None
    risk_gate_reason: Optional[str] = None
    risk_gate_reason_code: Optional[str] = None
    daily_loss: Optional[float] = None
    daily_loss_limit: Optional[float] = None
    consecutive_losses: Optional[int] = None
    consecutive_loss_limit: Optional[int] = None
    # DD 適応縮小の率と株数の倍率（#3374。8:50 の #3349 と同じ鍵）。判定には使わない。
    # ゲートを評価できなかった日・DD の率が読めないか数でない日は None
    dd_ratio: Optional[float] = None
    dd_scale: Optional[float] = None
    # VIX と新規の株数の倍率（#3382。8:50 と同じ鍵）。判定には使わない。
    # リスクのゲートが落ちた日・新規を止めた日・VIX が読めないか数でない日は None
    vix: Optional[float] = None
    vix_scale: Optional[float] = None
    correlation_gate_allowed: Optional[bool] = None
    correlation_gate_reason: Optional[str] = None
    enc: Optional[float] = None
    # 相関ゲートの平均相関（#2241）。相関ゲートを評価しなかった日は None
    avg_correlation: Optional[float] = None
    # 相関ゲートが ENC を数えた銘柄の数（#2262）。相関ゲートを評価しなかった日は None
    correlation_n_symbols: Optional[int] = None
    # 相関ゲートが ENC を数えた銘柄（#2595。8:50 の #2594 と同じ鍵）。評価しなかった日は None
    correlation_symbols: Optional[list[str]] = None
    # 相関ゲートから外した保有（#3817）。同じ回に全株の売りを出した保有と、翌朝の
    # ホライズン決済で手放す紙の保有。相関ゲートを評価しなかった日は None
    correlation_excluded_sells: Optional[list[str]] = None
    correlation_excluded_horizon_exits: Optional[list[str]] = None
    # 拘束の無い全株に約定待ちの成行 SELL が付いた紙の保有（#3836。8:50 の #3831 と同じ選び方）
    correlation_excluded_pending_sells: Optional[list[str]] = None
    new_buy_step_error: Optional[str] = None
    skip_reasons: dict[str, int] = field(default_factory=dict)
    buy_orders: int = 0
    sell_orders: int = 0
    skipped: int = 0
    errors: int = 0
    # 株数の計算に入らなかった日（ゲート・保有を読めない・手順の失敗）は None（#2858）
    zero_qty_symbols: Optional[list[dict[str, Any]]] = None
    # 出した新規買いの銘柄（#3396）。行は symbol・price・sized_qty（calc_position_size の株数）・
    # budget_cap_qty（1銘柄の予算の上限の株数。上限を当てなかったとき None）・qty（出した株数）。
    # 断られた買いは入れない。株数の計算に入らなかった日は zero_qty_symbols と同じく None
    placed_buy_symbols: Optional[list[dict[str, Any]]] = None
    # errors に数えた注文の銘柄（#2514）。行は symbol・side・kind（rejected か exception）
    failed_symbols: list[dict[str, Optional[str]]] = field(default_factory=list)
    # 株数を決める前に止めた新規買いの銘柄（#2829）。行は symbol・reason（skip_reasons の鍵）
    stopped_buy_symbols: list[dict[str, str]] = field(default_factory=list)
    # 約定待ちの SELL のため飛ばした保有の売りの銘柄（#2900。8:50 の #2888 と同じ鍵）。
    # 売りの走査に入らなかった日（保有を読めない）は None
    pending_exit_skipped_symbols: Optional[list[str]] = None

    def add_stopped_buy(self, symbol: str, reason: str) -> None:
        """株数を決める前に止めた新規買いを1行足す（#2829）。判定と数には使わない。"""
        self.stopped_buy_symbols.append({"symbol": symbol, "reason": reason})

    def add_failed(self, symbol: str, side: Optional[str], kind: str) -> None:
        """errors に数えた注文を1行足す（#2514）。判定と数には使わない。"""
        self.failed_symbols.append({"symbol": symbol, "side": side, "kind": kind})

    def add_zero_qty(
        self,
        symbol: str,
        reason: str,
        *,
        price: float,
        lot: int,
        sized_qty: int,
        budget: Optional[float],
    ) -> None:
        """株数0で飛ばした新規買いを1行足す（#1997）。判定と数には使わない。

        budget は 1銘柄の予算の上限を渡さなかったとき None で書く（#1925）。
        """
        if self.zero_qty_symbols is None:
            self.zero_qty_symbols = []
        self.zero_qty_symbols.append(
            {
                "symbol": symbol,
                "reason": reason,
                "price": float(price),
                "lot_cost": float(price * lot),
                "sized_qty": int(sized_qty),
                "budget": None if budget is None else float(budget),
            }
        )

    def add_placed_buy(
        self,
        symbol: str,
        *,
        price: float,
        sized_qty: int,
        budget_cap_qty: Optional[int],
        qty: int,
    ) -> None:
        """出した新規買いを1行足す（#3396）。判定と数には使わない。"""
        if self.placed_buy_symbols is None:
            self.placed_buy_symbols = []
        self.placed_buy_symbols.append(
            {
                "symbol": symbol,
                "price": float(price),
                "sized_qty": int(sized_qty),
                "budget_cap_qty": None if budget_cap_qty is None else int(budget_cap_qty),
                "qty": int(qty),
            }
        )


class UnavailableSymbol(Protocol):
    """シグナルを出せなかった銘柄（rule_engine の UnavailableRuleSymbol の形。#1520）。

    BC どうしは import しないので、記録に要る属性だけをここに書く。
    """

    symbol: str
    rule: str
    reason: str


def save_rule_gate_record(
    record: RuleGateRecord,
    *,
    unavailable_symbols: Sequence[UnavailableSymbol] = (),
    held_symbols: Optional[Collection[str]] = (),
    signals: Sequence[Mapping[str, Any]] = (),
) -> Optional[str]:
    """ルールの道の判定を results/orders/rule/ に書き、パスを返す。書けなければ None を返す。

    unavailable_symbols はシグナルを出せなかった銘柄で、held_symbols（約定済みの保有）に
    入るものは、その日のルールの売りを判定できなかった保有として別の一覧にも写す（#1520）。
    held_symbols のうち signals にも unavailable_symbols にも入らない銘柄は、その日のルールの
    判定の対象に入らなかった保有として、銘柄の順の一覧と数に写す（#1527）。
    held_symbols=None は保有を読めなかった日で、保有で分ける一覧と数を空と 0 でなく null にし、
    判定した日の「該当なし」と分ける（#1549）。その日はシグナルを走査しないので、
    skip_reasons・skipped・stopped_buy_symbols・stopped_buy_count も null にする（#2894）。
    """
    try:
        now = now_jst()
        day = now.date().isoformat()
        dest = Path(get_results_dir()) / "orders" / "rule" / f"{day}.json"
        payload: dict[str, Any] = {"date": day, "written_at": now.isoformat(), **asdict(record)}
        zero_qty = record.zero_qty_symbols
        payload["zero_qty_count"] = None if zero_qty is None else len(zero_qty)
        payload["failed_count"] = len(record.failed_symbols)
        payload["stopped_buy_count"] = len(record.stopped_buy_symbols)
        rows = [
            {"symbol": u.symbol, "rule": u.rule, "reason": u.reason} for u in unavailable_symbols
        ]
        payload["unavailable_symbols"] = rows
        payload["unavailable_count"] = len(rows)
        held_rows: Optional[list[dict[str, str]]] = None
        unjudged: Optional[list[str]] = None
        if held_symbols is not None:
            held_rows = [row for row in rows if row["symbol"] in held_symbols]
            judged = {item["symbol"] for item in signals} | {row["symbol"] for row in rows}
            unjudged = sorted(set(held_symbols) - judged)
        payload["unavailable_held_symbols"] = held_rows
        payload["unavailable_held_count"] = None if held_rows is None else len(held_rows)
        payload["unjudged_held_symbols"] = unjudged
        payload["unjudged_held_count"] = None if unjudged is None else len(unjudged)
        # 約定待ちのため飛ばした売り（#2900）。保有を読めなかった日は null
        pending_skips = None if held_symbols is None else record.pending_exit_skipped_symbols
        payload["pending_exit_skipped_symbols"] = pending_skips
        payload["pending_exit_skipped_count"] = (
            None if pending_skips is None else len(pending_skips)
        )
        if held_symbols is None:
            # シグナルを走査していない日は、止めた買い0件の日と分けて null にする（#2894）
            for key in ("skip_reasons", "skipped", "stopped_buy_symbols", "stopped_buy_count"):
                payload[key] = None
        _write_record(dest, payload)
    except Exception:
        logger.error("[rule] 新規を止めた判定の記録に失敗（発注は続ける）", exc_info=True)
        return None
    logger.info("[rule] 新規を止めた判定の記録を保存: %s", dest)
    return str(dest)


def finish_order_run(
    stats: OrderExecutionStats,
    *,
    market: str,
    mode: str,
    entry_error: Optional[Exception] = None,
    token_error: Optional[Exception] = None,
) -> OrderExecutionStats:
    """判定を記録してから、新規の手順の例外があれば投げ直し、無ければ stats を返す。

    token_error はトークンを取れなかった朝の失敗で、記録に書くだけで投げ直さない（#1533）。
    """
    stats["order_record_written"] = True  # ここから投げる例外を record_failed_run が書き直さない
    save_order_gate_record(
        stats, market=market, mode=mode, entry_error=entry_error, token_error=token_error
    )
    if entry_error is not None:
        raise entry_error
    return stats


def record_failed_run(
    stats: OrderExecutionStats, error: Exception, *, market: str, mode: str
) -> None:
    """finish_order_run より前に抜けた例外を、その回の記録として1回だけ書く（#1548）。

    書くのは例外までに stats に入った分である。呼び出し元が同じ例外を投げ直す。
    書き込みの失敗は save_order_gate_record の中で止まるので、元の例外は変わらない。
    """
    if stats["order_record_written"]:
        return
    logger.error("[exec] 発注の手順が例外で途中で止まった: %r", error, exc_info=error)
    stats["order_record_written"] = True
    save_order_gate_record(stats, market=market, mode=mode, entry_error=error)
