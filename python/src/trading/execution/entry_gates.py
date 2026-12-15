"""新規（買い・ショート）にだけ使うゲートの評価（#1281）。

DD の基準の更新・リスクのゲート・相関ゲートが落ちた日は、新規を止めたまま決済を続け、
呼び出し元が最後に同じ例外を投げ直す（16:30 の道の #1221 と同じ形）。
"""

from dataclasses import replace

from config.settings import CORRELATION_ENC_THRESHOLD
from config.trading_policy import MAX_ACCEPTABLE_DRAWDOWN
from src.trading.risk_manager import (
    RiskManager,
    compute_dd_capital_scale,
    compute_vix_position_scale,
)
from src.trading.types import CorrelationGateResult, TradingGateStatus
from src.utils.logger import get_logger

from .gate_record import _float_or_none, _int_or_none
from .stats import OrderExecutionStats

logger = get_logger(__name__)

_GATE_ERROR_REASON = "新規にだけ使うゲートを評価できない"


def _dd_values(risk: RiskManager) -> tuple[float | None, float | None]:
    """DD の率と、calc_position_size と同じ形で出した株数の倍率を返す（#3349）。

    記録に写すだけで、判定と株数には使わない。読めない・数でない値は両方 None にする。
    """
    try:
        raw = risk.get_current_dd_ratio()
    except Exception:
        logger.warning("[exec] DD の率を読めず、記録の dd_ratio・dd_scale は null", exc_info=True)
        return None, None
    ratio = _float_or_none(raw)
    if ratio is None:
        return None, None
    return ratio, compute_dd_capital_scale(ratio, MAX_ACCEPTABLE_DRAWDOWN)


def _vix_values(risk: RiskManager) -> tuple[float | None, float | None]:
    """VIX と、calc_position_size と同じ形で出した新規の株数の倍率を返す（#3382）。

    calc_position_size と同じ回のキャッシュから読み、1回の発注で VIX を2度取りに行かない。
    記録に写すだけで、判定と株数には使わない。読めない・数でない値は両方 None にし、
    VIX が None（取れない・古い）なら値は None で倍率は縮めたもの。
    """
    try:
        raw = risk._vix_cache.get()  # pylint: disable=protected-access
    except Exception:
        logger.warning("[exec] VIX を読めず、記録の vix・vix_scale は null", exc_info=True)
        return None, None
    if raw is None:
        return None, compute_vix_position_scale(None)
    vix = _float_or_none(raw)
    if vix is None:
        return None, None
    return vix, compute_vix_position_scale(vix)


def _evaluate_entry_gate(
    risk: RiskManager, stats: OrderExecutionStats
) -> tuple[TradingGateStatus, Exception | None]:
    """DD の基準を更新し、当日の新規の可否を返す。落ちたら不合格と例外を返す。"""
    try:
        risk.update_peak_balance()  # R-307: DD基準値を発注前に更新
        gate_status = risk.evaluate_trading_gate()
    except Exception as exc:
        logger.error(
            "[exec] DD の基準の更新かリスクのゲートに失敗。新規は止め、決済は続ける",
            exc_info=True,
        )
        gate = TradingGateStatus(is_allowed=False, stop_active=False, reason=_GATE_ERROR_REASON)
        return gate, exc
    # 連続損失の数と上限を記録に写す（#2239）。鍵と None の扱いは 16:30 の記録（#2221）とそろえる
    stats.update(
        {
            "consecutive_losses": _int_or_none(gate_status.consecutive_losses),
            "consecutive_loss_limit": _int_or_none(gate_status.consecutive_loss_limit),
        }
    )
    # DD 適応縮小の率と倍率を記録に写す（#3349）。読めない朝は None で、判定は変えない
    dd_ratio, dd_scale = _dd_values(risk)
    stats.update({"dd_ratio": dd_ratio, "dd_scale": dd_scale})
    # --- 当日取引可否: 不合格なら新規（買い・ショート）だけ止め、決済は続ける（#874） ---
    if not gate_status.is_allowed:
        logger.warning(
            "[exec] リスクチェック不合格 → 本日の新規発注をスキップ（決済は続ける）: %s",
            gate_status.reason or "理由未設定",
        )
        stats.update(
            {
                "trading_stopped": gate_status.stop_active,
                "stop_reason": gate_status.reason,
                "reason_code": gate_status.reason_code,
            }
        )
    else:
        # VIX の値と縮めの倍率を記録に写す（#3382）。新規を止めた朝は取りに行かず None
        vix, vix_scale = _vix_values(risk)
        stats.update({"vix": vix, "vix_scale": vix_scale})
    return gate_status, None


def _stopped_buy_key(
    stats: OrderExecutionStats, risk_allowed: bool, entry_error: Exception | None
) -> str:
    """新規買いを止めた朝の skip_reasons の鍵（16:30 の rule_execution とそろえる、#2248）。

    手順の失敗は new_buy_step_error、リスクのゲートは risk_gate、params が読めない朝は
    params_unreadable、予測が古い朝は stale_predictions、残りは相関ゲートの correlation_gate。
    """
    if entry_error is not None:
        return "new_buy_step_error"
    if not risk_allowed:
        return "risk_gate"
    if stats.get("params_unreadable_reason"):
        return "params_unreadable"
    if stats.get("stale_prediction_reason"):
        return "stale_predictions"
    return "correlation_gate"


def _block_entries(
    gate_status: TradingGateStatus,
) -> tuple[TradingGateStatus, CorrelationGateResult]:
    """ゲートの評価が落ちた日の、新規（買い・ショート）を止めるゲートの組を返す。"""
    reason = gate_status.reason or _GATE_ERROR_REASON
    # 測っていない ENC・平均相関（#2820）と、数えていない銘柄の数と一覧（#2835）は None にする
    corr_gate = CorrelationGateResult(
        is_allowed=False,
        enc=None,
        enc_threshold=CORRELATION_ENC_THRESHOLD,
        avg_correlation=None,
        n_symbols=None,
        symbols=None,
        reason=_GATE_ERROR_REASON,
    )
    return replace(gate_status, is_allowed=False, reason=reason), corr_gate
