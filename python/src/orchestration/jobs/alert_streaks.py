"""運用アラートの連続回数の更新（NF-303-2・3・4、#934、#940）。

日次の道（自動発注・ドリフトチェック・日次パイプライン）の結果から呼ぶ。更新の失敗で日次の道を止めない。
daily.py の行数ガード対策で、呼び出し側は1行で済むようにここへ置く。
JST の今日を渡し、同じ日のやり直しの回で二重に数えない（#1242）。
"""

from src.orchestration.jobs.common import today_jst_key
from src.utils.alert_service import (
    update_drift_warn_streak,
    update_health_degraded_streak,
    update_loss_limit_streak,
)
from src.utils.health_check import is_degraded_for_daily
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 日次損失の上限を確かめ終えた朝の reason_code（届いた朝と、その後の連続損失で止まった朝。#2833）
_LOSS_LIMIT_CHECKED_CODES = frozenset({"daily_loss_limit", "consecutive_loss_source_unavailable"})
# どちらも数えていなければ、ゲートを評価していない朝とみなす（#2825 の後は両方 None になりうる）
_GATE_COUNT_KEYS = ("daily_loss", "consecutive_losses")


def record_loss_limit_streak(stats: dict) -> None:
    """自動発注の結果から損失上限（R-003）の連続回数を更新する。

    trading_stopped は連続損失やドローダウンの停止でも真になるため、
    損失上限による停止（reason_code == "daily_loss_limit"）だけを数える。
    日次損失を読めなかった朝（reason_code == "daily_loss_source_unavailable"）と、ゲートを評価して
    いない朝（consecutive_losses の鍵があって、日次損失も連続損失も None）は、上限に届いたか分からないので据え置く（#2813）。
    連続損失だけを読めない朝（consecutive_loss_source_unavailable）は日次損失の上限を確かめた後に
    止まった朝なので、上限未満として0に戻す（#2833）。
    鍵の無い stats は、ゲートの記録を持たない形として今までどおり数える。
    """
    reason_code = stats.get("reason_code")
    gate_not_evaluated = "consecutive_losses" in stats and all(
        stats.get(key) is None for key in _GATE_COUNT_KEYS
    )
    if reason_code not in _LOSS_LIMIT_CHECKED_CODES and (
        reason_code == "daily_loss_source_unavailable" or gate_not_evaluated
    ):
        logger.info(
            "損失上限ストリーク据え置き: 損失上限を評価していない朝 reason_code=%s", reason_code
        )
        return
    try:
        update_loss_limit_streak(reason_code == "daily_loss_limit", today_jst_key())
    except Exception as e:
        logger.error("損失上限ストリーク更新失敗: %s", e, exc_info=True)


def record_drift_warn_streak(
    warn_detected: bool,
    share: float = 0.0,
    n_triggered: int = 0,
    n_evaluated: int = 0,
    not_evaluated: bool = False,
) -> None:
    """日次ドリフトチェックの判定からドリフト警告の連続回数と、その日の割合・件数・分母を記録する。

    not_evaluated が真の日（判定した銘柄が0）は連続回数を据え置く（#2796）。
    """
    try:
        update_drift_warn_streak(
            warn_detected,
            today_jst_key(),
            share,
            n_triggered,
            n_evaluated,
            not_evaluated=not_evaluated,
        )
    except Exception as e:
        logger.error("ドリフト警告ストリーク更新失敗: %s", e, exc_info=True)


def record_health_degraded_streak() -> None:
    """日次の道で1日1回、degraded の判定から NF-303-4 の連続回数を更新する。

    /health の中では更新しない（HEALTHCHECK が短い間隔で叩き、しきい値にすぐ届くため）。
    判定はスケジューラの鮮度を見ない is_degraded_for_daily を使う。
    """
    try:
        update_health_degraded_streak(is_degraded_for_daily(), today_jst_key())
    except Exception as e:
        logger.error("ヘルス degraded ストリーク更新失敗: %s", e, exc_info=True)
