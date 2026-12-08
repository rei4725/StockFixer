"""日次の道から週の学習を試みる入口（#2844、親 #2834 の段1）。

週の学習を日次の道の採点の後・予想の前に回すための呼び口である。まだどこからも呼ばない。
8:50 の発注の予想を遅らせず、学習の失敗で日次の予想を止めないように、次の4つでは
学習せずに戻る。

1. その週の学習がもう済んでいる
2. 決めた時刻（JST）を過ぎている
3. 統合モデルのロックが待たずに取れない
4. 学習が例外で落ちた（外に投げず error で記す）

どの場合も、戻り値の continue_daily_prediction は True で、呼び手は日次の予想へ進める。
"""

from datetime import datetime, time
from typing import Optional

from src.orchestration.types import GuardedWeeklyTrainingOutcome, GuardedWeeklyTrainingResult
from src.utils.japan_time import now_jst, to_jst
from src.utils.logger import get_logger

logger = get_logger(__name__)

# この時刻（JST）を過ぎていれば学習しない。学習は約20.5分かかり、8:50 の発注の前に
# 予想を終える余裕を残す（#2844）
WEEKLY_TRAINING_DEADLINE_JST = time(8, 10)


def _weekly_training_done_this_week() -> bool:
    """今週（UTC の ISO 週）の週の学習が済んでいれば True を返す。

    [4/4] で学び直す challenger がすべて今週学び直されているか、今週の影の比べの記録が
    学び直しを飛ばすと決めている（retrain_skipped）ときに済んだと数える。記録が読めない
    ときは済んだと数えない（_retrain_skipped_last_week と同じく学び直す側に倒す）。
    """
    from src.orchestration.jobs.weekly_training import (
        _RETRAIN_MODEL_TYPES,
        _challengers_trained_this_week,
    )
    from src.prediction.shadow_evaluation import _UNIFIED_CHALLENGER_NAMES
    from src.prediction.shadow_record import load_weekly_shadow_record

    names = [name for _, name in zip(_RETRAIN_MODEL_TYPES, _UNIFIED_CHALLENGER_NAMES)]
    if set(_challengers_trained_this_week(names)) >= set(names):
        return True
    try:
        record = load_weekly_shadow_record()
    except Exception:
        logger.warning("週の学習が済んだかを影の比べの記録で確かめられず", exc_info=True)
        return False
    return bool(record and record.get("retrain_skipped"))


def _past_deadline(now: datetime) -> bool:
    """now を JST にして、WEEKLY_TRAINING_DEADLINE_JST 以後なら True を返す。"""
    return to_jst(now).time() >= WEEKLY_TRAINING_DEADLINE_JST


def try_weekly_training_in_daily_run(
    now: Optional[datetime] = None,
) -> GuardedWeeklyTrainingResult:
    """日次の道の中で週の学習を試みる。学習できないときは学習せずに戻る（#2844）。

    now は時刻の線と比べる時刻（省略すると今の JST）。済んだかの判定は今の時刻で行う。
    cron の weekly_model_training とは別の入口で、そちらの動きは変えない。
    """
    from filelock import Timeout

    from src.orchestration.jobs import weekly_training
    from src.prediction.backtest_promotion import state

    if _weekly_training_done_this_week():
        logger.info("日次の道の週の学習: 今週はもう済んでいるので学習しない")
        return GuardedWeeklyTrainingResult(GuardedWeeklyTrainingOutcome.ALREADY_DONE)

    current = now if now is not None else now_jst()
    if _past_deadline(current):
        logger.warning(
            "日次の道の週の学習: %s JST を過ぎたので学習しない now=%s",
            WEEKLY_TRAINING_DEADLINE_JST.strftime("%H:%M"),
            to_jst(current).isoformat(),
        )
        return GuardedWeeklyTrainingResult(GuardedWeeklyTrainingOutcome.PAST_DEADLINE)

    lock = state.unified_model_lock()
    try:
        lock.acquire(timeout=0)
    except Timeout:
        logger.warning("日次の道の週の学習: 統合モデルのロックが取れないので学習しない")
        return GuardedWeeklyTrainingResult(GuardedWeeklyTrainingOutcome.LOCK_BUSY)

    try:
        weekly_training._run_weekly_training_locked()
    except Exception:
        logger.error("日次の道の週の学習が落ちた。日次の予想は続ける", exc_info=True)
        return GuardedWeeklyTrainingResult(GuardedWeeklyTrainingOutcome.FAILED)
    finally:
        lock.release()
    logger.info("日次の道の週の学習: 学習した")
    return GuardedWeeklyTrainingResult(GuardedWeeklyTrainingOutcome.TRAINED)
