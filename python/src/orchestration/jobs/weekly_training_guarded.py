"""日次の道から週の学習を試みる入口（#2844、親 #2834 の段1）。

週の学習を日次の道の採点の後・予想の前に回すための呼び口である。火曜の日次の道が
weekly_training_stage_in_daily_run から呼ぶ（#2845）。8:50 の発注の予想を遅らせず、学習の失敗で日次の予想を止めないように、次の5つでは
学習せずに戻る。

1. その週の学習がもう済んでいる
2. 決めた時刻（JST）を過ぎている
3. 同じ日（JST）にもう試みた印があり、済んでいない（前の回が学習の途中で消えたか落ちた。#3915）
4. 統合モデルのロックが待たずに取れない
5. 学習が例外で落ちた（外に投げず error で記す）

どの場合も、戻り値の continue_daily_prediction は True で、呼び手は日次の予想へ進める。
"""

import os
from datetime import datetime, time
from typing import Optional

from src.orchestration.types import GuardedWeeklyTrainingOutcome, GuardedWeeklyTrainingResult
from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import get_results_dir
from src.utils.japan_time import now_jst, to_jst
from src.utils.logger import get_logger

logger = get_logger(__name__)

# この時刻（JST）を過ぎていれば学習しない。学習は約20.5分かかり、8:50 の発注の前に
# 予想を終える余裕を残す（#2844）
WEEKLY_TRAINING_DEADLINE_JST = time(8, 10)

# 日次の道で週の学習を試みる曜日（JST の火曜。datetime.weekday の値）。火曜に学べば、
# 次の火曜の [2/6] の後の比べが火〜月の5回の予想を見る（#2845）
WEEKLY_TRAINING_WEEKDAY_JST = 1

# 日次の道で学習を試みた印の置き場（results/ の下）。ホストに残るので、コンテナの起き直しで消えない
WEEKLY_TRAINING_ATTEMPT_SUBDIR = "weekly_training_attempt"


def _attempt_path(now: datetime) -> str:
    """now の日（JST）の、学習を試みた印のパスを返す。"""
    name = f"{to_jst(now).strftime('%Y-%m-%d')}.json"
    return os.path.join(get_results_dir(), WEEKLY_TRAINING_ATTEMPT_SUBDIR, name)


def _attempted_today(now: datetime) -> bool:
    """同じ日（JST）に日次の道で学習を試みた印があれば True を返す（#3915）。

    ファイルが在るかだけを見て中身は読まないので、書きかけでも印と数える。在るかを
    確かめられないときは、その日の予想を守るため試みたと数え、学習は cron の回に任せる。
    """
    try:
        os.stat(_attempt_path(now))
    except FileNotFoundError:
        return False
    except Exception:
        logger.warning("日次の道の週の学習: 今日試みた印を読めず、試みたと数える", exc_info=True)
    return True


def _mark_attempt(now: datetime) -> None:
    """学習に入る直前に、その日（JST）の印を書く。書けなくても学習と予想は止めない（#3915）。"""
    try:
        write_json_atomic(_attempt_path(now), {"attempted_at": to_jst(now).isoformat()})
    except Exception:
        logger.warning("日次の道の週の学習: 今日試みた印を書けず。学習は続ける", exc_info=True)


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

    now は時刻の線と比べ、試みた印の日付を決める時刻（省略すると今の JST）。済んだかの
    判定は今の時刻で行う。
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

    if _attempted_today(current):
        logger.warning(
            "日次の道の週の学習: 今日はもう試みたが済んでいないので学び直さず予想へ進む。"
            "学習は cron の回に任せる now=%s",
            to_jst(current).isoformat(),
        )
        return GuardedWeeklyTrainingResult(GuardedWeeklyTrainingOutcome.ALREADY_ATTEMPTED)

    lock = state.unified_model_lock()
    try:
        lock.acquire(timeout=0)
    except Timeout:
        logger.warning("日次の道の週の学習: 統合モデルのロックが取れないので学習しない")
        return GuardedWeeklyTrainingResult(GuardedWeeklyTrainingOutcome.LOCK_BUSY)

    try:
        _mark_attempt(current)
        weekly_training._run_weekly_training_locked()
    except Exception:
        logger.error("日次の道の週の学習が落ちた。日次の予想は続ける", exc_info=True)
        return GuardedWeeklyTrainingResult(GuardedWeeklyTrainingOutcome.FAILED)
    finally:
        lock.release()
    logger.info("日次の道の週の学習: 学習した")
    return GuardedWeeklyTrainingResult(GuardedWeeklyTrainingOutcome.TRAINED)


def weekly_training_stage_in_daily_run(
    now: Optional[datetime] = None,
) -> Optional[GuardedWeeklyTrainingResult]:
    """日次の道の [2/6] の後・[3/6] の前の段。JST の火曜だけ週の学習を試みる（#2845）。

    曜日は JST で見る。月曜 07:30 JST は UTC では前の週の日曜なので、UTC で見ると
    済んだかの判定（UTC の ISO 週）と食い違う。火曜でなければ何もせず None を返す。
    例外は外に投げず error で記し、日次の予想へ進める。
    """
    current = now if now is not None else now_jst()
    if to_jst(current).weekday() != WEEKLY_TRAINING_WEEKDAY_JST:
        return None
    try:
        return try_weekly_training_in_daily_run(now=current)
    except Exception:
        logger.error("日次の道の週の学習の段が落ちた。日次の予想は続ける", exc_info=True)
        return None


def run_weekly_training_unless_done() -> bool:
    """cron の weekly_model_training の入口（#2845）。学んだら True を返す。

    その週の学習が日次の道で済んでいれば何もしない。済んでいなければ今までどおり
    run_weekly_training で学ぶ（ロックを待ち、取れなければ失敗にして補完に乗せる）。
    """
    from src.orchestration.jobs import weekly_training

    if _weekly_training_done_this_week():
        logger.info("cron の週の学習: 今週は日次の道で済んでいるので学習しない")
        return False
    weekly_training.run_weekly_training()
    return True
