"""日次の [2/6] の、前日予測の production と challenger の採点の段（#2986）。

daily.py からの責務分離（ファイル行数ガード対策）。失敗は投げず、モデルごとに知らせるだけにする。
"""

from src.orchestration.jobs.common import _handle_stage_error, _notify_stage_failure, is_today_jst
from src.orchestration.types import PipelineStage
from src.utils.logger import get_logger

logger = get_logger(__name__)


def accuracy_check_stage(rerun: bool) -> None:
    """前日予測を production と challenger の順に採点する（NON_CRITICAL）。

    rerun（今日の予想に入れ替わった後のやり直し）なら今日の回の行を採点から外し、
    production の精度の知らせは送らない。
    """
    from src.prediction.prediction_pipeline import run_accuracy_check
    from src.reporting.discord.discord_utils import send_accuracy_summary

    skip_predicted_at = is_today_jst if rerun else None

    try:
        summary = run_accuracy_check(
            horizon=1,
            model_name="production",
            model_version_filter="production",
            skip_predicted_at=skip_predicted_at,
        )
        if not rerun:  # 精度の知らせは1回目が送っている
            send_accuracy_summary(summary, horizon=1)
        logger.info("[2/6] 予測精度チェック完了 (production)")
    except Exception as e:
        # 採点は 3 の保存の後にやり直せないため知らせる。投げ直すと 3 の前に
        # やり直しが入り #904 の飛ばしと絡むため、知らせだけにする（#1006）
        _handle_stage_error(PipelineStage.NON_CRITICAL, "[2/6] 予測精度チェック (production)", e)
        _notify_stage_failure("[2/6] 予測精度チェック (production)", e)

    try:
        run_accuracy_check(
            horizon=1,
            model_name="challenger",
            model_version_filter="challenger",
            skip_predicted_at=skip_predicted_at,
        )
        logger.info("[2/6] 予測精度チェック完了 (challenger)")
    except Exception as e:
        # challenger の採点も 3 の保存の後にやり直せないため知らせる（#1152）
        _handle_stage_error(PipelineStage.NON_CRITICAL, "[2/6] 予測精度チェック (challenger)", e)
        _notify_stage_failure("[2/6] 予測精度チェック (challenger)", e)
