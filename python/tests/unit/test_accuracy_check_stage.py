"""日次の [2/6] の採点の段 accuracy_check_stage の直のテスト（#2986）。"""

from unittest.mock import MagicMock, patch

from src.orchestration.jobs.accuracy_check_stage import accuracy_check_stage
from src.orchestration.jobs.common import is_today_jst

_STAGE = "src.orchestration.jobs.accuracy_check_stage"


def _run(rerun: bool, run_side_effect=None):
    run_accuracy_check = MagicMock(side_effect=run_side_effect)
    send_accuracy_summary = MagicMock()
    notify = MagicMock()
    with (
        patch("src.prediction.prediction_pipeline.run_accuracy_check", run_accuracy_check),
        patch(
            "src.reporting.discord.discord_utils.send_accuracy_summary",
            send_accuracy_summary,
        ),
        patch(f"{_STAGE}._notify_stage_failure", notify),
    ):
        accuracy_check_stage(rerun)
    return run_accuracy_check, send_accuracy_summary, notify


def test_rerun_skips_today_and_does_not_send_summary():
    """やり直しでは今日の回を外して採点し、production の精度の知らせを送らない。"""
    run_accuracy_check, send_accuracy_summary, notify = _run(rerun=True)

    assert [c.kwargs["model_name"] for c in run_accuracy_check.call_args_list] == [
        "production",
        "challenger",
    ]
    assert all(
        c.kwargs["skip_predicted_at"] is is_today_jst for c in run_accuracy_check.call_args_list
    )
    send_accuracy_summary.assert_not_called()
    notify.assert_not_called()


def test_first_run_sends_summary_without_skip():
    """1回目は今日の回を外さず、production の精度を知らせる。"""
    run_accuracy_check, send_accuracy_summary, _ = _run(rerun=False)

    assert all(c.kwargs["skip_predicted_at"] is None for c in run_accuracy_check.call_args_list)
    send_accuracy_summary.assert_called_once_with(run_accuracy_check.return_value, horizon=1)


def test_production_failure_still_scores_challenger():
    """production の採点が落ちても challenger を採点し、production の失敗を知らせる。"""
    run_accuracy_check, send_accuracy_summary, notify = _run(
        rerun=False, run_side_effect=[RuntimeError("db"), None]
    )

    assert [c.kwargs["model_name"] for c in run_accuracy_check.call_args_list] == [
        "production",
        "challenger",
    ]
    send_accuracy_summary.assert_not_called()
    assert notify.call_count == 1
    assert notify.call_args.args[0] == "[2/6] 予測精度チェック (production)"
