"""週次の講評と Claude に渡した要約の記録のテスト（#2936）"""

import json
import logging
import os
from unittest.mock import MagicMock, patch

import pandas as pd

from config.settings import LLM_REVIEW_MODEL
from src.orchestration.jobs.weekly import run_weekly_report
from src.reporting.llm_review import _build_metrics_digest
from src.reporting.weekly_review_record import write_weekly_review_record

_RESULTS_DIR = "src.utils.data_path_utils.get_results_dir"
_WRITE = "src.reporting.weekly_review_record.write_weekly_review_record"
_WEEK = "2026-11-30"
_REVIEW = "- 今週の総評: 横ばい\n- 懸念点: 7203\n- 推奨アクション: 様子見"
_DIFF = {
    "tracked_count": 2,
    "paper_filled_count": 2,
    "comparable_count": 1,
    "avg_paper_slippage": 0.001,
    "avg_real_slippage": 0.002,
    "avg_abs_diff_ratio": 0.0015,
}
_WEEK_DF = pd.DataFrame(
    [
        {
            "market": "jp",
            "symbol": "7203",
            "direction_accuracy": 0.6,
            "mean_abs_error": 0.01,
            "n_samples": 30,
        },
        {
            "market": "us",
            "symbol": "AAPL",
            "direction_accuracy": 0.4,
            "mean_abs_error": 0.02,
            "n_samples": 25,
        },
    ]
)


def _read(tmp_path, week_start=_WEEK):
    path = os.path.join(str(tmp_path), "weekly_review", f"{week_start}.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_record_keeps_review_and_digest(tmp_path):
    """講評がある週は講評の文と、llm_review と同じ要約の文を残す"""
    with patch(_RESULTS_DIR, return_value=str(tmp_path)):
        write_weekly_review_record(_WEEK, _WEEK_DF, _DIFF, 1, _REVIEW)

    saved = _read(tmp_path)
    assert saved["week_start"] == _WEEK
    assert saved["review"] == _REVIEW
    assert saved["digest"] == _build_metrics_digest(_WEEK_DF, _DIFF, 1)
    assert "paper/real 乖離（直近7日）:" in saved["digest"]
    assert saved["model"] == LLM_REVIEW_MODEL
    assert saved["recorded_at"]


def test_record_review_none_keeps_null_and_digest(tmp_path):
    """講評が None の週は review を null にし、要約の文は残す"""
    with patch(_RESULTS_DIR, return_value=str(tmp_path)):
        write_weekly_review_record(_WEEK, _WEEK_DF, None, 1, None)

    saved = _read(tmp_path)
    assert saved["review"] is None
    assert saved["digest"] == _build_metrics_digest(_WEEK_DF, None, 1)


def test_record_empty_accuracy_keeps_null_digest(tmp_path):
    """精度の表が空か None の週は講評も要約も null にする"""
    with patch(_RESULTS_DIR, return_value=str(tmp_path)):
        write_weekly_review_record(_WEEK, pd.DataFrame(), _DIFF, 1, None)
        empty = _read(tmp_path)
        write_weekly_review_record("2026-11-23", None, _DIFF, 1, None)
        missing = _read(tmp_path, "2026-11-23")

    assert empty["review"] is None
    assert empty["digest"] is None
    assert missing["digest"] is None


def test_record_overwrites_same_week(tmp_path):
    """補完の回は同じ週のファイルを上書きする"""
    with patch(_RESULTS_DIR, return_value=str(tmp_path)):
        write_weekly_review_record(_WEEK, _WEEK_DF, None, 1, None)
        write_weekly_review_record(_WEEK, _WEEK_DF, None, 1, _REVIEW)

    assert _read(tmp_path)["review"] == _REVIEW
    assert os.listdir(os.path.join(str(tmp_path), "weekly_review")) == [f"{_WEEK}.json"]


def test_record_failure_logs_error_without_raising(caplog):
    """書けないときは例外を外に出さず ERROR を残す"""
    with (
        patch(_RESULTS_DIR, side_effect=OSError("書けない")),
        caplog.at_level(logging.ERROR),
    ):
        write_weekly_review_record(_WEEK, _WEEK_DF, None, 1, _REVIEW)

    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert any(_WEEK in r.getMessage() for r in errors)


def _run_report(review, *, record_error=None):
    """週報のジョブの他の依存を差し替えて流し、send_weekly_report のモックと例外を返す"""
    base = "src.reporting.discord.discord_utils"
    with (
        patch("src.prediction.db.load_drift_summary", return_value=_WEEK_DF),
        patch("src.prediction.db.load_weekly_accuracy_summary", return_value=_WEEK_DF),
        patch("src.prediction.db.save_weekly_accuracy_snapshot"),
        patch("src.infrastructure.persistence.analytics_query.PostgresAnalyticsQuery") as query,
        patch("src.reporting.llm_review.generate_weekly_review", return_value=review),
        patch("src.infrastructure.llm.factory.get_text_review_port"),
        patch(f"{base}.send_weekly_report") as report,
        patch("src.prediction.db.load_top_prediction_misses", return_value=MagicMock()),
        patch("src.prediction.miss_analysis.run_miss_analysis_batch", return_value=[]),
        patch(f"{base}.send_miss_analysis_summary"),
        patch(f"{base}.send_webhook_text") as notice,
        patch("src.orchestration.jobs.weekly.run_weekly_paper_results", return_value=True),
        patch(
            "src.orchestration.jobs.weekly._load_accuracy_reports_for_weekly",
            return_value=None,
        ),
    ):
        query.return_value.paper_real_diff_summary.return_value = _DIFF
        patcher = patch(_WRITE, side_effect=record_error) if record_error else None
        if patcher:
            patcher.start()
        try:
            run_weekly_report()
        finally:
            if patcher:
                patcher.stop()
    return report, notice, query


def test_run_weekly_report_writes_record(tmp_path):
    """週報のジョブは講評と要約を results/weekly_review に残す"""
    with patch(_RESULTS_DIR, return_value=str(tmp_path)):
        report, _, _ = _run_report(_REVIEW)

    report.assert_called_once()
    files = os.listdir(os.path.join(str(tmp_path), "weekly_review"))
    assert len(files) == 1
    saved = _read(tmp_path, files[0].removesuffix(".json"))
    assert saved["review"] == _REVIEW
    assert saved["digest"] == _build_metrics_digest(_WEEK_DF, _DIFF, 1)


def test_run_weekly_report_survives_record_error(tmp_path):
    """記録が例外を出しても send_weekly_report は同じ引数で呼ばれ、ジョブは落ちない"""
    with patch(_RESULTS_DIR, return_value=str(tmp_path)):
        report, notice, query = _run_report(_REVIEW, record_error=RuntimeError("壊れた"))

    report.assert_called_once()
    assert report.call_args.args == ()
    kwargs = dict(report.call_args.kwargs)
    assert kwargs.pop("accuracy_df").equals(_WEEK_DF)
    assert kwargs == {
        "horizon": 1,
        "diff_summary": _DIFF,
        "snapshots_df": query.return_value.weekly_accuracy_snapshots.return_value,
        "llm_review": _REVIEW,
        "accuracy_reports": None,
        "drift_flagged": set(),
    }
    # 失敗の知らせは出さず、ジョブは例外なく終わる（_run_report が NonRetryable を投げていない）
    notice.assert_not_called()
