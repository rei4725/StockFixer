"""週報の基準の行の入力（results/accuracy の採点の JSON）の読みと受け渡しのテスト（#2403・#2512）"""

import json
import logging
from unittest.mock import MagicMock, patch

import pandas as pd

from src.orchestration.jobs.weekly import _load_accuracy_reports_for_weekly, run_weekly_report

_RESULTS_DIR = "src.utils.data_path_utils.get_results_dir"
_LOAD_REPORTS = "src.reporting.accuracy_trend.load_accuracy_reports"
_ERROR_TEXT = "週報: 採点の JSON を読めず基準の行を省く"
_WEEK_DF = pd.DataFrame(
    [
        {
            "market": "jp",
            "symbol": "7203",
            "direction_accuracy": 0.6,
            "mean_abs_error": 0.01,
            "n_samples": 30,
        }
    ]
)


def _write_reports(tmp_path):
    """accuracy/ に日付の逆の順で2つの JSON を置く"""
    accuracy_dir = tmp_path / "accuracy"
    accuracy_dir.mkdir()
    (accuracy_dir / "2026-11-27.json").write_text(
        json.dumps({"date": "2026-11-27", "n": 2}), encoding="utf-8"
    )
    (accuracy_dir / "2026-11-20.json").write_text(
        json.dumps({"date": "2026-11-20", "n": 1}), encoding="utf-8"
    )


def _run_report() -> MagicMock:
    """週報のジョブの他の依存を差し替えて流し、send_weekly_report のモックを返す"""
    base = "src.reporting.discord.discord_utils"
    with (
        patch("src.prediction.db.load_drift_summary", return_value=_WEEK_DF),
        patch("src.prediction.db.load_weekly_accuracy_summary", return_value=_WEEK_DF),
        patch("src.prediction.db.save_weekly_accuracy_snapshot"),
        patch("src.infrastructure.persistence.analytics_query.PostgresAnalyticsQuery"),
        patch("src.reporting.llm_review.generate_weekly_review", return_value=None),
        patch("src.infrastructure.llm.factory.get_text_review_port"),
        patch(f"{base}.send_weekly_report") as report,
        patch("src.prediction.db.load_top_prediction_misses", return_value=MagicMock()),
        patch("src.prediction.miss_analysis.run_miss_analysis_batch", return_value=[]),
        patch(f"{base}.send_miss_analysis_summary"),
        patch(f"{base}.send_webhook_text"),
        patch("src.orchestration.jobs.weekly.run_weekly_paper_results", return_value=True),
    ):
        run_weekly_report()
    return report


def test_load_reads_accuracy_dir_in_date_order(tmp_path):
    """results/accuracy の2つの JSON を日付の順に返す"""
    _write_reports(tmp_path)
    with patch(_RESULTS_DIR, return_value=str(tmp_path)):
        reports = _load_accuracy_reports_for_weekly()

    assert reports is not None
    assert [r["date"] for r in reports] == ["2026-11-20", "2026-11-27"]
    assert [r["n"] for r in reports] == [1, 2]


def test_load_returns_none_and_logs_error_on_failure(tmp_path, caplog):
    """読みが例外を投げると None を返し、ERROR を残す"""
    with (
        patch(_RESULTS_DIR, return_value=str(tmp_path)),
        patch(_LOAD_REPORTS, side_effect=RuntimeError("壊れた")),
        caplog.at_level(logging.ERROR),
    ):
        reports = _load_accuracy_reports_for_weekly()

    assert reports is None
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert any(_ERROR_TEXT in r.getMessage() for r in errors)
    assert any("壊れた" in r.getMessage() for r in errors)


def test_run_weekly_report_passes_loaded_reports(tmp_path):
    """run_weekly_report は読めた採点の JSON を send_weekly_report に渡す"""
    _write_reports(tmp_path)
    with patch(_RESULTS_DIR, return_value=str(tmp_path)):
        report = _run_report()

    report.assert_called_once()
    passed = report.call_args.kwargs["accuracy_reports"]
    assert [r["date"] for r in passed] == ["2026-11-20", "2026-11-27"]


def test_run_weekly_report_passes_none_when_unreadable(tmp_path):
    """読めない週は accuracy_reports=None で週報を送り、ジョブを落とさない"""
    with (
        patch(_RESULTS_DIR, return_value=str(tmp_path)),
        patch(_LOAD_REPORTS, side_effect=RuntimeError("壊れた")),
    ):
        report = _run_report()

    report.assert_called_once()
    assert report.call_args.kwargs["accuracy_reports"] is None
