"""週次レポートが精度の読み込みの失敗を「データなし」と分けることのテスト（#1305）。"""

from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.infrastructure.persistence.analytics_query import PostgresAnalyticsQuery
from src.orchestration.job_errors import NonRetryableJobError
from src.orchestration.jobs.weekly import run_weekly_report
from src.prediction.db import (
    load_weekly_accuracy_snapshots,
    load_weekly_accuracy_summary,
    save_weekly_accuracy_snapshot,
)

_ACC = "src.prediction.db.accuracy"
_DRIFT_DF = pd.DataFrame(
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


def _run(
    mock_notice: MagicMock,
    mock_report: MagicMock,
    mock_save: MagicMock,
    patch_snapshots: bool = True,
) -> None:
    snapshots_patch = (
        patch.object(
            PostgresAnalyticsQuery, "weekly_accuracy_snapshots", return_value=pd.DataFrame()
        )
        if patch_snapshots
        else nullcontext()
    )
    with patch.object(
        PostgresAnalyticsQuery, "paper_real_diff_summary", return_value={"tracked_count": 0}
    ), snapshots_patch, patch("src.prediction.db.save_weekly_accuracy_snapshot", mock_save), patch(
        "src.reporting.discord.discord_utils.send_weekly_report", mock_report
    ), patch(
        "src.reporting.discord.discord_utils.send_webhook_text", mock_notice
    ), patch(
        "src.reporting.llm_review.generate_weekly_review", return_value=None
    ), patch(
        "src.infrastructure.llm.factory.get_text_review_port"
    ), patch(
        "src.prediction.db.load_top_prediction_misses", return_value=MagicMock()
    ), patch(
        "src.prediction.miss_analysis.run_miss_analysis_batch", return_value=[]
    ), patch(
        "src.reporting.discord.discord_utils.send_miss_analysis_summary"
    ), patch(
        "src.orchestration.jobs.weekly.run_weekly_paper_results"
    ):
        run_weekly_report()


def _run_failing(
    mock_notice: MagicMock,
    mock_report: MagicMock,
    mock_save: MagicMock,
    patch_snapshots: bool = True,
) -> None:
    """本体の段が落ちる回は、知らせの後にジョブの失敗になる（#1582）"""
    with pytest.raises(NonRetryableJobError, match="週のレポート本体"):
        _run(mock_notice, mock_report, mock_save, patch_snapshots)


@patch("src.prediction.db.load_drift_summary", return_value=_DRIFT_DF)
@patch(f"{_ACC}._db_connection", return_value=nullcontext(MagicMock()))
@patch(f"{_ACC}.pd.read_sql", side_effect=RuntimeError("could not write to disk"))
def test_weekly_summary_read_failure_sends_notice(mock_read_sql, mock_con, mock_drift):
    """週の記録の読み込みが落ちた週は、スナップショットを保存せず失敗を知らせる。"""
    mock_notice, mock_report, mock_save = MagicMock(), MagicMock(), MagicMock()
    _run_failing(mock_notice, mock_report, mock_save)

    mock_save.assert_not_called()
    mock_report.assert_not_called()
    mock_notice.assert_called_once()
    text = mock_notice.call_args[0][0]
    assert "❌ 週次レポート生成失敗" in text
    assert "could not write to disk" in text


@patch("src.prediction.db.load_weekly_accuracy_summary", return_value=_DRIFT_DF)
@patch(f"{_ACC}._db_connection", return_value=nullcontext(MagicMock()))
@patch(f"{_ACC}.pd.read_sql", side_effect=RuntimeError("db down"))
def test_drift_read_failure_sends_notice(mock_read_sql, mock_con, mock_week):
    """drift の読み込みが落ちた週は「精度データなし」で黙らず失敗を知らせる。"""
    mock_notice, mock_report, mock_save = MagicMock(), MagicMock(), MagicMock()
    _run_failing(mock_notice, mock_report, mock_save)

    mock_save.assert_not_called()
    mock_report.assert_not_called()
    mock_notice.assert_called_once()
    text = mock_notice.call_args[0][0]
    assert "❌ 週次レポート生成失敗" in text
    assert "db down" in text


@patch(f"{_ACC}._db_connection", side_effect=lambda: nullcontext(MagicMock()))
@patch(f"{_ACC}.pd.read_sql", return_value=pd.DataFrame())
def test_no_rows_week_notifies_and_continues(mock_read_sql, mock_con):
    """読めて0行の週は例外にならず、0行を知らせてレポートの段まで進む（#1582）。"""
    mock_notice, mock_report, mock_save = MagicMock(), MagicMock(), MagicMock()
    _run(mock_notice, mock_report, mock_save)

    mock_notice.assert_called_once()
    assert "⚠️ 週の精度の記録が0行" in mock_notice.call_args[0][0]
    mock_save.assert_called_once()
    assert mock_save.call_args.args[1].empty
    mock_report.assert_called_once()
    assert mock_report.call_args.kwargs["accuracy_df"].empty


@patch("src.prediction.db.load_drift_summary", return_value=_DRIFT_DF)
@patch("src.prediction.db.load_weekly_accuracy_summary", return_value=_DRIFT_DF)
@patch(f"{_ACC}._db_connection", side_effect=lambda: nullcontext(MagicMock()))
@patch(f"{_ACC}.bulk_insert", side_effect=RuntimeError("insert failed"))
def test_snapshot_save_failure_sends_notice(mock_insert, mock_con, mock_week, mock_drift):
    """週の記録の保存が落ちた週は、黙らず失敗を1回知らせる（#1328）。"""
    mock_notice, mock_report = MagicMock(), MagicMock()
    _run_failing(mock_notice, mock_report, save_weekly_accuracy_snapshot)

    mock_insert.assert_called_once()
    mock_report.assert_not_called()
    mock_notice.assert_called_once()
    text = mock_notice.call_args[0][0]
    assert "❌ 週次レポート生成失敗" in text
    assert "insert failed" in text


@patch(f"{_ACC}._db_connection", return_value=nullcontext(MagicMock()))
@patch(f"{_ACC}.pd.read_sql", side_effect=RuntimeError("db down"))
def test_weekly_summary_default_returns_empty(mock_read_sql, mock_con):
    """既定の呼び方は今までどおり空の表で返る。"""
    assert load_weekly_accuracy_summary("2026-10-19").empty


@patch("src.prediction.db.load_drift_summary", return_value=_DRIFT_DF)
@patch("src.prediction.db.load_weekly_accuracy_summary", return_value=_DRIFT_DF)
@patch(f"{_ACC}._db_connection", return_value=nullcontext(MagicMock()))
@patch(f"{_ACC}.pd.read_sql", side_effect=RuntimeError("snapshots read failed"))
def test_snapshots_read_failure_fails_report_stage(mock_read_sql, mock_con, mock_week, mock_drift):
    """前週比のスナップショットが読めない週は、前週比の無い週報を送らず本体の段の失敗にする（#2427）。"""
    mock_notice, mock_report, mock_save = MagicMock(), MagicMock(), MagicMock()
    _run_failing(mock_notice, mock_report, mock_save, patch_snapshots=False)

    mock_save.assert_called_once()
    mock_report.assert_not_called()
    mock_notice.assert_called_once()
    text = mock_notice.call_args[0][0]
    assert "❌ 週次レポート生成失敗" in text
    assert "snapshots read failed" in text


@patch(f"{_ACC}._db_connection", return_value=nullcontext(MagicMock()))
@patch(f"{_ACC}.pd.read_sql", side_effect=RuntimeError("db down"))
def test_snapshots_raise_on_error_raises(mock_read_sql, mock_con):
    """raise_on_error=True なら読み込みの失敗を空の表にせず投げる（#2427）。"""
    with pytest.raises(RuntimeError, match="db down"):
        load_weekly_accuracy_snapshots(n_weeks=4, raise_on_error=True)


@patch(f"{_ACC}._db_connection", return_value=nullcontext(MagicMock()))
@patch(f"{_ACC}.pd.read_sql", side_effect=RuntimeError("db down"))
def test_snapshots_default_returns_empty(mock_read_sql, mock_con):
    """既定の呼び方は今までどおり空の表で返る（#2427）。"""
    assert load_weekly_accuracy_snapshots(n_weeks=4).empty
