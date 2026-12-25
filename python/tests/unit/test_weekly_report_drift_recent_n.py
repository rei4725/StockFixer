"""週報の要注意の印と講評の要注意の行を、日次の検査と同じ直近の件数で判定するテスト（#3878）。

日次のドリフト検査と週次学習の後の警告は、銘柄ごとの直近 DRIFT_RECENT_N 件の採点で判定する。
週報の印と Claude 講評の要注意の行も同じ件数の表で判定し、学び直し済みの銘柄の古い外れで
日次と食い違わないようにする。全体平均・市場ごとの正解率と銘柄の表は既定の30件の表のまま。
"""

from unittest.mock import MagicMock, patch

import pandas as pd
from tests.unit.test_weekly_drift_recent_n import (
    _THRESHOLDS,
    _daily_triggered,
    _fake_load_drift_summary,
)

from src.infrastructure.persistence.analytics_query import PostgresAnalyticsQuery
from src.orchestration.jobs.weekly import run_weekly_report
from src.reporting import llm_review
from src.reporting.drift_thresholds import DRIFT_RECENT_N, select_drifted_symbols

_BOUNDARY = "src.prediction.challenger_window.current_production_changed_at"


def _run_weekly_report() -> tuple[MagicMock, MagicMock, MagicMock]:
    load = MagicMock(side_effect=_fake_load_drift_summary)
    report, review = MagicMock(), MagicMock(return_value=None)
    with patch("src.prediction.db.load_drift_summary", load), patch(
        _BOUNDARY, return_value=None
    ), patch("src.prediction.db.load_weekly_accuracy_summary", return_value=pd.DataFrame()), patch(
        "src.prediction.db.save_weekly_accuracy_snapshot"
    ), patch.object(
        PostgresAnalyticsQuery, "paper_real_diff_summary", return_value={"tracked_count": 0}
    ), patch.object(
        PostgresAnalyticsQuery, "weekly_accuracy_snapshots", return_value=pd.DataFrame()
    ), patch(
        "src.reporting.discord.discord_utils.send_weekly_report", report
    ), patch(
        "src.reporting.discord.discord_utils.send_webhook_text"
    ), patch(
        "src.reporting.llm_review.generate_weekly_review", review
    ), patch(
        "src.infrastructure.llm.factory.get_text_review_port"
    ), patch(
        "src.reporting.drift_thresholds.load_drift_thresholds", return_value=_THRESHOLDS
    ), patch(
        "src.orchestration.jobs.weekly._record_weekly_review"
    ), patch(
        "src.orchestration.jobs.weekly.weekly_skewed_weeks", return_value=[]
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
    return load, report, review


def test_weekly_report_reads_judgement_table_with_drift_recent_n():
    """印と講評の判定の表は recent_n=DRIFT_RECENT_N で読み、表示の表は既定の件数のまま。"""
    load, report, review = _run_weekly_report()

    assert load.call_count == 2
    assert "recent_n" not in load.call_args_list[0].kwargs
    assert load.call_args_list[1].kwargs["recent_n"] == DRIFT_RECENT_N
    # 全体平均・市場ごとの正解率の表は30件のまま
    assert set(report.call_args.kwargs["accuracy_df"]["n_samples"]) == {30}
    # 講評の要注意の行には20件の表が渡る
    assert set(review.call_args.kwargs["drift_df"]["n_samples"]) == {DRIFT_RECENT_N}
    assert set(review.call_args.args[0]["n_samples"]) == {30}


def test_weekly_marks_match_daily_check():
    """直近20件は良く21〜30件目が悪い銘柄に、週報は日次の検査と同じく印を付けない。"""
    _, report, _ = _run_weekly_report()
    weekly = {s for _, s in report.call_args.kwargs["drift_flagged"]}

    daily = _daily_triggered()
    assert daily == {"DRIFTED"}
    assert weekly == daily
    # 30件の表なら RECOVERED に印が付く（直す前の週報の判定）
    wide = select_drifted_symbols(_fake_load_drift_summary(recent_n=30), _THRESHOLDS)
    assert "RECOVERED" in set(wide.triggered["symbol"])


def test_review_drift_lines_use_drift_df():
    """講評の要注意の行は drift_df で判定し、全体平均は accuracy_df で数える。"""
    wide = _fake_load_drift_summary(recent_n=30)
    narrow = _fake_load_drift_summary(recent_n=DRIFT_RECENT_N)
    with patch("src.reporting.drift_thresholds.load_drift_thresholds", return_value=_THRESHOLDS):
        digest = llm_review._build_metrics_digest(wide, None, 1, drift_df=narrow)
        old = llm_review._build_metrics_digest(wide, None, 1)

    assert "jp/DRIFTED" in digest
    assert "jp/RECOVERED" not in digest
    assert "jp/RECOVERED" in old
    # 全体平均の行は同じ表から数えるので変わらない
    assert digest.splitlines()[1] == old.splitlines()[1]
