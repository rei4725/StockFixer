"""精度の表が production の版の境より後の採点だけで数えることのテスト（#2556）。

日次の精度の知らせ・週次学習のドリフト警告は run_accuracy_check の戻り値を、週報は
run_weekly_report の load_drift_summary を使う。採点の行は版にかかわらず
model_name="production" なので、境を since に渡して入れ替え前のモデルの採点を混ぜない。
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pandas as pd

from src.infrastructure.persistence.analytics_query import PostgresAnalyticsQuery
from src.orchestration.jobs.weekly import run_weekly_report
from src.prediction.prediction_pipeline import run_accuracy_check

_CHANGED_AT = datetime(2026, 11, 23, 13, 35, 13, tzinfo=timezone.utc)
_BOUNDARY = "src.prediction.challenger_window.current_production_changed_at"


def _run_accuracy_check(model_name: str, changed_at) -> tuple[MagicMock, MagicMock]:
    # 必須の値が欠けた行だけを返し、採点の行は作らずに最後の集計まで進める
    df_pred = pd.DataFrame([{"market": "us", "symbol": None, "predicted_at": "20261201_220000"}])
    mock_summary = MagicMock(return_value=pd.DataFrame())
    mock_boundary = MagicMock(return_value=changed_at)
    with patch("src.prediction.db.load_prediction_results", return_value=df_pred), patch(
        "src.prediction.db.save_prediction_accuracy"
    ), patch("src.prediction.db.load_drift_summary", mock_summary), patch(_BOUNDARY, mock_boundary):
        run_accuracy_check(horizon=1, model_name=model_name)
    return mock_summary, mock_boundary


def test_production_passes_boundary_as_since():
    """production の採点は、版の境を since に渡して集計する。"""
    mock_summary, _ = _run_accuracy_check("production", _CHANGED_AT)

    mock_summary.assert_called_once_with(
        horizon=1, model_name="production", raise_on_error=True, since=_CHANGED_AT
    )


def _assert_unbounded_call(mock_summary: MagicMock, model_name: str) -> None:
    """since を渡さないか since=None で、今までと同じ集計の呼び方であることを確かめる。"""
    mock_summary.assert_called_once()
    args, kwargs = mock_summary.call_args
    assert args == ()
    assert kwargs.pop("since", None) is None
    assert kwargs == {"horizon": 1, "model_name": model_name, "raise_on_error": True}


def test_production_without_boundary_keeps_call():
    """境が分からなければ、今までと同じ呼び方で集計する。"""
    mock_summary, _ = _run_accuracy_check("production", None)

    _assert_unbounded_call(mock_summary, "production")


def test_challenger_does_not_use_production_boundary():
    """challenger の採点には production の境を当てない。"""
    mock_summary, mock_boundary = _run_accuracy_check("challenger", _CHANGED_AT)

    _assert_unbounded_call(mock_summary, "challenger")
    mock_boundary.assert_not_called()


def _run_weekly_report(changed_at) -> MagicMock:
    mock_summary = MagicMock(return_value=pd.DataFrame())
    with patch("src.prediction.db.load_drift_summary", mock_summary), patch(
        _BOUNDARY, return_value=changed_at
    ), patch("src.prediction.db.load_weekly_accuracy_summary", return_value=pd.DataFrame()), patch(
        "src.prediction.db.save_weekly_accuracy_snapshot"
    ), patch(
        "src.utils.japan_time.now_jst", return_value=datetime(2026, 12, 3, 9, 0, 0)
    ), patch.object(
        PostgresAnalyticsQuery, "paper_real_diff_summary", return_value={"tracked_count": 0}
    ), patch.object(
        PostgresAnalyticsQuery, "weekly_accuracy_snapshots", return_value=pd.DataFrame()
    ), patch(
        "src.reporting.discord.discord_utils.send_weekly_report"
    ), patch(
        "src.reporting.discord.discord_utils.send_webhook_text"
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
    return mock_summary


def test_weekly_report_passes_boundary_as_since():
    """週報の精度の表は、production の版の境より後の採点で数える。

    判定の表（直近 DRIFT_RECENT_N 件、#3878）も同じ境で読む。
    """
    from src.reporting.drift_thresholds import DRIFT_RECENT_N

    mock_summary = _run_weekly_report(_CHANGED_AT)

    base = {"horizon": 1, "model_name": "production", "raise_on_error": True, "since": _CHANGED_AT}
    assert [c.kwargs for c in mock_summary.call_args_list] == [
        base,
        {**base, "recent_n": DRIFT_RECENT_N},
    ]


def test_weekly_report_without_boundary_keeps_call():
    """境が分からなければ、週報は今までと同じ呼び方で集計する（判定の表は件数だけ足す）。"""
    from src.reporting.drift_thresholds import DRIFT_RECENT_N

    mock_summary = _run_weekly_report(None)

    assert mock_summary.call_count == 2
    for call, extra in zip(mock_summary.call_args_list, ({}, {"recent_n": DRIFT_RECENT_N})):
        kwargs = dict(call.kwargs)
        assert call.args == ()
        assert kwargs.pop("since", None) is None
        assert kwargs == {"horizon": 1, "model_name": "production", "raise_on_error": True, **extra}
