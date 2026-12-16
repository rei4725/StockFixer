"""週報で要注意の判定が0銘柄の週に、印の代わりの行を出すテスト（#3404）。"""

from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd

from src.reporting.drift_thresholds import DriftThresholds

_LOAD = "src.reporting.drift_thresholds.load_drift_thresholds"
_BOUNDARY = datetime(2026, 12, 7, 16, 0, 3, tzinfo=timezone.utc)


def _df(accs, ns) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "market": ["us"] * len(accs),
            "symbol": [f"S{i}" for i in range(len(accs))],
            "direction_accuracy": accs,
            "mean_abs_error": [0.01] * len(accs),
            "n_samples": ns,
        }
    )


def _text(accuracy_df, **kwargs) -> str:
    """send_weekly_report の本文を返す。"""
    from src.reporting.discord.discord_utils import send_weekly_report

    with patch(
        "src.reporting.discord.webhook_sender.send_webhook_text", return_value=True
    ) as mock_send:
        send_weekly_report(
            accuracy_df=accuracy_df,
            diff_summary={"tracked_count": 0},
            snapshots_df=pd.DataFrame(),
            **kwargs,
        )
    return "\n".join(call.args[0] for call in mock_send.call_args_list)


def _marks(df, changed_at=_BOUNDARY):
    from src.orchestration.jobs.weekly_drift_marks import weekly_drift_marks

    with patch(_LOAD, return_value=DriftThresholds()):
        return weekly_drift_marks(df, changed_at)


def test_all_below_min_samples_writes_not_evaluated_line():
    """全銘柄が min_samples 未満なら印は付かず、境・最小サンプル数・銘柄数を含む判定0銘柄の行が出る"""
    df = _df([0.20, 0.40, 0.80], [3, 5, 4])
    flagged, line = _marks(df)
    assert flagged == set()
    assert line == (
        "要注意の判定: 0銘柄（版の境 2026-12-07T16:00:03+00:00 の後の採点が"
        "最小サンプル数 10 に届かない 3 銘柄）"
    )
    text = _text(df, drift_flagged=flagged, drift_not_evaluated=line)
    lines = text.splitlines()
    assert not [row for row in lines if row.startswith("• `") and row.endswith(" ⚠️")]
    # 銘柄別の節の行の直後、全体平均正解率の前に出る
    idx = lines.index(line)
    assert lines[idx - 1].startswith("• `")
    assert lines[idx + 2].startswith("**全体平均正解率**")


def test_not_evaluated_line_without_boundary():
    """版の境が分からない週は境を書かずに判定0銘柄の行を出す"""
    _, line = _marks(_df([0.20, 0.40], [3, 5]), changed_at=None)
    assert line == "要注意の判定: 0銘柄（採点が最小サンプル数 10 に届かない 2 銘柄）"


def test_evaluated_week_flags_only_over_line_without_not_evaluated_line():
    """一部の銘柄が min_samples 以上で線を超える週は、その銘柄だけに印が付き行は出ない"""
    df = _df([0.10, 0.30, 0.35, 0.40, 0.42, 0.20], [20, 20, 20, 20, 20, 3])
    flagged, line = _marks(df)
    assert flagged == {("us", "S0")}
    assert line is None
    text = _text(df, drift_flagged=flagged, drift_not_evaluated=line)
    rows = [row for row in text.splitlines() if row.startswith("• `")]
    assert [row.split("`")[1] for row in rows if row.endswith(" ⚠️")] == ["us/S0"]
    assert "要注意の判定" not in text


def test_run_weekly_report_passes_not_evaluated_line():
    """週報のジョブは判定0銘柄の週に、境の時刻を入れた行を send_weekly_report へ渡す"""
    from src.orchestration.jobs.weekly import run_weekly_report

    df = _df([0.20, 0.40], [3, 5])
    base = "src.reporting.discord.discord_utils"
    with (
        patch(
            "src.prediction.challenger_window.current_production_changed_at",
            return_value=_BOUNDARY,
        ),
        patch("src.prediction.db.load_drift_summary", return_value=df),
        patch("src.reporting.kpi.drop_stale_symbols", side_effect=lambda s, _: s),
        patch("src.prediction.db.load_weekly_accuracy_summary", return_value=df),
        patch("src.prediction.db.save_weekly_accuracy_snapshot"),
        patch("src.infrastructure.persistence.analytics_query.PostgresAnalyticsQuery") as query,
        patch("src.reporting.llm_review.generate_weekly_review", return_value=None),
        patch("src.infrastructure.llm.factory.get_text_review_port"),
        patch("src.orchestration.jobs.weekly._record_weekly_review"),
        patch(f"{base}.send_weekly_report") as report,
        patch("src.prediction.db.load_top_prediction_misses"),
        patch("src.prediction.miss_analysis.run_miss_analysis_batch", return_value=[]),
        patch(f"{base}.send_miss_analysis_summary"),
        patch(f"{base}.send_webhook_text"),
        patch("src.orchestration.jobs.weekly.run_weekly_paper_results", return_value=True),
        patch("src.orchestration.jobs.weekly._load_accuracy_reports_for_weekly", return_value=None),
        patch(_LOAD, return_value=DriftThresholds()),
    ):
        query.return_value.paper_real_diff_summary.return_value = {"tracked_count": 0}
        run_weekly_report()

    kwargs = report.call_args.kwargs
    assert kwargs["drift_flagged"] == set()
    assert kwargs["drift_not_evaluated"] == (
        "要注意の判定: 0銘柄（版の境 2026-12-07T16:00:03+00:00 の後の採点が"
        "最小サンプル数 10 に届かない 2 銘柄）"
    )


def test_empty_summary_has_no_marks():
    """空の表は印も行も None（今の印のまま）"""
    assert _marks(pd.DataFrame()) == (None, None)
