"""月報の閾値超過銘柄数は production の版の境より後の採点だけで数える（#2576）。

日次のドリフト検査（#2536）・週報（#2556）と同じく、境の時刻を drift_summary の since に渡す。
境が None なら今までと同じ呼び方になる。
"""

import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.infrastructure.persistence.analytics_query import PostgresAnalyticsQuery
from src.reporting.kpi import _REPORT_DAYS
from src.reporting.monthly import (
    _load_monthly_kpis,
    run_monthly_report,
    save_monthly_report_to_file,
)
from src.reporting.types import MonthlyReportSummary

_BOUNDARY = datetime(2026, 11, 23, 13, 35, 13, tzinfo=timezone.utc)


def _drift_calls(analytics: InMemoryAnalyticsQuery) -> list[dict]:
    return [kwargs for name, kwargs in analytics.calls if name == "drift_summary"]


class TestMonthlyDriftSince(unittest.TestCase):
    def test_boundary_is_passed_as_since(self):
        analytics = InMemoryAnalyticsQuery()
        _load_monthly_kpis(analytics, drift_since=_BOUNDARY)
        self.assertEqual(
            _drift_calls(analytics),
            [{"horizon": 1, "recent_n": _REPORT_DAYS, "since": _BOUNDARY}],
        )

    def test_none_boundary_keeps_previous_call(self):
        analytics = InMemoryAnalyticsQuery()
        _load_monthly_kpis(analytics, drift_since=None)
        self.assertEqual(_drift_calls(analytics), [{"horizon": 1, "recent_n": _REPORT_DAYS}])

    def test_saved_report_reads_drift_after_boundary(self):
        analytics = InMemoryAnalyticsQuery()
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch("src.reporting.monthly.get_results_dir", return_value=tmpdir),
                patch("src.reporting.monthly._load_latest_wf_summary", return_value=(None, None)),
            ):
                summary = run_monthly_report(target_month="2026-11", analytics=analytics)
                analytics.calls.clear()
                save_monthly_report_to_file(summary, analytics=analytics, drift_since=_BOUNDARY)
        self.assertEqual(
            _drift_calls(analytics),
            [{"horizon": 1, "recent_n": _REPORT_DAYS, "since": _BOUNDARY}],
        )


class TestPostgresDriftSummarySince(unittest.TestCase):
    def test_since_is_delegated_to_load_drift_summary(self):
        sentinel = pd.DataFrame({"x": [1]})
        with patch(
            "src.prediction.db.accuracy.load_drift_summary", return_value=sentinel
        ) as mock_load:
            result = PostgresAnalyticsQuery().drift_summary(
                horizon=1, recent_n=30, raise_on_error=True, since=_BOUNDARY
            )
        mock_load.assert_called_once_with(
            horizon=1,
            recent_n=30,
            model_name="production",
            raise_on_error=True,
            since=_BOUNDARY,
        )
        self.assertIs(result, sentinel)


class TestMonthlyJobPassesBoundary(unittest.TestCase):
    def test_job_reads_boundary_and_passes_it_to_save(self):
        from src.orchestration.jobs import periodic

        captured: dict = {}
        summary = MonthlyReportSummary(
            generated_at="2026-12-01T03:00:00",
            target_month="2026-11",
            net_return=None,
            max_drawdown=None,
            sharpe_ratio=None,
            hit_rate=None,
            avg_slippage=None,
            wf_snapshot_file=None,
            symbol_count=None,
        )

        def _fake_save(
            summary,
            drift_checker=None,
            *,
            analytics,
            baseline_fn=None,
            drift_since,
            challenger_since=None,
            roundtrip_orders_loader=None,
            roundtrip_split_loader=None,
            regime_leverage_rows_loader=None,
            index_strategies_dir=None,
            allocation_equity_loader=None,
        ):
            captured["drift_since"] = drift_since
            return "results/monthly/2026-11_report.md"

        with patch("src.reporting.monthly.run_monthly_report", return_value=summary), patch(
            "src.reporting.monthly.save_monthly_report_to_file", side_effect=_fake_save
        ), patch(
            "src.prediction.challenger_window.current_production_changed_at",
            return_value=_BOUNDARY,
        ), patch(
            "src.reporting.discord.discord_utils.send_monthly_report_notification"
        ), patch(
            "src.trading.paper_equity.get_paper_equity_curve",
            return_value=MagicMock(dropna=lambda: []),
        ):
            periodic.run_monthly_report_job()

        self.assertEqual(captured.get("drift_since"), _BOUNDARY)


if __name__ == "__main__":
    unittest.main()
