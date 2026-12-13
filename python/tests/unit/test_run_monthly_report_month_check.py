"""run_monthly_report.py の --month を、今の窓で答えられる月だけに絞るテスト（#3248）。"""

import unittest
from unittest.mock import MagicMock, patch

import run_monthly_report

from src.reporting.monthly import MonthlyReportSummary


def _summary(target_month):
    return MonthlyReportSummary(
        generated_at="2026-12-14T00:00:00",
        target_month=target_month,
        net_return=None,
        sharpe_ratio=None,
        max_drawdown=None,
        hit_rate=None,
        avg_slippage=None,
        wf_snapshot_file=None,
        symbol_count=None,
    )


class TestRunMonthlyReportMonthCheck(unittest.TestCase):
    def _main(self, argv):
        fake_run = MagicMock(side_effect=lambda target_month, analytics: _summary(target_month))
        with patch.object(run_monthly_report, "run_monthly_report", fake_run), patch(
            "src.orchestration.port_wiring.wire_ports"
        ), patch.object(run_monthly_report, "PostgresAnalyticsQuery"), patch(
            "src.reporting.query_service._current_month", return_value="2026-12"
        ), patch(
            "sys.argv", ["run_monthly_report.py", *argv]
        ):
            run_monthly_report.main()
        return fake_run

    def _assert_refused(self, argv):
        fake_run = MagicMock()
        with patch.object(run_monthly_report, "run_monthly_report", fake_run), patch(
            "src.orchestration.port_wiring.wire_ports"
        ), patch.object(run_monthly_report, "PostgresAnalyticsQuery"), patch(
            "src.reporting.query_service._current_month", return_value="2026-12"
        ), patch(
            "sys.argv", ["run_monthly_report.py", *argv]
        ):
            with self.assertRaises(SystemExit) as ctx:
                run_monthly_report.main()
        self.assertNotIn(ctx.exception.code, (0, None))
        fake_run.assert_not_called()

    def test_past_month_is_refused_without_computing(self):
        self._assert_refused(["--month", "2026-09"])

    def test_malformed_month_is_refused_without_computing(self):
        self._assert_refused(["--month", "2026-13"])

    def test_no_month_still_reports(self):
        fake_run = self._main([])
        fake_run.assert_called_once()
        self.assertIsNone(fake_run.call_args.kwargs["target_month"])

    def test_current_month_still_reports(self):
        fake_run = self._main(["--month", "2026-12"])
        fake_run.assert_called_once()
        self.assertEqual(fake_run.call_args.kwargs["target_month"], "2026-12")


if __name__ == "__main__":
    unittest.main()
