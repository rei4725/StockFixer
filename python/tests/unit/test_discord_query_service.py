"""ユニットテスト: discord_query_service"""

import csv
import json
import os
import tempfile
import unittest
from datetime import date
from unittest.mock import patch

from src.domain.types import PredictionResult
from src.infrastructure.in_memory import InMemoryAnalyticsQuery, InMemoryPredictionRepository
from src.reporting.query_service import (
    get_latest_market_prediction_snapshots,
    get_ranked_prediction_results,
    get_scheduler_job_statuses,
    get_signal_snapshot,
    get_watchlist_prediction_view,
)


def _pred_row(market: str, symbol: str, diff_ratio: float) -> dict:
    return {
        "market": market,
        "symbol": symbol,
        "current_price": 100.0,
        "avg_pred_price": 100.0 * (1 + diff_ratio),
        "diff_ratio": diff_ratio,
        "model_count": 2,
    }


class TestDiscordQueryService(unittest.TestCase):
    def test_get_latest_market_prediction_snapshots_builds_market_snapshots(self):
        repo = InMemoryPredictionRepository()
        # 古い時点の行はスナップショットに混ざらないこと
        repo.add("2026-04-05T00:00:00+00:00", [_pred_row("JP", "9999", 0.5)])
        repo.add(
            "2026-04-06T00:00:00+00:00",
            [_pred_row("JP", "7203", 0.01), _pred_row("JP", "6758", -0.02)],
        )

        latest_ts, snapshots = get_latest_market_prediction_snapshots(predictions=repo)

        self.assertEqual(latest_ts, "2026-04-06T00:00:00+00:00")
        self.assertEqual(len(snapshots), 1)
        self.assertEqual(snapshots[0].market, "JP")
        self.assertEqual([r.symbol for r in snapshots[0].top_results], ["7203", "6758"])
        self.assertEqual([r.symbol for r in snapshots[0].worst_results], ["6758", "7203"])

    def test_get_latest_market_prediction_snapshots_uses_production_run(self):
        repo = InMemoryPredictionRepository()
        repo.add(
            "20261021_073000",
            [{**_pred_row("JP", "7203", -0.02), "model_version": "production"}],
        )
        # production の後に保存される challenger の回は時刻が新しいが、通知には使わない
        repo.add(
            "20261021_074500",
            [{**_pred_row("JP", "7203", 0.05), "model_version": "challenger"}],
        )

        latest_ts, snapshots = get_latest_market_prediction_snapshots(predictions=repo)

        self.assertEqual(latest_ts, "20261021_073000")
        self.assertEqual(len(snapshots), 1)
        self.assertEqual([r.diff_ratio for r in snapshots[0].top_results], [-0.02])

    def test_get_latest_market_prediction_snapshots_warns_when_run_is_stale(self):
        repo = InMemoryPredictionRepository()
        # 金曜の回を翌週の水曜に読む（前の営業日の火曜より古い）
        repo.add("20261016_073000", [_pred_row("JP", "7203", 0.01)])

        with self.assertLogs("src.reporting.query_service", level="WARNING") as logs:
            latest_ts, snapshots = get_latest_market_prediction_snapshots(
                predictions=repo, today=date(2026, 10, 21)
            )

        self.assertEqual(latest_ts, "20261016_073000")
        self.assertEqual(len(snapshots), 1)
        self.assertTrue(any("古い" in message for message in logs.output))

    def test_get_latest_market_prediction_snapshots_accepts_previous_weekday_run(self):
        repo = InMemoryPredictionRepository()
        # 金曜の回を月曜に読むのは前の営業日の回なので WARNING を出さない
        repo.add("20261016_073000", [_pred_row("JP", "7203", 0.01)])

        with self.assertNoLogs("src.reporting.query_service", level="WARNING"):
            latest_ts, _ = get_latest_market_prediction_snapshots(
                predictions=repo, today=date(2026, 10, 19)
            )

        self.assertEqual(latest_ts, "20261016_073000")

    @patch("src.reporting.query_service._explain_shap_fn")
    @patch("src.reporting.query_service._predict_single_fn")
    def test_get_signal_snapshot_maps_prediction_and_shap(
        self,
        mock_predict_single_fn,
        mock_explain_shap_fn,
    ):
        mock_predict_single_fn.return_value = PredictionResult(
            market="jp",
            symbol="7203",
            current_price=100.0,
            avg_pred_price=101.0,
            diff_ratio=0.01,
            model_count=2,
        )
        mock_explain_shap_fn.return_value = {
            "direction": "up",
            "top_features": [{"feature": "close_lag_1", "shap_value": 0.5}],
        }

        snapshot = get_signal_snapshot("jp", "7203", explain=True)

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.prediction.symbol, "7203")
        self.assertEqual(snapshot.shap_direction, "up")
        self.assertEqual(snapshot.top_features[0].feature, "close_lag_1")

    def test_get_scheduler_job_statuses_reads_state_file(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = f"{temp_dir}/scheduler_queue_state.json"
            with open(state_path, "w", encoding="utf-8") as file_handle:
                json.dump(
                    {
                        "events": [
                            {
                                "job_id": "daily_pipeline",
                                "finished_at": "2026-04-06T00:30:00+00:00",
                                "status": "success",
                            }
                        ]
                    },
                    file_handle,
                )

            statuses = get_scheduler_job_statuses(state_path)

        self.assertEqual(statuses[0].job_id, "daily_pipeline")
        self.assertEqual(statuses[0].status, "success")

    # ------------------------------------------------------------------
    # get_monthly_report_summary
    # ------------------------------------------------------------------

    @patch("src.reporting.query_service._current_month", return_value="2026-04")
    @patch("src.reporting.monthly.run_monthly_report")
    def test_get_monthly_report_summary_delegates_to_pipeline(self, mock_run, _mock_month):
        from src.reporting.query_service import get_monthly_report_summary
        from src.reporting.types import MonthlyReportSummary

        expected = MonthlyReportSummary(
            generated_at="2026-04-12T00:00:00",
            target_month="2026-04",
            net_return=0.03,
            max_drawdown=-0.10,
            sharpe_ratio=1.1,
            hit_rate=0.6,
            avg_slippage=0.001,
            symbol_count=10,
            wf_snapshot_file="wf_summary_20260401.csv",
        )
        mock_run.return_value = expected
        analytics = InMemoryAnalyticsQuery()

        result = get_monthly_report_summary("2026-04", analytics=analytics)

        mock_run.assert_called_once_with(target_month="2026-04", analytics=analytics)
        self.assertEqual(result.target_month, "2026-04")
        self.assertAlmostEqual(result.net_return, 0.03)

    @patch("src.reporting.monthly.run_monthly_report")
    def test_get_monthly_report_summary_passes_none_when_month_omitted(self, mock_run):
        from src.reporting.query_service import get_monthly_report_summary
        from src.reporting.types import MonthlyReportSummary

        mock_run.return_value = MonthlyReportSummary(
            generated_at="2026-04-12T00:00:00",
            target_month="2026-04",
            net_return=None,
            max_drawdown=None,
            sharpe_ratio=None,
            hit_rate=None,
            avg_slippage=None,
        )

        analytics = InMemoryAnalyticsQuery()
        get_monthly_report_summary(analytics=analytics)

        mock_run.assert_called_once_with(target_month=None, analytics=analytics)

    @patch("src.reporting.query_service._current_month", return_value="2026-12")
    @patch("src.reporting.monthly.run_monthly_report")
    def test_get_monthly_report_summary_rejects_other_month(self, mock_run, _mock_month):
        from src.reporting.query_service import MonthlyReportMonthError, get_monthly_report_summary

        with self.assertRaises(MonthlyReportMonthError) as ctx:
            get_monthly_report_summary("2026-11", analytics=InMemoryAnalyticsQuery())

        self.assertIsInstance(ctx.exception, ValueError)
        self.assertIn("今の窓の数字しか出せない", str(ctx.exception))
        self.assertIn("2026-11", str(ctx.exception))
        mock_run.assert_not_called()

    @patch("src.reporting.query_service._current_month", return_value="2026-12")
    @patch("src.reporting.monthly.run_monthly_report")
    def test_get_monthly_report_summary_rejects_malformed_month(self, mock_run, _mock_month):
        from src.reporting.query_service import get_monthly_report_summary

        for bad in ("abc", "2026-12-01", "2026-1", "202612", "2026-13", " 2026-12"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as ctx:
                    get_monthly_report_summary(bad, analytics=InMemoryAnalyticsQuery())
                self.assertIn("YYYY-MM", str(ctx.exception))
        mock_run.assert_not_called()

    def test_current_month_uses_datetime_now(self):
        from datetime import datetime as real_datetime

        from src.reporting import query_service

        with patch("src.reporting.query_service.datetime") as mock_dt:
            mock_dt.now.return_value = real_datetime(2026, 12, 14, 4, 0)
            self.assertEqual(query_service._current_month(), "2026-12")

    # ------------------------------------------------------------------
    # get_latest_market_prediction_snapshots — no timestamp
    # ------------------------------------------------------------------

    def test_get_latest_market_prediction_snapshots_returns_none_when_no_timestamp(self):
        ts, snapshots = get_latest_market_prediction_snapshots(
            predictions=InMemoryPredictionRepository()
        )
        self.assertIsNone(ts)
        self.assertEqual(snapshots, [])

    # ------------------------------------------------------------------
    # get_ranked_prediction_results — else branch (all)
    # ------------------------------------------------------------------

    def test_get_ranked_prediction_results_all_mode(self):
        repo = InMemoryPredictionRepository()
        repo.add("20260406_000000", [_pred_row("us", "AAPL", 0.01), _pred_row("jp", "7203", 0.02)])
        result = get_ranked_prediction_results("us", "other", predictions=repo)
        self.assertEqual([r.symbol for r in result], ["AAPL"])

    def test_get_ranked_prediction_results_top10_limits_rows(self):
        repo = InMemoryPredictionRepository()
        repo.add(
            "20260406_000000",
            [_pred_row("us", f"S{i:02d}", 0.001 * i) for i in range(12)],
        )
        result = get_ranked_prediction_results("us", "top10", predictions=repo)
        self.assertEqual(len(result), 10)
        self.assertEqual(result[0].symbol, "S11")

    # ------------------------------------------------------------------
    # get_signal_snapshot — edge cases
    # ------------------------------------------------------------------

    @patch("src.reporting.query_service._explain_shap_fn")
    @patch("src.reporting.query_service._predict_single_fn", return_value=None)
    def test_get_signal_snapshot_returns_none_when_no_prediction(self, _mock_predict, _mock_shap):
        result = get_signal_snapshot("us", "AAPL")
        self.assertIsNone(result)

    @patch("src.reporting.query_service._explain_shap_fn")
    @patch("src.reporting.query_service._predict_single_fn")
    def test_get_signal_snapshot_without_explain(self, mock_predict, _mock_shap):
        mock_predict.return_value = PredictionResult(
            market="us",
            symbol="AAPL",
            current_price=150.0,
            avg_pred_price=152.0,
            diff_ratio=0.013,
            model_count=2,
        )
        result = get_signal_snapshot("us", "AAPL", explain=False)
        self.assertIsNotNone(result)
        self.assertIsNone(result.shap_direction)

    @patch("src.reporting.query_service._explain_shap_fn", return_value=None)
    @patch("src.reporting.query_service._predict_single_fn")
    def test_get_signal_snapshot_without_shap_result(self, mock_predict, _mock_shap):
        mock_predict.return_value = PredictionResult(
            market="us",
            symbol="AAPL",
            current_price=150.0,
            avg_pred_price=152.0,
            diff_ratio=0.013,
            model_count=2,
        )
        result = get_signal_snapshot("us", "AAPL", explain=True)
        self.assertIsNotNone(result)
        self.assertIsNone(result.shap_direction)

    # ------------------------------------------------------------------
    # get_watchlist_prediction_view
    # ------------------------------------------------------------------

    def _write_watchlist_csv(self, tmp_dir, rows):
        path = os.path.join(tmp_dir, "monitor_list.csv")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            for row in rows:
                writer.writerow(row)
        return path

    @patch("src.reporting.query_service._predict_single_fn")
    def test_get_watchlist_prediction_view_normal(self, mock_predict):
        mock_predict.return_value = PredictionResult(
            market="us",
            symbol="AAPL",
            current_price=150.0,
            avg_pred_price=152.0,
            diff_ratio=0.013,
            model_count=2,
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = self._write_watchlist_csv(tmp_dir, [["us", "AAPL"]])
            with patch("src.reporting.query_service.get_monitor_list_path", return_value=csv_path):
                view = get_watchlist_prediction_view()
        self.assertIsNone(view.error_message)
        self.assertEqual(len(view.rows), 1)
        self.assertEqual(view.rows[0].symbol, "AAPL")

    @patch("src.reporting.query_service._predict_single_fn", return_value=None)
    def test_get_watchlist_prediction_view_no_prediction(self, _mock):
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = self._write_watchlist_csv(tmp_dir, [["us", "AAPL"]])
            with patch("src.reporting.query_service.get_monitor_list_path", return_value=csv_path):
                view = get_watchlist_prediction_view()
        self.assertIsNone(view.error_message)
        self.assertEqual(len(view.rows), 1)
        self.assertIsNone(view.rows[0].current_price)

    def test_get_watchlist_prediction_view_skips_short_rows(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = self._write_watchlist_csv(tmp_dir, [["us"], ["us", "AAPL"]])
            with patch("src.reporting.query_service.get_monitor_list_path", return_value=csv_path):
                with patch("src.reporting.query_service._predict_single_fn", return_value=None):
                    view = get_watchlist_prediction_view()
        self.assertEqual(len(view.rows), 1)

    @patch("src.reporting.query_service._predict_single_fn")
    def test_get_watchlist_prediction_view_error_returns_error_message(self, _mock_predict):
        with patch(
            "src.reporting.query_service.get_monitor_list_path",
            return_value="/nonexistent/path.csv",
        ):
            view = get_watchlist_prediction_view()
        self.assertIsNotNone(view.error_message)
        self.assertIn("エラー", view.error_message)


if __name__ == "__main__":
    unittest.main()
