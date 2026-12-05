"""ユニットテスト: 週次 DB メンテナンスの DB サイズ警告の枝（#2631）

weekly.py の run_weekly_db_maintenance は、完了の知らせの後に
``error_msg is None and size_after_gb > DB_SIZE_ALERT_GB`` のときだけ
send_webhook_text で警告を送る。この条件の各項を固める。
"""

import unittest
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

_GIB = 1024 * 1024 * 1024


class TestWeeklyDbSizeAlert(unittest.TestCase):
    def setUp(self):
        for target in (
            "src.orchestration.jobs.weekly.run_symbol_master_refresh",
            "src.orchestration.jobs.weekly.run_index_strategies_backtest_stage",
            "src.orchestration.jobs.db_maintenance_record.write_db_maintenance_record",
            "src.utils.db.compact.vacuum_database",
        ):
            p = patch(target)
            p.start()
            self.addCleanup(p.stop)

    def _run(self, size_bytes: int, purge_error: Exception | None = None, alert_gb=None):
        mock_con = MagicMock()
        mock_con.execute.return_value.fetchone.return_value = (size_bytes,)

        @contextmanager
        def fake_conn():
            yield mock_con

        purge_kwargs = (
            {"side_effect": purge_error} if purge_error else {"return_value": {"shap_values": 1}}
        )
        patches = [
            patch("src.utils.db._db_connection", side_effect=fake_conn),
            patch("src.utils.db.retention.purge_old_training_logs", **purge_kwargs),
            patch("src.orchestration.jobs.weekly._is_first_week_of_month", return_value=False),
            patch("src.reporting.discord.discord_utils.send_db_maintenance_completion"),
            patch("src.reporting.discord.discord_utils.send_webhook_text"),
        ]
        if alert_gb is not None:
            patches.append(patch("config.settings.DB_SIZE_ALERT_GB", alert_gb))
        started = [p.start() for p in patches]
        try:
            from src.orchestration.jobs.weekly import run_weekly_db_maintenance

            run_weekly_db_maintenance()
        finally:
            for p in reversed(patches):
                p.stop()
        completion, webhook = started[3], started[4]
        completion.assert_called_once()
        return completion, webhook

    def test_sends_warning_when_over_threshold_without_error(self):
        completion, webhook = self._run(3 * _GIB, alert_gb=2.0)
        self.assertIsNone(completion.call_args.kwargs["error"])
        webhook.assert_called_once()
        text = webhook.call_args.args[0]
        self.assertIn("DB サイズ警告", text)
        self.assertIn("3.0 GB", text)
        self.assertIn("閾値 2.0 GB", text)

    def test_no_warning_below_default_threshold(self):
        _, webhook = self._run(10 * 1024 * 1024)
        webhook.assert_not_called()

    def test_no_warning_when_exactly_at_threshold(self):
        _, webhook = self._run(2 * _GIB, alert_gb=2.0)
        webhook.assert_not_called()

    def test_no_warning_when_retention_failed_even_if_over_threshold(self):
        completion, webhook = self._run(3 * _GIB, purge_error=RuntimeError("boom"), alert_gb=2.0)
        self.assertEqual(completion.call_args.kwargs["error"], "boom")
        webhook.assert_not_called()


if __name__ == "__main__":
    unittest.main()
