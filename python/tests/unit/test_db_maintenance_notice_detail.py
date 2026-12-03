"""ユニットテスト: 週次 DB メンテナンスの知らせの retention 削除行数と VACUUM の欄（#2490）"""

import unittest
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

from src.reporting.discord.discord_utils import send_db_maintenance_completion


def _embed_from_post(mock_post) -> dict:
    payload = mock_post.call_args.kwargs["json_payload"]
    return payload["embeds"][0]


def _fields_map(embed: dict) -> dict:
    return {f["name"]: f["value"] for f in embed["fields"]}


@patch(
    "src.reporting.discord.webhook_sender._rate_limiter.check_and_record",
    return_value=(True, None),
)
@patch("src.reporting.discord.webhook_sender._post_webhook")
class TestNoticeFields(unittest.TestCase):
    def _send(self, mock_post, **kwargs) -> dict:
        mock_post.return_value = MagicMock(raise_for_status=MagicMock(return_value=None))
        self.assertTrue(
            send_db_maintenance_completion(
                elapsed_seconds=1.0, size_before_mb=10.0, size_after_mb=9.0, **kwargs
            )
        )
        return _fields_map(_embed_from_post(mock_post))

    def test_shows_deleted_rows_per_table_and_vacuum(self, mock_post, _rl):
        fields = self._send(
            mock_post,
            deleted_rows={"shap_values": 1200, "model_metrics": 0, "data_quality_log": 34},
            vacuumed=True,
        )
        self.assertEqual(
            fields["🧹 retention 削除"],
            "合計 1,234 行\nshap_values: 1,200 行\nmodel_metrics: 0 行\ndata_quality_log: 34 行",
        )
        self.assertEqual(fields["🧽 VACUUM"], "実行した")

    def test_shows_zero_rows_and_vacuum_skipped(self, mock_post, _rl):
        fields = self._send(mock_post, deleted_rows={}, vacuumed=False)
        self.assertEqual(fields["🧹 retention 削除"], "合計 0 行")
        self.assertEqual(fields["🧽 VACUUM"], "実行せず")

    def test_without_new_args_keeps_current_fields(self, mock_post, _rl):
        fields = self._send(mock_post)
        self.assertEqual(set(fields), {"🕐 時刻", "⏱ 処理時間", "💾 DBサイズ"})

    def test_error_ignores_new_args(self, mock_post, _rl):
        fields = self._send(mock_post, error="失敗", deleted_rows={"x": 1}, vacuumed=True)
        self.assertEqual(set(fields), {"🕐 時刻", "❌ エラー"})


class TestWeeklyPassesDetail(unittest.TestCase):
    def setUp(self):
        for target in (
            "src.orchestration.jobs.weekly.run_symbol_master_refresh",
            "src.orchestration.jobs.weekly.run_index_strategies_backtest_stage",
        ):
            p = patch(target)
            p.start()
            self.addCleanup(p.stop)

    def _run(self, first_week: bool):
        mock_con = MagicMock()
        mock_con.execute.return_value.fetchone.return_value = (10 * 1024 * 1024,)

        @contextmanager
        def fake_conn():
            yield mock_con

        deleted = {"shap_values": 5, "feature_selection_log": 2}
        with (
            patch("src.utils.db._db_connection", side_effect=fake_conn),
            patch("src.utils.db.retention.purge_old_training_logs", return_value=deleted),
            patch("src.utils.db.compact.vacuum_database") as mock_vacuum,
            patch("config.settings.DB_COMPACT_ENABLED", True),
            patch("src.orchestration.jobs.weekly._is_first_week_of_month", return_value=first_week),
            patch("src.reporting.discord.discord_utils.send_db_maintenance_completion") as send,
        ):
            from src.orchestration.jobs.weekly import run_weekly_db_maintenance

            run_weekly_db_maintenance()
        send.assert_called_once()
        return send.call_args.kwargs, mock_vacuum, deleted

    def test_passes_deleted_rows_and_vacuumed_true(self):
        kwargs, mock_vacuum, deleted = self._run(first_week=True)
        mock_vacuum.assert_called_once()
        self.assertEqual(kwargs["deleted_rows"], deleted)
        self.assertIs(kwargs["vacuumed"], True)
        self.assertIsNone(kwargs["error"])

    def test_passes_vacuumed_false_when_not_first_week(self):
        kwargs, mock_vacuum, deleted = self._run(first_week=False)
        mock_vacuum.assert_not_called()
        self.assertEqual(kwargs["deleted_rows"], deleted)
        self.assertIs(kwargs["vacuumed"], False)
