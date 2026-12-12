"""ユニットテスト: 知らせの時刻の欄が discord_text.jst_time_field に寄っていること（#2270, #3124）"""

from unittest.mock import MagicMock, patch

from src.reporting.discord import discord_utils, notifications_db
from src.reporting.discord.discord_text import DISCORD_DATETIME_FORMAT


def test_daily_pipeline_completion_uses_shared_time_field():
    with (
        patch(
            "src.reporting.discord.discord_text.format_jst", return_value="2026/11/30 04:00:00"
        ) as mock_fmt,
        patch.object(discord_utils, "send_status_fields", return_value=True) as mock_send,
    ):
        discord_utils.send_daily_pipeline_completion(
            include_forecast=False, predictions=MagicMock()
        )

    fields = mock_send.call_args.args[1]
    assert fields[0] == {"name": "🕐 時刻", "value": "2026/11/30 04:00:00", "inline": True}
    mock_fmt.assert_called_once_with(fmt=DISCORD_DATETIME_FORMAT)


def test_backup_completion_uses_shared_time_field():
    with (
        patch("src.reporting.discord.discord_text.format_jst", return_value="2026/11/30 04:00:00"),
        patch.object(notifications_db, "send_status_fields", return_value=True) as mock_send,
    ):
        notifications_db.send_backup_completion("b.duckdb", 1.0, 2.0, 0, error="x")

    fields = mock_send.call_args.args[1]
    assert fields[0] == {"name": "🕐 時刻", "value": "2026/11/30 04:00:00", "inline": True}
