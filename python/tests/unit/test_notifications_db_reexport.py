"""ユニットテスト: DB の手入れの知らせを discord_utils から読み直す（#2606）"""

from src.reporting.discord import discord_utils, notifications_db


def test_discord_utils_reexports_db_notices_as_same_objects():
    assert discord_utils.send_db_maintenance_completion is (
        notifications_db.send_db_maintenance_completion
    )
    assert discord_utils.send_backup_completion is notifications_db.send_backup_completion
