"""ユニットテスト: discord_utils._jst_time_field（#2270）"""

from unittest.mock import patch

from src.reporting.discord import discord_utils
from src.reporting.discord.discord_text import DISCORD_DATETIME_FORMAT


def test_jst_time_field_returns_time_field_with_patched_format_jst():
    with patch(
        "src.reporting.discord.discord_utils.format_jst", return_value="2026/11/30 04:00:00"
    ) as mock_fmt:
        field = discord_utils._jst_time_field()

    assert field == {"name": "🕐 時刻", "value": "2026/11/30 04:00:00", "inline": True}
    mock_fmt.assert_called_once_with(fmt=DISCORD_DATETIME_FORMAT)
