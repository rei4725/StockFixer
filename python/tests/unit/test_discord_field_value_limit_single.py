"""Discord の embed の欄の値の上限を discord_text の1か所で持つことのテスト（#3126）。"""

from src.reporting.discord import (
    discord_text,
    notifications_backtest_watch,
    notifications_report,
    trade_details,
)


def test_field_value_limits_match_shared_limit() -> None:
    shared = discord_text.DISCORD_EMBED_FIELD_VALUE_LIMIT
    assert notifications_report._DISCORD_FIELD_VALUE_MAX == shared
    assert trade_details.FIELD_VALUE_LIMIT == shared
    assert notifications_backtest_watch._FIELD_LIMIT == shared
