"""引け前の知らせと regime leverage の表が日本時間を utils/japan_time から読むことを確かめる（#3549）。"""

import inspect
from datetime import date, datetime, timezone
from unittest.mock import patch

from src.reporting import regime_leverage_trend
from src.trading import pre_close_alert_service
from src.utils.japan_time import JAPAN_TIMEZONE

_SELF_MADE_JST = 'ZoneInfo("Asia/Tokyo")'


def test_regime_leverage_trend_jst_is_japan_timezone() -> None:
    assert regime_leverage_trend.JST is JAPAN_TIMEZONE


def test_regime_leverage_trend_source_does_not_build_jst() -> None:
    assert _SELF_MADE_JST not in inspect.getsource(regime_leverage_trend)


def test_pre_close_alert_service_source_does_not_build_jst() -> None:
    assert _SELF_MADE_JST not in inspect.getsource(pre_close_alert_service)


def test_today_jst_reads_now_jst_across_date_change() -> None:
    # UTC 2026-12-17 15:30 は JST 2026-12-18 00:30
    fixed = datetime(2026, 12, 17, 15, 30, tzinfo=timezone.utc).astimezone(JAPAN_TIMEZONE)
    with patch.object(pre_close_alert_service, "now_jst", return_value=fixed):
        assert pre_close_alert_service._today_jst() == date(2026, 12, 18)
