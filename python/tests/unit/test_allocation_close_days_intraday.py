"""配分戦略の close_days から、米国の引けの前に取った日の足を外す（#3800）。"""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd

from src.reporting.monthly_allocation import allocation_lines
from src.trading.allocation_strategy.equity import (
    CLOSE_DAYS_ATTR,
    build_allocation_equity_series,
    get_allocation_equity_curve,
)
from src.trading.allocation_strategy.types import AllocationSnapshot

_NY = ZoneInfo("America/New_York")
_INDEX = pd.bdate_range("2026-12-21", "2026-12-31")
# 2027-01-01 03:00 JST の月報の回。米国東部では 2026-12-31 13:00 で場中
_BEFORE_CLOSE = datetime(2026, 12, 31, 13, 0, tzinfo=_NY)
_AFTER_CLOSE = datetime(2026, 12, 31, 16, 0, tzinfo=_NY)


def _snapshot(executed_at: datetime = datetime(2026, 12, 21)) -> AllocationSnapshot:
    return AllocationSnapshot(
        id=1,
        executed_at=executed_at,
        action="initial",
        tqqq_price=0.0,
        shy_price=0.0,
        tqqq_qty_before=0.0,
        shy_qty_before=0.0,
        cash_before=0.0,
        tqqq_qty_after=100.0,
        shy_qty_after=50.0,
        cash_after=10.0,
    )


def _prices(value: float) -> pd.Series:
    return pd.Series(value, index=_INDEX)


def _close_days(fetched_at):
    equity = build_allocation_equity_series(
        [_snapshot()], _prices(80.0), _prices(85.0), _INDEX, fetched_at=fetched_at
    )
    return equity.attrs[CLOSE_DAYS_ATTR]


def test_before_close_drops_today_from_close_days():
    days = _close_days(_BEFORE_CLOSE)

    assert pd.Timestamp("2026-12-31") not in days
    assert list(days) == list(_INDEX[:-1])


def test_before_close_in_utc_is_read_in_us_eastern():
    """UTC で渡しても米国東部の日と時刻で比べる（2026-12-31 18:00 UTC は東部 13:00）"""
    days = _close_days(datetime(2026, 12, 31, 18, 0, tzinfo=timezone.utc))

    assert list(days) == list(_INDEX[:-1])


def test_after_close_keeps_close_days_unchanged():
    assert list(_close_days(_AFTER_CLOSE)) == list(_close_days(None))
    assert list(_close_days(_AFTER_CLOSE)) == list(_INDEX)


def test_summer_time_close_uses_eastern_daylight_time():
    """夏時間の 2026-07-01 は 20:00 UTC が東部 16:00 で引けの後、19:59 UTC は引けの前"""
    index = pd.bdate_range("2026-06-29", "2026-07-01")
    snap = [_snapshot(datetime(2026, 6, 29))]

    def days(fetched_at):
        equity = build_allocation_equity_series(
            snap,
            pd.Series(80.0, index=index),
            pd.Series(85.0, index=index),
            index,
            fetched_at=fetched_at,
        )
        return list(equity.attrs[CLOSE_DAYS_ATTR])

    assert days(datetime(2026, 7, 1, 20, 0, tzinfo=timezone.utc)) == list(index)
    assert days(datetime(2026, 7, 1, 19, 59, tzinfo=timezone.utc)) == list(index[:-1])


def _port() -> MagicMock:
    port = MagicMock()
    port.get_stock_data.return_value = pd.DataFrame({"Close": [80.0] * len(_INDEX)}, index=_INDEX)
    port.get_splits.return_value = pd.Series(dtype=float)
    return port


def _curve(fetched_at: datetime) -> pd.Series:
    with patch(
        "src.trading.allocation_strategy.equity.list_snapshots", return_value=[_snapshot()]
    ), patch("src.trading.allocation_strategy.equity.datetime") as mock_datetime, patch(
        "src.trading.allocation_strategy.equity._utcnow",
        return_value=fetched_at.astimezone(timezone.utc),
    ):
        mock_datetime.now.return_value = datetime(2027, 1, 1, 3, 0)
        return get_allocation_equity_curve(_port(), days=30)


def test_monthly_report_marks_december_missing_when_fetched_before_close():
    equity = _curve(_BEFORE_CLOSE)

    assert pd.Timestamp("2026-12-31") not in equity.attrs[CLOSE_DAYS_ATTR]
    lines = allocation_lines("2026-12", lambda: equity)
    assert any("| N/A |" in line for line in lines)
    assert any("2026-12-31" in line and "欠け（N/A）" in line for line in lines)


def test_monthly_report_keeps_december_when_fetched_after_close():
    equity = _curve(_AFTER_CLOSE)

    assert pd.Timestamp("2026-12-31") in equity.attrs[CLOSE_DAYS_ATTR]
    lines = allocation_lines("2026-12", lambda: equity)
    assert not any("N/A" in line for line in lines)
