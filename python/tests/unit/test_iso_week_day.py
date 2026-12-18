"""ユニットテスト: ISO 週の名前（YYYY-Www）を日付に読み戻す iso_week_day（#3578）。"""

from datetime import date, timedelta

import pytest

from src.trading.paper_weekly_backfill import _week_end_of
from src.utils.japan_time import iso_week_day, iso_week_name


@pytest.mark.parametrize(
    ("name", "weekday", "expected"),
    [
        ("2026-W45", 1, date(2026, 11, 2)),
        ("2026-W45", 5, date(2026, 11, 6)),
        # 年をまたぐ週は、ISO の年の名前から次の年の日付に戻る
        ("2026-W53", 5, date(2027, 1, 1)),
        ("2027-W01", 1, date(2027, 1, 4)),
    ],
)
def test_iso_week_day(name: str, weekday: int, expected: date) -> None:
    assert iso_week_day(name, weekday) == expected


@pytest.mark.parametrize("name", ["notes", "2025-W53"])
def test_iso_week_day_unreadable_name_raises(name: str) -> None:
    with pytest.raises(ValueError):
        iso_week_day(name, 1)


@pytest.mark.parametrize(
    "day", [date(2026, 12, 28) + timedelta(days=offset) for offset in range(10)]
)
def test_iso_week_day_round_trips_iso_week_name(day: date) -> None:
    assert iso_week_day(iso_week_name(day), day.isoweekday()) == day


def test_week_end_of_returns_friday() -> None:
    assert _week_end_of("2026-W45") == date(2026, 11, 6)


def test_week_end_of_unreadable_name_raises() -> None:
    with pytest.raises(ValueError):
        _week_end_of("notes")
