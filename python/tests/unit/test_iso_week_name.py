"""ユニットテスト: ISO 週の名前（YYYY-Www）を1か所で作る iso_week_name（#3548）。"""

from datetime import date

import pytest

from src.trading.paper_weekly_backfill import week_name
from src.utils.japan_time import iso_week_name


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (date(2026, 11, 13), "2026-W46"),
        # 年をまたぐ週は、ISO の年（週の木曜の年）の名前になる
        (date(2026, 12, 31), "2026-W53"),
        (date(2027, 1, 1), "2026-W53"),
        (date(2027, 1, 4), "2027-W01"),
        # 1桁の週は0で埋める
        (date(2026, 1, 5), "2026-W02"),
        (date(2026, 3, 6), "2026-W10"),
    ],
)
def test_iso_week_name(day: date, expected: str) -> None:
    assert iso_week_name(day) == expected


@pytest.mark.parametrize(
    "day",
    [date(2026, 11, 13), date(2026, 12, 31), date(2027, 1, 1), date(2027, 1, 4), date(2026, 1, 5)],
)
def test_paper_week_name_matches_iso_week_name(day: date) -> None:
    assert week_name(day) == iso_week_name(day)
