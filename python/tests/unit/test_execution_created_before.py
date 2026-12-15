"""sl_tp._created_before_today と selection._created_before の日の境のテスト（#3351）。

created_at の列は tz 無しの UTC で、JST の日付に直して今日（または判定の日）と比べる。
UTC の 15:00 が JST の 0:00 にあたるので、その両側を直に確かめる。
"""

from datetime import date, datetime

import pandas as pd
import pytest

from src.trading.execution import sl_tp
from src.trading.execution.selection import _created_before
from src.trading.execution.sl_tp import _created_before_today
from src.utils.japan_time import JAPAN_TIMEZONE

_TODAY_JST = datetime(2026, 12, 15, 8, 50, tzinfo=JAPAN_TIMEZONE)


@pytest.fixture(autouse=True)
def _fix_today(monkeypatch: pytest.MonkeyPatch) -> None:
    """JST の今日を 2026-12-15 に決める。"""
    monkeypatch.setattr(sl_tp, "now_jst", lambda: _TODAY_JST)


def test_created_before_today_none_is_false() -> None:
    assert _created_before_today(None) is False


@pytest.mark.parametrize(
    ("created_at", "expected"),
    [
        # tz 無しの UTC 12-14 14:59:59 は JST 12-14 23:59:59 で、今日より前
        ("2026-12-14 14:59:59", True),
        # tz 無しの UTC 12-14 15:00:00 は JST 12-15 00:00:00 で、今日の注文
        ("2026-12-14 15:00:00", False),
        (pd.Timestamp("2026-12-14 14:59:59"), True),
        (pd.Timestamp("2026-12-14 15:00:00"), False),
        (datetime(2026, 12, 14, 14, 59, 59), True),
        (datetime(2026, 12, 14, 15, 0, 0), False),
    ],
)
def test_created_before_today_naive_utc_boundary(created_at: object, expected: bool) -> None:
    assert _created_before_today(created_at) is expected


@pytest.mark.parametrize(
    ("created_at", "expected"),
    [
        ("2026-12-14T23:59:59+09:00", True),
        ("2026-12-15T00:00:00+09:00", False),
        # tz つきの UTC も JST に直して比べる
        ("2026-12-14T14:59:59+00:00", True),
        ("2026-12-14T15:00:00+00:00", False),
    ],
)
def test_created_before_today_tz_aware(created_at: str, expected: bool) -> None:
    assert _created_before_today(created_at) is expected


@pytest.mark.parametrize(
    "created_at",
    [
        None,
        "2026-12-14 14:59:59",
        "2026-12-14 15:00:00",
        "2026-12-14T23:59:59+09:00",
        "2026-12-15T00:00:00+09:00",
    ],
)
def test_created_before_without_judge_day_matches_today(created_at: object) -> None:
    assert _created_before(created_at, None) is _created_before_today(created_at)


def test_created_before_judge_day_none_created_at_is_false() -> None:
    assert _created_before(None, date(2026, 12, 16)) is False


@pytest.mark.parametrize(
    ("created_at", "expected"),
    [
        # tz 無しの UTC 12-15 14:59:59 は JST 12-15 23:59:59 で、判定の日 12-16 より前
        ("2026-12-15 14:59:59", True),
        # tz 無しの UTC 12-15 15:00:00 は JST 12-16 00:00:00 で、判定の日と同じ日
        ("2026-12-15 15:00:00", False),
        ("2026-12-15T23:59:59+09:00", True),
        ("2026-12-16T00:00:00+09:00", False),
    ],
)
def test_created_before_with_judge_day_boundary(created_at: str, expected: bool) -> None:
    assert _created_before(created_at, date(2026, 12, 16)) is expected


def test_created_before_judge_day_ignores_today() -> None:
    """判定の日が渡れば、今日（JST 12-15）ではなくその日で比べる（16:30 の道）。"""
    # JST 12-15 の朝の注文: 今日より前ではないが、判定の日 12-16 より前
    assert _created_before_today("2026-12-15 00:00:00") is False
    assert _created_before("2026-12-15 00:00:00", date(2026, 12, 16)) is True
