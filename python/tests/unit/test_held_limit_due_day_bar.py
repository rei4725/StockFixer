"""据え置いた指値は、有効な日と同じ日の足だけで判定する（#3073）"""

from datetime import date, datetime

import pandas as pd
import pytest

from src.trading.brokers.paper import settle_outcome as so
from src.trading.brokers.paper.bar_timing import choose_settle_bar
from src.trading.brokers.paper.held_limit import (
    HeldLimitBarNotClosedError,
    closed_bar_reaches_limit,
)

_PREDICTED = "20261208_163000"
# 2026-12-09 9:00 JST に出た指値。有効な日は 12-09
_CREATED = datetime(2026, 12, 9, 0, 0)


def _hist(days: list[str]) -> pd.DataFrame:
    idx = pd.DatetimeIndex([pd.Timestamp(d) for d in days]).tz_localize("Asia/Tokyo")
    n = len(days)
    return pd.DataFrame(
        {"Open": [100.0] * n, "High": [120.0] * n, "Low": [80.0] * n, "Close": [100.0] * n},
        index=idx,
    )


def _now(day: date) -> datetime:
    return pd.Timestamp(datetime(day.year, day.month, day.day, 9, 5)).tz_localize("Asia/Tokyo")


def test_holds_when_due_day_row_missing_and_only_today_row():
    today = date(2026, 12, 10)
    held_pos, _, hold = choose_settle_bar(
        _hist(["2026-12-10"]), "7203", "jp", _PREDICTED, _CREATED, True, today, _now(today)
    )
    assert held_pos is None
    assert hold is not None and hold[0] == so.HELD_NO_BAR


def test_next_day_does_not_judge_with_other_day_bar():
    today = date(2026, 12, 11)
    hist = _hist(["2026-12-10", "2026-12-11"])
    held_pos, _, hold = choose_settle_bar(
        hist, "7203", "jp", _PREDICTED, _CREATED, True, today, _now(today)
    )
    assert held_pos is None
    assert hold is not None and hold[0] == so.HELD_NO_BAR
    with pytest.raises(HeldLimitBarNotClosedError):
        closed_bar_reaches_limit(
            hist, "jp", 1, 110.0, _PREDICTED, _CREATED, today, _now(today), require_closed_bar=True
        )


def test_nan_due_day_row_is_still_the_chosen_bar():
    # 有効な日の行が NaN のまま窓に残るときは、その行を選び（9:05 は HELD_NAN で据え置く）、
    # 次の日の足で判定しない
    today = date(2026, 12, 11)
    hist = _hist(["2026-12-09", "2026-12-10", "2026-12-11"])
    hist.iloc[0] = float("nan")
    held_pos, bar_date, hold = choose_settle_bar(
        hist, "7203", "jp", _PREDICTED, _CREATED, True, today, _now(today)
    )
    assert held_pos == 0 and bar_date == date(2026, 12, 9) and hold is None


def test_expires_when_due_day_row_unreadable_for_three_business_days():
    # 有効な日 12-09（水）から 12-14（月）は3営業日後
    today = date(2026, 12, 14)
    _, _, hold = choose_settle_bar(
        _hist(["2026-12-10", "2026-12-11", "2026-12-14"]),
        "7203",
        "jp",
        _PREDICTED,
        _CREATED,
        True,
        today,
        _now(today),
    )
    assert hold is not None and hold[0] == so.EXPIRED


def test_still_holds_two_business_days_after_due_day():
    today = date(2026, 12, 11)
    _, _, hold = choose_settle_bar(
        _hist(["2026-12-10", "2026-12-11"]),
        "7203",
        "jp",
        _PREDICTED,
        _CREATED,
        True,
        today,
        _now(today),
    )
    assert hold is not None and hold[0] == so.HELD_NO_BAR


def test_uses_due_day_bar_when_present():
    today = date(2026, 12, 10)
    hist = _hist(["2026-12-09", "2026-12-10"])
    held_pos, bar_date, hold = choose_settle_bar(
        hist, "7203", "jp", _PREDICTED, _CREATED, True, today, _now(today)
    )
    assert held_pos == 0 and bar_date == date(2026, 12, 9) and hold is None


def test_due_day_after_holiday_uses_next_business_day_bar():
    # 金曜 12-11 の引けの後に出た注文は、有効な日が月曜 12-14
    created = datetime(2026, 12, 11, 7, 0)  # 16:00 JST
    today = date(2026, 12, 15)
    hist = _hist(["2026-12-14", "2026-12-15"])
    held_pos, bar_date, hold = choose_settle_bar(
        hist, "7203", "jp", "20261211_163000", created, True, today, _now(today)
    )
    assert held_pos == 0 and bar_date == date(2026, 12, 14) and hold is None
