"""regime_leverage_trend の部品を直に呼ぶテスト（#3761）。

_change_from_entry・_stop_cushion・_to_utc_date・_split_ratio の、表の値を空にする境
（欠け・0・負・分割の比）を固める。
"""

from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from src.reporting.regime_leverage_trend import (
    _change_from_entry,
    _split_ratio,
    _stop_cushion,
    _to_utc_date,
)

JST_FIXED = timezone(timedelta(hours=9))


class TestChangeFromEntry:
    def test_entry_none_returns_none(self) -> None:
        assert _change_from_entry(1_100_000.0, None) is None

    def test_entry_zero_returns_none(self) -> None:
        assert _change_from_entry(1_100_000.0, 0.0) is None

    def test_positive_entry_returns_ratio_minus_one(self) -> None:
        assert _change_from_entry(1_100_000.0, 1_000_000.0) == pytest.approx(0.1)


class TestStopCushion:
    def test_spy_none_returns_none(self) -> None:
        assert _stop_cushion(None, 150.0, 60_000.0) is None

    def test_usdjpy_none_returns_none(self) -> None:
        assert _stop_cushion(500.0, None, 60_000.0) is None

    def test_stop_none_returns_none(self) -> None:
        assert _stop_cushion(500.0, 150.0, None) is None

    def test_stop_zero_returns_none(self) -> None:
        assert _stop_cushion(500.0, 150.0, 0.0) is None

    def test_stop_negative_returns_none(self) -> None:
        assert _stop_cushion(500.0, 150.0, -1.0) is None

    def test_positive_values_return_cushion(self) -> None:
        # 500 * 150 / 60000 - 1 = 0.25
        assert _stop_cushion(500.0, 150.0, 60_000.0) == pytest.approx(0.25)


class TestToUtcDate:
    def test_naive_takes_date_as_is(self) -> None:
        assert _to_utc_date(datetime(2026, 3, 10, 23, 30)) == date(2026, 3, 10)

    def test_aware_jst_morning_is_previous_utc_day(self) -> None:
        # 日本時間 3/11 08:00 は UTC 3/10 23:00
        executed_at = datetime(2026, 3, 11, 8, 0, tzinfo=JST_FIXED)
        assert executed_at.date() == date(2026, 3, 11)
        assert _to_utc_date(executed_at) == date(2026, 3, 10)


class TestSplitRatio:
    ENTRY = date(2026, 1, 5)
    EXECUTED = datetime(2026, 3, 10, 21, 0, tzinfo=timezone.utc)
    ROW_DAY = date(2026, 3, 10)

    def _row(self) -> SimpleNamespace:
        return SimpleNamespace(entry_date=self.ENTRY, executed_at=self.EXECUTED)

    def test_split_factor_none_returns_one(self) -> None:
        assert _split_ratio(self._row(), None) == 1.0  # type: ignore[arg-type]

    def test_row_without_entry_date_returns_one(self) -> None:
        row = SimpleNamespace(executed_at=self.EXECUTED)
        calls: list = []

        def reader(since: object) -> float:
            calls.append(since)
            return 2.0

        assert _split_ratio(row, reader) == 1.0  # type: ignore[arg-type]
        assert calls == []

    def test_row_with_entry_date_none_returns_one(self) -> None:
        row = SimpleNamespace(entry_date=None, executed_at=self.EXECUTED)
        assert _split_ratio(row, lambda since: 2.0) == 1.0  # type: ignore[arg-type]

    def test_after_entry_none_returns_none(self) -> None:
        def reader(since: object) -> object:
            return None if since == self.ENTRY else 1.0

        assert _split_ratio(self._row(), reader) is None  # type: ignore[arg-type]

    def test_after_row_none_returns_none(self) -> None:
        def reader(since: object) -> object:
            return 2.0 if since == self.ENTRY else None

        assert _split_ratio(self._row(), reader) is None  # type: ignore[arg-type]

    def test_after_row_zero_returns_none(self) -> None:
        def reader(since: object) -> float:
            return 2.0 if since == self.ENTRY else 0.0

        assert _split_ratio(self._row(), reader) is None  # type: ignore[arg-type]

    def test_after_row_negative_returns_none(self) -> None:
        def reader(since: object) -> float:
            return 2.0 if since == self.ENTRY else -1.0

        assert _split_ratio(self._row(), reader) is None  # type: ignore[arg-type]

    def test_normal_ratio_is_quotient(self) -> None:
        seen: list = []

        def reader(since: object) -> float:
            seen.append(since)
            return 2.0 if since == self.ENTRY else 1.0

        assert _split_ratio(self._row(), reader) == pytest.approx(2.0)  # type: ignore[arg-type]
        assert seen == [self.ENTRY, self.ROW_DAY]

    def test_row_day_uses_utc_date_of_aware_time(self) -> None:
        # 日本時間 3/11 08:00 の行の足の日は UTC の 3/10
        row = SimpleNamespace(
            entry_date=self.ENTRY,
            executed_at=datetime(2026, 3, 11, 8, 0, tzinfo=JST_FIXED),
        )
        seen: list = []

        def reader(since: object) -> float:
            seen.append(since)
            return 4.0 if since == self.ENTRY else 2.0

        assert _split_ratio(row, reader) == pytest.approx(2.0)  # type: ignore[arg-type]
        assert seen == [self.ENTRY, date(2026, 3, 10)]
