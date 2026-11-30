"""reporting/kpi.py の drop_stale_symbols・predicted_jst_date・window_start_jst を直に確かめる（#2322）。

日次のドリフト検査・週報・月報がそろって使う物差しなので、境の時刻と読めない値の扱いを固定する。
今の時計には頼らず、固定した cutoff か差し替えた時刻だけを使う。
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd

from src.reporting import kpi
from src.reporting.kpi import drop_stale_symbols, predicted_jst_date, window_start_jst

_CUTOFF = datetime(2026, 10, 22, 12, 0, 0)


class TestDropStaleSymbols:
    def test_none_is_returned_as_is(self) -> None:
        assert drop_stale_symbols(None, _CUTOFF) is None  # type: ignore[arg-type]

    def test_empty_frame_is_returned_as_is(self) -> None:
        df = pd.DataFrame(columns=["symbol", "last_predicted_at"])
        assert drop_stale_symbols(df, _CUTOFF) is df

    def test_frame_without_column_is_returned_as_is(self) -> None:
        df = pd.DataFrame({"symbol": ["AAA", "BBB"], "mae": [0.1, 0.2]})
        out = drop_stale_symbols(df, _CUTOFF)
        assert out is df

    def test_row_exactly_at_cutoff_is_kept_and_one_second_before_is_dropped(self) -> None:
        df = pd.DataFrame(
            {
                "symbol": ["EQ", "OLD"],
                "last_predicted_at": ["20261022_120000", "20261022_115959"],
            }
        )
        out = drop_stale_symbols(df, _CUTOFF)
        assert out["symbol"].tolist() == ["EQ"]

    def test_unreadable_time_rows_are_kept(self) -> None:
        df = pd.DataFrame(
            {
                "symbol": ["BAD", "NONE", "OLD"],
                "last_predicted_at": ["not-a-time", None, "20261001_000000"],
            }
        )
        out = drop_stale_symbols(df, _CUTOFF)
        assert out["symbol"].tolist() == ["BAD", "NONE"]

    def test_other_separator_format_is_read(self) -> None:
        df = pd.DataFrame(
            {
                "symbol": ["NEW", "OLD"],
                "last_predicted_at": ["20261022-224556", "20261021-224556"],
            }
        )
        out = drop_stale_symbols(df, _CUTOFF)
        assert out["symbol"].tolist() == ["NEW"]


class TestPredictedJstDate:
    def test_utc_1459_stays_on_same_day(self) -> None:
        out = predicted_jst_date(pd.Series(["20261022_145959"]))
        assert out.iloc[0] == pd.Timestamp("2026-10-22")

    def test_utc_1500_moves_to_next_jst_midnight(self) -> None:
        out = predicted_jst_date(pd.Series(["20261022_150000"]))
        assert out.iloc[0] == pd.Timestamp("2026-10-23")

    def test_unreadable_values_are_nat(self) -> None:
        out = predicted_jst_date(pd.Series(["garbage", None, ""]))
        assert out.isna().all()


def _fixed_clock(fixed_utc: datetime) -> type:
    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[no-untyped-def,override]
            if tz is None:
                return fixed_utc.replace(tzinfo=None)
            return fixed_utc.astimezone(tz)

    return _FixedDatetime


class TestWindowStartJst:
    def _run(self, fixed_utc: datetime, days: int) -> pd.Timestamp:
        with patch.object(kpi, "datetime", _fixed_clock(fixed_utc)):
            return window_start_jst(days)

    def test_before_utc_1500_uses_same_jst_day(self) -> None:
        got = self._run(datetime(2026, 10, 22, 14, 59, 59, tzinfo=timezone.utc), 30)
        assert got == pd.Timestamp("2026-10-22") - pd.Timedelta(days=30)

    def test_at_utc_1500_uses_next_jst_day(self) -> None:
        got = self._run(datetime(2026, 10, 22, 15, 0, 0, tzinfo=timezone.utc), 30)
        assert got == pd.Timestamp("2026-10-23") - pd.Timedelta(days=30)

    def test_crossing_utc_1500_shifts_by_one_day(self) -> None:
        before = self._run(datetime(2026, 10, 22, 14, 59, 59, tzinfo=timezone.utc), 7)
        after = self._run(datetime(2026, 10, 22, 15, 0, 0, tzinfo=timezone.utc), 7)
        assert after - before == pd.Timedelta(days=1)
        assert before == pd.Timestamp("2026-10-15")
