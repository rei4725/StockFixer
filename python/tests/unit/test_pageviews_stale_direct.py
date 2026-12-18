"""pageviews_stale と _fill_after_table_end を直に呼ぶテスト（#3602）

線は config.settings.STALE_BARS_MAX_WEEKDAYS を読んで組み、数を書き写さない。
"""

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

from config.settings import STALE_BARS_MAX_WEEKDAYS
from src.market_data.wikipedia_features import _fill_after_table_end, pageviews_stale

# 水曜の足
_BAR_DAY = pd.Timestamp("2026-10-21")


def _table(last_day: pd.Timestamp, tz: str | None = None) -> pd.DataFrame:
    dates = pd.date_range(last_day - pd.Timedelta(days=30), last_day, name="date", tz=tz)
    return pd.DataFrame({"pageviews": np.full(len(dates), 1000.0)}, index=dates)


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]


def _last_day_behind(weekdays: int) -> pd.Timestamp:
    """足の日から平日で weekdays 日遅れた表の最後の日（平日）を返す。"""
    return _BAR_DAY - BDay(weekdays)


class TestPageviewsStale:
    def test_none_is_not_stale(self, caplog):
        with caplog.at_level("WARNING"):
            assert pageviews_stale(None, _BAR_DAY, "us", "AAPL") is False
        assert _warnings(caplog) == []

    def test_empty_frame_is_not_stale(self, caplog):
        empty = pd.DataFrame({"pageviews": []}, index=pd.DatetimeIndex([], name="date"))
        with caplog.at_level("WARNING"):
            assert pageviews_stale(empty, _BAR_DAY, "us", "AAPL") is False
        assert _warnings(caplog) == []

    def test_exactly_on_line_is_not_stale_and_no_warning(self, caplog):
        table = _table(_last_day_behind(STALE_BARS_MAX_WEEKDAYS))
        with caplog.at_level("WARNING"):
            assert pageviews_stale(table, _BAR_DAY, "us", "AAPL") is False
        assert _warnings(caplog) == []

    def test_one_day_over_line_is_stale_and_warns(self, caplog):
        last_day = _last_day_behind(STALE_BARS_MAX_WEEKDAYS + 1)
        table = _table(last_day)
        with caplog.at_level("WARNING"):
            assert pageviews_stale(table, _BAR_DAY, "jp", "7203") is True
        warnings = _warnings(caplog)
        assert len(warnings) == 1
        assert "jp/7203" in warnings[0]
        assert last_day.strftime("%Y-%m-%d") in warnings[0]

    def test_tz_aware_table_and_bar_match_naive(self, caplog):
        for weekdays, expected in (
            (STALE_BARS_MAX_WEEKDAYS, False),
            (STALE_BARS_MAX_WEEKDAYS + 1, True),
        ):
            last_day = _last_day_behind(weekdays)
            naive = pageviews_stale(_table(last_day), _BAR_DAY, "us", "AAPL")
            aware = pageviews_stale(
                _table(last_day, tz="UTC"),
                _BAR_DAY.tz_localize("America/New_York"),
                "us",
                "AAPL",
            )
            assert naive is expected
            assert aware is naive


def _bars_index(start: str, end: str, tz: str | None = None) -> pd.DatetimeIndex:
    return pd.bdate_range(start, end, tz=tz)


class TestFillAfterTableEnd:
    def test_all_nan_table_returns_aligned(self):
        index = _bars_index("2026-10-12", "2026-10-21")
        aligned = pd.Series(np.nan, index=index, name="pageviews")
        table = pd.Series(np.nan, index=pd.date_range("2026-10-01", "2026-10-15"), name="pageviews")

        result = _fill_after_table_end(aligned, table)

        assert result is aligned

    def test_fills_only_after_table_end_and_keeps_gaps_inside(self):
        table = pd.Series(
            [100.0, 200.0, 300.0],
            index=pd.DatetimeIndex(["2026-10-12", "2026-10-14", "2026-10-15"]),
            name="pageviews",
        )
        index = _bars_index("2026-10-12", "2026-10-21")
        aligned = table.reindex(index)

        result = _fill_after_table_end(aligned, table)

        # 表の中の欠け（10-13）は NaN のまま
        assert np.isnan(result.loc["2026-10-13"])
        assert result.loc["2026-10-12"] == 100.0
        assert result.loc["2026-10-15"] == 300.0
        # 表の最後の日より後は表の最後の値
        after = result.loc["2026-10-16":]
        assert len(after) == 4
        assert (after == 300.0).all()
        # 入力は書き換えない
        assert aligned.loc["2026-10-16":].isna().all()

    def test_tz_aware_bar_index_fills_same_as_naive(self):
        table = pd.Series(
            [100.0, 200.0, 300.0],
            index=pd.DatetimeIndex(["2026-10-12", "2026-10-14", "2026-10-15"]),
            name="pageviews",
        )
        naive_index = _bars_index("2026-10-12", "2026-10-21")
        aware_index = _bars_index("2026-10-12", "2026-10-21", tz="Asia/Tokyo")
        naive_aligned = table.reindex(naive_index)
        aware_aligned = pd.Series(naive_aligned.to_numpy(), index=aware_index, name="pageviews")

        naive = _fill_after_table_end(naive_aligned, table)
        aware = _fill_after_table_end(aware_aligned, table)

        assert aware.index.equals(aware_index)
        np.testing.assert_array_equal(aware.to_numpy(), naive.to_numpy())
        assert (aware.iloc[-4:] == 300.0).all()

    def test_nothing_to_fill_returns_aligned(self):
        table = pd.Series(
            np.full(15, 500.0),
            index=pd.date_range("2026-10-08", "2026-10-22"),
            name="pageviews",
        )
        index = _bars_index("2026-10-12", "2026-10-21")
        aligned = table.reindex(index)

        result = _fill_after_table_end(aligned, table)

        assert result is aligned
