"""challenger_window の窓の部品を直に確かめる（#3428）。

_predicted_at_utc・_predicted_day・_rows_after・_jp_days は、影の比べ・昇格ゲート・採点の JSON の
production の窓から通る。読めない時刻・境ちょうど・jp の日の数え方を、filter_* を通さずに縛る。
"""

from datetime import datetime, timezone

import pandas as pd
import pytest

from src.prediction.base_bar_date import _base_bar_date
from src.prediction.challenger_window import (
    _day_series,
    _jp_days,
    _key_series,
    _predicted_at_utc,
    _predicted_day,
    _row_keys,
    _rows_after,
)


class TestPredictedAtUtc:
    def test_readable_value_is_utc_datetime(self):
        assert _predicted_at_utc("20261215_233000") == datetime(
            2026, 12, 15, 23, 30, 0, tzinfo=timezone.utc
        )

    @pytest.mark.parametrize("value", ["garbage", "", "20261215"])
    def test_unreadable_value_is_none(self, value):
        assert _predicted_at_utc(value) is None


class TestPredictedDay:
    def test_unreadable_value_returns_first_eight_digits(self):
        assert _predicted_day("garbage") == ""
        assert _predicted_day("20261215") == "20261215"

    def test_without_market_uses_jst_date(self):
        # UTC 15:00 は JST の翌日 00:00
        assert _predicted_day("20261215_150000") == "20261216"
        assert _predicted_day("20261215_145959") == "20261215"

    @pytest.mark.parametrize(
        "predicted_at, market",
        [
            ("20261215_233000", "jp"),
            ("20261216_070000", "jp"),
            ("20261215_233000", "us"),
        ],
    )
    def test_with_market_matches_base_bar_date(self, predicted_at, market):
        expected = _base_bar_date(predicted_at, market).strftime("%Y%m%d")
        assert _predicted_day(predicted_at, market) == expected

    def test_with_market_jp_before_close_is_previous_day(self):
        # UTC 23:30 は JST 08:30 で、東証の引けの前なので前の日の足
        assert _predicted_day("20261215_233000", "jp") == "20261215"
        # UTC 07:00 は JST 16:00 で、引けの後なのでその日の足
        assert _predicted_day("20261216_070000", "jp") == "20261216"


class TestRowsAfter:
    def test_keeps_only_rows_after_since(self):
        since = datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)
        df = pd.DataFrame(
            {
                "predicted_at": [
                    "20261215_110000",
                    "20261215_120000",
                    "20261215_120001",
                    "garbage",
                    "20261216_000000",
                ],
                "symbol": ["before", "exact", "after", "bad", "later"],
            }
        )
        kept = _rows_after(df, since)
        assert list(kept["symbol"]) == ["after", "later"]


class TestJpDays:
    def test_without_market_column_is_none(self):
        df = pd.DataFrame({"predicted_at": ["20261215_233000"]})
        assert _jp_days(df) is None

    def test_without_jp_rows_is_empty_list(self):
        df = pd.DataFrame({"predicted_at": ["20261215_233000"], "market": ["us"]})
        assert _jp_days(df) == []

    def test_mixed_markets_returns_only_jp_days_sorted(self):
        df = pd.DataFrame(
            {
                "predicted_at": [
                    "20261216_070000",
                    "20261215_233000",
                    "20261210_233000",
                    "20261216_233000",
                ],
                "market": ["jp", "jp", "us", "jp"],
            }
        )
        assert _jp_days(df) == ["20261215", "20261216"]


class TestDaySeries:
    def test_without_market_column_uses_jst_date(self):
        # UTC 15:00 は JST の翌日 00:00
        df = pd.DataFrame({"predicted_at": ["20261215_145959", "20261215_150000"]}, index=[10, 20])
        days = _day_series(df)
        assert list(days) == ["20261215", "20261216"]
        assert list(days.index) == [10, 20]

    def test_mixed_markets_match_predicted_day_per_row(self):
        df = pd.DataFrame(
            {
                "predicted_at": ["20261215_233000", "20261215_233000", "20261216_070000"],
                "market": ["jp", "us", "jp"],
            },
            index=[3, 1, 2],
        )
        days = _day_series(df)
        expected = [_predicted_day(pa, m) for pa, m in zip(df["predicted_at"], df["market"])]
        assert list(days) == expected
        assert list(days.index) == [3, 1, 2]


class TestKeySeries:
    def test_empty_frame_is_none(self):
        df = pd.DataFrame(columns=["predicted_at", "market", "symbol"])
        assert _key_series(df) is None

    @pytest.mark.parametrize("missing", ["market", "symbol"])
    def test_missing_market_or_symbol_is_none(self, missing):
        df = pd.DataFrame(
            {"predicted_at": ["20261216_070000"], "market": ["jp"], "symbol": ["7203"]}
        ).drop(columns=[missing])
        assert _key_series(df) is None

    def test_int_symbol_becomes_string(self):
        df = pd.DataFrame({"predicted_at": ["20261216_070000"], "market": ["jp"], "symbol": [7203]})
        keys = _key_series(df)
        assert keys is not None
        assert keys.iloc[0] == ("20261216", "jp", "7203")

    def test_jp_before_close_is_previous_trading_day(self):
        # UTC 23:30 は JST 08:30 で、東証の引けの前なので前の日の足
        df = pd.DataFrame(
            {"predicted_at": ["20261215_233000"], "market": ["jp"], "symbol": ["7203"]},
            index=[5],
        )
        keys = _key_series(df)
        assert keys is not None
        assert list(keys.index) == [5]
        assert keys.iloc[0] == ("20261215", "jp", "7203")


class TestRowKeys:
    def test_same_key_rows_collapse_to_one(self):
        df = pd.DataFrame(
            {
                "predicted_at": ["20261216_070000", "20261216_080000", "20261216_070000"],
                "market": ["jp", "jp", "jp"],
                "symbol": ["7203", "7203", "6758"],
            }
        )
        assert _row_keys(df) == frozenset({("20261216", "jp", "7203"), ("20261216", "jp", "6758")})

    def test_none_key_series_passes_through_as_none(self):
        df = pd.DataFrame({"predicted_at": ["20261216_070000"], "market": ["jp"]})
        assert _row_keys(df) is None
