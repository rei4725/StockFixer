"""challenger_window の窓の部品を直に確かめる（#3428）。

_predicted_at_utc・_predicted_day・_rows_after・_jp_days は、影の比べ・昇格ゲート・採点の JSON の
production の窓から通る。読めない時刻・境ちょうど・jp の日の数え方を、filter_* を通さずに縛る。
"""

from datetime import datetime, timezone

import pandas as pd
import pytest

from src.prediction.base_bar_date import _base_bar_date
from src.prediction.challenger_window import (
    _jp_days,
    _predicted_at_utc,
    _predicted_day,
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
