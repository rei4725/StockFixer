"""build_latest_feature_row の None を返す枝と、行を返す形を直に確かめるテスト（#3724）"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.market_data.latest_feature_row import build_latest_feature_row


def _make_frame(periods: int = 5, with_earnings: bool = False) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=periods, freq="B")
    df = pd.DataFrame(
        {
            "Close": [100.0 + i for i in range(periods)],
            "Volume": [1000.0 + 10 * i for i in range(periods)],
        },
        index=dates,
    )
    if with_earnings:
        df["earnings_flag"] = 0
    return df


class TestBuildLatestFeatureRowNoneBranches(unittest.TestCase):
    def test_empty_df_returns_none(self):
        df = _make_frame().iloc[0:0]
        self.assertIsNone(build_latest_feature_row(df, ["Close_lag1"]))

    def test_empty_lag_columns_returns_none(self):
        self.assertIsNone(build_latest_feature_row(_make_frame(), []))

    def test_unknown_source_column_returns_none(self):
        self.assertIsNone(build_latest_feature_row(_make_frame(), ["Close_lag1", "Nope_lag1"]))

    def test_non_digit_lag_returns_none(self):
        self.assertIsNone(build_latest_feature_row(_make_frame(), ["Close_lagx"]))

    def test_name_without_lag_suffix_returns_none(self):
        self.assertIsNone(build_latest_feature_row(_make_frame(), ["Close"]))

    def test_lag_not_less_than_row_count_returns_none(self):
        df = _make_frame(periods=3)
        self.assertIsNotNone(build_latest_feature_row(df, ["Close_lag2"]))
        self.assertIsNone(build_latest_feature_row(df, ["Close_lag3"]))

    def test_nan_in_lagged_earlier_day_returns_none(self):
        df = _make_frame(periods=5)
        df.iloc[-2, df.columns.get_loc("Close")] = np.nan
        self.assertFalse(df.iloc[-1].isnull().any())

        self.assertIsNone(build_latest_feature_row(df, ["Close_lag1"]))
        # 欠けた日を引かないラグだけなら行を返す
        self.assertIsNotNone(build_latest_feature_row(df, ["Close_lag2", "Volume_lag1"]))


class TestBuildLatestFeatureRowEarningsZero(unittest.TestCase):
    def test_returns_row_when_earnings_flag_is_zero(self):
        df = _make_frame(periods=5, with_earnings=True)
        lag_columns = ["Volume_lag2", "Close_lag1", "earnings_flag_lag3", "Close_lag4"]

        row = build_latest_feature_row(df, lag_columns)

        self.assertIsNotNone(row)
        assert row is not None
        self.assertIsInstance(row, pd.DataFrame)
        self.assertEqual(len(row), 1)
        self.assertEqual(list(row.index), [df.index[-1]])
        self.assertEqual(list(row.columns), lag_columns)
        for name in lag_columns:
            col, _, lag = name.rpartition("_lag")
            self.assertEqual(row[name].iloc[0], df[col].iloc[-1 - int(lag)])


if __name__ == "__main__":
    unittest.main()
