"""walk_forward_trend.error_mask が、寄せる前の3つの写しと同じ印を返す（#3525）。"""

import numpy as np
import pandas as pd
import pytest

from src.reporting.walk_forward_trend import error_mask


def _error_mask_before(df: pd.DataFrame) -> pd.Series:
    """寄せる前の walk_forward_trend._error_mask・optimize_history_trend._error_mask・
    walk_forward_symbol_trend._error_flags の本文の写し（3つとも同じ本文）。"""
    if "error" not in df.columns:
        return pd.Series(False, index=df.index)
    errors = df["error"]
    return errors.notna() & (errors.astype(str).str.strip() != "")


CASES = {
    "no_error_column": pd.DataFrame({"symbol": ["A", "B"], "total_return": [0.1, -0.2]}),
    "empty_frame_no_column": pd.DataFrame({"symbol": pd.Series([], dtype=object)}),
    "all_nan": pd.DataFrame({"symbol": ["A", "B"], "error": [np.nan, np.nan]}),
    "all_none": pd.DataFrame({"symbol": ["A", "B"], "error": [None, None]}),
    "mixed": pd.DataFrame(
        {
            "symbol": ["A", "B", "C", "D", "E", "F"],
            "error": [np.nan, "", "   ", "boom", " fail ", None],
        }
    ),
    "numeric_values": pd.DataFrame({"symbol": ["A", "B", "C"], "error": [0, 1.5, np.nan]}),
    "custom_index": pd.DataFrame({"error": ["x", "", np.nan]}, index=[10, 20, 30]),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_error_mask_matches_before_copy(name: str) -> None:
    df = CASES[name]
    got = error_mask(df)
    expected = _error_mask_before(df)
    pd.testing.assert_series_equal(got, expected)


def test_error_mask_values_on_mixed_frame() -> None:
    got = error_mask(CASES["mixed"])
    assert got.tolist() == [False, False, False, True, True, False]


def test_error_mask_without_column_is_all_false() -> None:
    got = error_mask(CASES["no_error_column"])
    assert got.tolist() == [False, False]
    assert got.index.equals(CASES["no_error_column"].index)
