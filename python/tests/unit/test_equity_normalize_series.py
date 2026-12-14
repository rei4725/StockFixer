"""損益曲線の系列をそろえる _normalize_series の、時差と頭の NaN の扱いのテスト（#3249）。"""

import numpy as np
import pandas as pd
import pytest

from src.reporting.equity_chart import _normalize_series, write_equity_csv


def _read(path: str) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0, parse_dates=True)


def test_tz_aware_and_naive_series_line_up_on_same_naive_dates(tmp_path):
    bench = pd.Series(
        [50.0, 55.0],
        index=pd.date_range("2026-06-01", periods=2, freq="D", tz="America/New_York"),
    )
    paper = pd.Series([200.0, 220.0], index=pd.date_range("2026-06-01", periods=2, freq="D"))
    out = str(tmp_path / "eq.csv")

    write_equity_csv({"Paper": paper, "S&P 500": bench}, out)

    df = _read(out)
    assert list(df.columns) == [
        "Paper normalized",
        "Paper value",
        "S&P 500 normalized",
        "S&P 500 value",
    ]
    assert df.index.tz is None
    assert list(df.index) == list(pd.date_range("2026-06-01", periods=2, freq="D"))
    assert df["Paper value"].tolist() == [200.0, 220.0]
    assert df["S&P 500 value"].tolist() == [50.0, 55.0]
    assert df["S&P 500 normalized"].tolist() == pytest.approx([100.0, 110.0])


def test_leading_nan_uses_first_valid_value_as_base():
    values = pd.Series([np.nan, 50.0, 55.0], index=pd.date_range("2026-06-01", periods=3, freq="D"))

    [(label, raw, normalized)] = _normalize_series({"Paper": values})

    assert label == "Paper"
    assert raw.tolist() == [50.0, 55.0]
    assert normalized.iloc[0] == pytest.approx(100.0)
    assert normalized.iloc[-1] == pytest.approx(110.0)


def test_does_not_rewrite_caller_series_index():
    index = pd.date_range("2026-06-01", periods=2, freq="D", tz="America/New_York")
    values = pd.Series([50.0, 55.0], index=index)

    [(_label, raw, _normalized)] = _normalize_series({"S&P 500": values})

    assert raw.index.tz is None
    assert str(values.index.tz) == "America/New_York"
    assert values.index.equals(index)
