"""流れの表の Markdown の書き方の共有の部品（#2439）のテスト。期待値は手で書いた文字列。"""

import math
from typing import Any

import pandas as pd

from src.reporting.data_quality_trend import format_data_quality_trend_markdown
from src.reporting.factory_runs_trend import format_factory_runs_trend_markdown
from src.reporting.markdown_table import blank_cell, format_markdown_table


def _old_cell(value: Any) -> str:
    # 置き換えの前に data_quality_trend.py と factory_runs_trend.py にあった _cell の本文の写し
    if value is None:
        return ""
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.4f}"
    return str(value)


def _old_format(df: pd.DataFrame) -> str:
    # 置き換えの前の format_*_markdown の本文の写し
    if df.empty:
        return "データなし"
    columns = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for values in df.itertuples(index=False):
        lines.append("| " + " | ".join(_old_cell(v) for v in values) + " |")
    return "\n".join(lines)


def _sample() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2026-12-01", "2026-12-02"],
            "market": ["jp", "us"],
            "count": [3, 0],
            "rate": [0.123456, float("nan")],
            "note": [None, "x"],
        }
    )


def test_blank_cell_none_and_nan_are_empty():
    assert blank_cell(None) == ""
    assert blank_cell(float("nan")) == ""


def test_blank_cell_float_int_and_str():
    assert blank_cell(1.5) == "1.5000"
    assert blank_cell(0.123456) == "0.1235"
    assert blank_cell(7) == "7"
    assert blank_cell("jp") == "jp"


def test_format_markdown_table_empty_is_no_data():
    assert format_markdown_table(pd.DataFrame(columns=["a", "b"])) == "データなし"


def test_format_markdown_table_rows():
    expected = "\n".join(
        [
            "| date | market | count | rate | note |",
            "| --- | --- | --- | --- | --- |",
            "| 2026-12-01 | jp | 3 | 0.1235 |  |",
            "| 2026-12-02 | us | 0 |  | x |",
        ]
    )
    assert format_markdown_table(_sample()) == expected


def test_format_markdown_table_uses_given_cell():
    df = pd.DataFrame({"a": [1]})
    assert format_markdown_table(df, cell=lambda v: f"<{v}>") == "| a |\n| --- |\n| <1> |"


def test_replaced_functions_return_same_string_as_before():
    for df in (_sample(), pd.DataFrame(columns=["date", "market"])):
        before = _old_format(df)
        assert format_data_quality_trend_markdown(df) == before
        assert format_factory_runs_trend_markdown(df) == before
