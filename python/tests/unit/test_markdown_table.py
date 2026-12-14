"""流れの表の Markdown の書き方の共有の部品（#2439）のテスト。期待値は手で書いた文字列。"""

import math
from typing import Any

import pandas as pd

from src.reporting.data_quality_trend import format_data_quality_trend_markdown
from src.reporting.drift_check_trend import format_drift_check_markdown
from src.reporting.factory_runs_trend import format_factory_runs_trend_markdown
from src.reporting.markdown_table import (
    blank_cell,
    f4_cell,
    format_markdown_table,
    null_cell,
    null_str_cell,
)
from src.reporting.order_sector_cap_trend import format_sector_cap_markdown
from src.reporting.rule_zero_qty_trend import format_zero_qty_markdown
from src.reporting.unified_training_trend import format_unified_training_markdown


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


def _old_null_cell(value: Any) -> str:
    # 置き換えの前に drift_check_trend.py と unified_training_trend.py にあった _cell の本文の写し（#2652）
    if value is None or value is pd.NA:
        return "null"
    if isinstance(value, float):
        return "null" if math.isnan(value) else f"{value:.4g}"
    return str(value)


def _old_null_format(df: pd.DataFrame) -> str:
    # 置き換えの前の format_drift_check_markdown と format_unified_training_markdown の本文の写し
    if df.empty:
        return "データなし"
    columns = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for values in df.itertuples(index=False):
        lines.append("| " + " | ".join(_old_null_cell(v) for v in values) + " |")
    return "\n".join(lines)


def test_null_cell_matches_old_cell():
    values: list[Any] = [
        None,
        pd.NA,
        float("nan"),
        0.123456,
        1.5,
        12345.678,
        7,
        0,
        True,
        False,
        "jp",
        "",
    ]
    for value in values:
        assert null_cell(value) == _old_null_cell(value)


def test_null_cell_hand_written():
    assert null_cell(None) == "null"
    assert null_cell(pd.NA) == "null"
    assert null_cell(float("nan")) == "null"
    assert null_cell(0.123456) == "0.1235"
    assert null_cell(7) == "7"
    assert null_cell(True) == "True"
    assert null_cell("jp") == "jp"


def _null_sample() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "date": ["2026-12-01", "2026-12-02", "2026-12-03"],
            "flag": [True, None, False],
            "rate": [0.123456, float("nan"), 2.0],
            "count": [3, None, 0],
            "note": [None, "x", "y"],
        }
    )
    return df.astype({"count": "Int64"})


def test_null_replaced_functions_return_same_string_as_before():
    for df in (_null_sample(), pd.DataFrame(columns=["date", "flag"])):
        before = _old_null_format(df)
        assert format_drift_check_markdown(df) == before
        assert format_unified_training_markdown(df) == before


def test_null_sample_hand_written():
    expected = "\n".join(
        [
            "| date | flag | rate | count | note |",
            "| --- | --- | --- | --- | --- |",
            "| 2026-12-01 | True | 0.1235 | 3 | null |",
            "| 2026-12-02 | null | null | null | x |",
            "| 2026-12-03 | False | 2 | 0 | y |",
        ]
    )
    assert format_markdown_table(_null_sample(), null_cell) == expected


def _old_null_str_cell(value: Any) -> str:
    # 置き換えの前に order_sector_cap_trend.py と rule_zero_qty_trend.py にあった _cell の本文の写し（#2743）
    if value is None or value is pd.NA:
        return "null"
    return str(value)


def _old_null_str_format(df: pd.DataFrame) -> str:
    # 置き換えの前の format_sector_cap_markdown と format_zero_qty_markdown の本文の写し
    if df.empty:
        return "データなし"
    columns = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for values in df.itertuples(index=False):
        lines.append("| " + " | ".join(_old_null_str_cell(v) for v in values) + " |")
    return "\n".join(lines)


def test_null_str_cell_matches_old_cell():
    values: list[Any] = [
        None,
        pd.NA,
        0.123456,
        1.5,
        12345.678,
        7,
        0,
        True,
        False,
        "jp",
        "",
    ]
    for value in values:
        assert null_str_cell(value) == _old_null_str_cell(value)
    # float の NaN だけは、意図して nan から null に変えた（#2751）
    assert _old_null_str_cell(float("nan")) == "nan"


def test_null_str_cell_hand_written():
    assert null_str_cell(None) == "null"
    assert null_str_cell(pd.NA) == "null"
    assert null_str_cell(float("nan")) == "null"
    assert null_str_cell(0.123456) == "0.123456"
    assert null_str_cell(7) == "7"
    assert null_str_cell(True) == "True"
    assert null_str_cell("jp") == "jp"


def _null_str_sample() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "date": ["2026-12-01", "2026-12-02", "2026-12-03"],
            "price": [1234.5, None, 0.123456],
            "dropped": [3, None, 0],
            "note": ["w", "x", "y"],
        }
    )
    return df.astype({"price": "Float64", "dropped": "Int64"})


def test_null_str_replaced_functions_return_same_string_as_before():
    for df in (_null_str_sample(), pd.DataFrame(columns=["date", "sector"])):
        before = _old_null_str_format(df)
        assert format_sector_cap_markdown(df) == before
        assert format_zero_qty_markdown(df) == before


def test_null_str_sample_hand_written():
    expected = "\n".join(
        [
            "| date | price | dropped | note |",
            "| --- | --- | --- | --- |",
            "| 2026-12-01 | 1234.5 | 3 | w |",
            "| 2026-12-02 | null | null | x |",
            "| 2026-12-03 | 0.123456 | 0 | y |",
        ]
    )
    assert format_markdown_table(_null_str_sample(), null_str_cell) == expected


def _old_f4_cell(value: Any) -> str:
    # 置き換えの前に accuracy_trend.py・rule_accuracy_trend.py・rule_excess_trend.py にあった
    # _cell の本文の写し（#3310）
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.4f}"
    return str(value)


def test_f4_cell_matches_old_cell():
    values: list[Any] = [
        None,
        float("nan"),
        0.123456,
        1.5,
        12345.678,
        7,
        0,
        True,
        False,
        "jp",
        "",
    ]
    for value in values:
        assert f4_cell(value) == _old_f4_cell(value)


def test_f4_cell_hand_written():
    assert f4_cell(None) == "None"
    assert f4_cell(float("nan")) == ""
    assert f4_cell(0.123456) == "0.1235"
    assert f4_cell(7) == "7"
    assert f4_cell(True) == "True"
    assert f4_cell("jp") == "jp"
