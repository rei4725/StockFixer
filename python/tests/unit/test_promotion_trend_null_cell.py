"""昇格ゲートと夜間の仮の入れ替えの流れの表の Markdown を null_cell に寄せたテスト（#2742）。

文字の列（pandas 3 の str の型）の欠けは float の NaN で来る。置き換えの前の _cell は "nan" と
書いたが、置き換えの後は約束どおり "null" と書く。数の列（Float64・Int64・boolean）と空の表は、
置き換えの前と同じ文字列を返す。
"""

from typing import Any

import pandas as pd

from src.reporting.backtest_promotion_trend import (
    build_backtest_promotion_trend,
    format_backtest_promotion_markdown,
)
from src.reporting.promotion_gate_trend import (
    build_promotion_gate_trend,
    format_promotion_gate_markdown,
)


def _old_cell(value: Any) -> str:
    # 置き換えの前に promotion_gate_trend.py と backtest_promotion_trend.py にあった _cell の本文の写し
    if value is None or value is pd.NA:
        return "null"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _old_format(df: pd.DataFrame) -> str:
    # 置き換えの前の format_promotion_gate_markdown と format_backtest_promotion_markdown の本文の写し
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


def _numeric_sample() -> pd.DataFrame:
    # 数の列（Float64・Int64・boolean）だけの表。欠けは pd.NA で来る
    df = pd.DataFrame(
        {
            "rate": [0.123456, None, 2.0, 12345.678],
            "count": [3, None, 0, 7],
            "flag": [True, None, False, True],
        }
    )
    return df.astype({"rate": "Float64", "count": "Int64", "flag": "boolean"})


def _formatters() -> tuple:
    return (format_promotion_gate_markdown, format_backtest_promotion_markdown)


def test_numeric_and_empty_tables_return_same_string_as_before():
    tables = (_numeric_sample(), pd.DataFrame(columns=["rate", "count"]))
    for df in tables:
        before = _old_format(df)
        for format_markdown in _formatters():
            assert format_markdown(df) == before


def test_numeric_sample_hand_written():
    expected = "\n".join(
        [
            "| rate | count | flag |",
            "| --- | --- | --- |",
            "| 0.1235 | 3 | True |",
            "| null | null | null |",
            "| 2 | 0 | False |",
            "| 1.235e+04 | 7 | True |",
        ]
    )
    for format_markdown in _formatters():
        assert format_markdown(_numeric_sample()) == expected


def test_text_column_missing_is_null():
    df = pd.DataFrame({"note": ["x", None], "count": [1, None]}).astype({"count": "Int64"})
    expected = "\n".join(
        [
            "| note | count |",
            "| --- | --- |",
            "| x | 1 |",
            "| null | null |",
        ]
    )
    for format_markdown in _formatters():
        assert format_markdown(df) == expected


def test_promotion_gate_missing_text_columns_are_null():
    records = [
        {"_file": "20261201_000000_promotion_result", "evaluated_at": "2026-12-01T00:00:00"},
        {"_file": "20261202_000000_promotion_result"},
    ]
    text = format_promotion_gate_markdown(build_promotion_gate_trend(records))
    row = text.splitlines()[3]
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[0] == "20261202_000000_promotion_result"
    # evaluated_at・shadow_model・current_model の欠けは null
    assert cells[1:4] == ["null", "null", "null"]
    assert "nan" not in text


def test_backtest_promotion_missing_text_columns_are_null():
    records = [
        {"_file": "20261201_000000", "started_at": "2026-12-01T00:00:00", "outcome": "kept"},
        {"_file": "20261202_000000"},
    ]
    text = format_backtest_promotion_markdown(build_backtest_promotion_trend(records))
    header = [c.strip() for c in text.splitlines()[0].strip("|").split("|")]
    cells = [c.strip() for c in text.splitlines()[3].strip("|").split("|")]
    row = dict(zip(header, cells))
    assert row["started_at"] == "null"
    assert row["version"] == "null"
    assert row["outcome"] == "null"
    assert "nan" not in text
