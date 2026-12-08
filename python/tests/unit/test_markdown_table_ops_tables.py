"""scheduler_run_trend・rule_backtest_gap_trend・optimal_params_summary の表の書き方を
共有の format_markdown_table に寄せた（#2803）ことのテスト。置き換えの前の本文の写しと比べる。"""

import math
from datetime import datetime
from typing import Any, Callable

import pandas as pd

from src.reporting.optimal_params_summary import format_summary_markdown
from src.reporting.rule_backtest_gap_trend import format_gap_trend_markdown
from src.reporting.scheduler_run_trend import format_scheduler_run_markdown


def _old_scheduler_cell(value: Any) -> str:
    # 置き換えの前に scheduler_run_trend.py にあった _cell の本文の写し
    if value is None or value is pd.NA or (isinstance(value, float) and pd.isna(value)):
        return "null"
    return str(value).replace("|", "\\|")


def _old_gap_cell(value: Any) -> str:
    # 置き換えの前に rule_backtest_gap_trend.py にあった _cell の本文の写し
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.4f}"
    return str(value)


def _old_summary_cell(value: Any) -> str:
    # 置き換えの前に optimal_params_summary.py にあった _cell の本文の写し
    if value is None:
        return ""
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.4f}"
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    return str(value)


def _old_format(df: pd.DataFrame, cell: Callable[[Any], str]) -> str:
    # 置き換えの前の3つの format_*_markdown の本文の写し（セルの書き方だけが違う）
    if df.empty:
        return "データなし"
    columns = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for values in df.itertuples(index=False):
        lines.append("| " + " | ".join(cell(v) for v in values) + " |")
    return "\n".join(lines)


def _sample() -> pd.DataFrame:
    # None・pd.NA・NaN・float・int・bool・| を含む文字列・pd.Timestamp を混ぜた表
    return pd.DataFrame(
        {
            "a": pd.Series([None, pd.NA, float("nan"), 0.123456], dtype=object),
            "b": pd.Series([7, True, False, "x|y"], dtype=object),
            "c": pd.Series(
                [pd.Timestamp("2026-12-01T09:30:00"), 1.5, 0, "jp"],
                dtype=object,
            ),
            "d": [1.0, float("nan"), 12345.678, 2.0],
            "e": ["w", "a|b", "", "z"],
        }
    )


def _frames() -> list[pd.DataFrame]:
    return [_sample(), pd.DataFrame(columns=["a", "b"])]


def test_scheduler_run_markdown_same_as_before():
    for df in _frames():
        assert format_scheduler_run_markdown(df) == _old_format(df, _old_scheduler_cell)


def test_gap_trend_markdown_same_as_before():
    for df in _frames():
        assert format_gap_trend_markdown(df) == _old_format(df, _old_gap_cell)


def test_summary_markdown_same_as_before():
    for df in _frames():
        assert format_summary_markdown(df) == _old_format(df, _old_summary_cell)


def test_empty_is_no_data():
    empty = pd.DataFrame(columns=["a", "b"])
    assert format_scheduler_run_markdown(empty) == "データなし"
    assert format_gap_trend_markdown(empty) == "データなし"
    assert format_summary_markdown(empty) == "データなし"


def test_sample_hand_written_rows():
    df = pd.DataFrame(
        {
            "x": pd.Series([None, True, 0.5], dtype=object),
            "y": ["a|b", "c", "d"],
        }
    )
    assert format_scheduler_run_markdown(df) == "\n".join(
        ["| x | y |", "| --- | --- |", "| null | a\\|b |", "| True | c |", "| 0.5 | d |"]
    )
    assert format_gap_trend_markdown(df) == "\n".join(
        ["| x | y |", "| --- | --- |", "|  | a|b |", "| true | c |", "| 0.5000 | d |"]
    )
