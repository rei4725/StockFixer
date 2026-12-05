"""欠けを null と書く流れの表を null_cell と format_markdown_table に寄せた4つの関数のテスト（#2661）。

置き換えの前の本文をテストの中に写し、同じ文字列を返すことを確かめる。
"""

import math
from typing import Any, Callable

import pandas as pd
import pytest

from src.reporting import (
    optimize_history_trend,
    prediction_coverage_trend,
    prediction_run_stats_trend,
    walk_forward_trend,
)
from src.reporting.markdown_table import null_cell
from src.reporting.optimize_history_trend import format_optimize_history_trend_markdown
from src.reporting.prediction_coverage_trend import format_prediction_coverage_markdown
from src.reporting.prediction_run_stats_trend import format_run_stats_markdown
from src.reporting.walk_forward_trend import format_walk_forward_trend_markdown


def _old_cell_isnan(value: Any) -> str:
    # 置き換えの前に prediction_coverage_trend.py と prediction_run_stats_trend.py にあった _cell の写し
    if value is None or value is pd.NA:
        return "null"
    if isinstance(value, float):
        return "null" if math.isnan(value) else f"{value:.4g}"
    return str(value)


def _old_cell_ne(value: Any) -> str:
    # 置き換えの前に optimize_history_trend.py と walk_forward_trend.py にあった _cell の写し
    if value is None or value is pd.NA:
        return "null"
    if isinstance(value, float):
        return "null" if value != value else f"{value:.4g}"
    return str(value)


def _old_format(df: pd.DataFrame, cell: Callable[[Any], str]) -> str:
    # 置き換えの前の format_*_markdown の本文の写し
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
    return pd.DataFrame(
        {
            "date": ["2026-12-01", "2026-12-02", "2026-12-03"],
            "market": ["jp", "us", "jp"],
            "count": [3, 0, 12],
            "rate": [0.123456789, float("nan"), -1.5],
            "big": [123456.789, float("inf"), 1e-7],
            "note": [None, "x", "y"],
            "flag": [True, None, False],
            "nullable": pd.array([1, pd.NA, 3], dtype="Int64"),
        }
    )


def _frames() -> list[pd.DataFrame]:
    return [_sample(), pd.DataFrame(columns=["date", "market"])]


_VALUES: list[Any] = [
    None,
    pd.NA,
    float("nan"),
    float("inf"),
    0.123456789,
    -1.5,
    123456.789,
    0.0,
    7,
    0,
    True,
    False,
    "jp",
    "",
]


@pytest.mark.parametrize("old_cell", [_old_cell_isnan, _old_cell_ne])
def test_null_cell_matches_old_cell(old_cell):
    for value in _VALUES:
        assert null_cell(value) == old_cell(value)


@pytest.mark.parametrize(
    "format_fn, old_cell",
    [
        (format_prediction_coverage_markdown, _old_cell_isnan),
        (format_run_stats_markdown, _old_cell_isnan),
        (format_optimize_history_trend_markdown, _old_cell_ne),
        (format_walk_forward_trend_markdown, _old_cell_ne),
    ],
)
def test_same_string_as_before(format_fn, old_cell):
    for df in _frames():
        assert format_fn(df) == _old_format(df, old_cell)


@pytest.mark.parametrize(
    "module, name",
    [
        (prediction_coverage_trend, "format_prediction_coverage_markdown"),
        (prediction_run_stats_trend, "format_run_stats_markdown"),
        (optimize_history_trend, "format_optimize_history_trend_markdown"),
        (walk_forward_trend, "format_walk_forward_trend_markdown"),
    ],
)
def test_calls_shared_format_with_null_cell(monkeypatch, module, name):
    calls: list[tuple[pd.DataFrame, Any]] = []

    def _fake(df: pd.DataFrame, cell: Any = None) -> str:
        calls.append((df, cell))
        return "shared"

    monkeypatch.setattr(module, "format_markdown_table", _fake, raising=False)
    df = _sample()
    assert getattr(module, name)(df) == "shared"
    assert len(calls) == 1
    assert calls[0][0] is df
    assert calls[0][1] is null_cell
