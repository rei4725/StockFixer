"""rule_weekly_trend の format_weekly_markdown を markdown_table に寄せたテスト（#3070）。

置き換えの前の本文をテストの中に写し、同じ文字列を返すことを確かめる。
"""

import math
from typing import Any

import pandas as pd

from src.reporting import rule_weekly_trend
from src.reporting.rule_weekly_trend import format_weekly_markdown

_OLD_COUNT_COLUMNS = frozenset(("n", "n_outcomes", "added", "removed", "changed"))


def _old_cell(column: str, value: Any) -> str:
    # 置き換えの前に rule_weekly_trend.py にあった _cell の写し
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.0f}" if column in _OLD_COUNT_COLUMNS else f"{value:.4f}"
    return str(value)


def _old_format(df: pd.DataFrame) -> str:
    # 置き換えの前の format_weekly_markdown の本文の写し
    if df.empty:
        return "データなし"
    columns = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for values in df.itertuples(index=False):
        lines.append("| " + " | ".join(_old_cell(c, v) for c, v in zip(columns, values)) + " |")
    return "\n".join(lines)


def _mixed() -> pd.DataFrame:
    # 件数の列に int・float・NaN・None、率の列に float・NaN・None、文字列の列を混ぜる
    return pd.DataFrame(
        {
            "week": ["2026-W48", "2026-W49", "2026-W50", "2026-W51"],
            "n": pd.Series([3, 2.6, float("nan"), None], dtype=object),
            "edge": pd.Series([0.123456789, float("nan"), None, -1.5], dtype=object),
            "added": [1.0, 0.0, float("nan"), 12.4],
            "changed": [0, 1, 2, 3],
            "rate": [0.5, 2.6, float("nan"), -0.00001],
            "evaluated_on": ["2026-12-01", None, "x", "y"],
        }
    )


def _frames() -> list[pd.DataFrame]:
    return [
        _mixed(),
        pd.DataFrame(columns=["week", "n", "edge"]),
        pd.DataFrame(columns=rule_weekly_trend.OUTCOME_COLUMNS),
        pd.DataFrame(columns=rule_weekly_trend.DIFF_COLUMNS),
    ]


def test_same_string_as_before():
    for df in _frames():
        assert format_weekly_markdown(df) == _old_format(df)


def test_count_and_rate_cells():
    out = format_weekly_markdown(_mixed()).splitlines()
    assert out[2] == "| 2026-W48 | 3 | 0.1235 | 1 | 0 | 0.5000 | 2026-12-01 |"
    assert out[3] == "| 2026-W49 | 3 |  | 0 | 1 | 2.6000 |  |"
    assert out[4] == "| 2026-W50 |  |  |  | 2 |  | x |"


def test_input_not_changed():
    df = _mixed()
    before = df.copy()
    format_weekly_markdown(df)
    pd.testing.assert_frame_equal(df, before)


def test_calls_shared_format_markdown_table(monkeypatch):
    calls: list[pd.DataFrame] = []

    def _fake(df: pd.DataFrame, cell: Any = None) -> str:
        calls.append(df)
        return "shared"

    monkeypatch.setattr(rule_weekly_trend, "format_markdown_table", _fake, raising=False)
    assert format_weekly_markdown(_mixed()) == "shared"
    assert len(calls) == 1
