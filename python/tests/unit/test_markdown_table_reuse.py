"""流れの表の書き方を markdown_table に寄せた3つの関数のテスト（#2651）。

置き換えの前の本文をテストの中に写し、同じ文字列を返すことを確かめる。
"""

import math
from typing import Any, Callable

import pandas as pd
import pytest

from src.reporting import paper_weekly_trend, regime_leverage_trend, volatility_compare_trend
from src.reporting.paper_weekly_trend import format_paper_weekly_markdown
from src.reporting.regime_leverage_trend import format_regime_leverage_trend_markdown
from src.reporting.volatility_compare_trend import format_compare_markdown


def _old_cell_4(value: Any) -> str:
    # 置き換えの前に volatility_compare_trend.py と regime_leverage_trend.py にあった _cell の写し
    if value is None:
        return ""
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.4f}"
    return str(value)


def _old_cell_6(value: Any) -> str:
    # 置き換えの前に paper_weekly_trend.py にあった _cell の写し（小数6桁）
    if value is None:
        return ""
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.6f}"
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
            "week": ["2026-W48", "2026-W49", "2026-W50"],
            "market": ["jp", "us", "jp"],
            "count": [3, 0, 12],
            "rate": [0.123456789, float("nan"), -1.5],
            "note": [None, "x", "y"],
            "flag": [True, None, False],
        }
    )


def _frames() -> list[pd.DataFrame]:
    return [_sample(), pd.DataFrame(columns=["week", "market"])]


@pytest.mark.parametrize(
    "format_fn, old_cell",
    [
        (format_compare_markdown, _old_cell_4),
        (format_regime_leverage_trend_markdown, _old_cell_4),
        (format_paper_weekly_markdown, _old_cell_6),
    ],
)
def test_same_string_as_before(format_fn, old_cell):
    for df in _frames():
        assert format_fn(df) == _old_format(df, old_cell)


def test_paper_weekly_keeps_six_decimals():
    df = pd.DataFrame({"rate": [0.123456789]})
    assert format_paper_weekly_markdown(df) == "| rate |\n| --- |\n| 0.123457 |"


@pytest.mark.parametrize(
    "module, name",
    [
        (volatility_compare_trend, "format_compare_markdown"),
        (regime_leverage_trend, "format_regime_leverage_trend_markdown"),
        (paper_weekly_trend, "format_paper_weekly_markdown"),
    ],
)
def test_calls_shared_format_markdown_table(monkeypatch, module, name):
    calls: list[pd.DataFrame] = []

    def _fake(df: pd.DataFrame, cell: Any = None) -> str:
        calls.append(df)
        return "shared"

    monkeypatch.setattr(module, "format_markdown_table", _fake, raising=False)
    df = _sample()
    assert getattr(module, name)(df) == "shared"
    assert len(calls) == 1
    assert calls[0] is df
