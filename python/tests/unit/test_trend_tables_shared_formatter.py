"""accuracy_trend・rule_accuracy_trend・shadow_trend の表を共有の部品に寄せたテスト（#2802）。

置き換えの前の本文をテストの中に写し、置き換えの後の関数が同じ文字列を返すことを確かめる。
"""

import math
from typing import Any, Callable

import pandas as pd

from src.reporting.accuracy_trend import format_trend_markdown
from src.reporting.rule_accuracy_trend import format_rule_trend_markdown
from src.reporting.rule_excess_trend import format_rule_excess_markdown
from src.reporting.shadow_trend import format_shadow_markdown


def _old_f4_cell(value: Any) -> str:
    # 置き換えの前に accuracy_trend.py と rule_accuracy_trend.py にあった _cell の本文の写し
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.4f}"
    return str(value)


def _old_shadow_cell(value: Any) -> str:
    # 置き換えの前に shadow_trend.py にあった _cell の本文の写し
    if value is None:
        return ""
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.4g}"
    return str(value)


def _old_format(df: pd.DataFrame, cell: Callable[[Any], str]) -> str:
    # 置き換えの前の3つの format_*_markdown の本文の写し（セルだけ各ファイルの _cell）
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
    # None・NaN・float・int・bool・文字列を含む表
    return pd.DataFrame(
        {
            "date": ["2026-12-01", "2026-12-02", "2026-12-03"],
            "rate": [0.123456, float("nan"), 12345.678],
            "count": [3, 0, 7],
            "flag": [True, False, True],
            "note": [None, "x", ""],
            "mixed": [None, 1.5, "y"],
        },
    ).astype({"mixed": object, "note": object})


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=["date", "market"])


def test_format_trend_markdown_same_as_before():
    for df in (_sample(), _empty()):
        assert format_trend_markdown(df) == _old_format(df, _old_f4_cell)


def test_format_rule_trend_markdown_same_as_before():
    for df in (_sample(), _empty()):
        assert format_rule_trend_markdown(df) == _old_format(df, _old_f4_cell)


def test_format_rule_excess_markdown_same_as_before():
    # rule_excess_trend.py にあった _cell も同じ本文の写しだった（#3310）
    for df in (_sample(), _empty()):
        assert format_rule_excess_markdown(df) == _old_format(df, _old_f4_cell)


def test_format_shadow_markdown_same_as_before():
    for df in (_sample(), _empty()):
        assert format_shadow_markdown(df) == _old_format(df, _old_shadow_cell)


def test_sample_hand_written():
    # None の扱いと桁の違いが、置き換えの後も残ることを手で書いた期待値で確かめる
    f4 = "\n".join(
        [
            "| date | rate | count | flag | note | mixed |",
            "| --- | --- | --- | --- | --- | --- |",
            # note の列は pandas が None を NaN にするので空、object の mixed の列は None のまま
            "| 2026-12-01 | 0.1235 | 3 | True |  | None |",
            "| 2026-12-02 |  | 0 | False | x | 1.5000 |",
            "| 2026-12-03 | 12345.6780 | 7 | True |  | y |",
        ]
    )
    shadow = "\n".join(
        [
            "| date | rate | count | flag | note | mixed |",
            "| --- | --- | --- | --- | --- | --- |",
            "| 2026-12-01 | 0.1235 | 3 | True |  |  |",
            "| 2026-12-02 |  | 0 | False | x | 1.5 |",
            "| 2026-12-03 | 1.235e+04 | 7 | True |  | y |",
        ]
    )
    assert format_trend_markdown(_sample()) == f4
    assert format_rule_trend_markdown(_sample()) == f4
    assert format_shadow_markdown(_sample()) == shadow
    for formatter in (format_trend_markdown, format_rule_trend_markdown, format_shadow_markdown):
        assert formatter(_empty()) == "データなし"
