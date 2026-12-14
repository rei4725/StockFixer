"""流れの表を Markdown の表の文字列にする共有の部品（#2439）。

reporting の下の流れの表（data_quality_trend・factory_runs_trend など）が、それぞれ同じ本文で
写していたセルの書き方と表の書き方を1か所に置く。
"""

import math
from typing import Any, Callable

import pandas as pd


def blank_cell(value: Any) -> str:
    """セルの値を文字列にする（None と NaN は空、float は小数4桁、ほかは str）。"""
    if value is None:
        return ""
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.4f}"
    return str(value)


def f4_cell(value: Any) -> str:
    """セルの値を文字列にする（NaN は空、float は小数4桁、ほかは str。None は "None" のまま）。"""
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.4f}"
    return str(value)


def null_cell(value: Any) -> str:
    """セルの値を文字列にする（None・pd.NA・NaN は null、float は有効4桁、ほかは str）。"""
    if value is None or value is pd.NA:
        return "null"
    if isinstance(value, float):
        # 欠けのある数の列は float になり、欠けは NaN で来る
        return "null" if math.isnan(value) else f"{value:.4g}"
    return str(value)


def null_str_cell(value: Any) -> str:
    """セルの値を文字列にする（None・pd.NA・NaN は null、ほかは str。float の桁は丸めない）。"""
    if value is None or value is pd.NA:
        return "null"
    if isinstance(value, float) and math.isnan(value):
        # pandas 3 の str の型の列は、欠けを float の NaN で持つ（#2751）
        return "null"
    return str(value)


def format_markdown_table(df: pd.DataFrame, cell: Callable[[Any], str] = blank_cell) -> str:
    """表を Markdown の表の文字列にする（行が無ければ「データなし」）。"""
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
