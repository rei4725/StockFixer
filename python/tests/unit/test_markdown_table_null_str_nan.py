"""文字の列（pandas 3 の str の型）の欠けを3つの流れの表が null と書くテスト（#2751）。

pandas 3 は文字と欠けの混ざる列を str の型と推し、欠けを float の NaN で持つ。
null_str_cell はそれも null と書き、order_gate_trend もこの部品に寄せる。
"""

import math

import pandas as pd
import pytest

from src.reporting import order_gate_trend
from src.reporting.markdown_table import null_str_cell
from src.reporting.order_gate_trend import format_order_gate_markdown
from src.reporting.order_sector_cap_trend import format_sector_cap_markdown
from src.reporting.rule_zero_qty_trend import format_zero_qty_markdown

_FORMATTERS = [format_order_gate_markdown, format_sector_cap_markdown, format_zero_qty_markdown]


def _str_sample() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "date": ["2026-12-01", "2026-12-02"],
            "reason": ["cap", None],
            "count": [3, None],
            "rate": [0.123456, None],
            "flag": [True, None],
        }
    )
    return df.astype({"reason": "str", "count": "Int64", "rate": "Float64", "flag": "boolean"})


def test_str_column_missing_is_float_nan():
    value = _str_sample()["reason"].iloc[1]
    assert isinstance(value, float) and math.isnan(value)


@pytest.mark.parametrize("formatter", _FORMATTERS)
def test_str_column_missing_is_null(formatter):
    expected = "\n".join(
        [
            "| date | reason | count | rate | flag |",
            "| --- | --- | --- | --- | --- |",
            "| 2026-12-01 | cap | 3 | 0.123456 | True |",
            "| 2026-12-02 | null | null | null | null |",
        ]
    )
    assert formatter(_str_sample()) == expected


def test_null_str_cell_float_nan_is_null():
    assert null_str_cell(float("nan")) == "null"
    assert null_str_cell(0.123456) == "0.123456"
    assert null_str_cell(12345.678) == "12345.678"
    assert null_str_cell(False) == "False"


def test_order_gate_uses_shared_cell(monkeypatch):
    calls = []

    def _fake(df, cell):
        calls.append(cell)
        return "x"

    monkeypatch.setattr(order_gate_trend, "format_markdown_table", _fake, raising=False)
    assert format_order_gate_markdown(_str_sample()) == "x"
    assert calls == [null_str_cell]
