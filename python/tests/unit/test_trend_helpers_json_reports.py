"""order_gate_trend の真偽の列と rule_zero_qty_trend の sized_qty の読み方が、
json_reports の bool_or_na・int_or_none に寄せても変わらないことを確かめる（#3617）。"""

import pandas as pd

from src.reporting.order_gate_trend import (
    FLAG_COLUMNS,
    GATE_FLAG_COLUMNS,
    ROUTE_MORNING,
    build_order_gate_trend,
)
from src.reporting.rule_zero_qty_trend import to_zero_qty_days

VALUES = [True, False, None, 1, 0, "true", 3.0, 2.7, 7]


def test_order_gate_flag_columns_keep_bool_and_na_others() -> None:
    records = [
        {"date": f"2026-12-{i + 1:02d}", "route": ROUTE_MORNING}
        | {key: value for key in FLAG_COLUMNS + GATE_FLAG_COLUMNS}
        for i, value in enumerate(VALUES)
    ]
    df = build_order_gate_trend(records)
    for key in FLAG_COLUMNS + GATE_FLAG_COLUMNS:
        got = df[key].tolist()
        assert got[0] is True
        assert got[1] is False
        assert all(v is pd.NA for v in got[2:]), (key, got)


def test_order_gate_flag_missing_key_is_na() -> None:
    df = build_order_gate_trend([{"date": "2026-12-01", "route": ROUTE_MORNING}])
    for key in FLAG_COLUMNS + GATE_FLAG_COLUMNS:
        assert df[key].iloc[0] is pd.NA


def test_rule_zero_qty_sized_qty_reads_numbers_only() -> None:
    items = [{"symbol": f"S{i}", "sized_qty": value} for i, value in enumerate(VALUES)]
    days = to_zero_qty_days([{"date": "2026-12-01", "zero_qty_symbols": items}])
    got = [row.sized_qty for row in days[0].rows]
    assert got == [None, None, None, 1, 0, None, 3, 2, 7]
    assert all(type(v) is int for v in got if v is not None)
