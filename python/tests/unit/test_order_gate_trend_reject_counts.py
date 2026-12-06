"""流れの表の zero_qty_count・sl_tp_rejected_count・order_rejected_count・
order_exception_count の列のテスト（#2705）。

どれかの記録に鍵があるときだけ、order_failure_count の後ろ（表の右端）に Int64 の列として置く。
鍵の無い記録（古い日・片方の道に無い鍵）は欠けにして 0 と分ける。
"""

import pandas as pd

from src.reporting.order_gate_trend import (
    ORDER_FAILURE_COLUMN,
    REJECT_COUNT_COLUMNS,
    ROUTE_MORNING,
    ROUTE_RULE,
    build_order_gate_trend,
)

_COLUMNS = [
    "zero_qty_count",
    "sl_tp_rejected_count",
    "order_rejected_count",
    "order_exception_count",
]


def _record(day, route, **extra):
    record = {"date": day, "route": route, "market": "jp", "mode": "paper", "buy_orders": 0}
    record.update(extra)
    return record


def _at(df, day, route):
    rows = df[(df["date"] == day) & (df["route"] == route)]
    assert len(rows) == 1
    return rows.iloc[0]


def _mixed_records():
    return [
        # 新しい 8:50 の記録（4つの鍵と order_failure_count がある）
        _record(
            "2026-12-04",
            ROUTE_MORNING,
            errors=3,
            order_failure_count=3,
            zero_qty_count=2,
            sl_tp_rejected_count=1,
            order_rejected_count=0,
            order_exception_count=2,
        ),
        # 16:30 の記録は zero_qty_count だけ
        _record("2026-12-04", ROUTE_RULE, errors=0, zero_qty_count=5),
        # 古い 8:50 の記録（鍵が無い）
        _record("2026-12-03", ROUTE_MORNING, errors=1),
        # 古い 16:30 の記録（鍵が無い）
        _record("2026-12-03", ROUTE_RULE, errors=0),
    ]


def test_column_names_are_exported_in_order():
    assert list(REJECT_COUNT_COLUMNS) == _COLUMNS


def test_reject_count_columns_values_nulls_and_position():
    df = build_order_gate_trend(_mixed_records())
    assert list(df.columns[-4:]) == _COLUMNS
    assert df.columns[-5] == ORDER_FAILURE_COLUMN
    for column in _COLUMNS:
        assert str(df[column].dtype) == "Int64"
    morning = _at(df, "2026-12-04", ROUTE_MORNING)
    assert int(morning["zero_qty_count"]) == 2
    assert int(morning["sl_tp_rejected_count"]) == 1
    assert int(morning["order_rejected_count"]) == 0
    assert int(morning["order_exception_count"]) == 2
    rule = _at(df, "2026-12-04", ROUTE_RULE)
    assert int(rule["zero_qty_count"]) == 5
    for column in _COLUMNS[1:]:
        assert pd.isna(rule[column])
    for route in (ROUTE_MORNING, ROUTE_RULE):
        old = _at(df, "2026-12-03", route)
        for column in _COLUMNS:
            assert pd.isna(old[column])


def test_null_value_is_missing_not_zero():
    df = build_order_gate_trend([_record("2026-12-04", ROUTE_MORNING, order_rejected_count=None)])
    assert list(df.columns[-1:]) == ["order_rejected_count"]
    assert pd.isna(_at(df, "2026-12-04", ROUTE_MORNING)["order_rejected_count"])


def test_only_columns_with_a_key_are_added():
    records = [_record("2026-12-04", ROUTE_RULE, zero_qty_count=0)]
    df = build_order_gate_trend(records)
    assert df.columns[-1] == "zero_qty_count"
    assert int(_at(df, "2026-12-04", ROUTE_RULE)["zero_qty_count"]) == 0
    for column in _COLUMNS[1:]:
        assert column not in df.columns


def test_no_key_in_any_record_keeps_table_unchanged():
    records = _mixed_records()
    df = build_order_gate_trend(records)
    stripped = [{k: v for k, v in r.items() if k not in _COLUMNS} for r in records]
    without = build_order_gate_trend(stripped)
    for column in _COLUMNS:
        assert column not in without.columns
    assert without.columns[-1] == ORDER_FAILURE_COLUMN
    assert list(df.columns[:-4]) == list(without.columns)
    pd.testing.assert_frame_equal(df[list(without.columns)], without)
