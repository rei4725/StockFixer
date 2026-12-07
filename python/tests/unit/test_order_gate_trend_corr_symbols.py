"""流れの表の correlation_symbols の列のテスト（#2754）。

どれかの記録に鍵があるときだけ、REJECT_COUNT_COLUMNS のさらに右（表の右端）に string の列として置く。
値は銘柄を記録の順に空白でつないだ文字列、空のリストは空の文字、鍵の無い記録と null は欠け。
"""

import pandas as pd

from src.reporting.order_gate_trend import (
    CORRELATION_SYMBOLS_COLUMN,
    ROUTE_MORNING,
    ROUTE_RULE,
    build_order_gate_trend,
)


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
        _record(
            "2026-12-07",
            ROUTE_MORNING,
            order_exception_count=0,
            correlation_symbols=["9432", "6753"],
        ),
        _record("2026-12-07", ROUTE_RULE, correlation_symbols=[]),
        _record("2026-12-06", ROUTE_MORNING, correlation_symbols=None),
        _record("2026-12-06", ROUTE_RULE),
    ]


def test_column_name():
    assert CORRELATION_SYMBOLS_COLUMN == "correlation_symbols"


def test_values_for_list_empty_missing_and_null():
    df = build_order_gate_trend(_mixed_records())
    assert df.columns[-1] == "correlation_symbols"
    assert df.columns[-2] == "order_exception_count"
    assert str(df["correlation_symbols"].dtype) == "string"
    assert _at(df, "2026-12-07", ROUTE_MORNING)["correlation_symbols"] == "9432 6753"
    assert _at(df, "2026-12-07", ROUTE_RULE)["correlation_symbols"] == ""
    assert pd.isna(_at(df, "2026-12-06", ROUTE_MORNING)["correlation_symbols"])
    assert pd.isna(_at(df, "2026-12-06", ROUTE_RULE)["correlation_symbols"])


def test_no_key_in_any_record_keeps_table_unchanged():
    records = _mixed_records()
    df = build_order_gate_trend(records)
    stripped = [{k: v for k, v in r.items() if k != "correlation_symbols"} for r in records]
    without = build_order_gate_trend(stripped)
    assert "correlation_symbols" not in without.columns
    assert list(df.columns[:-1]) == list(without.columns)
    pd.testing.assert_frame_equal(df[list(without.columns)], without)
