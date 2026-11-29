"""流れの表の連続損失の数と上限の列のテスト（#2240）。"""

import pandas as pd

from src.reporting.order_gate_trend import (
    ROUTE_MORNING,
    ROUTE_RULE,
    build_order_gate_trend,
    format_order_gate_csv,
)

_CONSECUTIVE = ["consecutive_losses", "consecutive_loss_limit"]


def _record(day, route, **extra):
    record = {"date": day, "route": route, "market": "jp", "mode": "paper", "buy_orders": 0}
    record.update(extra)
    return record


def _records():
    return [
        _record("2026-11-12", ROUTE_MORNING),
        _record("2026-11-12", ROUTE_RULE, consecutive_losses=2, consecutive_loss_limit=5),
        # 古い 16:30 の記録（鍵が無い）
        _record("2026-11-11", ROUTE_RULE),
        # 値が null の記録
        _record("2026-11-13", ROUTE_RULE, consecutive_losses=None, consecutive_loss_limit=None),
        _record("2026-11-14", ROUTE_RULE, consecutive_losses=0, consecutive_loss_limit=5),
    ]


def _at(df, day, route):
    rows = df[(df["date"] == day) & (df["route"] == route)]
    assert len(rows) == 1
    return rows.iloc[0]


def test_consecutive_columns_at_right_end():
    df = build_order_gate_trend(_records())
    assert list(df.columns[-2:]) == _CONSECUTIVE
    without = build_order_gate_trend(
        [{k: v for k, v in r.items() if k not in _CONSECUTIVE} for r in _records()]
    )
    assert list(df.columns[:-2]) == list(without.columns)
    pd.testing.assert_frame_equal(df[list(without.columns)], without)
    for column in _CONSECUTIVE:
        assert str(df[column].dtype) == "Int64"


def test_consecutive_values_and_missing():
    df = build_order_gate_trend(_records())
    rule = _at(df, "2026-11-12", ROUTE_RULE)
    assert rule["consecutive_losses"] == 2
    assert rule["consecutive_loss_limit"] == 5
    zero = _at(df, "2026-11-14", ROUTE_RULE)
    assert zero["consecutive_losses"] == 0
    for day, route in (
        ("2026-11-12", ROUTE_MORNING),
        ("2026-11-11", ROUTE_RULE),
        ("2026-11-13", ROUTE_RULE),
    ):
        row = _at(df, day, route)
        for column in _CONSECUTIVE:
            assert pd.isna(row[column]), (day, route, column)

    lines = format_order_gate_csv(df).splitlines()
    header = lines[0].split(",")
    index = header.index("consecutive_losses")
    values = {
        (cells[0], cells[1]): cells[index] for cells in (line.split(",") for line in lines[1:])
    }
    assert values[("2026-11-12", ROUTE_RULE)] == "2"
    assert values[("2026-11-14", ROUTE_RULE)] == "0"
    assert values[("2026-11-12", ROUTE_MORNING)] == "null"
    assert values[("2026-11-11", ROUTE_RULE)] == "null"
    assert values[("2026-11-13", ROUTE_RULE)] == "null"
