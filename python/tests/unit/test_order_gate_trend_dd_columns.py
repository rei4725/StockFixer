"""流れの表の DD の率と縮めの倍率の列のテスト（#3375）。"""

import pandas as pd

from src.reporting.order_gate_trend import (
    _BASE_COLUMNS,
    _GATE_COLUMNS,
    ROUTE_MORNING,
    ROUTE_RULE,
    build_order_gate_trend,
    format_order_gate_csv,
)

_DD = ["dd_ratio", "dd_scale"]


def _record(day, route, **extra):
    record = {"date": day, "route": route, "market": "jp", "mode": "paper", "buy_orders": 0}
    record.update(extra)
    return record


def _records():
    return [
        _record("2026-12-15", ROUTE_MORNING, dd_ratio=0.12, dd_scale=0.5),
        # 値が null の 8:50 の記録
        _record("2026-12-14", ROUTE_MORNING, dd_ratio=None, dd_scale=None),
        # 16:30 の記録は鍵が無い
        _record("2026-12-15", ROUTE_RULE, consecutive_losses=1, consecutive_loss_limit=5),
    ]


def _at(df, day, route):
    rows = df[(df["date"] == day) & (df["route"] == route)]
    assert len(rows) == 1
    return rows.iloc[0]


def test_dd_columns_at_right_end_with_values_and_missing():
    df = build_order_gate_trend(_records())
    assert list(df.columns[-2:]) == _DD
    without = build_order_gate_trend(
        [{k: v for k, v in r.items() if k not in _DD} for r in _records()]
    )
    assert list(df.columns[:-2]) == list(without.columns)
    pd.testing.assert_frame_equal(df[list(without.columns)], without)
    for column in _DD:
        assert str(df[column].dtype) == "Float64"

    morning = _at(df, "2026-12-15", ROUTE_MORNING)
    assert morning["dd_ratio"] == 0.12
    assert morning["dd_scale"] == 0.5
    for day, route in (("2026-12-14", ROUTE_MORNING), ("2026-12-15", ROUTE_RULE)):
        row = _at(df, day, route)
        for column in _DD:
            assert pd.isna(row[column]), (day, route, column)


def test_no_dd_columns_when_no_record_has_keys():
    records = [{k: v for k, v in r.items() if k not in _DD} for r in _records()]
    df = build_order_gate_trend(records)
    for column in _DD:
        assert column not in df.columns
    assert list(df.columns) == (
        _BASE_COLUMNS + _GATE_COLUMNS + ["consecutive_losses", "consecutive_loss_limit"]
    )
    with_dd = build_order_gate_trend(_records())
    pd.testing.assert_frame_equal(with_dd.drop(columns=_DD), df)


def test_dd_missing_is_null_in_csv():
    df = build_order_gate_trend(_records())
    lines = format_order_gate_csv(df).splitlines()
    header = lines[0].split(",")
    ratio = header.index("dd_ratio")
    scale = header.index("dd_scale")
    cells = {(c[0], c[1]): (c[ratio], c[scale]) for c in (line.split(",") for line in lines[1:])}
    assert cells[("2026-12-15", ROUTE_MORNING)] == ("0.12", "0.5")
    assert cells[("2026-12-14", ROUTE_MORNING)] == ("null", "null")
    assert cells[("2026-12-15", ROUTE_RULE)] == ("null", "null")
