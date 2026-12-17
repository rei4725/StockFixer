"""流れの表の VIX と縮めの倍率の列のテスト（#3501）。"""

import pandas as pd

from src.reporting.order_gate_trend import (
    _BASE_COLUMNS,
    _GATE_COLUMNS,
    ROUTE_MORNING,
    ROUTE_RULE,
    build_order_gate_trend,
    format_order_gate_csv,
)

_VIX = ["vix", "vix_scale"]
_DD = ["dd_ratio", "dd_scale"]


def _record(day, route, **extra):
    record = {"date": day, "route": route, "market": "jp", "mode": "paper", "buy_orders": 0}
    record.update(extra)
    return record


def _records():
    return [
        _record("2026-12-17", ROUTE_MORNING, dd_ratio=0.1, dd_scale=1.0, vix=23.77, vix_scale=1.0),
        _record("2026-12-16", ROUTE_MORNING, dd_ratio=0.2, dd_scale=0.5, vix=31.5, vix_scale=0.5),
        # 16:30 の記録で鍵のあるもの
        _record("2026-12-16", ROUTE_RULE, vix=24.61, vix_scale=1.0),
        # 値が null の 8:50 の記録
        _record(
            "2026-12-15", ROUTE_MORNING, dd_ratio=None, dd_scale=None, vix=None, vix_scale=None
        ),
        # 鍵の無い 16:30 の記録
        _record("2026-12-15", ROUTE_RULE),
        # 数でない値・bool は欠け
        _record("2026-12-14", ROUTE_MORNING, vix="high", vix_scale=True),
    ]


def _without_vix():
    return [{k: v for k, v in r.items() if k not in _VIX} for r in _records()]


def _at(df, day, route):
    rows = df[(df["date"] == day) & (df["route"] == route)]
    assert len(rows) == 1
    return rows.iloc[0]


def test_vix_columns_values_and_missing():
    df = build_order_gate_trend(_records())
    for column in _VIX:
        assert str(df[column].dtype) == "Float64"
    morning = _at(df, "2026-12-17", ROUTE_MORNING)
    assert morning["vix"] == 23.77
    assert morning["vix_scale"] == 1.0
    shrunk = _at(df, "2026-12-16", ROUTE_MORNING)
    assert shrunk["vix"] == 31.5
    assert shrunk["vix_scale"] == 0.5
    rule = _at(df, "2026-12-16", ROUTE_RULE)
    assert rule["vix"] == 24.61
    assert rule["vix_scale"] == 1.0
    for day, route in (
        ("2026-12-15", ROUTE_MORNING),
        ("2026-12-15", ROUTE_RULE),
        ("2026-12-14", ROUTE_MORNING),
    ):
        row = _at(df, day, route)
        for column in _VIX:
            assert pd.isna(row[column]), (day, route, column)


def test_vix_columns_right_of_dd_and_drop_equals_without():
    df = build_order_gate_trend(_records())
    assert list(df.columns[-4:]) == _DD + _VIX
    without = build_order_gate_trend(_without_vix())
    assert list(df.columns[:-2]) == list(without.columns)
    pd.testing.assert_frame_equal(df.drop(columns=_VIX), without)


def test_no_vix_columns_when_no_record_has_keys():
    records = [{k: v for k, v in r.items() if k not in _VIX + _DD} for r in _records()]
    df = build_order_gate_trend(records)
    for column in _VIX:
        assert column not in df.columns
    assert list(df.columns) == _BASE_COLUMNS + _GATE_COLUMNS


def test_vix_missing_is_null_in_csv():
    df = build_order_gate_trend(_records())
    lines = format_order_gate_csv(df).splitlines()
    header = lines[0].split(",")
    vix = header.index("vix")
    scale = header.index("vix_scale")
    cells = {(c[0], c[1]): (c[vix], c[scale]) for c in (line.split(",") for line in lines[1:])}
    assert cells[("2026-12-17", ROUTE_MORNING)] == ("23.77", "1.0")
    assert cells[("2026-12-16", ROUTE_RULE)] == ("24.61", "1.0")
    assert cells[("2026-12-15", ROUTE_MORNING)] == ("null", "null")
    assert cells[("2026-12-15", ROUTE_RULE)] == ("null", "null")
    assert cells[("2026-12-14", ROUTE_MORNING)] == ("null", "null")
