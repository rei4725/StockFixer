"""流れの表の params_unreadable_reason の有無の列のテスト（#2404）。"""

import json
import sys

import pandas as pd

from src.reporting.order_gate_trend import (
    ROUTE_MORNING,
    ROUTE_RULE,
    build_order_gate_trend,
    format_order_gate_csv,
)

_COLUMN = "params_unreadable_reason"
_TEXT = "optimal_params.json を読めない銘柄 3件、先頭 7203"


def _record(day, route, **extra):
    record = {"date": day, "route": route, "market": "jp", "mode": "paper", "buy_orders": 0}
    record.update(extra)
    return record


def _records():
    return [
        _record("2026-11-27", ROUTE_MORNING, params_unreadable_reason=None),
        _record("2026-11-28", ROUTE_MORNING, params_unreadable_reason=_TEXT, errors=1),
        # 古い 8:50 の記録（鍵が無い）
        _record("2026-11-26", ROUTE_MORNING),
        # 16:30 の記録には鍵が無い
        _record("2026-11-27", ROUTE_RULE),
    ]


def _at(df, day, route):
    rows = df[(df["date"] == day) & (df["route"] == route)]
    assert len(rows) == 1
    return rows.iloc[0]


def test_params_unreadable_column_at_right_end():
    df = build_order_gate_trend(_records())
    assert df.columns[-1] == _COLUMN
    assert str(df[_COLUMN].dtype) == "boolean"
    without = build_order_gate_trend(
        [{k: v for k, v in r.items() if k != _COLUMN} for r in _records()]
    )
    assert _COLUMN not in without.columns
    assert list(df.columns[:-1]) == list(without.columns)
    pd.testing.assert_frame_equal(df[list(without.columns)], without)


def test_params_unreadable_values_and_missing():
    df = build_order_gate_trend(_records())
    assert bool(_at(df, "2026-11-28", ROUTE_MORNING)[_COLUMN]) is True
    assert bool(_at(df, "2026-11-27", ROUTE_MORNING)[_COLUMN]) is False
    assert pd.isna(_at(df, "2026-11-26", ROUTE_MORNING)[_COLUMN])
    assert pd.isna(_at(df, "2026-11-27", ROUTE_RULE)[_COLUMN])

    lines = format_order_gate_csv(df).splitlines()
    header = lines[0].split(",")
    index = header.index(_COLUMN)
    values = {
        (cells[0], cells[1]): cells[index] for cells in (line.split(",") for line in lines[1:])
    }
    assert values[("2026-11-28", ROUTE_MORNING)] == "True"
    assert values[("2026-11-27", ROUTE_MORNING)] == "False"
    assert values[("2026-11-26", ROUTE_MORNING)] == "null"
    assert values[("2026-11-27", ROUTE_RULE)] == "null"


def test_cli_markdown_shows_params_unreadable_column(tmp_path, monkeypatch, capsys):
    import run_order_gate_trend as cli

    morning = {"date": "2026-11-28", "market": "jp", "mode": "paper", "errors": 1}
    morning["params_unreadable_reason"] = _TEXT
    (tmp_path / "2026-11-28.json").write_text(json.dumps(morning), encoding="utf-8")
    rule_dir = tmp_path / "rule"
    rule_dir.mkdir()
    rule = {"date": "2026-11-28", "market": "jp", "errors": 0}
    (rule_dir / "2026-11-28.json").write_text(json.dumps(rule), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_order_gate_trend.py", "--dir", str(tmp_path)])
    cli.main()
    lines = capsys.readouterr().out.splitlines()
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    assert header[-1] == _COLUMN
    cells = [[c.strip() for c in line.strip("|").split("|")] for line in lines[2:]]
    assert [(row[1], row[-1]) for row in cells] == [("0850", "True"), ("1630", "null")]
