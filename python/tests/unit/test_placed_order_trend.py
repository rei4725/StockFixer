"""8:50 の記録の placed_orders を読み返す表のテスト（#3588）。"""

import json
import sys

import pandas as pd
import run_placed_order_trend

from src.reporting.placed_order_trend import (
    DAILY_COLUMNS,
    KEY_LIST,
    KEY_MISSING,
    KEY_NULL,
    SIDE_COUNT_COLUMNS,
    SIDE_NAMES,
    SUMMARY_COLUMNS,
    build_placed_order_rows,
    build_placed_order_summary,
    format_placed_order_csv,
    format_placed_order_markdown,
    load_placed_order_days,
    tail_days,
    to_placed_order_days,
)
from src.trading.brokers.base import OrderSide


def _order(symbol, side=1, qty=100, price=1500.0, is_market=False):
    return {"symbol": symbol, "side": side, "qty": qty, "price": price, "is_market": is_market}


_MISSING = object()


def _morning(day, placed=_MISSING, dd_scale=1.0, vix_scale=1.0):
    record = {"date": day, "market": "jp", "dd_scale": dd_scale, "vix_scale": vix_scale}
    if placed is not _MISSING:
        record["placed_orders"] = placed
        record["placed_order_count"] = len(placed) if isinstance(placed, list) else 0
    return record


def _write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_side_names_match_order_side():
    assert SIDE_NAMES == {int(side): side.name for side in OrderSide}
    assert SIDE_COUNT_COLUMNS == tuple(side.name.lower() for side in OrderSide)


def test_row_table_columns_and_order():
    records = [
        _morning("2026-12-18", [_order("7203", 2, 200, 2500.0, True), _order("6758")], 0.8, 0.9),
        _morning("2026-12-17", [_order("9984", 3, 50, 9000.0)]),
    ]

    df = build_placed_order_rows(to_placed_order_days(records))

    assert list(df.columns) == list(DAILY_COLUMNS)
    assert list(zip(df["date"], df["symbol"])) == [
        ("2026-12-17", "9984"),
        ("2026-12-18", "6758"),
        ("2026-12-18", "7203"),
    ]
    row = df.iloc[2]
    assert row["side"] == "SELL"
    assert row["qty"] == 200
    assert row["price"] == 2500.0
    assert bool(row["is_market"]) is True
    assert row["dd_scale"] == 0.8
    assert row["vix_scale"] == 0.9
    assert df.iloc[0]["side"] == "SHORT"


def test_missing_null_and_empty_key_are_told_apart():
    records = [
        _morning("2026-12-15"),
        _morning("2026-12-16", None),
        _morning("2026-12-17", []),
        _morning("2026-12-18", [_order("7203", 1, 100), _order("6758", 2, 300), _order("1", 4, 5)]),
    ]

    days = to_placed_order_days(records)
    summary = build_placed_order_summary(days).set_index("date")

    assert list(summary.columns) == [c for c in SUMMARY_COLUMNS if c != "date"]
    assert summary.loc["2026-12-15", "key_status"] == KEY_MISSING
    assert summary.loc["2026-12-16", "key_status"] == KEY_NULL
    assert summary.loc["2026-12-17", "key_status"] == KEY_LIST
    for day in ("2026-12-15", "2026-12-16"):
        assert pd.isna(summary.loc[day, "placed"])
        assert pd.isna(summary.loc[day, "buy"])
        assert pd.isna(summary.loc[day, "qty_sum"])
    assert summary.loc["2026-12-17", "placed"] == 0
    assert summary.loc["2026-12-17", "buy"] == 0
    assert summary.loc["2026-12-17", "other_side"] == 0
    assert summary.loc["2026-12-17", "qty_sum"] == 0
    assert summary.loc["2026-12-18", "placed"] == 3
    assert summary.loc["2026-12-18", "buy"] == 1
    assert summary.loc["2026-12-18", "sell"] == 1
    assert summary.loc["2026-12-18", "short"] == 0
    assert summary.loc["2026-12-18", "short_cover"] == 1
    assert summary.loc["2026-12-18", "qty_sum"] == 405
    assert build_placed_order_rows(days)["date"].tolist() == ["2026-12-18"] * 3


def test_bad_rows_and_values_are_skipped_or_null():
    rows = [
        "not a dict",
        {"side": 1, "qty": 1},
        {"symbol": "", "side": 1},
        {"symbol": "5019", "side": 1, "qty": "x", "price": True, "is_market": "yes"},
    ]

    df = build_placed_order_rows(to_placed_order_days([_morning("2026-12-17", rows)]))

    assert list(df["symbol"]) == ["5019"]
    assert pd.isna(df.iloc[0]["qty"])
    assert pd.isna(df.iloc[0]["price"])
    assert pd.isna(df.iloc[0]["is_market"])
    assert "null" in format_placed_order_csv(df).splitlines()[1]


def test_unknown_side_int_is_kept_as_number_and_counted_apart():
    rows = [_order("1001", 9, 10), _order("1002", None, 20), _order("1003", "BUY", 30)]

    days = to_placed_order_days([_morning("2026-12-17", rows)])
    df = build_placed_order_rows(days).set_index("symbol")
    summary = build_placed_order_summary(days).iloc[0]

    assert df.loc["1001", "side"] == "9"
    assert pd.isna(df.loc["1002", "side"])
    assert pd.isna(df.loc["1003", "side"])
    assert summary["placed"] == 3
    assert summary["buy"] == 0
    assert summary["other_side"] == 3
    assert summary["qty_sum"] == 60


def _cli_dir(tmp_path):
    orders_dir = tmp_path / "orders"
    rule_dir = orders_dir / "rule"
    rule_dir.mkdir(parents=True)
    _write(orders_dir / "2026-12-16.json", _morning("2026-12-16"))
    _write(
        orders_dir / "2026-12-17.json",
        _morning("2026-12-17", [_order("7203", 1, 100, 2500.0, True)], 0.8, 0.9),
    )
    _write(rule_dir / "2026-12-17.json", _morning("2026-12-17", [_order("9999", 2, 1)]))
    _write(rule_dir / "2026-12-19.json", _morning("2026-12-19", [_order("8888", 1, 1)]))
    return orders_dir


def _run_cli(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["run_placed_order_trend.py", *args])
    run_placed_order_trend.main()
    return capsys.readouterr().out


def test_cli_reads_morning_dir_only_and_prints_rows(tmp_path, monkeypatch, capsys):
    orders_dir = _cli_dir(tmp_path)

    out = _run_cli(monkeypatch, capsys, "--dir", str(orders_dir))

    expected = build_placed_order_rows(load_placed_order_days(str(orders_dir)))
    assert out == format_placed_order_markdown(expected) + "\n"
    lines = out.splitlines()
    assert lines[0].startswith("| date | symbol | side | qty | price | is_market |")
    assert sum(line.startswith("| 2026-12-17 | 7203 | BUY | 100 |") for line in lines) == 1
    assert "9999" not in out
    assert "8888" not in out
    assert "2026-12-19" not in out


def test_cli_summary_csv_and_tail(tmp_path, monkeypatch, capsys):
    orders_dir = _cli_dir(tmp_path)

    out = _run_cli(
        monkeypatch, capsys, "--dir", str(orders_dir), "--table", "summary", "--format", "csv"
    )
    lines = out.splitlines()
    assert lines[0] == ",".join(SUMMARY_COLUMNS)
    assert lines[1] == f"2026-12-16,{KEY_MISSING},null,null,null,null,null,null,null"
    assert lines[2] == f"2026-12-17,{KEY_LIST},1,1,0,0,0,0,100"
    assert len(lines) == 3

    out = _run_cli(
        monkeypatch, capsys, "--dir", str(orders_dir), "--table", "summary", "--tail", "1"
    )
    days = tail_days(load_placed_order_days(str(orders_dir)), 1)
    assert out == format_placed_order_markdown(build_placed_order_summary(days)) + "\n"
    assert "2026-12-16" not in out


def test_cli_output_writes_file(tmp_path, monkeypatch, capsys):
    orders_dir = _cli_dir(tmp_path)
    dest = tmp_path / "placed.csv"

    out = _run_cli(
        monkeypatch, capsys, "--dir", str(orders_dir), "--format", "csv", "--output", str(dest)
    )

    assert out == ""
    with open(dest, encoding="utf-8", newline="") as f:
        assert f.read() == format_placed_order_csv(
            build_placed_order_rows(load_placed_order_days(str(orders_dir)))
        )
