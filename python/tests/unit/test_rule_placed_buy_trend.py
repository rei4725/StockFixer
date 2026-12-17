"""16:30 のルールの記録の placed_buy_symbols を読み返す表のテスト（#3518）。"""

import json
import logging
import sys

import pandas as pd
import run_rule_placed_buy_trend

from src.reporting.rule_placed_buy_trend import (
    DAILY_COLUMNS,
    KEY_LIST,
    KEY_MISSING,
    KEY_NULL,
    LIMIT_BUDGET_CAP,
    LIMIT_SIZED,
    SUMMARY_COLUMNS,
    build_placed_buy_rows,
    build_placed_buy_summary,
    format_placed_buy_csv,
    format_placed_buy_markdown,
    load_placed_buy_days,
    tail_days,
    to_placed_buy_days,
)


def _buy(symbol, price=1500.0, sized_qty=100, budget_cap_qty=None, qty=100):
    return {
        "symbol": symbol,
        "price": price,
        "sized_qty": sized_qty,
        "budget_cap_qty": budget_cap_qty,
        "qty": qty,
    }


_MISSING = object()


def _rule(day, placed=_MISSING, dd_scale=1.0, vix_scale=1.0, **overrides):
    record = {
        "date": day,
        "market": "jp",
        "allow_new_buys": True,
        "dd_scale": dd_scale,
        "vix_scale": vix_scale,
        "buy_orders": 0,
    }
    if placed is not _MISSING:
        record["placed_buy_symbols"] = placed
    record.update(overrides)
    return record


def _write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_row_table_columns_and_values():
    records = [_rule("2026-12-17", [_buy("7261", 1200.0, 1000, 100, 100)], 0.8, 0.9)]

    df = build_placed_buy_rows(to_placed_buy_days(records))

    assert list(df.columns) == list(DAILY_COLUMNS)
    row = df.iloc[0]
    assert row["date"] == "2026-12-17"
    assert row["symbol"] == "7261"
    assert row["price"] == 1200.0
    assert row["sized_qty"] == 1000
    assert row["budget_cap_qty"] == 100
    assert row["qty"] == 100
    assert row["dd_scale"] == 0.8
    assert row["vix_scale"] == 0.9
    assert row["limited_by"] == LIMIT_BUDGET_CAP


def test_limit_mark_budget_cap_only_when_cap_cut_sized_qty():
    rows = [
        _buy("1001", sized_qty=1000, budget_cap_qty=100, qty=100),
        _buy("1002", sized_qty=200, budget_cap_qty=500, qty=200),
        _buy("1003", sized_qty=300, budget_cap_qty=300, qty=300),
    ]

    df = build_placed_buy_rows(to_placed_buy_days([_rule("2026-12-17", rows)]))

    by_symbol = df.set_index("symbol")
    assert by_symbol.loc["1001", "limited_by"] == LIMIT_BUDGET_CAP
    assert by_symbol.loc["1002", "limited_by"] == LIMIT_SIZED
    assert by_symbol.loc["1003", "limited_by"] == LIMIT_SIZED


def test_null_budget_cap_qty_row():
    rows = [_buy("2002", sized_qty=300, budget_cap_qty=None, qty=300)]

    df = build_placed_buy_rows(to_placed_buy_days([_rule("2026-12-17", rows)]))

    assert pd.isna(df.iloc[0]["budget_cap_qty"])
    assert df.iloc[0]["limited_by"] == LIMIT_SIZED
    assert "null" in format_placed_buy_csv(df).splitlines()[1]


def test_missing_null_and_empty_key_are_told_apart():
    records = [
        _rule("2026-12-15"),
        _rule("2026-12-16", None),
        _rule("2026-12-17", []),
        _rule("2026-12-18", [_buy("7261", 1200.0, 1000, 100, 100), _buy("7203")]),
    ]

    days = to_placed_buy_days(records)
    rows = build_placed_buy_rows(days)
    summary = build_placed_buy_summary(days).set_index("date")

    assert list(rows["date"]) == ["2026-12-18", "2026-12-18"]
    assert list(summary.columns) == [c for c in SUMMARY_COLUMNS if c != "date"]
    assert summary.loc["2026-12-15", "key_status"] == KEY_MISSING
    assert summary.loc["2026-12-16", "key_status"] == KEY_NULL
    assert summary.loc["2026-12-17", "key_status"] == KEY_LIST
    assert pd.isna(summary.loc["2026-12-15", "placed"])
    assert pd.isna(summary.loc["2026-12-16", "placed"])
    assert summary.loc["2026-12-17", "placed"] == 0
    assert summary.loc["2026-12-17", "budget_capped"] == 0
    assert summary.loc["2026-12-17", "sized_qty_sum"] == 0
    assert summary.loc["2026-12-18", "placed"] == 2
    assert summary.loc["2026-12-18", "budget_capped"] == 1
    assert summary.loc["2026-12-18", "sized_qty_sum"] == 1100
    assert summary.loc["2026-12-18", "qty_sum"] == 200


def test_bad_rows_and_values_are_skipped_or_null():
    rows = ["not a dict", {"price": 1.0}, {"symbol": "5019", "price": "x", "qty": True}]

    df = build_placed_buy_rows(to_placed_buy_days([_rule("2026-12-17", rows)]))

    assert list(df["symbol"]) == ["5019"]
    assert pd.isna(df.iloc[0]["price"])
    assert pd.isna(df.iloc[0]["qty"])
    assert pd.isna(df.iloc[0]["limited_by"])


def test_broken_json_is_skipped_with_warning(tmp_path, caplog):
    (tmp_path / "2026-12-15.json").write_text("{not json", encoding="utf-8")
    _write(tmp_path / "2026-12-16.json", ["not", "a", "dict"])
    _write(tmp_path / "2026-12-17.json", _rule("2026-12-17", [_buy("7261")]))

    with caplog.at_level(logging.WARNING):
        days = load_placed_buy_days(str(tmp_path))

    assert [d.date for d in days] == ["2026-12-17"]
    assert "読めず飛ばす" in caplog.text
    assert "形が違う" in caplog.text


def _cli_dir(tmp_path):
    rule_dir = tmp_path / "rule"
    rule_dir.mkdir()
    _write(rule_dir / "2026-12-16.json", _rule("2026-12-16"))
    _write(
        rule_dir / "2026-12-17.json",
        _rule("2026-12-17", [_buy("7261", 1200.0, 1000, 100, 100)], 0.8, 0.9),
    )
    return rule_dir


def _run_cli(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["run_rule_placed_buy_trend.py", *args])
    run_rule_placed_buy_trend.main()
    return capsys.readouterr().out


def test_cli_reads_dir_and_prints_rows(tmp_path, monkeypatch, capsys):
    rule_dir = _cli_dir(tmp_path)

    out = _run_cli(monkeypatch, capsys, "--dir", str(rule_dir))

    assert (
        out
        == format_placed_buy_markdown(build_placed_buy_rows(load_placed_buy_days(str(rule_dir))))
        + "\n"
    )
    lines = out.splitlines()
    assert lines[0].startswith("| date | symbol | price | sized_qty | budget_cap_qty | qty |")
    assert sum(line.startswith("| 2026-12-17 | 7261 |") for line in lines) == 1
    assert LIMIT_BUDGET_CAP in out


def test_cli_summary_csv_and_tail(tmp_path, monkeypatch, capsys):
    rule_dir = _cli_dir(tmp_path)

    out = _run_cli(
        monkeypatch, capsys, "--dir", str(rule_dir), "--table", "summary", "--format", "csv"
    )
    lines = out.splitlines()
    assert lines[0] == ",".join(SUMMARY_COLUMNS)
    assert lines[1].startswith(f"2026-12-16,{KEY_MISSING},")
    assert lines[2].startswith(f"2026-12-17,{KEY_LIST},0.8,0.9,1,1,1000,100")

    out = _run_cli(monkeypatch, capsys, "--dir", str(rule_dir), "--table", "summary", "--tail", "1")
    days = tail_days(load_placed_buy_days(str(rule_dir)), 1)
    assert out == format_placed_buy_markdown(build_placed_buy_summary(days)) + "\n"
    assert "2026-12-16" not in out


def test_cli_output_writes_file(tmp_path, monkeypatch, capsys):
    rule_dir = _cli_dir(tmp_path)
    dest = tmp_path / "placed.csv"

    out = _run_cli(
        monkeypatch, capsys, "--dir", str(rule_dir), "--format", "csv", "--output", str(dest)
    )

    assert out == ""
    with open(dest, encoding="utf-8", newline="") as f:
        assert f.read() == format_placed_buy_csv(
            build_placed_buy_rows(load_placed_buy_days(str(rule_dir)))
        )
