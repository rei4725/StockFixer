"""採点のまだデータなしの行を model_name・銘柄・予想ごとにまとめる表（#3043）のテスト。"""

import json
import logging
import sys

import pandas as pd

from src.reporting.accuracy_skip_symbol_days import (
    ACCURACY_SKIP_SYMBOL_DAYS_COLUMNS,
    build_accuracy_skip_symbol_days,
    format_accuracy_skip_symbol_days_csv,
    format_accuracy_skip_symbol_days_markdown,
    load_accuracy_skip_symbol_days,
)


def _row(market, symbol, predicted_at, last_bar_date) -> dict:
    return {
        "market": market,
        "symbol": symbol,
        "predicted_at": predicted_at,
        "last_bar_date": last_bar_date,
    }


def _write(path, record) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


def _rows(df) -> dict:
    return {
        (r["model_name"], r["market"], r["symbol"], r["predicted_at"]): (
            r["days"],
            r["first_date"],
            r["last_date"],
            None if pd.isna(r["last_bar_date"]) else r["last_bar_date"],
        )
        for _, r in df.iterrows()
    }


def _write_days(tmp_path) -> None:
    # HOLX は2日とも載り、last_bar_date は後の日の値が残る。AES は 12-10 だけ
    _write(
        tmp_path / "2026-12-10_production.json",
        {
            "date": "2026-12-10",
            "model_name": "production",
            "no_future_rows": [
                _row("us", "HOLX", "2026-10-01T00:00:00+00:00", "2026-02-03"),
                _row("us", "AES", "2026-12-09T00:00:00+00:00", "2026-12-08"),
            ],
        },
    )
    _write(
        tmp_path / "2026-12-11_production.json",
        {
            "date": "2026-12-11",
            "model_name": "production",
            "no_future_rows": [
                _row("us", "HOLX", "2026-10-01T00:00:00+00:00", "2026-02-04"),
            ],
        },
    )
    _write(
        tmp_path / "2026-12-11_challenger.json",
        {
            "date": "2026-12-11",
            "model_name": "challenger",
            "no_future_rows": [
                _row("us", "KVUE", "2026-11-01T00:00:00+00:00", "2026-10-30"),
            ],
        },
    )


def test_two_days_give_days_first_last_and_last_bar_date(tmp_path):
    _write_days(tmp_path)
    df = load_accuracy_skip_symbol_days(str(tmp_path))

    assert list(df.columns) == ACCURACY_SKIP_SYMBOL_DAYS_COLUMNS
    assert _rows(df) == {
        ("production", "us", "HOLX", "2026-10-01T00:00:00+00:00"): (
            2,
            "2026-12-10",
            "2026-12-11",
            "2026-02-04",
        ),
        ("production", "us", "AES", "2026-12-09T00:00:00+00:00"): (
            1,
            "2026-12-10",
            "2026-12-10",
            "2026-12-08",
        ),
        ("challenger", "us", "KVUE", "2026-11-01T00:00:00+00:00"): (
            1,
            "2026-12-11",
            "2026-12-11",
            "2026-10-30",
        ),
    }
    # model_name・market・symbol・predicted_at の順に並ぶ
    assert list(zip(df["model_name"], df["symbol"])) == [
        ("challenger", "KVUE"),
        ("production", "AES"),
        ("production", "HOLX"),
    ]
    assert df["days"].dtype == "int64"


def test_bad_records_and_items_are_skipped_and_same_day_counts_once():
    good = _row("jp", "5202", "2026-09-23T00:00:00+00:00", "2026-09-22")
    records = [
        ("2026-12-09", "production", {"date": "2026-12-09"}),  # 鍵が無い（古い形）
        ("2026-12-09", "challenger", {"no_future_rows": None}),
        ("2026-12-10", "production", {"no_future_rows": {"symbol": "5202"}}),  # 一覧でない
        (
            "2026-12-11",
            "production",
            {
                "no_future_rows": [
                    good,
                    dict(good, last_bar_date="2026-09-24"),  # 同じ日に同じ組が2度
                    "5202",  # dict でない
                    42,
                    None,
                    {"market": "jp", "predicted_at": "2026-09-23T00:00:00+00:00"},
                    {"market": "jp", "symbol": None},
                    {"market": "jp", "symbol": ""},
                ]
            },
        ),
    ]
    df = build_accuracy_skip_symbol_days(records)
    assert _rows(df) == {
        ("production", "jp", "5202", "2026-09-23T00:00:00+00:00"): (
            1,
            "2026-12-11",
            "2026-12-11",
            "2026-09-24",
        ),
    }


def test_missing_market_or_predicted_at_is_null():
    records = [("2026-12-11", "production", {"no_future_rows": [{"symbol": "DAY"}]})]
    df = build_accuracy_skip_symbol_days(records)
    row = df.iloc[0]
    assert row["symbol"] == "DAY" and row["days"] == 1
    assert pd.isna(row["market"]) and pd.isna(row["predicted_at"])
    assert pd.isna(row["last_bar_date"])


def test_model_filter_and_tail(tmp_path):
    _write_days(tmp_path)
    df = load_accuracy_skip_symbol_days(str(tmp_path), model_name="production", tail=1)
    assert _rows(df) == {
        ("production", "us", "HOLX", "2026-10-01T00:00:00+00:00"): (
            1,
            "2026-12-11",
            "2026-12-11",
            "2026-02-04",
        ),
    }
    assert load_accuracy_skip_symbol_days(str(tmp_path), tail=0).empty


def test_broken_json_is_skipped_with_warning(tmp_path, caplog):
    _write_days(tmp_path)
    (tmp_path / "2026-12-12_production.json").write_text("{not json", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        df = load_accuracy_skip_symbol_days(str(tmp_path))

    assert any(r.levelno == logging.WARNING for r in caplog.records)
    assert len(df) == 3


def test_no_rows_gives_data_nashi(tmp_path):
    df = load_accuracy_skip_symbol_days(str(tmp_path / "missing"))
    assert df.empty and list(df.columns) == ACCURACY_SKIP_SYMBOL_DAYS_COLUMNS
    assert format_accuracy_skip_symbol_days_markdown(df) == "データなし"

    df = build_accuracy_skip_symbol_days([("2026-12-11", "production", {"no_future_rows": []})])
    assert df.empty
    assert format_accuracy_skip_symbol_days_markdown(df) == "データなし"


def test_formats():
    records = [("2026-12-11", "production", {"no_future_rows": [{"symbol": "DAY"}]})]
    df = build_accuracy_skip_symbol_days(records)
    csv_lines = format_accuracy_skip_symbol_days_csv(df).splitlines()
    assert csv_lines[0].split(",") == ACCURACY_SKIP_SYMBOL_DAYS_COLUMNS
    assert csv_lines[1] == "production,null,DAY,null,1,2026-12-11,2026-12-11,null"
    assert "| production | null | DAY | null | 1 | 2026-12-11 | 2026-12-11 | null |" in (
        format_accuracy_skip_symbol_days_markdown(df)
    )


def test_cli_markdown_and_csv(tmp_path, monkeypatch, capsys):
    import run_accuracy_skip_symbol_days as cli

    _write_days(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_accuracy_skip_symbol_days.py", "--dir", str(tmp_path)])
    cli.main()
    text = capsys.readouterr().out
    assert (
        "| production | us | HOLX | 2026-10-01T00:00:00+00:00 | 2 | 2026-12-10 | 2026-12-11 |"
        " 2026-02-04 |"
    ) in text
    assert text.endswith("\n")

    out = tmp_path / "out" / "symbols.csv"
    out.parent.mkdir()
    argv = ["run_accuracy_skip_symbol_days.py", "--dir", str(tmp_path), "--model", "production"]
    argv += ["--tail", "1", "--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert capsys.readouterr().out == ""
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == ACCURACY_SKIP_SYMBOL_DAYS_COLUMNS
    assert lines[1:] == [
        "production,us,HOLX,2026-10-01T00:00:00+00:00,1,2026-12-11,2026-12-11,2026-02-04"
    ]
