"""決算日の取り直しの記録の流れの表（#2910）のテスト。"""

import json
import logging
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from src.market_data.event_calendar import EarningsRefreshResult
from src.orchestration.jobs.earnings_calendar_record import write_earnings_calendar_record
from src.reporting.earnings_calendar_trend import (
    COLUMNS,
    format_earnings_calendar_csv,
    format_earnings_calendar_markdown,
    load_earnings_calendar_trend,
)

JST = ZoneInfo("Asia/Tokyo")


def _write_runs(tmp_path) -> None:
    # 書く側の関数で形を作る。同じ日の2回と、段ごと落ちた回
    write_earnings_calendar_record(
        EarningsRefreshResult(targets=5, saved=3, empty=["7203", "6758"], failed=[]),
        out_dir=str(tmp_path),
        now=datetime(2026, 12, 9, 7, 0, 0, 123456, tzinfo=JST),
    )
    write_earnings_calendar_record(
        EarningsRefreshResult(targets=5, saved=4, empty=[], failed=["9984"]),
        out_dir=str(tmp_path),
        now=datetime(2026, 12, 9, 19, 30, 0, 1, tzinfo=JST),
    )
    write_earnings_calendar_record(
        None,
        error="RuntimeError: db down",
        out_dir=str(tmp_path),
        now=datetime(2026, 12, 8, 7, 0, tzinfo=JST),
    )


def test_same_day_two_runs_are_two_rows_and_failed_stage_is_null(tmp_path):
    _write_runs(tmp_path)
    df = load_earnings_calendar_trend(str(tmp_path))

    assert list(df.columns) == COLUMNS
    assert list(df["date"]) == ["2026-12-08", "2026-12-09", "2026-12-09"]
    assert df.iloc[1]["run_at_jst"] == "2026-12-09T07:00:00.123456+09:00"
    assert df.iloc[2]["run_at_jst"] == "2026-12-09T19:30:00.000001+09:00"

    first = df.iloc[1]
    assert (first["targets"], first["saved"]) == (5, 3)
    assert (first["empty_count"], first["failed_count"]) == (2, 0)
    assert first["empty_symbols"] == "7203;6758"
    assert first["failed_symbols"] == ""
    assert pd.isna(first["error"])
    second = df.iloc[2]
    assert second["failed_symbols"] == "9984"
    assert second["empty_symbols"] == ""

    # 段ごと落ちた回は、数を 0 でなく欠けにし、error を出す
    broken = df.iloc[0]
    for column in ["targets", "saved", "empty_count", "failed_count"]:
        assert pd.isna(broken[column]), column
    assert pd.isna(broken["empty_symbols"]) and pd.isna(broken["failed_symbols"])
    assert broken["error"] == "RuntimeError: db down"


def test_non_string_failed_items_and_wrong_types(tmp_path):
    record = {
        "date": "2026-12-10",
        "run_at_jst": "2026-12-10T07:00:00+09:00",
        "targets": "5",
        "saved": 2.0,
        "empty_count": True,
        "empty": "7203",
        "failed_count": 3,
        "failed": [{"symbol": "9984", "error": "x"}, 1234, None],
        "error": 1,
    }
    (tmp_path / "2026-12-10_070000_000000.json").write_text(json.dumps(record), encoding="utf-8")

    df = load_earnings_calendar_trend(str(tmp_path))

    row = df.iloc[0]
    for column in ["targets", "saved", "empty_count", "empty_symbols", "error"]:
        assert pd.isna(row[column]), column
    assert row["failed_count"] == 3
    assert row["failed_symbols"] == "9984;1234;null"


def test_date_falls_back_to_file_name(tmp_path):
    (tmp_path / "2026-12-11_070000_000000.json").write_text(json.dumps({}), encoding="utf-8")
    df = load_earnings_calendar_trend(str(tmp_path))
    assert list(df["date"]) == ["2026-12-11"]
    assert pd.isna(df.iloc[0]["run_at_jst"])


def test_skips_wrong_names_and_broken_json_with_warning(tmp_path, caplog):
    _write_runs(tmp_path)
    (tmp_path / "2026-12-07_070000_000000.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-12-06_070000_000000.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "2026-12-05.json").write_text(json.dumps({"targets": 1}), encoding="utf-8")
    (tmp_path / "latest.json").write_text(json.dumps({"targets": 1}), encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        df = load_earnings_calendar_trend(str(tmp_path))

    assert list(df["date"]) == ["2026-12-08", "2026-12-09", "2026-12-09"]
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("2026-12-07_070000_000000.json" in m for m in messages)
    assert any("2026-12-06_070000_000000.json" in m for m in messages)
    assert any("2026-12-05.json" in m for m in messages)
    assert any("latest.json" in m for m in messages)


def test_missing_dir_is_empty_table(tmp_path):
    empty = load_earnings_calendar_trend(str(tmp_path / "missing"))
    assert list(empty.columns) == COLUMNS
    assert len(empty) == 0
    assert format_earnings_calendar_markdown(empty) == "データなし"


def test_markdown_and_csv_output(tmp_path):
    _write_runs(tmp_path)
    df = load_earnings_calendar_trend(str(tmp_path))

    csv_lines = format_earnings_calendar_csv(df).splitlines()
    assert csv_lines[0].split(",") == COLUMNS
    assert csv_lines[1] == (
        "2026-12-08,2026-12-08T07:00:00+09:00,null,null,null,null,null,null,RuntimeError: db down"
    )
    assert csv_lines[2] == "2026-12-09,2026-12-09T07:00:00.123456+09:00,5,3,2,0,7203;6758,,null"
    markdown = format_earnings_calendar_markdown(df)
    assert "| 2026-12-09 | 2026-12-09T19:30:00.000001+09:00 | 5 | 4 | 0 | 1 |  | 9984 | null |" in (
        markdown
    )


def test_cli_markdown_csv_and_tail(tmp_path, monkeypatch, capsys):
    import run_earnings_calendar_trend as cli

    _write_runs(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_earnings_calendar_trend.py", "--dir", str(tmp_path)])
    cli.main()
    text = capsys.readouterr().out
    assert text.startswith("| date | run_at_jst | targets | saved |")
    assert text.count("| 2026-12-09 |") == 2 and "| 2026-12-08 |" in text
    assert text.endswith("\n")

    out = tmp_path / "out" / "trend.csv"
    out.parent.mkdir()
    argv = ["run_earnings_calendar_trend.py", "--dir", str(tmp_path), "--tail", "1"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert lines[1].startswith("2026-12-09,2026-12-09T19:30:00.000001+09:00,5,4,0,1,,9984,")


def test_cli_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    import run_earnings_calendar_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_earnings_calendar_trend.py", "--dir", str(tmp_path)])
    cli.main()
    assert capsys.readouterr().out == "データなし\n"
