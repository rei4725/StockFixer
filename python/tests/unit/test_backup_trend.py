"""日次の DB バックアップの記録の流れの表（#2877）のテスト。"""

import json
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.orchestration.jobs.backup_record import write_backup_record
from src.reporting.backup_trend import (
    COLUMNS,
    format_backup_csv,
    format_backup_markdown,
    load_backup_trend,
)

JST = ZoneInfo("Asia/Tokyo")


def _write_two_days(tmp_path) -> None:
    # 12-09 を先に書き、名前の順に並ぶことも見る。書く側の関数で形を作る
    write_backup_record(
        {
            "size_mb": 636.53,
            "elapsed_seconds": 125.4,
            "pruned_count": 1,
            "backup_path": "/backups/20261209_030000/stockfixer.dump",
        },
        out_dir=str(tmp_path),
        now=datetime(2026, 12, 9, 3, 2, tzinfo=JST),
    )
    write_backup_record(
        {
            "size_mb": 630.25,
            "elapsed_seconds": 120.0,
            "pruned_count": 0,
            "error": "pg_dump failed",
        },
        out_dir=str(tmp_path),
        now=datetime(2026, 12, 8, 3, 2, tzinfo=JST),
    )


def test_two_days_in_date_order_with_size_change(tmp_path):
    _write_two_days(tmp_path)
    df = load_backup_trend(str(tmp_path))

    assert list(df.columns) == COLUMNS
    assert list(df["date"]) == ["2026-12-08", "2026-12-09"]
    assert pd.isna(df.iloc[0]["size_change_mb"])
    assert df.iloc[1]["size_change_mb"] == pytest.approx(636.53 - 630.25)
    assert list(df["size_mb"]) == [630.25, 636.53]
    assert list(df["elapsed_seconds"]) == [120.0, 125.4]
    assert list(df["pruned_count"]) == [0, 1]
    assert [bool(v) for v in df["failed"]] == [True, False]
    assert pd.isna(df.iloc[0]["backup_dir"])
    assert df.iloc[1]["backup_dir"] == "20261209_030000"


def test_missing_and_wrong_type_fields_are_null_not_zero(tmp_path):
    _write_two_days(tmp_path)
    (tmp_path / "2026-12-10.json").write_text(json.dumps({"date": "2026-12-10"}), encoding="utf-8")
    wrong = {
        "size_mb": "640",
        "elapsed_seconds": True,
        "pruned_count": "2",
        "failed": 1,
        "backup_dir": 20261211,
    }
    (tmp_path / "2026-12-11.json").write_text(json.dumps(wrong), encoding="utf-8")
    (tmp_path / "2026-12-12.json").write_text(json.dumps({"size_mb": 650.0}), encoding="utf-8")

    df = load_backup_trend(str(tmp_path))

    assert list(df["date"]) == [
        "2026-12-08",
        "2026-12-09",
        "2026-12-10",
        "2026-12-11",
        "2026-12-12",
    ]
    for i in (2, 3):
        row = df.iloc[i]
        for column in COLUMNS[1:]:
            assert pd.isna(row[column]), (i, column)
    # 前の行の size_mb が欠けなら、差も欠け
    assert df.iloc[4]["size_mb"] == 650.0
    assert pd.isna(df.iloc[4]["size_change_mb"])


def test_skips_non_date_names_and_broken_json(tmp_path):
    _write_two_days(tmp_path)
    (tmp_path / "2026-12-07.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-12-06.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "latest.json").write_text(json.dumps({"size_mb": 1.0}), encoding="utf-8")
    (tmp_path / "2026-12-05.txt").write_text(json.dumps({"size_mb": 1.0}), encoding="utf-8")

    df = load_backup_trend(str(tmp_path))

    assert list(df["date"]) == ["2026-12-08", "2026-12-09"]
    # 飛ばした行は差の前の行にならない
    assert pd.isna(df.iloc[0]["size_change_mb"])


def test_markdown_and_csv_output(tmp_path):
    _write_two_days(tmp_path)
    df = load_backup_trend(str(tmp_path))

    csv_lines = format_backup_csv(df).splitlines()
    assert csv_lines[0].split(",") == COLUMNS
    assert csv_lines[1] == "2026-12-08,630.25,null,120.0,0,True,null"
    assert csv_lines[2].startswith("2026-12-09,636.53,6.28")
    assert csv_lines[2].endswith(",125.4,1,False,20261209_030000")
    markdown = format_backup_markdown(df)
    assert "| 2026-12-08 | 630.2 | null | 120 | 0 | True | null |" in markdown

    empty = load_backup_trend(str(tmp_path / "missing"))
    assert list(empty.columns) == COLUMNS
    assert format_backup_markdown(empty) == "データなし"


def test_cli_tail_and_csv(tmp_path, monkeypatch, capsys):
    import run_backup_trend as cli

    _write_two_days(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_backup_trend.py", "--dir", str(tmp_path)])
    cli.main()
    text = capsys.readouterr().out
    assert "| 2026-12-08 |" in text and "| 2026-12-09 |" in text

    out = tmp_path / "out" / "trend.csv"
    out.parent.mkdir()
    argv = ["run_backup_trend.py", "--dir", str(tmp_path), "--tail", "1"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and lines[1].startswith("2026-12-09,636.53,")


def test_cli_single_record_markdown(tmp_path, monkeypatch, capsys):
    import run_backup_trend as cli

    record = {
        "date": "2026-12-09",
        "recorded_at": "2026-12-08T18:05:00+00:00",
        "size_mb": 636.53,
        "elapsed_seconds": 125.4,
        "pruned_count": 0,
        "failed": False,
        "backup_dir": "20261209_030000",
    }
    (tmp_path / "2026-12-09.json").write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_backup_trend.py", "--dir", str(tmp_path)])
    cli.main()
    assert capsys.readouterr().out == (
        "| date | size_mb | size_change_mb | elapsed_seconds | pruned_count | failed"
        " | backup_dir |\n"
        "| --- | --- | --- | --- | --- | --- | --- |\n"
        "| 2026-12-09 | 636.5 | null | 125.4 | 0 | False | 20261209_030000 |\n"
    )


def test_cli_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    import run_backup_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_backup_trend.py", "--dir", str(tmp_path)])
    cli.main()
    assert capsys.readouterr().out == "データなし\n"
