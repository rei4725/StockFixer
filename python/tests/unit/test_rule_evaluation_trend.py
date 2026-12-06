"""週次ルール評価の回の記録の流れの表（#2559）のテスト。"""

import json
import sys
from datetime import datetime, timezone

import pandas as pd

from src.orchestration.jobs.rule_evaluation_record import write_rule_evaluation_record
from src.reporting.rule_evaluation_trend import (
    COLUMNS,
    format_rule_evaluation_csv,
    format_rule_evaluation_markdown,
    load_rule_evaluation_trend,
)


def _write_runs(tmp_path) -> None:
    # 書く側の関数でそのままの形を作る。12-01 の回を先に書き、11-24 の回を後に書く
    write_rule_evaluation_record(
        {
            "evaluated": 30,
            "effective": 25,
            "skipped": 2,
            "errors": 3,
            "symbol_errors": 2,
            "other_errors": 1,
            "failed_symbols": ["7203", "6758"],
        },
        "jp",
        out_dir=str(tmp_path),
        now=datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc),
    )
    # 11-24 の回は失敗の内訳の鍵が無い（None で残る）
    write_rule_evaluation_record(
        {"evaluated": 30, "effective": 28, "skipped": 2, "errors": 0, "failed_symbols": []},
        "jp",
        out_dir=str(tmp_path),
        now=datetime(2026, 11, 24, 9, 0, tzinfo=timezone.utc),
    )


def test_runs_in_record_order(tmp_path):
    _write_runs(tmp_path)
    df = load_rule_evaluation_trend(str(tmp_path))

    assert list(df.columns) == COLUMNS
    assert list(df["run"]) == ["2026-11-24_180000", "2026-12-01_180000"]
    assert list(df["recorded_at"]) == ["2026-11-24T09:00:00+00:00", "2026-12-01T09:00:00+00:00"]
    assert list(df["market"]) == ["jp", "jp"]
    assert list(df["effective"]) == [28, 25]
    last = df.iloc[1]
    assert (last["evaluated"], last["skipped"], last["errors"]) == (30, 2, 3)
    assert (last["symbol_errors"], last["other_errors"]) == (2, 1)


def test_missing_keys_are_null_not_zero(tmp_path):
    _write_runs(tmp_path)
    df = load_rule_evaluation_trend(str(tmp_path))
    first = df.iloc[0]
    assert pd.isna(first["symbol_errors"]) and pd.isna(first["other_errors"])
    assert first["errors"] == 0

    (tmp_path / "2026-11-17_180000.json").write_text(json.dumps({"market": "jp"}), "utf-8")
    df = load_rule_evaluation_trend(str(tmp_path))
    bare = df.iloc[0]
    assert bare["market"] == "jp" and pd.isna(bare["recorded_at"])
    for column in COLUMNS[3:]:
        assert pd.isna(bare[column]), column

    csv_row = format_rule_evaluation_csv(df).splitlines()[2]
    assert (
        csv_row == "2026-11-24_180000,2026-11-24T09:00:00+00:00,jp,30,28,2,0,null,null,0,,null,null"
    )
    markdown = format_rule_evaluation_markdown(df)
    assert "| 2026-11-17_180000 | null | jp | null |" in markdown


def test_failed_symbols_empty_and_named(tmp_path):
    _write_runs(tmp_path)
    df = load_rule_evaluation_trend(str(tmp_path))
    first, last = df.iloc[0], df.iloc[1]
    assert first["n_failed_symbols"] == 0 and first["failed_symbols"] == ""
    assert last["n_failed_symbols"] == 2 and last["failed_symbols"] == "7203 6758"


def test_skips_bad_names_and_broken_json(tmp_path):
    _write_runs(tmp_path)
    (tmp_path / "2026-11-10_180000.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-11-11_180000.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "2026-11-12.json").write_text(json.dumps({"evaluated": 9}), encoding="utf-8")
    (tmp_path / "latest.json").write_text(json.dumps({"evaluated": 9}), encoding="utf-8")
    (tmp_path / "2026-11-13_180000.json").write_bytes(b"\xff\xfe\x00")

    df = load_rule_evaluation_trend(str(tmp_path))

    assert list(df["run"]) == ["2026-11-24_180000", "2026-12-01_180000"]


def test_cli_tail_and_csv(tmp_path, monkeypatch, capsys):
    import run_rule_evaluation_trend as cli

    _write_runs(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_rule_evaluation_trend.py", "--dir", str(tmp_path)])
    cli.main()
    text = capsys.readouterr().out
    assert "| 2026-11-24_180000 |" in text and "| 2026-12-01_180000 |" in text

    out = tmp_path / "out" / "trend.csv"
    out.parent.mkdir()
    argv = ["run_rule_evaluation_trend.py", "--dir", str(tmp_path), "--tail", "1"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == COLUMNS
    assert len(lines) == 2 and lines[1].startswith("2026-12-01_180000,")


def test_cli_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    import run_rule_evaluation_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_rule_evaluation_trend.py", "--dir", str(tmp_path)])
    cli.main()
    assert capsys.readouterr().out == "データなし\n"
