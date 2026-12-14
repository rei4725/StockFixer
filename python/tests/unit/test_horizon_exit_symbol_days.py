"""ホライズン決済の記録を種類・銘柄ごとにまとめる表（#3304）のテスト。"""

import json
import logging
import sys

from src.reporting.horizon_exit_symbol_days import (
    HORIZON_EXIT_SYMBOL_DAYS_COLUMNS,
    build_horizon_exit_symbol_days,
    format_horizon_exit_symbol_days_csv,
    format_horizon_exit_symbol_days_markdown,
    load_horizon_exit_symbol_days,
)


def _write(path, record) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


def _rows(df) -> dict:
    return {
        (r["kind"], r["symbol"]): (
            r["days"],
            r["runs"],
            r["first_date"],
            r["last_date"],
            r["recorded_days"],
        )
        for _, r in df.iterrows()
    }


def _write_runs(tmp_path) -> None:
    # 12-11 は 8:50 と 9:00 の2回、12-12 は1回（failed が null）、12-14 は1回（pending の鍵なし）
    _write(
        tmp_path / "2026-12-11_085001_000001.json",
        {"no_position": ["7186", "9104"], "failed": [], "pending": ["6758"]},
    )
    _write(
        tmp_path / "2026-12-11_090001_000001.json",
        {"no_position": ["7186", "9104"], "failed": ["7203"], "pending": []},
    )
    _write(
        tmp_path / "2026-12-12_090001_000001.json",
        {"no_position": ["7186"], "failed": None, "pending": []},
    )
    _write(
        tmp_path / "2026-12-14_090001_000001.json",
        {"no_position": ["7186"], "failed": ["7203"]},
    )


def test_same_day_two_runs_count_one_day_and_two_runs(tmp_path):
    _write_runs(tmp_path)
    df = load_horizon_exit_symbol_days(str(tmp_path))

    assert list(df.columns) == HORIZON_EXIT_SYMBOL_DAYS_COLUMNS
    assert _rows(df) == {
        # 12-12 の null は failed の recorded_days に数えない（12-11 と 12-14 の2日）
        ("failed", "7203"): (2, 2, "2026-12-11", "2026-12-14", 2),
        ("no_position", "7186"): (3, 4, "2026-12-11", "2026-12-14", 3),
        ("no_position", "9104"): (1, 2, "2026-12-11", "2026-12-11", 3),
        # 12-14 は pending の鍵が無いので recorded_days に数えない
        ("pending", "6758"): (1, 1, "2026-12-11", "2026-12-11", 2),
    }
    # 種類の決まった順（failed → no_position → pending → zero_qty → exited）、その中は銘柄の順
    assert list(zip(df["kind"], df["symbol"])) == [
        ("failed", "7203"),
        ("no_position", "7186"),
        ("no_position", "9104"),
        ("pending", "6758"),
    ]


def test_duplicates_and_bad_entries_in_one_run():
    records = [
        ("2026-12-11_090001_000001", {"zero_qty": ["7203", "7203", "", None, 42], "exited": []}),
    ]
    df = build_horizon_exit_symbol_days(records)
    # 1回の中の重なりは1回。空の文字・null・文字でない項目は飛ばす
    assert _rows(df) == {("zero_qty", "7203"): (1, 1, "2026-12-11", "2026-12-11", 1)}


def test_broken_files_are_skipped_with_warning(tmp_path, caplog):
    _write_runs(tmp_path)
    (tmp_path / "2026-12-13_090001_000001.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-12-13_085001_000001.json").write_text("[1, 2]", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        df = load_horizon_exit_symbol_days(str(tmp_path))

    assert any(r.levelno == logging.WARNING for r in caplog.records)
    assert _rows(df)[("no_position", "7186")] == (3, 4, "2026-12-11", "2026-12-14", 3)


def test_tail_keeps_last_days(tmp_path):
    _write_runs(tmp_path)
    df = load_horizon_exit_symbol_days(str(tmp_path), tail=2)
    assert _rows(df) == {
        ("failed", "7203"): (1, 1, "2026-12-14", "2026-12-14", 1),
        ("no_position", "7186"): (2, 2, "2026-12-12", "2026-12-14", 2),
    }
    assert load_horizon_exit_symbol_days(str(tmp_path), tail=0).empty


def test_no_rows_gives_data_nashi(tmp_path):
    df = load_horizon_exit_symbol_days(str(tmp_path / "missing"))
    assert df.empty and list(df.columns) == HORIZON_EXIT_SYMBOL_DAYS_COLUMNS
    assert format_horizon_exit_symbol_days_markdown(df) == "データなし"


def test_formats():
    df = build_horizon_exit_symbol_days([("2026-12-14_090001_000001", {"no_position": ["285A"]})])
    csv_lines = format_horizon_exit_symbol_days_csv(df).splitlines()
    assert csv_lines[0].split(",") == HORIZON_EXIT_SYMBOL_DAYS_COLUMNS
    assert csv_lines[1] == "no_position,285A,1,1,2026-12-14,2026-12-14,1"
    assert "| no_position | 285A | 1 | 1 | 2026-12-14 | 2026-12-14 | 1 |" in (
        format_horizon_exit_symbol_days_markdown(df)
    )


def test_cli_markdown_and_csv(tmp_path, monkeypatch, capsys):
    import run_horizon_exit_symbol_days as cli

    _write_runs(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_horizon_exit_symbol_days.py", "--dir", str(tmp_path)])
    cli.main()
    text = capsys.readouterr().out
    assert "| no_position | 7186 | 3 | 4 | 2026-12-11 | 2026-12-14 | 3 |" in text
    assert text.endswith("\n")

    out = tmp_path / "out" / "symbols.csv"
    out.parent.mkdir()
    argv = ["run_horizon_exit_symbol_days.py", "--dir", str(tmp_path), "--tail", "1"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert capsys.readouterr().out == ""
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == HORIZON_EXIT_SYMBOL_DAYS_COLUMNS
    assert "no_position,7186,1,1,2026-12-14,2026-12-14,1" in lines
    assert len(lines) == 3
