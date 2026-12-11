"""run_unknown_sector_trend.py（業種不明の銘柄の流れの表の CLI）の枝のテスト（#3001）。

tmp_path に採点の JSON を置き、sys.argv を差し替えて main() を呼び、引数の枝と出力を確かめる。
期待値は偽の入力から手で数えた値。
"""

import io
import json
import sys

import pandas as pd
import pytest

from src.reporting.unknown_sector_trend import TREND_COLUMNS


def _write(directory, day, models):
    (directory / f"{day}.json").write_text(
        json.dumps({"date": day, "models": models}), encoding="utf-8"
    )


@pytest.fixture
def accuracy_dir(tmp_path):
    directory = tmp_path / "acc"
    directory.mkdir()
    _write(
        directory,
        "2026-12-06",
        {
            "production": {
                "1d": {
                    "unknown_sector_symbols": [
                        {"market": "jp", "symbol": "1570"},
                        {"market": "us", "symbol": "FISV"},
                    ]
                }
            },
            "challenger": {"1d": {"unknown_sector_symbols": []}},
        },
    )
    _write(
        directory,
        "2026-12-07",
        {
            "production": {"1d": {"unknown_sector_symbols": [{"market": "jp", "symbol": "1570"}]}},
            "challenger": {"1d": {"unknown_sector_symbols": [{"market": "jp", "symbol": "1570"}]}},
        },
    )
    return directory


def _run(monkeypatch, *args):
    import run_unknown_sector_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_unknown_sector_trend.py", *args])
    cli.main()


def _table_rows(lines):
    """Markdown の表の行を、見出しの列の名前で引ける dict の list にする。"""
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(header, (c.strip() for c in ln.strip("|").split("|")))) for ln in lines[2:]]


def test_dir_reads_rows_as_markdown(accuracy_dir, monkeypatch, capsys):
    _run(monkeypatch, "--dir", str(accuracy_dir))
    lines = capsys.readouterr().out.splitlines()

    header = [c.strip() for c in lines[0].strip("|").split("|")]
    assert header == TREND_COLUMNS
    rows = _table_rows(lines)
    assert len(rows) == 3
    assert [(r["model"], r["market"], r["symbol"], r["n_days"]) for r in rows] == [
        ("production", "jp", "1570", "2"),
        ("challenger", "jp", "1570", "1"),
        ("production", "us", "FISV", "1"),
    ]
    assert [r["n_key_days"] for r in rows] == ["2", "2", "2"]


def test_model_filters_out_other_models(accuracy_dir, monkeypatch, capsys):
    _run(monkeypatch, "--dir", str(accuracy_dir), "--model", "challenger")
    rows = _table_rows(capsys.readouterr().out.splitlines())

    assert len(rows) == 1
    assert {r["model"] for r in rows} == {"challenger"}
    assert (rows[0]["symbol"], rows[0]["first_date"], rows[0]["last_date"]) == (
        "1570",
        "2026-12-07",
        "2026-12-07",
    )


def test_csv_header_follows_trend_columns(accuracy_dir, monkeypatch, capsys):
    _run(monkeypatch, "--dir", str(accuracy_dir), "--format", "csv", "--model", "production")
    df = pd.read_csv(io.StringIO(capsys.readouterr().out), dtype=str)

    assert list(df.columns) == TREND_COLUMNS
    assert len(df) == 2
    assert list(zip(df["symbol"], df["n_days"])) == [("1570", "2"), ("FISV", "1")]


def test_output_writes_file_and_not_stdout(accuracy_dir, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out.csv"
    _run(monkeypatch, "--dir", str(accuracy_dir), "--format", "csv", "--output", str(out))

    assert capsys.readouterr().out == ""
    df = pd.read_csv(out, dtype=str)
    assert list(df.columns) == TREND_COLUMNS
    assert len(df) == 3
    assert list(df["model"]) == ["production", "challenger", "production"]


def test_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    _run(monkeypatch, "--dir", str(empty))

    assert capsys.readouterr().out == "データなし\n"


def test_model_without_rows_prints_no_data(accuracy_dir, monkeypatch, capsys):
    _run(monkeypatch, "--dir", str(accuracy_dir), "--model", "no_such_model")

    assert capsys.readouterr().out == "データなし\n"


def test_no_dir_reads_results_accuracy(accuracy_dir, monkeypatch, capsys):
    import run_unknown_sector_trend as cli

    # --dir を省くと get_results_dir() の下の accuracy を読む
    results = accuracy_dir.parent
    accuracy_dir.rename(results / "accuracy")
    monkeypatch.setattr(cli, "get_results_dir", lambda: str(results))
    _run(monkeypatch, "--format", "csv")
    df = pd.read_csv(io.StringIO(capsys.readouterr().out), dtype=str)

    assert len(df) == 3
    assert list(df["symbol"]) == ["1570", "1570", "FISV"]
