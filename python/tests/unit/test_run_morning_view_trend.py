"""run_morning_view_trend.py（朝の目線の記録の表の CLI）の枝のテスト（#3001）。

CLI のモジュールの load_view_records を差し替え、DB を読まずに引数の枝と出力を確かめる。
期待値は偽の入力から手で数えた値。
"""

import io
import sys
from datetime import date

import pandas as pd
import pytest

from src.reporting.morning_view import ViewRecord
from src.reporting.morning_view_trend import COLUMNS

# 日の順をわざと崩して渡す（表は日の順に並ぶ）
_RECORDS = [
    ViewRecord(date(2026, 12, 8), "down", "futures", "down", -0.8),
    ViewRecord(date(2026, 12, 7), "up", "model", "down", 1.2),
    ViewRecord(date(2026, 12, 9), "up", "model", "up", None),
]


@pytest.fixture
def records(monkeypatch):
    import run_morning_view_trend as cli

    monkeypatch.setattr(cli, "load_view_records", lambda: list(_RECORDS))


def _run(monkeypatch, *args):
    import run_morning_view_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_morning_view_trend.py", *args])
    cli.main()


def _table_rows(lines):
    """Markdown の表の行を、見出しの列の名前で引ける dict の list にする。"""
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(header, (c.strip() for c in ln.strip("|").split("|")))) for ln in lines[2:]]


def test_no_args_prints_all_days_as_markdown(records, monkeypatch, capsys):
    _run(monkeypatch)
    lines = capsys.readouterr().out.splitlines()

    assert [c.strip() for c in lines[0].strip("|").split("|")] == COLUMNS
    rows = _table_rows(lines)
    assert len(rows) == 3
    assert [r["day"] for r in rows] == ["2026-12-07", "2026-12-08", "2026-12-09"]
    assert [r["view"] for r in rows] == ["up", "down", "up"]


def test_days_keeps_latest_two(records, monkeypatch, capsys):
    _run(monkeypatch, "--days", "2")
    rows = _table_rows(capsys.readouterr().out.splitlines())

    assert len(rows) == 2
    assert [r["day"] for r in rows] == ["2026-12-08", "2026-12-09"]


def test_csv_writes_null_for_missing(records, monkeypatch, capsys):
    _run(monkeypatch, "--format", "csv")
    out = capsys.readouterr().out
    df = pd.read_csv(io.StringIO(out), dtype=str, keep_default_na=False)

    assert list(df.columns) == COLUMNS
    assert len(df) == 3
    last = df.iloc[2]
    assert last["day"] == "2026-12-09"
    # 答え合わせ前の日は、騰落率・答え・当たりが null と書かれる
    assert [last[c] for c in ["actual_change_pct", "outcome", "view_hit"]] == [
        "null",
        "null",
        "null",
    ]
    first = df.iloc[0]
    assert (first["outcome"], first["view_hit"], first["futures_hit"]) == ("up", "True", "False")


def test_output_writes_file_and_not_stdout(records, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out.csv"
    _run(monkeypatch, "--format", "csv", "--days", "1", "--output", str(out))

    assert capsys.readouterr().out == ""
    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert list(df.columns) == COLUMNS
    assert len(df) == 1
    assert df.loc[0, "day"] == "2026-12-09"


def test_no_records_prints_no_data(monkeypatch, capsys):
    import run_morning_view_trend as cli

    monkeypatch.setattr(cli, "load_view_records", lambda: [])
    _run(monkeypatch)

    assert capsys.readouterr().out == "データなし\n"
