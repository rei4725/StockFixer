"""run_data_quality_trend.py（品質の記録の流れの表の CLI）の枝のテスト（#2399）。

load_quality_logs を差し替え、DB を読まずに CLI が渡す引数と出力の形を確かめる。
"""

import sys
from datetime import datetime

import pandas as pd

from src.utils.db.quality_log import QualityLogRecord


def _records():
    return [
        QualityLogRecord("jp", "7203", "zero_volume", "warning", "d", "2026-11-02T01:00:00+00:00"),
        QualityLogRecord("jp", "7203", "zero_volume", "warning", "d", "2026-11-02T02:00:00+00:00"),
        QualityLogRecord("jp", "6758", "zero_volume", "warning", "d", "2026-11-02T03:00:00+00:00"),
        QualityLogRecord("us", "AAPL", "missing_rows", "error", "d", "2026-11-03T00:00:00+00:00"),
    ]


def _run(monkeypatch, *args):
    """CLI を流し、load_quality_logs が受けた引数の list を返す。"""
    import run_data_quality_trend as cli

    calls = []

    def fake_load(**kwargs):
        calls.append(kwargs)
        return _records()

    monkeypatch.setattr(cli, "load_quality_logs", fake_load)
    monkeypatch.setattr(sys, "argv", ["run_data_quality_trend.py", *args])
    cli.main()
    return calls


def _table_rows(lines):
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(header, (c.strip() for c in ln.strip("|").split("|")))) for ln in lines[2:]]


def test_default_prints_markdown_and_passes_no_filters(monkeypatch, capsys):
    calls = _run(monkeypatch)
    out = capsys.readouterr().out
    lines = out.splitlines()

    assert calls == [{"since": None, "until": None, "market": None}]
    assert out.endswith("\n")
    assert lines[0] == "| date | market | check_name | level | count | symbols |"
    assert set(lines[1].replace("|", "").split()) == {"---"}
    rows = _table_rows(lines)
    assert [(r["date"], r["market"], r["count"], r["symbols"]) for r in rows] == [
        ("2026-11-02", "jp", "3", "2"),
        ("2026-11-03", "us", "1", "1"),
    ]


def test_market_since_until_are_passed_to_loader(monkeypatch, capsys):
    calls = _run(monkeypatch, "--market", "jp", "--since", "2026-11-01", "--until", "2026-11-04")
    capsys.readouterr()

    assert calls == [
        {
            "since": datetime(2026, 11, 1),
            "until": datetime(2026, 11, 4),
            "market": "jp",
        }
    ]
    # 文字列ではなく datetime.fromisoformat で読んだ値を渡す
    assert isinstance(calls[0]["since"], datetime)
    assert isinstance(calls[0]["until"], datetime)


def test_since_keeps_timezone_offset(monkeypatch, capsys):
    calls = _run(monkeypatch, "--since", "2026-11-01T09:00:00+09:00")
    capsys.readouterr()

    since = calls[0]["since"]
    assert since == datetime.fromisoformat("2026-11-01T09:00:00+09:00")
    assert since.utcoffset() is not None
    assert calls[0]["until"] is None
    assert calls[0]["market"] is None


def test_csv_output_writes_file_not_stdout(tmp_path, monkeypatch, capsys):
    out = tmp_path / "out.csv"
    _run(monkeypatch, "--format", "csv", "--output", str(out))

    assert capsys.readouterr().out == ""
    df = pd.read_csv(out)
    assert list(df.columns) == ["date", "market", "check_name", "level", "count", "symbols"]
    assert list(df["count"]) == [3, 1]
    assert list(df["symbols"]) == [2, 1]


def test_csv_to_stdout(monkeypatch, capsys):
    _run(monkeypatch, "--format", "csv")
    lines = capsys.readouterr().out.splitlines()

    assert lines == [
        "date,market,check_name,level,count,symbols",
        "2026-11-02,jp,zero_volume,warning,3,2",
        "2026-11-03,us,missing_rows,error,1,1",
    ]


def test_markdown_output_to_file(tmp_path, monkeypatch, capsys):
    out = tmp_path / "out.md"
    _run(monkeypatch, "--output", str(out))

    assert capsys.readouterr().out == ""
    text = out.read_text(encoding="utf-8")
    assert text.startswith("| date | market | check_name | level | count | symbols |")
    assert text.endswith("\n")
