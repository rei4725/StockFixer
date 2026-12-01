"""run_factory_runs_trend.py（戦略ファクトリーの台帳の流れの表の CLI）の枝のテスト（#2399）。

load_factory_runs を差し替え、DB を読まずに CLI が渡す引数と出力の形を確かめる。
"""

import sys
from datetime import datetime, timezone

import pandas as pd

from src.utils.db.factory_runs import FactoryRunRecord


def _record(day, market, passed, reasons=None):
    return FactoryRunRecord(
        hypothesis_hash=f"h-{day}-{market}-{passed}",
        market=market,
        evaluated_at=datetime.fromisoformat(f"{day}T00:00:00").replace(tzinfo=timezone.utc),
        gate_passed=passed,
        gate_reasons=reasons,
        portfolio_sharpe_ratio=None,
        dsr=None,
        num_trades=None,
        portfolio_max_drawdown=None,
    )


def _records():
    return [
        _record("2026-11-02", "jp", True),
        _record("2026-11-02", "jp", False, "dsr 0.1 < 0.95; num_trades 3 < 30"),
        _record("2026-11-03", "us", False, "チャンピオンが無い"),
    ]


def _run(monkeypatch, *args):
    """CLI を流し、load_factory_runs が受けた引数の list を返す。"""
    import run_factory_runs_trend as cli

    calls = []

    def fake_load(**kwargs):
        calls.append(kwargs)
        return _records()

    monkeypatch.setattr(cli, "load_factory_runs", fake_load)
    monkeypatch.setattr(sys, "argv", ["run_factory_runs_trend.py", *args])
    cli.main()
    return calls


def _table_rows(lines):
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(header, (c.strip() for c in ln.strip("|").split("|")))) for ln in lines[2:]]


def test_default_prints_markdown_and_passes_no_filters(monkeypatch, capsys):
    calls = _run(monkeypatch)
    out = capsys.readouterr().out
    lines = out.splitlines()

    assert calls == [{"market": None, "since": None}]
    assert out.endswith("\n")
    assert lines[0].startswith("| date | market | evaluated | passed | failed_num_trades |")
    assert set(lines[1].replace("|", "").split()) == {"---"}
    rows = _table_rows(lines)
    assert [(r["date"], r["market"], r["evaluated"], r["passed"]) for r in rows] == [
        ("2026-11-02", "jp", "2", "1"),
        ("2026-11-03", "us", "1", "0"),
    ]
    assert rows[0]["failed_dsr"] == "1"
    assert rows[0]["failed_num_trades"] == "1"
    assert rows[1]["failed_no_champion"] == "1"


def test_market_and_since_are_passed_to_loader(monkeypatch, capsys):
    calls = _run(monkeypatch, "--market", "jp", "--since", "2026-11-01")
    capsys.readouterr()

    assert calls == [{"market": "jp", "since": datetime(2026, 11, 1)}]
    # 文字列ではなく datetime.fromisoformat で読んだ値を渡す
    assert isinstance(calls[0]["since"], datetime)


def test_since_only_leaves_market_none(monkeypatch, capsys):
    calls = _run(monkeypatch, "--since", "2026-11-01T12:30:00")
    capsys.readouterr()

    assert calls == [{"market": None, "since": datetime(2026, 11, 1, 12, 30)}]


def test_csv_output_writes_file_not_stdout(tmp_path, monkeypatch, capsys):
    out = tmp_path / "out.csv"
    _run(monkeypatch, "--format", "csv", "--output", str(out))

    assert capsys.readouterr().out == ""
    df = pd.read_csv(out)
    assert list(df.columns[:4]) == ["date", "market", "evaluated", "passed"]
    assert list(df["evaluated"]) == [2, 1]
    assert list(df["passed"]) == [1, 0]
    assert list(df["failed_no_champion"]) == [0, 1]


def test_csv_to_stdout(monkeypatch, capsys):
    _run(monkeypatch, "--format", "csv")
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("date,market,evaluated,passed,")
    assert len(lines) == 3
    assert lines[1].startswith("2026-11-02,jp,2,1,")


def test_markdown_output_to_file(tmp_path, monkeypatch, capsys):
    out = tmp_path / "out.md"
    _run(monkeypatch, "--output", str(out))

    assert capsys.readouterr().out == ""
    text = out.read_text(encoding="utf-8")
    assert text.startswith("| date | market | evaluated | passed |")
    assert text.endswith("\n")
