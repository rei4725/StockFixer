"""run_multibagger_trend.py（月次 multibagger の記録の表の CLI）の枝のテスト（#3590）。"""

import json
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from src.orchestration.jobs.multibagger_record import build_multibagger_record
from src.screening.types import MultibaggerCandidate

JST = ZoneInfo("Asia/Tokyo")


def _candidate(symbol: str, score: float) -> MultibaggerCandidate:
    return MultibaggerCandidate(
        market="us",
        symbol=symbol,
        multibagger_score=score,
        trend_score=0.8,
        growth_score=0.7,
        quality_score=0.6,
        close=120.0,
        revenue_cagr_3y=0.30,
        roe=0.25,
        op_margin=0.20,
        net_margin=0.15,
        debt_to_equity=0.4,
        market_cap=5e9,
        fundamentals_missing=False,
    )


def _result(symbols: list[tuple[str, float]], actions: list[str]) -> dict:
    return {
        "market": "us",
        "new_candidates": [_candidate(s, score) for s, score in symbols],
        "position_actions": [
            {"symbol": f"P{i}", "action": a, "reason": "hold", "price": 1.0}
            for i, a in enumerate(actions)
        ],
        "skipped_positions": [],
        "screen_failed": False,
        "fundamentals_failed": 0,
        "fundamentals_missing": 0,
        "fundamentals_stale": 0,
        "close_failed": [],
        "notified": True,
    }


def _data_dir(tmp_path):
    data = tmp_path / "multibagger"
    data.mkdir()
    runs = [
        (datetime(2027, 1, 1, 4, 0, 0, 1, tzinfo=JST), [("AAA", 0.9), ("BBB", 0.8)], ["HOLD"]),
        (datetime(2027, 2, 1, 4, 0, 0, 2, tzinfo=JST), [("BBB", 0.7), ("CCC", 0.6)], ["EXIT"]),
        (datetime(2027, 3, 1, 4, 0, 0, 3, tzinfo=JST), [("BBB", 0.75)], ["HOLD", "SCALE_OUT"]),
    ]
    for stamp, symbols, actions in runs:
        record = build_multibagger_record(_result(symbols, actions), (), stamp)
        name = f"{stamp.strftime('%Y-%m-%d')}_{stamp.strftime('%H%M%S_%f')}.json"
        (data / name).write_text(json.dumps(record), encoding="utf-8")
    return data


def _run(monkeypatch, *args):
    import run_multibagger_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_multibagger_trend.py", *args])
    cli.main()


def _table_rows(lines):
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(header, (c.strip() for c in ln.strip("|").split("|")))) for ln in lines[2:]]


def test_no_args_prints_runs_markdown(tmp_path, monkeypatch, capsys):
    data = _data_dir(tmp_path)
    _run(monkeypatch, "--dir", str(data))
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("| date | run | market | n_candidates | n_new | n_dropped |")
    rows = _table_rows(lines)
    assert [(r["date"], r["n_candidates"], r["n_new"], r["n_dropped"]) for r in rows] == [
        ("2027-01-01", "2", "null", "null"),
        ("2027-02-01", "2", "1", "1"),
        ("2027-03-01", "1", "0", "1"),
    ]
    assert [(r["n_hold"], r["n_scale_out"], r["n_exit"]) for r in rows] == [
        ("1", "0", "0"),
        ("0", "0", "1"),
        ("1", "1", "0"),
    ]


def test_dir_defaults_to_results_multibagger(tmp_path, monkeypatch, capsys):
    import run_multibagger_trend as cli

    _data_dir(tmp_path)
    monkeypatch.setattr(cli, "get_results_dir", lambda: str(tmp_path))
    _run(monkeypatch)

    assert len(_table_rows(capsys.readouterr().out.splitlines())) == 3


def test_table_symbols_markdown(tmp_path, monkeypatch, capsys):
    data = _data_dir(tmp_path)
    _run(monkeypatch, "--dir", str(data), "--table", "symbols")
    lines = capsys.readouterr().out.splitlines()

    assert lines[0] == "| market | symbol | n_runs | first_date | last_date | last_score |"
    rows = _table_rows(lines)
    assert [(r["symbol"], r["n_runs"], r["first_date"], r["last_date"]) for r in rows] == [
        ("BBB", "3", "2027-01-01", "2027-03-01"),
        ("AAA", "1", "2027-01-01", "2027-01-01"),
        ("CCC", "1", "2027-02-01", "2027-02-01"),
    ]
    assert rows[0]["last_score"] == "0.75"


def test_tail_keeps_last_runs(tmp_path, monkeypatch, capsys):
    data = _data_dir(tmp_path)
    _run(monkeypatch, "--dir", str(data), "--tail", "2")
    rows = _table_rows(capsys.readouterr().out.splitlines())

    # 直近2回だけ使うので、2月の回が最初の回になり出入りは空
    assert [(r["date"], r["n_new"]) for r in rows] == [("2027-02-01", "null"), ("2027-03-01", "0")]


def test_csv_output_writes_file_and_not_stdout(tmp_path, monkeypatch, capsys):
    data = _data_dir(tmp_path)
    out = tmp_path / "out.csv"
    _run(
        monkeypatch,
        *["--dir", str(data), "--table", "symbols", "--format", "csv", "--output", str(out)],
    )

    assert capsys.readouterr().out == ""
    df = pd.read_csv(out)
    assert list(df.columns) == [
        "market",
        "symbol",
        "n_runs",
        "first_date",
        "last_date",
        "last_score",
    ]
    assert list(df["symbol"]) == ["BBB", "AAA", "CCC"]
    assert list(df["n_runs"]) == [3, 1, 1]


def test_csv_without_output_prints_runs_csv(tmp_path, monkeypatch, capsys):
    data = _data_dir(tmp_path)
    _run(monkeypatch, "--dir", str(data), "--format", "csv")
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("date,run,market,n_candidates,n_new,n_dropped,")
    assert lines[1].startswith("2027-01-01,2027-01-01_040000_000001,us,2,null,null,")
    assert len(lines) == 4


def test_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    _run(monkeypatch, "--dir", str(tmp_path))
    assert capsys.readouterr().out == "データなし\n"
