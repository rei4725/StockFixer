"""run_drift_check_symbol_trend.py（ドリフトチェックの銘柄ごとの表の CLI）のテスト（#2352）。"""

import json
import sys

import pandas as pd


def _entry(symbol, disposition):
    return {
        "market": "jp",
        "symbol": symbol,
        "disposition": disposition,
        "mean_abs_error": 0.03,
        "direction_accuracy": 0.4,
    }


def _write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


def _write_three_days(directory):
    _write(
        directory / "2026-11-12.json",
        {"triggered_symbols": [_entry("7203", "retrained"), _entry("6758", "over_cap")]},
    )
    _write(directory / "2026-11-13.json", {"triggered_symbols": [_entry("7203", "fresh_skipped")]})
    # 一覧の無い日
    _write(directory / "2026-11-14.json", {"n_triggered": 3})


def _rows(lines):
    rows = []
    for line in lines[2:]:
        if not line.startswith("|"):
            break
        rows.append(tuple(c.strip() for c in line.strip("|").split("|")[:3]))
    return rows


def test_cli_markdown_has_symbol_rows_and_days_without_list(tmp_path, monkeypatch, capsys):
    import run_drift_check_symbol_trend as cli

    _write_three_days(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_drift_check_symbol_trend.py", "--dir", str(tmp_path)])
    cli.main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("| market | symbol | n_days |")
    assert _rows(lines) == [("jp", "7203", "2"), ("jp", "6758", "1")]
    assert lines[-1] == "一覧のある日: 2、一覧の無い日: 1"


def test_cli_csv_output_writes_table_only(tmp_path, monkeypatch, capsys):
    import run_drift_check_symbol_trend as cli

    record_dir = tmp_path / "drift_check"
    _write_three_days(record_dir)
    out = tmp_path / "out.csv"
    argv = ["run_drift_check_symbol_trend.py", "--dir", str(record_dir)]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert capsys.readouterr().out == ""
    df = pd.read_csv(out, dtype=str)
    assert list(zip(df["symbol"], df["n_days"])) == [("7203", "2"), ("6758", "1")]
    assert list(df["n_fresh_skipped"]) == ["1", "0"]
    assert "一覧の無い日" not in out.read_text(encoding="utf-8")


def test_cli_empty_dir_prints_no_data_and_zero_days(tmp_path, monkeypatch, capsys):
    import run_drift_check_symbol_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_drift_check_symbol_trend.py", "--dir", str(tmp_path)])
    cli.main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "データなし"
    assert lines[-1] == "一覧のある日: 0、一覧の無い日: 0"


def test_cli_markdown_shows_days_not_evaluated(tmp_path, monkeypatch, capsys):
    """判定した銘柄が0の日を、一覧のある日と分けて数を出す（#3435）。"""
    import run_drift_check_symbol_trend as cli

    _write_three_days(tmp_path)
    _write(
        tmp_path / "2026-11-15.json",
        {
            "n_evaluated": 0,
            "triggered_symbols": [],
            "not_evaluated": {"reason": "below_min_samples_after_boundary"},
        },
    )
    monkeypatch.setattr(sys, "argv", ["run_drift_check_symbol_trend.py", "--dir", str(tmp_path)])
    cli.main()
    lines = capsys.readouterr().out.splitlines()
    assert "判定していない日（判定した銘柄が0）: 1" in lines
    assert lines[-1] == "一覧のある日: 2、一覧の無い日: 1"
