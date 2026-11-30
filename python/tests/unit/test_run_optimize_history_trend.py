"""run_optimize_history_trend.py（最適化の回ごとの最良の行の表の CLI）のテスト（#2352）。"""

import sys

import pandas as pd


def _write_run(directory, symbol_dir, run, rows):
    path = directory / symbol_dir / f"optimize_{run}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_two_runs(directory):
    # sharpe_ratio で選ぶと threshold 0.01 と 0.02、total_return で選ぶと 0.03 と 0.03
    _write_run(
        directory,
        "jp_7203",
        "20261101_120000",
        [
            {"threshold": 0.01, "sharpe_ratio": 1.5, "total_return": 0.05},
            {"threshold": 0.03, "sharpe_ratio": 0.5, "total_return": 0.20},
        ],
    )
    _write_run(
        directory,
        "jp_7203",
        "20261108_120000",
        [
            {"threshold": 0.02, "sharpe_ratio": 2.0, "total_return": 0.01},
            {"threshold": 0.03, "sharpe_ratio": 0.1, "total_return": 0.30},
        ],
    )


def _rows(lines, n_columns):
    return [tuple(c.strip() for c in line.strip("|").split("|")[:n_columns]) for line in lines[2:]]


def test_cli_markdown_default_sort_by_sharpe(tmp_path, monkeypatch, capsys):
    import run_optimize_history_trend as cli

    _write_two_runs(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_optimize_history_trend.py", "--dir", str(tmp_path)])
    cli.main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("| market | symbol | run | n_candidates | n_errors | threshold |")
    assert _rows(lines, 6) == [
        ("jp", "7203", "20261101_120000", "2", "0", "0.01"),
        ("jp", "7203", "20261108_120000", "2", "0", "0.02"),
    ]


def test_cli_sort_by_total_return_picks_other_rows(tmp_path, monkeypatch, capsys):
    import run_optimize_history_trend as cli

    _write_two_runs(tmp_path)
    argv = ["run_optimize_history_trend.py", "--dir", str(tmp_path), "--sort-by", "total_return"]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = capsys.readouterr().out.splitlines()
    assert [row[5] for row in _rows(lines, 6)] == ["0.03", "0.03"]


def test_cli_csv_output_writes_file(tmp_path, monkeypatch, capsys):
    import run_optimize_history_trend as cli

    record_dir = tmp_path / "optimize"
    _write_two_runs(record_dir)
    out = tmp_path / "out.csv"
    argv = ["run_optimize_history_trend.py", "--dir", str(record_dir)]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert capsys.readouterr().out == ""
    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert list(df["run"]) == ["20261101_120000", "20261108_120000"]
    assert list(df["threshold"]) == ["0.01", "0.02"]
    assert list(df["threshold_changed"]) == ["null", "True"]
    assert list(df["pbo"]) == ["null", "null"]


def test_cli_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    import run_optimize_history_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_optimize_history_trend.py", "--dir", str(tmp_path)])
    cli.main()
    assert capsys.readouterr().out == "データなし\n"
