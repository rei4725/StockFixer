"""run_walk_forward_symbol_trend.py（WF の銘柄ごとの勝ち負けの表の CLI）のテスト（#2352）。"""

import sys

import pandas as pd


def _write_run(directory, run, rows):
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(directory / f"wf_summary_{run}.csv", index=False)


def _write_three_runs(directory):
    # 7203 は古い順に +0.04, -0.02, -0.01 で、新しい側から負けが2回続く
    _write_run(
        directory,
        "20261101_000000",
        [
            {"market": "jp", "symbol": "7203", "total_return": 0.04, "sharpe_ratio": 1.0},
            {"market": "us", "symbol": "AAPL", "total_return": 0.02, "sharpe_ratio": 0.5},
        ],
    )
    _write_run(
        directory,
        "20261108_000000",
        [
            {"market": "jp", "symbol": "7203", "total_return": -0.02, "sharpe_ratio": -1.0},
            {"market": "us", "symbol": "AAPL", "total_return": 0.01, "sharpe_ratio": 0.3},
        ],
    )
    _write_run(
        directory,
        "20261115_000000",
        [
            {"market": "jp", "symbol": "7203", "total_return": -0.01, "sharpe_ratio": -0.5},
            {"market": "us", "symbol": "AAPL", "total_return": -0.03, "sharpe_ratio": -0.2},
        ],
    )


def _rows(lines, n_columns):
    return [tuple(c.strip() for c in line.strip("|").split("|")[:n_columns]) for line in lines[2:]]


def test_cli_markdown_default_view_is_streaks(tmp_path, monkeypatch, capsys):
    import run_walk_forward_symbol_trend as cli

    _write_three_runs(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_walk_forward_symbol_trend.py", "--dir", str(tmp_path)])
    cli.main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("| market | symbol | n_runs | n_errors | first_run | last_run |")
    rows = _rows(lines, 8)
    assert [(r[0], r[1], r[2], r[6], r[7]) for r in rows] == [
        ("jp", "7203", "3", "2", "3"),
        ("us", "AAPL", "3", "1", "3"),
    ]


def test_cli_recent_n_limits_mean_to_last_runs(tmp_path, monkeypatch, capsys):
    import run_walk_forward_symbol_trend as cli

    _write_three_runs(tmp_path)
    argv = ["run_walk_forward_symbol_trend.py", "--dir", str(tmp_path), "--recent-n", "1"]
    argv += ["--format", "csv"]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = capsys.readouterr().out.splitlines()
    header = lines[0].split(",")
    values = [dict(zip(header, line.split(","))) for line in lines[1:]]
    assert [v["recent_n_valid"] for v in values] == ["1", "1"]
    assert [float(v["recent_total_return_mean"]) for v in values] == [-0.01, -0.03]


def test_cli_view_positive_csv_output_writes_file(tmp_path, monkeypatch, capsys):
    import run_walk_forward_symbol_trend as cli

    report_dir = tmp_path / "reports"
    _write_three_runs(report_dir)
    out = tmp_path / "out.csv"
    argv = ["run_walk_forward_symbol_trend.py", "--dir", str(report_dir), "--view", "positive"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert capsys.readouterr().out == ""
    df = pd.read_csv(out, dtype=str)
    assert list(df.columns) == [
        "run",
        "market",
        "n_symbols",
        "n_valid",
        "n_positive",
        "positive_rate",
    ]
    all_rows = df[df["market"] == "ALL"]
    assert list(zip(all_rows["run"], all_rows["n_positive"])) == [
        ("20261101_000000", "2"),
        ("20261108_000000", "1"),
        ("20261115_000000", "0"),
    ]
    assert len(df) == 9
