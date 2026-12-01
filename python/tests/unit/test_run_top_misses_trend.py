"""run_top_misses_trend.py（大外れの銘柄の流れの表の CLI）の枝のテスト（#2397）。"""

import json
import sys

import pandas as pd
import pytest


def _miss(symbol, predicted, actual):
    return {
        "market": "us",
        "symbol": symbol,
        "predicted_ratio": predicted,
        "actual_ratio": actual,
        "abs_error": abs(predicted - actual),
    }


def _write_three_days(directory):
    """3日分の採点の JSON を書く。

    production の AAPL は3日とも、MSFT は1日目だけ、challenger の AAPL は2日目だけ出る。
    """
    days = [
        ("2026-11-02", [_miss("AAPL", 0.03, -0.01), _miss("MSFT", 0.01, 0.03)], []),
        ("2026-11-03", [_miss("AAPL", 0.02, -0.02)], [_miss("AAPL", 0.04, -0.02)]),
        ("2026-11-04", [_miss("AAPL", 0.01, 0.06)], []),
    ]
    for day, production, challenger in days:
        report = {
            "date": day,
            "models": {
                "production": {"1": {"top_misses": production}},
                "challenger": {"1": {"top_misses": challenger}},
            },
        }
        (directory / f"{day}.json").write_text(json.dumps(report), encoding="utf-8")


def _run(monkeypatch, *args):
    import run_top_misses_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_top_misses_trend.py", *args])
    cli.main()


def _table_rows(lines):
    """Markdown の表の行を、見出しの列の名前で引ける dict の list にする。"""
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(header, (c.strip() for c in ln.strip("|").split("|")))) for ln in lines[2:]]


def test_no_args_prints_markdown_for_all_models(tmp_path, monkeypatch, capsys):
    _write_three_days(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path))
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("| model | horizon | market | symbol | n_days |")
    assert set(lines[1].replace("|", "").split()) == {"---"}
    rows = _table_rows(lines)
    assert sorted((r["model"], r["symbol"], r["n_days"]) for r in rows) == [
        ("challenger", "AAPL", "1"),
        ("production", "AAPL", "3"),
        ("production", "MSFT", "1"),
    ]


def test_model_filters_rows(tmp_path, monkeypatch, capsys):
    _write_three_days(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--model", "challenger")
    rows = _table_rows(capsys.readouterr().out.splitlines())

    assert [(r["model"], r["symbol"]) for r in rows] == [("challenger", "AAPL")]
    assert float(rows[0]["max_abs_error"]) == pytest.approx(0.06)


def test_min_days_drops_rows_below_lower_bound(tmp_path, monkeypatch, capsys):
    _write_three_days(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--min-days", "2")
    rows = _table_rows(capsys.readouterr().out.splitlines())

    assert [(r["model"], r["symbol"], r["n_days"]) for r in rows] == [("production", "AAPL", "3")]
    assert (rows[0]["first_date"], rows[0]["last_date"]) == ("2026-11-02", "2026-11-04")
    assert (rows[0]["n_over"], rows[0]["n_under"]) == ("2", "1")


def test_min_days_keeps_rows_equal_to_lower_bound(tmp_path, monkeypatch, capsys):
    _write_three_days(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--min-days", "3")
    rows = _table_rows(capsys.readouterr().out.splitlines())

    assert [(r["model"], r["symbol"]) for r in rows] == [("production", "AAPL")]


def test_min_days_above_all_prints_no_data(tmp_path, monkeypatch, capsys):
    _write_three_days(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--min-days", "4")

    assert capsys.readouterr().out == "データなし\n"


def test_csv_prints_to_stdout(tmp_path, monkeypatch, capsys):
    _write_three_days(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--format", "csv")
    out = capsys.readouterr().out

    assert out.startswith("model,horizon,market,symbol,n_days,")
    assert len(out.splitlines()) == 4


def test_model_min_days_csv_output_writes_file_and_not_stdout(tmp_path, monkeypatch, capsys):
    accuracy_dir = tmp_path / "accuracy"
    accuracy_dir.mkdir()
    _write_three_days(accuracy_dir)
    out = tmp_path / "out.csv"
    _run(
        monkeypatch,
        *["--dir", str(accuracy_dir), "--model", "production", "--min-days", "1"],
        *["--format", "csv", "--output", str(out)],
    )

    # --output を渡したときは標準出力に書かない
    assert capsys.readouterr().out == ""
    df = pd.read_csv(out)
    assert list(zip(df["model"], df["symbol"], df["n_days"])) == [
        ("production", "AAPL", 3),
        ("production", "MSFT", 1),
    ]
    aapl = df[df["symbol"] == "AAPL"].iloc[0]
    assert aapl["mean_abs_error"] == pytest.approx((0.04 + 0.04 + 0.05) / 3)
