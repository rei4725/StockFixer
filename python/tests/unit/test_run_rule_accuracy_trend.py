"""run_rule_accuracy_trend.py（ルールの採点の流れの表の CLI）のテスト（#2367）。"""

import json
import sys

import pandas as pd

from src.reporting.rule_accuracy_trend import (
    format_rule_trend_markdown,
    load_rule_accuracy_trend,
)


def _stats(n, edge):
    return {
        "n": n,
        "hit_rate": 0.5 + edge,
        "baseline_rate": 0.5,
        "edge": edge,
        "mean_signed_return": edge / 10,
    }


def _section():
    return {
        "rules": {"R-001": {"buy": {"5": _stats(10, 0.1)}}},
        "overall": {"buy": {"5": _stats(30, 0.02)}, "sell": {"5": _stats(20, -0.01)}},
        "predictions": {
            "production": {"h1_claim": {"1": _stats(40, 0.03)}},
            "challenger": {"h5_claim": {"5": _stats(40, 0.04)}},
        },
    }


def _write_day(directory):
    report = {"market": "jp", "windows": {"28d": _section(), "all": _section()}}
    (directory / "2026-11-30.json").write_text(json.dumps(report), encoding="utf-8")


def _rows(lines):
    # Markdown の表の頭の2行を除いた行の window と rule と direction
    return [tuple(c.strip() for c in line.strip("|").split("|")[2:5]) for line in lines[2:]]


def _run(cli, monkeypatch, capsys, *extra):
    argv = ["run_rule_accuracy_trend.py", *extra]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    return capsys.readouterr().out


def test_cli_default_keeps_only_rule_rows(tmp_path, monkeypatch, capsys):
    import run_rule_accuracy_trend as cli

    _write_day(tmp_path)
    out = _run(cli, monkeypatch, capsys, "--dir", str(tmp_path))
    expected = format_rule_trend_markdown(load_rule_accuracy_trend(str(tmp_path))) + "\n"
    assert out == expected
    assert _rows(out.splitlines()) == [("28d", "R-001", "buy"), ("all", "R-001", "buy")]


def test_cli_table_rules_matches_default(tmp_path, monkeypatch, capsys):
    import run_rule_accuracy_trend as cli

    _write_day(tmp_path)
    default = _run(cli, monkeypatch, capsys, "--dir", str(tmp_path))
    rules = _run(cli, monkeypatch, capsys, "--dir", str(tmp_path), "--table", "rules")
    assert rules == default


def test_cli_table_summary_has_overall_and_predictions(tmp_path, monkeypatch, capsys):
    import run_rule_accuracy_trend as cli

    _write_day(tmp_path)
    out = _run(cli, monkeypatch, capsys, "--dir", str(tmp_path), "--table", "summary")
    lines = out.splitlines()
    assert lines[0].startswith("| date | market | window | rule | direction | horizon | n |")
    rows = _rows(lines)
    assert rows == [
        ("28d", "overall", "buy"),
        ("28d", "overall", "sell"),
        ("28d", "prediction:challenger", "h5_claim"),
        ("28d", "prediction:production", "h1_claim"),
        ("all", "overall", "buy"),
        ("all", "overall", "sell"),
        ("all", "prediction:challenger", "h5_claim"),
        ("all", "prediction:production", "h1_claim"),
    ]
    assert all(rule != "R-001" for _, rule, _ in rows)


def test_cli_summary_filters_rule_and_direction(tmp_path, monkeypatch, capsys):
    import run_rule_accuracy_trend as cli

    _write_day(tmp_path)
    args = ["--dir", str(tmp_path), "--table", "summary", "--rule", "overall"]
    out = _run(cli, monkeypatch, capsys, *args, "--direction", "buy")
    assert _rows(out.splitlines()) == [("28d", "overall", "buy"), ("all", "overall", "buy")]


def test_cli_summary_csv_output_file(tmp_path, monkeypatch, capsys):
    import run_rule_accuracy_trend as cli

    _write_day(tmp_path)
    dest = tmp_path / "out.csv"
    args = ["--dir", str(tmp_path), "--table", "summary", "--window", "28d"]
    args += ["--format", "csv", "--output", str(dest)]
    assert _run(cli, monkeypatch, capsys, *args) == ""
    df = pd.read_csv(dest, dtype=str)
    assert list(zip(df["rule"], df["direction"])) == [
        ("overall", "buy"),
        ("overall", "sell"),
        ("prediction:challenger", "h5_claim"),
        ("prediction:production", "h1_claim"),
    ]
    assert set(df["window"]) == {"28d"}
    assert float(df.loc[0, "edge"]) == 0.02
