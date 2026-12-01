"""run_backtest_promotion_trend.py（夜間の仮の入れ替えの記録の流れの表の CLI）の枝のテスト（#2397）。"""

import json
import sys

import pandas as pd
import pytest


def _evaluated(candidate_hit, production_hit):
    return {
        "started_at": "2026-11-01T16:00:00+00:00",
        "version": "3.0.0",
        "outcome": "kept",
        "swapped": False,
        "evaluation": {
            "candidate": {"hit_rate_minus_majority": candidate_hit},
            "production": {"hit_rate_minus_majority": production_hit},
            "markets": {"jp": {"n_compared": 120}},
        },
        "reason": "日ごとの勝ち越しが足りない",
    }


def _write_three_runs(directory):
    """3回分の記録と、読まない state.json を書く（3回目は evaluation の無い skipped）。"""
    runs = {
        "20261101_010000.json": _evaluated(0.02, 0.03),
        "20261102_010000.json": _evaluated(0.04, 0.01),
        "20261102_010000_2.json": {"started_at": "2026-11-02T16:05:00+00:00", "outcome": "skipped"},
        "state.json": {"last": "20261102_010000_2"},
    }
    for name, record in runs.items():
        (directory / name).write_text(json.dumps(record), encoding="utf-8")


def _run(monkeypatch, *args):
    import run_backtest_promotion_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_backtest_promotion_trend.py", *args])
    cli.main()


def _table_rows(lines):
    """Markdown の表の行を、見出しの列の名前で引ける dict の list にする。"""
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(header, (c.strip() for c in ln.strip("|").split("|")))) for ln in lines[2:]]


def test_no_args_prints_markdown_for_all_runs(tmp_path, monkeypatch, capsys):
    _write_three_runs(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path))
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("| file | started_at | version |")
    assert set(lines[1].replace("|", "").split()) == {"---"}
    rows = _table_rows(lines)
    # state.json は読まない
    assert [r["file"] for r in rows] == [
        "20261101_010000",
        "20261102_010000",
        "20261102_010000_2",
    ]
    assert [r["outcome"] for r in rows] == ["kept", "kept", "skipped"]
    assert [r["n_compared_jp"] for r in rows] == ["120", "120", "null"]
    assert [r["reason_daily_vote"] for r in rows] == ["True", "True", "null"]


def test_tail_keeps_last_runs(tmp_path, monkeypatch, capsys):
    _write_three_runs(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--tail", "2")
    rows = _table_rows(capsys.readouterr().out.splitlines())

    assert [r["file"] for r in rows] == ["20261102_010000", "20261102_010000_2"]
    assert float(rows[0]["candidate_hit_rate_minus_majority"]) == pytest.approx(0.04)


def test_csv_prints_to_stdout_with_null_for_missing(tmp_path, monkeypatch, capsys):
    _write_three_runs(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--format", "csv")
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("file,started_at,version,")
    assert len(lines) == 4
    # evaluation の無い回の欠けは null と書く（0 と分ける）
    assert lines[3].startswith("20261102_010000_2,")
    assert ",null," in lines[3]


def test_tail_csv_output_writes_file_and_not_stdout(tmp_path, monkeypatch, capsys):
    results_dir = tmp_path / "backtest_promotion"
    results_dir.mkdir()
    _write_three_runs(results_dir)
    out = tmp_path / "out.csv"
    _run(
        monkeypatch,
        *["--dir", str(results_dir), "--tail", "1", "--format", "csv", "--output", str(out)],
    )

    # --output を渡したときは標準出力に書かない
    assert capsys.readouterr().out == ""
    df = pd.read_csv(out, keep_default_na=False)
    assert list(df["file"].astype(str)) == ["20261102_010000_2"]
    assert df["outcome"].iloc[0] == "skipped"
    assert df["n_compared_jp"].iloc[0] == "null"


def test_output_writes_markdown_file(tmp_path, monkeypatch, capsys):
    results_dir = tmp_path / "backtest_promotion"
    results_dir.mkdir()
    _write_three_runs(results_dir)
    out = tmp_path / "out.md"
    _run(monkeypatch, "--dir", str(results_dir), "--output", str(out))

    assert capsys.readouterr().out == ""
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("| file |")
    assert len(_table_rows(lines)) == 3
