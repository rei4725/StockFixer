"""run_paper_weekly_trend.py（紙の売買の週の成績の流れの表の CLI）の枝のテスト（#2398）。"""

import json
import sys

import pandas as pd
import pytest


def _section(weekly, excess):
    return {
        "benchmark_ticker": "BENCH",
        "weekly_return": weekly,
        "benchmark_return": weekly - excess,
        "excess_return": excess,
        "excess_return_unscaled": excess,
        "exposure": 0.5,
        "excess_basis": "exposure_scaled",
        "fills": 3,
        "partial_week": False,
    }


def _write_two_weeks(directory):
    """2週分、2市場（jp・us）の紙の週の JSON を書く。"""
    for week, jp, us in [("2026-W46", 0.01, 0.02), ("2026-W47", 0.03, -0.01)]:
        report = {
            "week": week,
            "start": "2026-11-09",
            "end": "2026-11-13",
            "markets": {"jp": _section(jp, 0.005), "us": _section(us, -0.005)},
        }
        (directory / f"{week}.json").write_text(json.dumps(report), encoding="utf-8")


def _run(monkeypatch, *args):
    import run_paper_weekly_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_paper_weekly_trend.py", *args])
    cli.main()


def _table_rows(lines):
    """Markdown の表の行を、見出しの列の名前で引ける dict の list にする。"""
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(header, (c.strip() for c in ln.strip("|").split("|")))) for ln in lines[2:]]


def test_no_args_prints_markdown_for_all_markets(tmp_path, monkeypatch, capsys):
    data = tmp_path / "paper"
    data.mkdir()
    _write_two_weeks(data)
    _run(monkeypatch, "--dir", str(data))
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("| week | start | end | market |")
    assert set(lines[1].replace("|", "").split()) == {"---"}
    rows = _table_rows(lines)
    # 2週 × 2市場
    assert [(r["week"], r["market"]) for r in rows] == [
        ("2026-W46", "jp"),
        ("2026-W46", "us"),
        ("2026-W47", "jp"),
        ("2026-W47", "us"),
    ]


def test_dir_defaults_to_results_paper(tmp_path, monkeypatch, capsys):
    import run_paper_weekly_trend as cli

    data = tmp_path / "paper"
    data.mkdir()
    _write_two_weeks(data)
    monkeypatch.setattr(cli, "get_results_dir", lambda: str(tmp_path))
    _run(monkeypatch)

    rows = _table_rows(capsys.readouterr().out.splitlines())
    assert len(rows) == 4


def test_market_filter_keeps_only_that_market(tmp_path, monkeypatch, capsys):
    data = tmp_path / "paper"
    data.mkdir()
    _write_two_weeks(data)
    _run(monkeypatch, "--dir", str(data), "--market", "us")
    rows = _table_rows(capsys.readouterr().out.splitlines())

    assert [(r["week"], r["market"]) for r in rows] == [("2026-W46", "us"), ("2026-W47", "us")]
    assert [float(r["weekly_return"]) for r in rows] == pytest.approx([0.02, -0.01])
    # 累計は市場ごと（絞る前に計算した us の値）
    assert [float(r["cum_weekly_return"]) for r in rows] == pytest.approx([0.02, 1.02 * 0.99 - 1.0])


def test_market_filter_with_no_match_prints_no_data(tmp_path, monkeypatch, capsys):
    data = tmp_path / "paper"
    data.mkdir()
    _write_two_weeks(data)
    _run(monkeypatch, "--dir", str(data), "--market", "xx")

    assert capsys.readouterr().out == "データなし\n"


def test_csv_output_writes_file_and_not_stdout(tmp_path, monkeypatch, capsys):
    data = tmp_path / "paper"
    data.mkdir()
    _write_two_weeks(data)
    out = tmp_path / "out.csv"
    _run(monkeypatch, "--dir", str(data), "--format", "csv", "--output", str(out))

    # --output を渡したときは標準出力に書かない
    assert capsys.readouterr().out == ""
    df = pd.read_csv(out)
    assert list(df.columns[:4]) == ["week", "start", "end", "market"]
    assert list(zip(df["week"], df["market"])) == [
        ("2026-W46", "jp"),
        ("2026-W46", "us"),
        ("2026-W47", "jp"),
        ("2026-W47", "us"),
    ]
    assert list(df["weekly_return"]) == pytest.approx([0.01, 0.02, 0.03, -0.01])


def test_csv_without_output_prints_csv(tmp_path, monkeypatch, capsys):
    data = tmp_path / "paper"
    data.mkdir()
    _write_two_weeks(data)
    _run(monkeypatch, "--dir", str(data), "--format", "csv", "--market", "jp")
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("week,start,end,market,")
    assert len(lines) == 3
    assert all(",jp," in ln for ln in lines[1:])


def _write_with_allocation(directory):
    """2週分の紙の週の JSON に、核の allocation の行を足して書く（#3681）。"""
    _write_two_weeks(directory)
    for week, weekly in [("2026-W46", 0.04), ("2026-W47", -0.02)]:
        path = directory / f"{week}.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        report["cores"] = {"allocation": {"weekly_return": weekly, "exposure": 0.9}}
        path.write_text(json.dumps(report), encoding="utf-8")


def test_with_cores_adds_allocation_rows(tmp_path, monkeypatch, capsys):
    data = tmp_path / "paper"
    data.mkdir()
    _write_with_allocation(data)
    _run(monkeypatch, "--dir", str(data), "--with-cores", "--market", "allocation")
    rows = _table_rows(capsys.readouterr().out.splitlines())

    assert [(r["week"], r["market"]) for r in rows] == [
        ("2026-W46", "allocation"),
        ("2026-W47", "allocation"),
    ]
    assert [float(r["cum_weekly_return"]) for r in rows] == pytest.approx([0.04, 1.04 * 0.98 - 1.0])


def test_without_with_cores_ignores_allocation(tmp_path, monkeypatch, capsys):
    data = tmp_path / "paper"
    data.mkdir()
    _write_with_allocation(data)
    _run(monkeypatch, "--dir", str(data))
    rows = _table_rows(capsys.readouterr().out.splitlines())

    assert [(r["week"], r["market"]) for r in rows] == [
        ("2026-W46", "jp"),
        ("2026-W46", "us"),
        ("2026-W47", "jp"),
        ("2026-W47", "us"),
    ]
