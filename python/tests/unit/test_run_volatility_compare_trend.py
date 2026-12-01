"""run_volatility_compare_trend.py（値動きの量と損切りの線の比べの流れの CLI）の枝のテスト（#2418）。"""

import json
import sys

import pandas as pd
import pytest


def _form(name, k, total, dd, rov):
    return {
        "form": name,
        "k": k,
        "symbols": 3,
        "num_trades": 10,
        "stop_outs": 2,
        "max_drawdown": dd,
        "total_return": total,
        "return_over_volatility": rov,
    }


def _market(forms):
    return {
        "symbols_target": 4,
        "symbols_over_limit": 0,
        "symbols": 3,
        "symbols_failed": 1,
        "symbols_lacking_forecast": 0,
        "period": {"start": "2021-11-01", "end": "2026-11-06"},
        "forms": forms,
    }


def _write(directory, week, markets):
    report = {"week": week, "as_of": "2026-11-08", "markets": markets}
    (directory / f"{week}.json").write_text(json.dumps(report), encoding="utf-8")


def _write_two_weeks(directory):
    """2週分、us・jp の2市場、fixed と stop の2つの形の比べの JSON を書く。"""
    _write(
        directory,
        "2026-W46",
        {
            "us": _market(
                [_form("fixed", None, 0.1, -0.2, 0.5), _form("stop", 2.0, 0.3, -0.1, 0.4)]
            ),
            "jp": _market(
                [_form("fixed", None, -0.1, -0.3, 0.2), _form("stop", 2.0, 0.0, -0.2, 0.3)]
            ),
        },
    )
    _write(
        directory,
        "2026-W47",
        {
            "us": _market(
                [_form("fixed", None, 0.2, -0.2, 0.6), _form("stop", 2.0, 0.1, -0.1, 0.5)]
            ),
            "jp": _market(
                [_form("fixed", None, 0.0, -0.1, 0.1), _form("stop", 2.0, 0.4, -0.1, 0.3)]
            ),
        },
    )


def _run(monkeypatch, *args):
    import run_volatility_compare_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_volatility_compare_trend.py", *args])
    cli.main()


def _table_rows(lines):
    """Markdown の表の行を、見出しの列の名前で引ける dict の list にする。"""
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(header, (c.strip() for c in ln.strip("|").split("|")))) for ln in lines[2:]]


def test_no_args_prints_markdown_for_all_weeks_and_markets(tmp_path, monkeypatch, capsys):
    _write_two_weeks(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path))
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("| week | market | form | k |")
    assert set(lines[1].replace("|", "").split()) == {"---"}
    rows = _table_rows(lines)
    # 2週 × 2市場 × 2形。週・市場の順で、形は JSON の順
    assert [(r["week"], r["market"], r["form"]) for r in rows] == [
        ("2026-W46", "jp", "fixed"),
        ("2026-W46", "jp", "stop"),
        ("2026-W46", "us", "fixed"),
        ("2026-W46", "us", "stop"),
        ("2026-W47", "jp", "fixed"),
        ("2026-W47", "jp", "stop"),
        ("2026-W47", "us", "fixed"),
        ("2026-W47", "us", "stop"),
    ]
    # k の無い fixed は空、stop は 4 桁
    assert rows[0]["k"] == ""
    assert rows[1]["k"] == "2.0000"
    assert rows[3]["total_return_vs_fixed"] == "0.2000"


def test_market_filter_keeps_only_that_market(tmp_path, monkeypatch, capsys):
    _write_two_weeks(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--market", "jp")
    rows = _table_rows(capsys.readouterr().out.splitlines())

    assert [(r["week"], r["market"], r["form"]) for r in rows] == [
        ("2026-W46", "jp", "fixed"),
        ("2026-W46", "jp", "stop"),
        ("2026-W47", "jp", "fixed"),
        ("2026-W47", "jp", "stop"),
    ]
    # 差は同じ週・同じ市場の fixed との差のまま
    stop = [float(r["total_return_vs_fixed"]) for r in rows if r["form"] == "stop"]
    assert stop == pytest.approx([0.1, 0.4])


def test_market_without_rows_prints_no_data(tmp_path, monkeypatch, capsys):
    _write_two_weeks(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--market", "uk")

    assert capsys.readouterr().out == "データなし\n"


def test_csv_to_stdout(tmp_path, monkeypatch, capsys):
    _write_two_weeks(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--format", "csv", "--market", "us")
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("week,market,form,k,period_start,")
    assert len(lines) == 1 + 4
    assert lines[1].startswith("2026-W46,us,fixed,,2021-11-01,")
    assert lines[2].startswith("2026-W46,us,stop,2.0,2021-11-01,")


def test_csv_output_file_leaves_stdout_empty(tmp_path, monkeypatch, capsys):
    _write_two_weeks(tmp_path)
    out = tmp_path / "out.csv"
    _run(monkeypatch, "--dir", str(tmp_path), "--format", "csv", "--output", str(out))

    # --output を渡したときは標準出力に書かない
    assert capsys.readouterr().out == ""
    df = pd.read_csv(out)
    assert len(df) == 8
    us_stop = df[(df["week"] == "2026-W47") & (df["market"] == "us") & (df["form"] == "stop")]
    row = us_stop.iloc[0]
    assert row["total_return_vs_fixed"] == pytest.approx(-0.1)
    assert row["max_drawdown_vs_fixed"] == pytest.approx(0.1)
    assert row["return_over_volatility_vs_fixed"] == pytest.approx(-0.1)


def test_markdown_output_file_leaves_stdout_empty(tmp_path, monkeypatch, capsys):
    _write_two_weeks(tmp_path)
    out = tmp_path / "out.md"
    _run(monkeypatch, "--dir", str(tmp_path), "--market", "us", "--output", str(out))

    assert capsys.readouterr().out == ""
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("| week | market | form | k |")
    assert len(lines) == 2 + 4
