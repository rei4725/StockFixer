"""run_walk_forward_trend.py（週の Walk-Forward の流れの表の CLI）の枝のテスト（#2418）。"""

import sys

import pandas as pd
import pytest

_HEADER = (
    "market,symbol,total_return,sharpe_ratio,max_drawdown,cost_impact_return,"
    "win_rate,num_trades,error\n"
)
_RUN1 = (
    _HEADER + "us,AAPL,0.10,1.0,-0.05,0.08,0.6,10,\n" + "jp,7203,-0.20,-1.0,-0.25,-0.22,0.5,6,\n"
)
_RUN2 = _HEADER + "us,AAPL,0.30,2.0,-0.15,0.20,0.4,20,\n" + "jp,7203,,,,,,,wf_df is empty\n"


def _write_two_runs(directory):
    """2回分（us・jp の2銘柄ずつ）の wf_summary を書く。2回目の jp は error の行。"""
    (directory / "wf_summary_20261116_000000.csv").write_text(_RUN1, encoding="utf-8")
    (directory / "wf_summary_20261123_000000.csv").write_text(_RUN2, encoding="utf-8")


def _run(monkeypatch, *args):
    import run_walk_forward_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_walk_forward_trend.py", *args])
    cli.main()


def _table_rows(lines):
    """Markdown の表の行を、見出しの列の名前で引ける dict の list にする。"""
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(header, (c.strip() for c in ln.strip("|").split("|")))) for ln in lines[2:]]


def test_no_args_prints_markdown_for_all_runs_and_markets(tmp_path, monkeypatch, capsys):
    _write_two_runs(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path))
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("| run | market | n_symbols | n_errors | total_return_mean |")
    assert set(lines[1].replace("|", "").split()) == {"---"}
    rows = _table_rows(lines)
    # 2回 × (ALL・jp・us)
    assert [(r["run"], r["market"]) for r in rows] == [
        ("20261116_000000", "ALL"),
        ("20261116_000000", "jp"),
        ("20261116_000000", "us"),
        ("20261123_000000", "ALL"),
        ("20261123_000000", "jp"),
        ("20261123_000000", "us"),
    ]
    all2 = rows[3]
    assert (all2["n_symbols"], all2["n_errors"]) == ("2", "1")
    assert float(all2["total_return_mean"]) == pytest.approx(0.30)
    # error の行だけの市場の成績は欠け（null）
    assert rows[4]["total_return_mean"] == "null"


def test_market_filter_keeps_only_that_market(tmp_path, monkeypatch, capsys):
    _write_two_runs(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--market", "us")
    rows = _table_rows(capsys.readouterr().out.splitlines())

    assert [(r["run"], r["market"]) for r in rows] == [
        ("20261116_000000", "us"),
        ("20261123_000000", "us"),
    ]
    assert [float(r["total_return_mean"]) for r in rows] == pytest.approx([0.10, 0.30])


def test_market_all_keeps_only_all_rows(tmp_path, monkeypatch, capsys):
    _write_two_runs(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--market", "ALL")
    rows = _table_rows(capsys.readouterr().out.splitlines())

    assert [(r["run"], r["market"], r["n_symbols"]) for r in rows] == [
        ("20261116_000000", "ALL", "2"),
        ("20261123_000000", "ALL", "2"),
    ]
    assert float(rows[0]["total_return_mean"]) == pytest.approx(-0.05)


def test_market_without_rows_prints_no_data(tmp_path, monkeypatch, capsys):
    _write_two_runs(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--market", "uk")

    assert capsys.readouterr().out == "データなし\n"


def test_csv_to_stdout_writes_null_for_missing(tmp_path, monkeypatch, capsys):
    _write_two_runs(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--format", "csv", "--market", "jp")
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("run,market,n_symbols,n_errors,total_return_mean,")
    assert len(lines) == 3
    assert lines[1].startswith("20261116_000000,jp,1,0,-0.2,")
    assert lines[2].startswith("20261123_000000,jp,1,1,null,")


def test_csv_output_file_leaves_stdout_empty(tmp_path, monkeypatch, capsys):
    _write_two_runs(tmp_path)
    out = tmp_path / "out.csv"
    _run(monkeypatch, "--dir", str(tmp_path), "--format", "csv", "--output", str(out))

    # --output を渡したときは標準出力に書かない
    assert capsys.readouterr().out == ""
    df = pd.read_csv(out, na_values=["null"], dtype={"run": str})
    assert len(df) == 6
    assert list(df["market"]) == ["ALL", "jp", "us", "ALL", "jp", "us"]
    us2 = df[(df["run"] == "20261123_000000") & (df["market"] == "us")].iloc[0]
    assert us2["num_trades_mean"] == pytest.approx(20.0)
    jp2 = df[(df["run"] == "20261123_000000") & (df["market"] == "jp")].iloc[0]
    assert pd.isna(jp2["total_return_mean"])


def test_markdown_output_file_leaves_stdout_empty(tmp_path, monkeypatch, capsys):
    _write_two_runs(tmp_path)
    out = tmp_path / "out.md"
    _run(monkeypatch, "--dir", str(tmp_path), "--output", str(out))

    assert capsys.readouterr().out == ""
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("| run | market |")
    assert len(lines) == 2 + 6
