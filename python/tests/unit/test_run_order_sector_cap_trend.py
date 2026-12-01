"""run_order_sector_cap_trend.py（業種の上限で落とした数の流れの表の CLI）の枝のテスト（#2398）。"""

import json
import sys

import pandas as pd


def _write_three_days(directory):
    """3日分の 8:50 の記録を書く（業種の上限の鍵の無い古い日を1つ混ぜる）。"""
    records = {
        "2026-11-01": {"skip_reasons": {}},
        "2026-11-02": {"sector_cap_by_sector": {"Tech": 2, "Bank": 1}},
        "2026-11-03": {"sector_cap_by_sector": {"Tech": 1}},
        "2026-11-04": {"sector_cap_by_sector": {"Bank": 3, "Tech": 0}},
    }
    for day, record in records.items():
        (directory / f"{day}.json").write_text(json.dumps(record), encoding="utf-8")


def _run(monkeypatch, *args):
    import run_order_sector_cap_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_order_sector_cap_trend.py", *args])
    cli.main()


def _table_rows(lines):
    """Markdown の表の行を、見出しの列の名前で引ける dict の list にする。"""
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(header, (c.strip() for c in ln.strip("|").split("|")))) for ln in lines[2:]]


def _data_dir(tmp_path):
    data = tmp_path / "orders"
    data.mkdir()
    _write_three_days(data)
    return data


def test_no_args_prints_daily_markdown(tmp_path, monkeypatch, capsys):
    data = _data_dir(tmp_path)
    _run(monkeypatch, "--dir", str(data))
    lines = capsys.readouterr().out.splitlines()

    assert lines[0] == "| date | sector | dropped |"
    assert set(lines[1].replace("|", "").split()) == {"---"}
    rows = _table_rows(lines)
    # 鍵の無い 2026-11-01 は行を作らない。日の中は落とした数の多い順
    assert [(r["date"], r["sector"], r["dropped"]) for r in rows] == [
        ("2026-11-02", "Tech", "2"),
        ("2026-11-02", "Bank", "1"),
        ("2026-11-03", "Tech", "1"),
        ("2026-11-04", "Bank", "3"),
        ("2026-11-04", "Tech", "0"),
    ]


def test_dir_defaults_to_results_orders(tmp_path, monkeypatch, capsys):
    import run_order_sector_cap_trend as cli

    _data_dir(tmp_path)
    monkeypatch.setattr(cli, "get_results_dir", lambda: str(tmp_path))
    _run(monkeypatch)

    rows = _table_rows(capsys.readouterr().out.splitlines())
    assert len(rows) == 5


def test_table_summary_prints_totals_per_sector(tmp_path, monkeypatch, capsys):
    data = _data_dir(tmp_path)
    _run(monkeypatch, "--dir", str(data), "--table", "summary")
    lines = capsys.readouterr().out.splitlines()

    assert lines[0] == "| sector | dropped | days | recorded_days |"
    rows = _table_rows(lines)
    assert [(r["sector"], r["dropped"], r["days"], r["recorded_days"]) for r in rows] == [
        ("Bank", "4", "2", "3"),
        ("Tech", "3", "2", "3"),
    ]


def test_tail_keeps_last_recorded_days(tmp_path, monkeypatch, capsys):
    data = _data_dir(tmp_path)
    _run(monkeypatch, "--dir", str(data), "--tail", "2")
    rows = _table_rows(capsys.readouterr().out.splitlines())

    # 鍵のある日のうち直近2日（2026-11-03・2026-11-04）だけ
    assert [(r["date"], r["sector"], r["dropped"]) for r in rows] == [
        ("2026-11-03", "Tech", "1"),
        ("2026-11-04", "Bank", "3"),
        ("2026-11-04", "Tech", "0"),
    ]


def test_tail_with_summary_counts_only_tail_days(tmp_path, monkeypatch, capsys):
    data = _data_dir(tmp_path)
    _run(monkeypatch, "--dir", str(data), "--table", "summary", "--tail", "1")
    rows = _table_rows(capsys.readouterr().out.splitlines())

    assert [(r["sector"], r["dropped"], r["days"], r["recorded_days"]) for r in rows] == [
        ("Bank", "3", "1", "1"),
        ("Tech", "0", "0", "1"),
    ]


def test_csv_output_writes_file_and_not_stdout(tmp_path, monkeypatch, capsys):
    data = _data_dir(tmp_path)
    out = tmp_path / "out.csv"
    _run(
        monkeypatch,
        *["--dir", str(data), "--table", "summary", "--format", "csv", "--output", str(out)],
    )

    # --output を渡したときは標準出力に書かない
    assert capsys.readouterr().out == ""
    df = pd.read_csv(out)
    assert list(df.columns) == ["sector", "dropped", "days", "recorded_days"]
    assert list(df["sector"]) == ["Bank", "Tech"]
    assert list(df["dropped"]) == [4, 3]


def test_csv_without_output_prints_daily_csv(tmp_path, monkeypatch, capsys):
    data = _data_dir(tmp_path)
    _run(monkeypatch, "--dir", str(data), "--format", "csv", "--tail", "1")

    assert capsys.readouterr().out.splitlines() == [
        "date,sector,dropped",
        "2026-11-04,Bank,3",
        "2026-11-04,Tech,0",
    ]
