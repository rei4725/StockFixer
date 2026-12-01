"""run_monthly_report_trend.py（月次レポートの流れの表の CLI）の枝のテスト（#2418）。"""

import sys

import pandas as pd


def _report(month, net_return, wf_jp_return):
    """KPI の節と市場ごとの2つの節（#2263・#1816）を持つ月次レポートの Markdown。"""
    return "\n".join(
        [
            f"# StockFixer 月次レポート {month}",
            "",
            "## KPI サマリー",
            "",
            "| 指標 | 値 |",
            "|---|---|",
            f"| Net Return | {net_return} |",
            "| Hit Rate | 51.00% |",
            "| 集計銘柄数 | 98 |",
            "| WF スナップショット | N/A |",
            "",
            "## Walk-Forward の市場ごとの内訳",
            "",
            "| 市場 | 銘柄数 | Net Return | Max Drawdown | Sharpe Ratio |",
            "|---|---|---|---|---|",
            f"| jp | 40 | {wf_jp_return} | -30.00% | -1.50 |",
            "| us | 60 | -39.88% | -45.00% | -2.10 |",
            "",
            "## 市場別の的中率と基準（直近30日）",
            "",
            "| 市場 | 件数 | 的中率 | 多数派の基準 | 差 | rank_corr |",
            "|---|---|---|---|---|---|",
            "| jp | 500 | 51.26% | 52.00% | -0.74pt | 0.03 |",
            "",
            "## ドリフト状況（直近30日）",
            "",
            "閾値超過銘柄数: 5",
            "",
        ]
    )


def _write_two_months(directory):
    """2か月分の月次レポートを、月の逆の順で書く。"""
    (directory / "2026-11_report.md").write_text(
        _report("2026-11", "-35.00%", "-24.29%"), encoding="utf-8"
    )
    (directory / "2026-10_report.md").write_text(
        _report("2026-10", "-22.15%", "-10.00%"), encoding="utf-8"
    )


def _run(monkeypatch, *args):
    import run_monthly_report_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_monthly_report_trend.py", *args])
    cli.main()


def _table_rows(lines):
    """Markdown の表の行を、見出しの列の名前で引ける dict の list にする。"""
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(header, (c.strip() for c in ln.strip("|").split("|")))) for ln in lines[2:]]


def test_no_args_prints_month_table_markdown(tmp_path, monkeypatch, capsys):
    _write_two_months(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path))
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("| month | net_return | max_drawdown |")
    assert set(lines[1].replace("|", "").split()) == {"---"}
    rows = _table_rows(lines)
    assert [(r["month"], r["net_return"]) for r in rows] == [
        ("2026-10", "-22.15%"),
        ("2026-11", "-35.00%"),
    ]
    assert rows[0]["symbol_count"] == "98"
    assert rows[0]["wf_snapshot"] == ""
    assert rows[0]["drift_symbol_count"] == "5"
    # 市場ごとの節の列は既定の表に出ない
    assert "section" not in rows[0]


def test_table_market_prints_month_section_market_rows(tmp_path, monkeypatch, capsys):
    _write_two_months(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--table", "market")
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("| month | section | market | symbol_count |")
    rows = _table_rows(lines)
    assert [(r["month"], r["section"], r["market"]) for r in rows] == [
        ("2026-10", "wf", "jp"),
        ("2026-10", "wf", "us"),
        ("2026-10", "baseline", "jp"),
        ("2026-11", "wf", "jp"),
        ("2026-11", "wf", "us"),
        ("2026-11", "baseline", "jp"),
    ]
    assert [r["net_return"] for r in rows if (r["section"], r["market"]) == ("wf", "jp")] == [
        "-10.00%",
        "-24.29%",
    ]
    assert rows[2]["hit_minus_majority"] == "-0.74pt"


def test_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    _run(monkeypatch, "--dir", str(tmp_path))

    assert capsys.readouterr().out == "データなし\n"


def test_csv_to_stdout(tmp_path, monkeypatch, capsys):
    _write_two_months(tmp_path)
    _run(monkeypatch, "--dir", str(tmp_path), "--format", "csv")
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("month,net_return,max_drawdown,sharpe_ratio,hit_rate,")
    assert len(lines) == 1 + 2
    assert lines[1].startswith("2026-10,-22.15%,,,51.00%,")


def test_table_market_csv_output_file_leaves_stdout_empty(tmp_path, monkeypatch, capsys):
    _write_two_months(tmp_path)
    out = tmp_path / "out.csv"
    _run(
        monkeypatch,
        *["--dir", str(tmp_path), "--table", "market", "--format", "csv", "--output", str(out)],
    )

    # --output を渡したときは標準出力に書かない
    assert capsys.readouterr().out == ""
    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert len(df) == 6
    assert list(df.columns[:3]) == ["month", "section", "market"]
    base = df[(df["month"] == "2026-11") & (df["section"] == "baseline")].iloc[0]
    assert (base["market"], base["count"], base["rank_corr"]) == ("jp", "500", "0.03")


def test_markdown_output_file_leaves_stdout_empty(tmp_path, monkeypatch, capsys):
    _write_two_months(tmp_path)
    out = tmp_path / "out.md"
    _run(monkeypatch, "--dir", str(tmp_path), "--output", str(out))

    assert capsys.readouterr().out == ""
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("| month | net_return |")
    assert len(lines) == 2 + 2
