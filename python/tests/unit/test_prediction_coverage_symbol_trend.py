"""予想を出せなかった銘柄ごとの表と、その CLI のテスト（#2774）。"""

import json
import sys

import pandas as pd

from src.reporting.prediction_coverage_symbol_trend import (
    SYMBOL_TREND_COLUMNS,
    format_prediction_coverage_symbol_trend_csv,
    format_prediction_coverage_symbol_trend_markdown,
    load_prediction_coverage_symbol_trend,
)


def _symbols(pairs):
    return [{"market": m, "symbol": s} for m, s in pairs]


def _section(stale=(), errors=(), other=None):
    section = {
        "label": "x",
        "n_predicted": 5,
        "n_total": 8,
        "n_stale": len(stale),
        "n_error": len(errors),
        "n_other": len(other) if other is not None else 1,
        "stale_symbols": _symbols(stale),
        "error_symbols": _symbols(errors),
    }
    if other is not None:
        section["other_symbols"] = _symbols(other)
    return section


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _three_days(directory):
    # 1日目: 古い記録の形（production に other_symbols の鍵が無い）
    _write(
        directory / "2026-12-03.json",
        {
            "production": _section(stale=[("us", "KVUE"), ("us", "PSKY")]),
            "challenger": _section(stale=[("us", "KVUE"), ("us", "PSKY")]),
        },
    )
    # 2日目: 同じ日に同じ銘柄が重なる（stale の重なりと、stale と error の重なり）
    _write(
        directory / "2026-12-04.json",
        {
            "production": _section(
                stale=[("us", "KVUE"), ("us", "KVUE"), ("us", "PSKY")],
                errors=[("us", "KVUE"), ("jp", "7203")],
                other=[],
            ),
            "challenger": _section(stale=[("us", "PSKY")]),
        },
    )
    # 3日目: production に other_symbols。challenger は鍵が無い
    _write(
        directory / "2026-12-07.json",
        {
            "production": _section(stale=[("us", "KVUE"), ("us", "PSKY")], other=[("us", "TECH")]),
            "challenger": _section(stale=[("us", "KVUE")]),
        },
    )


def _row(df, section, market, symbol):
    hit = df[(df["section"] == section) & (df["market"] == market) & (df["symbol"] == symbol)]
    assert len(hit) == 1
    return hit.iloc[0].to_dict()


def test_rows_count_days_kinds_and_sections(tmp_path):
    """続いた日数・最初と最後の日・種類ごとの数を、節ごとに分けて数え、多い順に並べる。"""
    _three_days(tmp_path)

    result = load_prediction_coverage_symbol_trend(str(tmp_path))

    assert result.n_record_days == 3
    df = result.table
    assert list(df.columns) == SYMBOL_TREND_COLUMNS
    # 並びは n_days の多い順、同じなら section（production が先）・market・symbol の順
    assert list(zip(df["section"], df["market"], df["symbol"], df["n_days"])) == [
        ("production", "us", "KVUE", 3),
        ("production", "us", "PSKY", 3),
        ("challenger", "us", "KVUE", 2),
        ("challenger", "us", "PSKY", 2),
        ("production", "jp", "7203", 1),
        ("production", "us", "TECH", 1),
    ]

    kvue = _row(df, "production", "us", "KVUE")
    # 12-04 は stale の重なりと error があっても1日。stale は1日に1回まで
    assert (kvue["n_days"], kvue["n_stale"], kvue["n_error"], kvue["n_other"]) == (3, 3, 1, 0)
    assert (kvue["first_date"], kvue["last_date"]) == ("2026-12-03", "2026-12-07")

    tech = _row(df, "production", "us", "TECH")
    assert (tech["n_days"], tech["n_stale"], tech["n_error"], tech["n_other"]) == (1, 0, 0, 1)
    assert (tech["first_date"], tech["last_date"]) == ("2026-12-07", "2026-12-07")

    ch_kvue = _row(df, "challenger", "us", "KVUE")
    # 12-04 に challenger で出なかったので、日数は2で、first と last は離れる
    assert (ch_kvue["n_days"], ch_kvue["first_date"], ch_kvue["last_date"]) == (
        2,
        "2026-12-03",
        "2026-12-07",
    )
    ch_psky = _row(df, "challenger", "us", "PSKY")
    assert (ch_psky["first_date"], ch_psky["last_date"]) == ("2026-12-03", "2026-12-04")


def test_n_other_not_counted_without_other_symbols_key(tmp_path):
    """other_symbols の鍵の無い節は、n_other が正でも n_other を数えない。"""
    _three_days(tmp_path)

    df = load_prediction_coverage_symbol_trend(str(tmp_path)).table

    assert df[df["section"] == "challenger"]["n_other"].tolist() == [0, 0]
    assert df["n_other"].sum() == 1


def test_broken_lists_and_sections_are_skipped(tmp_path):
    """形の違う一覧・節はその種類（節）を数えず、ほかの種類は数える。"""
    section = _section(errors=[("us", "A")])
    section["stale_symbols"] = ["broken"]
    _write(tmp_path / "2026-12-05.json", {"production": section, "challenger": "broken"})

    df = load_prediction_coverage_symbol_trend(str(tmp_path)).table

    assert list(zip(df["section"], df["symbol"], df["n_stale"], df["n_error"])) == [
        ("production", "A", 0, 1)
    ]


def test_empty_records_show_no_data(tmp_path):
    """記録が無ければ Markdown は「データなし」、CSV は見出しだけ。"""
    result = load_prediction_coverage_symbol_trend(str(tmp_path))

    assert result.n_record_days == 0
    assert format_prediction_coverage_symbol_trend_markdown(result.table) == "データなし"
    csv_text = format_prediction_coverage_symbol_trend_csv(result.table)
    assert csv_text.strip() == ",".join(SYMBOL_TREND_COLUMNS)


def test_markdown_row_values(tmp_path):
    _three_days(tmp_path)

    df = load_prediction_coverage_symbol_trend(str(tmp_path)).table
    lines = format_prediction_coverage_symbol_trend_markdown(df).splitlines()

    assert lines[0].startswith("| section | market | symbol | n_days |")
    assert lines[2] == "| production | us | KVUE | 3 | 2026-12-03 | 2026-12-07 | 3 | 1 | 0 |"


def test_cli_markdown_prints_table_and_record_days(tmp_path, monkeypatch, capsys):
    import run_prediction_coverage_symbol_trend as cli

    _three_days(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["run_prediction_coverage_symbol_trend.py", "--dir", str(tmp_path)]
    )
    cli.main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("| section | market | symbol | n_days |")
    assert lines[-1] == "記録のある日: 3"


def _mixed_other_keys(directory):
    # 1日目: どちらの節も other_symbols の鍵が無い
    _write(
        directory / "2026-12-03.json",
        {
            "production": _section(stale=[("us", "KVUE")]),
            "challenger": _section(stale=[("us", "KVUE")]),
        },
    )
    # 2日目: production だけに other_symbols の鍵がある
    _write(
        directory / "2026-12-07.json",
        {
            "production": _section(stale=[("us", "KVUE")], other=[("us", "TECH")]),
            "challenger": _section(stale=[("us", "KVUE")]),
        },
    )
    # 3日目: 両方に other_symbols の鍵がある
    _write(
        directory / "2026-12-11.json",
        {
            "production": _section(stale=[("us", "KVUE")], other=[("us", "TECH")]),
            "challenger": _section(stale=[("us", "KVUE")], other=[("us", "SOFT")]),
        },
    )


def test_recorded_days_count_days_with_each_list_key(tmp_path):
    """節と種類ごとに、一覧の鍵があった日だけを数える。n_record_days は変えない。"""
    _mixed_other_keys(tmp_path)

    result = load_prediction_coverage_symbol_trend(str(tmp_path))

    assert result.n_record_days == 3
    assert result.recorded_days == {
        "production": {"stale": 3, "error": 3, "other": 2},
        "challenger": {"stale": 3, "error": 3, "other": 1},
    }


def test_recorded_days_skip_days_without_section(tmp_path):
    """節が無い日・節が形の違う日は、その節のどの種類の日数にも数えない。"""
    _write(tmp_path / "2026-12-03.json", {"production": _section(stale=[("us", "A")], other=[])})
    _write(tmp_path / "2026-12-04.json", {"production": _section(), "challenger": "broken"})
    section = _section(other=[])
    section["stale_symbols"] = ["broken"]
    _write(tmp_path / "2026-12-05.json", {"production": section, "challenger": _section()})

    result = load_prediction_coverage_symbol_trend(str(tmp_path))

    assert result.n_record_days == 3
    assert result.recorded_days == {
        "production": {"stale": 2, "error": 3, "other": 2},
        "challenger": {"stale": 1, "error": 1, "other": 0},
    }


def test_cli_markdown_prints_recorded_days(tmp_path, monkeypatch, capsys):
    import run_prediction_coverage_symbol_trend as cli

    _mixed_other_keys(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["run_prediction_coverage_symbol_trend.py", "--dir", str(tmp_path)]
    )
    cli.main()
    lines = capsys.readouterr().out.splitlines()
    assert "一覧の鍵のあった日 production: stale 3, error 3, other 2" in lines
    assert "一覧の鍵のあった日 challenger: stale 3, error 3, other 1" in lines
    assert lines[-1] == "記録のある日: 3"


def test_cli_csv_output_writes_table_only(tmp_path, monkeypatch, capsys):
    import run_prediction_coverage_symbol_trend as cli

    record_dir = tmp_path / "prediction_coverage"
    _three_days(record_dir)
    out = tmp_path / "out.csv"
    argv = ["run_prediction_coverage_symbol_trend.py", "--dir", str(record_dir)]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert capsys.readouterr().out == ""
    df = pd.read_csv(out, dtype=str)
    assert list(df.columns) == SYMBOL_TREND_COLUMNS
    assert list(zip(df["section"], df["symbol"], df["n_days"])) == [
        ("production", "KVUE", "3"),
        ("production", "PSKY", "3"),
        ("challenger", "KVUE", "2"),
        ("challenger", "PSKY", "2"),
        ("production", "7203", "1"),
        ("production", "TECH", "1"),
    ]
    assert "記録のある日" not in out.read_text(encoding="utf-8")


def test_cli_csv_to_stdout_with_no_records(tmp_path, monkeypatch, capsys):
    import run_prediction_coverage_symbol_trend as cli

    argv = ["run_prediction_coverage_symbol_trend.py", "--dir", str(tmp_path), "--format", "csv"]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert capsys.readouterr().out.strip() == ",".join(SYMBOL_TREND_COLUMNS)
