"""予想の回の記録の流れの表のテスト（#2459）"""

import json
import sys

import pandas as pd

from src.reporting.prediction_coverage_trend import (
    TREND_COLUMNS,
    format_prediction_coverage_csv,
    format_prediction_coverage_markdown,
    load_prediction_coverage_trend,
)


def _section(n_predicted, n_total, stale, errors=(), n_other=0):
    return {
        "label": "x",
        "recorded_at": "2026-12-01T00:00:00Z",
        "n_predicted": n_predicted,
        "n_total": n_total,
        "n_stale": len(stale),
        "n_error": len(errors),
        "n_other": n_other,
        "stale_symbols": [{"market": m, "symbol": s} for m, s in stale],
        "error_symbols": [{"market": m, "symbol": s} for m, s in errors],
    }


def _write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def _two_days(tmp_path):
    # 1日目: production と challenger。2日目: production だけ。古い銘柄 jp/7203 が重なる
    _write(
        tmp_path / "2026-12-01.json",
        {
            "date": "2026-12-01",
            # 節の書かれた順と、表の節の順（production が先）が違っても並べ直す
            "challenger": _section(9, 10, [("us", "AAPL")]),
            "production": _section(7, 10, [("jp", "7203"), ("jp", "6758")], [("us", "MSFT")]),
        },
    )
    _write(
        tmp_path / "2026-12-02.json",
        {
            "date": "2026-12-02",
            "production": _section(9, 12, [("jp", "7203"), ("us", "NVDA"), ("us", "AAPL")]),
        },
    )


def test_rows_in_date_and_section_order_with_hand_counted_values(tmp_path):
    _two_days(tmp_path)

    df = load_prediction_coverage_trend(str(tmp_path))

    assert list(df.columns) == TREND_COLUMNS
    assert list(zip(df["date"], df["section"])) == [
        ("2026-12-01", "production"),
        ("2026-12-01", "challenger"),
        ("2026-12-02", "production"),
    ]
    # coverage: 7/10, 9/10, 9/12
    assert df["coverage"].tolist() == [0.7, 0.9, 0.75]
    # 1日目は前の記録が無く空。2日目の production は jp/7203 だけが前の production と重なる
    # （us/AAPL は前の challenger の古い銘柄で、production とは数えない）
    assert pd.isna(df.loc[0, "n_stale_repeated"])
    assert pd.isna(df.loc[1, "n_stale_repeated"])
    assert df.loc[2, "n_stale_repeated"] == 1
    assert df["n_stale"].tolist() == [2, 1, 3]
    assert df["n_error"].tolist() == [1, 0, 0]
    assert df["n_predicted"].tolist() == [7, 9, 9]
    assert df["n_total"].tolist() == [10, 10, 12]


def test_bad_files_are_skipped_and_zero_total_gives_null_coverage(tmp_path):
    (tmp_path / "2026-11-28.json").write_text("{broken", encoding="utf-8")
    _write(tmp_path / "2026-11-29.json", [1, 2, 3])
    _write(tmp_path / "note.json", {"production": _section(1, 1, [])})
    _write(tmp_path / "2026-11-30-old.json", {"production": _section(1, 1, [])})
    _write(
        tmp_path / "2026-12-01.json",
        {"production": _section(0, 0, []), "other": _section(1, 2, [])},
    )

    df = load_prediction_coverage_trend(str(tmp_path))

    assert list(zip(df["date"], df["section"])) == [("2026-12-01", "production")]
    assert pd.isna(df.loc[0, "coverage"])
    assert "null" in format_prediction_coverage_csv(df).splitlines()[1]
    assert ",0.0," not in format_prediction_coverage_csv(df)


def test_missing_total_gives_null_coverage_and_markdown_writes_null(tmp_path):
    _write(tmp_path / "2026-12-01.json", {"production": {"n_predicted": 3}})

    df = load_prediction_coverage_trend(str(tmp_path))
    text = format_prediction_coverage_markdown(df)

    assert pd.isna(df.loc[0, "coverage"])
    assert text.splitlines()[2] == (
        "| 2026-12-01 | production | 3 | null | null | null | null | null | null |"
    )


def test_empty_dir_gives_empty_table(tmp_path):
    df = load_prediction_coverage_trend(str(tmp_path / "missing"))

    assert df.empty
    assert list(df.columns) == TREND_COLUMNS
    assert format_prediction_coverage_markdown(df) == "データなし"


def test_cli_tail_and_csv(tmp_path, monkeypatch, capsys):
    import run_prediction_coverage_trend as cli

    _two_days(tmp_path)
    argv = ["run_prediction_coverage_trend.py", "--dir", str(tmp_path), "--tail", "1"]
    monkeypatch.setattr(sys, "argv", argv + ["--format", "csv"])
    cli.main()
    lines = capsys.readouterr().out.splitlines()

    assert lines[0] == ",".join(TREND_COLUMNS)
    assert lines[1:] == ["2026-12-02,production,9,12,0.75,3,0,0,1"]

    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    markdown = capsys.readouterr().out.splitlines()
    assert markdown[0].startswith("| date | section |")
    assert markdown[2] == "| 2026-12-02 | production | 9 | 12 | 0.75 | 3 | 0 | 0 | 1 |"


def test_cli_without_records_prints_no_data(tmp_path, monkeypatch, capsys):
    import run_prediction_coverage_trend as cli

    output = tmp_path / "out.md"
    argv = ["run_prediction_coverage_trend.py", "--dir", str(tmp_path), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()

    assert capsys.readouterr().out == ""
    assert output.read_text(encoding="utf-8") == "データなし\n"
