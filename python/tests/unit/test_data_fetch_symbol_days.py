"""取得の記録の銘柄の一覧を銘柄ごとにまとめる表（#2785）のテスト。"""

import json
import sys

from src.reporting.data_fetch_symbol_days import (
    SYMBOL_DAYS_COLUMNS,
    build_data_fetch_symbol_days,
    format_symbol_days_csv,
    format_symbol_days_markdown,
    load_data_fetch_symbol_days,
)

# 12-04: 一覧の鍵が無い古い形（数だけ）。12-05・12-07: 一覧の鍵がある形
_OLD = {
    "total": 3,
    "failed_symbols": [{"market": "us", "symbol": "MSFT", "error": "x"}],
    "markets": [{"market": "us", "total": 3, "skipped_other": 3}],
}
_NEW_1 = {
    "total": 3,
    "failed_symbols": [],
    "price_step_symbols": [{"market": "jp", "symbol": "8306"}],
    "stale_bar_symbols": [{"market": "jp", "symbol": "7203", "last_bar": "2026-12-04", "days": 1}],
    "skipped_macro_symbols": [],
    "skipped_other_symbols": [
        {"market": "us", "symbol": "KVUE"},
        {"market": "us", "symbol": "PSKY"},
    ],
}
_NEW_2 = {
    "total": 3,
    "failed_symbols": [{"market": "us", "symbol": "MSFT", "error": "y"}],
    "price_step_symbols": [],
    "stale_bar_symbols": [],
    "skipped_macro_symbols": [],
    "skipped_other_symbols": [
        {"market": "us", "symbol": "KVUE"},
        {"market": "us", "symbol": "VYLR"},
    ],
}


def _write(tmp_path) -> None:
    for date, data in (("2026-12-04", _OLD), ("2026-12-05", _NEW_1), ("2026-12-07", _NEW_2)):
        (tmp_path / f"{date}.json").write_text(json.dumps(data), encoding="utf-8")


def _rows(df) -> dict:
    return {
        (r["kind"], r["market"], r["symbol"]): (
            r["days"],
            r["first_date"],
            r["last_date"],
            r["recorded_days"],
        )
        for _, r in df.iterrows()
    }


def test_days_first_and_last_per_kind_market_symbol(tmp_path):
    _write(tmp_path)
    df = load_data_fetch_symbol_days(str(tmp_path))

    assert list(df.columns) == SYMBOL_DAYS_COLUMNS
    assert _rows(df) == {
        # failed_symbols は古い形にもあるので3日とも数える
        ("failed", "us", "MSFT"): (2, "2026-12-04", "2026-12-07", 3),
        ("price_step", "jp", "8306"): (1, "2026-12-05", "2026-12-05", 2),
        ("stale_bar", "jp", "7203"): (1, "2026-12-05", "2026-12-05", 2),
        # 12-04 は一覧の鍵が無いので数えない（数の上では skipped_other が 3 でも）
        ("skipped_other", "us", "KVUE"): (2, "2026-12-05", "2026-12-07", 2),
        ("skipped_other", "us", "PSKY"): (1, "2026-12-05", "2026-12-05", 2),
        ("skipped_other", "us", "VYLR"): (1, "2026-12-07", "2026-12-07", 2),
    }
    assert list(df["kind"]) == [
        "failed",
        "price_step",
        "stale_bar",
        "skipped_other",
        "skipped_other",
        "skipped_other",
    ]


def test_old_records_only_give_empty_table():
    df = build_data_fetch_symbol_days([("2026-12-04", {"total": 3, "markets": []})])
    assert df.empty and list(df.columns) == SYMBOL_DAYS_COLUMNS
    assert format_symbol_days_markdown(df) == "データなし"


def test_duplicates_in_one_day_count_once_and_bad_entries_are_skipped():
    data = {
        "skipped_other_symbols": [
            {"market": "us", "symbol": "KVUE"},
            {"market": "us", "symbol": "KVUE"},
            {"market": "us"},
            "KVUE",
        ]
    }
    df = build_data_fetch_symbol_days([("2026-12-05", data)])
    assert _rows(df) == {("skipped_other", "us", "KVUE"): (1, "2026-12-05", "2026-12-05", 1)}


def test_bad_files_are_skipped(tmp_path):
    _write(tmp_path)
    (tmp_path / "2026-12-06.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-12-03.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "latest.json").write_text(json.dumps(_NEW_2), encoding="utf-8")

    df = load_data_fetch_symbol_days(str(tmp_path))

    assert _rows(df)[("skipped_other", "us", "KVUE")] == (2, "2026-12-05", "2026-12-07", 2)


def test_tail_limits_to_last_days(tmp_path):
    _write(tmp_path)
    df = load_data_fetch_symbol_days(str(tmp_path), tail=1)
    assert _rows(df) == {
        ("failed", "us", "MSFT"): (1, "2026-12-07", "2026-12-07", 1),
        ("skipped_other", "us", "KVUE"): (1, "2026-12-07", "2026-12-07", 1),
        ("skipped_other", "us", "VYLR"): (1, "2026-12-07", "2026-12-07", 1),
    }


def test_formats():
    df = build_data_fetch_symbol_days([("2026-12-07", _NEW_2)])
    csv_lines = format_symbol_days_csv(df).splitlines()
    assert csv_lines[0].split(",") == SYMBOL_DAYS_COLUMNS
    assert csv_lines[1] == "failed,us,MSFT,1,2026-12-07,2026-12-07,1"
    assert "| skipped_other | us | KVUE | 1 | 2026-12-07 | 2026-12-07 | 1 |" in (
        format_symbol_days_markdown(df)
    )


def test_cli_by_symbol_markdown_and_csv(tmp_path, monkeypatch, capsys):
    import run_data_fetch_trend as cli

    _write(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["run_data_fetch_trend.py", "--dir", str(tmp_path), "--by-symbol"]
    )
    cli.main()
    text = capsys.readouterr().out
    assert "| skipped_other | us | KVUE | 2 | 2026-12-05 | 2026-12-07 | 2 |" in text
    assert text.endswith("\n")

    out = tmp_path / "out" / "symbols.csv"
    out.parent.mkdir()
    argv = ["run_data_fetch_trend.py", "--dir", str(tmp_path), "--by-symbol"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == SYMBOL_DAYS_COLUMNS
    assert "skipped_other,us,KVUE,2,2026-12-05,2026-12-07,2" in lines
    assert len(lines) == 7
