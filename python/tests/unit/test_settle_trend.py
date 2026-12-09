"""紙の約定の回の記録の流れの表（#2909）のテスト。"""

import json
import logging
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from src.orchestration.jobs.settle_record import write_settle_record
from src.reporting.settle_trend import (
    BASE_COLUMNS,
    TAIL_COLUMNS,
    format_settle_csv,
    format_settle_markdown,
    load_settle_trend,
)
from src.trading.brokers.paper.settle_outcome import SettleOutcome

JST = ZoneInfo("Asia/Tokyo")


def _o(order_id: str, symbol: str, outcome: str) -> SettleOutcome:
    return SettleOutcome(order_id=order_id, symbol=symbol, side=1, outcome=outcome, reason="r")


def _write_runs(tmp_path) -> None:
    # 書く側の関数で形を作る。同じ日の 9:05 とやり直し、次の日の落ちた回
    write_settle_record(
        [
            _o("1", "7203.T", "filled"),
            _o("2", "6758.T", "held_no_bar"),
            _o("3", "9984.T", "held_no_bar"),
        ],
        out_dir=str(tmp_path),
        now=datetime(2026, 12, 8, 9, 5, tzinfo=JST),
    )
    write_settle_record(
        [_o("2", "6758.T", "filled"), _o("3", "9984.T", "rejected_cash")],
        out_dir=str(tmp_path),
        now=datetime(2026, 12, 8, 9, 35, tzinfo=JST),
    )
    write_settle_record(
        None,
        error="boom",
        out_dir=str(tmp_path),
        now=datetime(2026, 12, 9, 9, 5, tzinfo=JST),
    )


def test_two_runs_same_day_are_two_rows_and_missing_outcome_is_null(tmp_path):
    _write_runs(tmp_path)
    df = load_settle_trend(str(tmp_path))

    count_columns = ["count_filled", "count_held_no_bar", "count_rejected_cash"]
    assert list(df.columns) == BASE_COLUMNS + count_columns + TAIL_COLUMNS
    assert list(df["date"]) == ["2026-12-08", "2026-12-08", "2026-12-09"]
    assert df.iloc[0]["run_at_jst"].startswith("2026-12-08T09:05:00")
    assert df.iloc[1]["run_at_jst"].startswith("2026-12-08T09:35:00")
    assert list(df["total"][:2]) == [3, 2]
    assert list(df["count_filled"][:2]) == [1, 1]
    assert df.iloc[0]["count_held_no_bar"] == 2
    # counts に無い行き先は 0 でなく欠け
    assert pd.isna(df.iloc[0]["count_rejected_cash"])
    assert pd.isna(df.iloc[1]["count_held_no_bar"])
    assert df.iloc[1]["count_rejected_cash"] == 1
    assert df.iloc[0]["held_symbols"] == "6758.T 9984.T"
    assert df.iloc[1]["held_symbols"] == ""
    assert pd.isna(df.iloc[0]["error"]) and pd.isna(df.iloc[1]["error"])


def test_error_run_has_null_counts_and_error(tmp_path):
    _write_runs(tmp_path)
    row = load_settle_trend(str(tmp_path)).iloc[2]

    assert row["error"] == "boom"
    assert pd.isna(row["total"])
    assert pd.isna(row["held_symbols"])
    for column in ["count_filled", "count_held_no_bar", "count_rejected_cash"]:
        assert pd.isna(row[column]), column


def test_wrong_type_counts_are_null(tmp_path):
    record = {
        "date": "2026-12-10",
        "run_at_jst": 1,
        "counts": {"filled": 1.0, "expired": "2", "held_nan": True},
        "orders": "x",
        "error": 3,
    }
    (tmp_path / "2026-12-10_090500_000000.json").write_text(json.dumps(record), encoding="utf-8")
    row = load_settle_trend(str(tmp_path)).iloc[0]

    for column in ["run_at_jst", "total", "held_symbols", "error"]:
        assert pd.isna(row[column]), column
    for column in ["count_filled", "count_expired", "count_held_nan"]:
        assert pd.isna(row[column]), column


def test_skips_bad_names_and_broken_json_with_warning(tmp_path, caplog):
    _write_runs(tmp_path)
    (tmp_path / "2026-12-07_090500_000000.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-12-06_090500_000000.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "2026-12-05.json").write_text(json.dumps({"counts": {}}), encoding="utf-8")
    (tmp_path / "latest.json").write_text(json.dumps({"counts": {}}), encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        df = load_settle_trend(str(tmp_path))

    assert list(df["date"]) == ["2026-12-08", "2026-12-08", "2026-12-09"]
    warned = " ".join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    for name in [
        "2026-12-07_090500_000000.json",
        "2026-12-06_090500_000000.json",
        "2026-12-05.json",
        "latest.json",
    ]:
        assert name in warned, name


def test_missing_dir_is_empty_table(tmp_path):
    empty = load_settle_trend(str(tmp_path / "missing"))
    assert empty.empty
    assert list(empty.columns) == BASE_COLUMNS + TAIL_COLUMNS
    assert format_settle_markdown(empty) == "データなし"


def test_markdown_and_csv_output(tmp_path):
    _write_runs(tmp_path)
    df = load_settle_trend(str(tmp_path))

    csv_lines = format_settle_csv(df).splitlines()
    assert csv_lines[0].split(",") == [
        "date",
        "run_at_jst",
        "total",
        "count_filled",
        "count_held_no_bar",
        "count_rejected_cash",
        "held_symbols",
        "error",
    ]
    assert csv_lines[1] == "2026-12-08,2026-12-08T09:05:00+09:00,3,1,2,null,6758.T 9984.T,null"
    assert csv_lines[3] == "2026-12-09,2026-12-09T09:05:00+09:00,null,null,null,null,null,boom"
    markdown = format_settle_markdown(df)
    assert "| 2026-12-08 | 2026-12-08T09:35:00+09:00 | 2 | 1 | null | 1 |" in markdown


def test_cli_markdown_csv_and_tail(tmp_path, monkeypatch, capsys):
    import run_settle_trend as cli

    _write_runs(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_settle_trend.py", "--dir", str(tmp_path)])
    cli.main()
    text = capsys.readouterr().out
    assert text.count("| 2026-12-08 |") == 2 and "| 2026-12-09 |" in text

    # --tail 1 は直近の1日（その日の回はすべて）
    out = tmp_path / "out" / "trend.csv"
    out.parent.mkdir()
    argv = ["run_settle_trend.py", "--dir", str(tmp_path), "--tail", "1"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and lines[1].startswith("2026-12-09,")

    argv = ["run_settle_trend.py", "--dir", str(tmp_path), "--tail", "2", "--format", "csv"]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert len(capsys.readouterr().out.splitlines()) == 4


def test_cli_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    import run_settle_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_settle_trend.py", "--dir", str(tmp_path)])
    cli.main()
    assert capsys.readouterr().out == "データなし\n"
