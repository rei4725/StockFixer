"""引け前の評価の記録を銘柄と型ごとにまとめる表（#3305）のテスト。"""

import json
import sys

import pandas as pd

from src.reporting.pre_close_symbol_days import (
    PRE_CLOSE_SYMBOL_DAYS_COLUMNS,
    build_pre_close_symbol_days,
    format_pre_close_symbol_days_csv,
    format_pre_close_symbol_days_markdown,
    load_pre_close_symbol_days,
)


def _pos(symbol, alert_type, hold=None, diff=None) -> dict:
    return {
        "symbol": symbol,
        "alert_type": alert_type,
        "hold_pnl_ratio": hold,
        "diff_ratio": diff,
    }


def _day(date, positions, skip_reason=None) -> tuple[str, dict]:
    return date, {"date": date, "skip_reason": skip_reason, "positions": positions}


def _cell(value):
    return None if pd.isna(value) else value


def _rows(df) -> dict:
    return {
        (r["symbol"], r["alert_type"]): (
            r["days"],
            r["first_date"],
            r["last_date"],
            _cell(r["last_hold_pnl_ratio"]),
            _cell(r["last_diff_ratio"]),
            _cell(r["current_streak"]),
        )
        for _, r in df.iterrows()
    }


def test_days_first_last_and_streak_counts_only_last_type():
    records = [
        _day("2026-12-08", [_pos("7201", "hold", 0.01, 0.002), _pos("9984", "stop_loss", -0.05)]),
        _day("2026-12-09", [_pos("7201", "take_profit", 0.06, -0.01)]),
        _day("2026-12-10", [_pos("7201", "hold", 0.05, 0.001)]),
        _day("2026-12-11", [_pos("7201", "take_profit", 0.07, -0.02)]),
        _day("2026-12-14", [_pos("7201", "take_profit", 0.0773, -0.03)]),
    ]
    df = build_pre_close_symbol_days(records)

    assert list(df.columns) == PRE_CLOSE_SYMBOL_DAYS_COLUMNS
    assert _rows(df) == {
        # 今の型は take_profit。12-09 の take_profit は 12-10 の hold で切れるので数えない
        ("7201", "take_profit"): (3, "2026-12-09", "2026-12-14", 0.0773, -0.03, 2),
        ("7201", "hold"): (2, "2026-12-08", "2026-12-10", 0.05, 0.001, None),
        # 12-09 以後に載らない銘柄も、最後の日まで続いた日数を出す
        ("9984", "stop_loss"): (1, "2026-12-08", "2026-12-08", -0.05, None, 1),
    }
    # 銘柄の順、その中は書く側の型の順
    assert list(zip(df["symbol"], df["alert_type"])) == [
        ("7201", "take_profit"),
        ("7201", "hold"),
        ("9984", "stop_loss"),
    ]


def test_absent_day_breaks_streak_and_skipped_day_does_not():
    records = [
        _day("2026-12-08", [_pos("7201", "take_profit", 0.06)]),
        # 保有0件の日（評価した日）は、続きを切る
        _day("2026-12-09", [], skip_reason="no_positions"),
        _day("2026-12-10", [_pos("7201", "take_profit", 0.07)]),
        # 評価しなかった日は数えず、続きも切らない
        _day("2026-12-11", None, skip_reason="no_prediction"),
        _day("2026-12-14", [_pos("7201", "take_profit", 0.08)]),
    ]
    df = build_pre_close_symbol_days(records)
    assert _rows(df) == {
        ("7201", "take_profit"): (3, "2026-12-08", "2026-12-14", 0.08, None, 2),
    }


def test_skip_reason_day_with_positions_is_not_counted():
    records = [
        _day("2026-12-10", [_pos("7201", "take_profit", 0.07)]),
        _day("2026-12-11", [_pos("7201", "stop_loss", -0.1)], skip_reason="no_prediction"),
    ]
    df = build_pre_close_symbol_days(records)
    assert _rows(df) == {
        ("7201", "take_profit"): (1, "2026-12-10", "2026-12-10", 0.07, None, 1),
    }


def test_non_list_positions_and_bad_items_are_skipped():
    records = [
        ("2026-12-08", {"date": "2026-12-08", "positions": {"7201": "take_profit"}}),
        ("2026-12-09", {"date": "2026-12-09"}),
        _day(
            "2026-12-10",
            [
                {"alert_type": "take_profit", "hold_pnl_ratio": 0.1},
                {"symbol": None, "alert_type": "hold"},
                {"symbol": "", "alert_type": "hold"},
                {"symbol": "6758"},
                42,
                None,
                _pos("7201", "take_profit", 0.07, "x"),
                # 同じ日の2度は1日。最後の項目の値を出す
                _pos("7201", "take_profit", 0.08, -0.01),
            ],
        ),
    ]
    df = build_pre_close_symbol_days(records)
    assert _rows(df) == {
        ("7201", "take_profit"): (1, "2026-12-10", "2026-12-10", 0.08, -0.01, 1),
    }


def test_not_a_number_ratio_is_null():
    df = build_pre_close_symbol_days([_day("2026-12-10", [_pos("7201", "hold", "x", True)])])
    assert _rows(df) == {("7201", "hold"): (1, "2026-12-10", "2026-12-10", None, None, 1)}


def test_no_rows_gives_data_nashi(tmp_path):
    df = load_pre_close_symbol_days(str(tmp_path / "missing"))
    assert df.empty and list(df.columns) == PRE_CLOSE_SYMBOL_DAYS_COLUMNS
    assert format_pre_close_symbol_days_markdown(df) == "データなし"


def _write_days(tmp_path) -> None:
    for date, positions in [
        ("2026-12-10", [_pos("7201", "take_profit", 0.06, -0.01)]),
        ("2026-12-11", [_pos("7201", "take_profit", 0.07, -0.02)]),
        ("2026-12-14", [_pos("7201", "take_profit", 0.0773, -0.03)]),
    ]:
        record = {"date": date, "skip_reason": None, "positions": positions}
        (tmp_path / f"{date}.json").write_text(json.dumps(record), encoding="utf-8")
    (tmp_path / "notes.json").write_text("{}", encoding="utf-8")


def test_load_and_tail(tmp_path):
    _write_days(tmp_path)
    df = load_pre_close_symbol_days(str(tmp_path))
    assert _rows(df) == {
        ("7201", "take_profit"): (3, "2026-12-10", "2026-12-14", 0.0773, -0.03, 3),
    }
    df = load_pre_close_symbol_days(str(tmp_path), tail=2)
    assert _rows(df) == {
        ("7201", "take_profit"): (2, "2026-12-11", "2026-12-14", 0.0773, -0.03, 2),
    }
    assert load_pre_close_symbol_days(str(tmp_path), tail=0).empty


def test_formats():
    records = [_day("2026-12-14", [_pos("7201", "take_profit", 0.0773, -0.03)])]
    df = build_pre_close_symbol_days(records)
    csv_lines = format_pre_close_symbol_days_csv(df).splitlines()
    assert csv_lines[0].split(",") == PRE_CLOSE_SYMBOL_DAYS_COLUMNS
    assert csv_lines[1] == "7201,take_profit,1,2026-12-14,2026-12-14,0.0773,-0.03,1"
    assert "| 7201 | take_profit | 1 | 2026-12-14 | 2026-12-14 | 0.0773 | -0.03 | 1 |" in (
        format_pre_close_symbol_days_markdown(df)
    )


def test_cli_markdown_and_csv(tmp_path, monkeypatch, capsys):
    import run_pre_close_symbol_days as cli

    _write_days(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_pre_close_symbol_days.py", "--dir", str(tmp_path)])
    cli.main()
    text = capsys.readouterr().out
    assert "| 7201 | take_profit | 3 | 2026-12-10 | 2026-12-14 | 0.0773 | -0.03 | 3 |" in text
    assert text.endswith("\n")

    out = tmp_path / "out" / "symbols.csv"
    out.parent.mkdir()
    argv = ["run_pre_close_symbol_days.py", "--dir", str(tmp_path), "--tail", "1"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert capsys.readouterr().out == ""
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == PRE_CLOSE_SYMBOL_DAYS_COLUMNS
    assert lines[1:] == ["7201,take_profit,1,2026-12-14,2026-12-14,0.0773,-0.03,1"]
