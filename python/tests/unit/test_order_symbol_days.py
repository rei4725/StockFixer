"""発注の記録の銘柄の一覧を道・種類・銘柄ごとにまとめる表（#2994）のテスト。"""

import json
import logging
import sys

import pandas as pd

from src.reporting.order_symbol_days import (
    ORDER_SYMBOL_DAYS_COLUMNS,
    build_order_symbol_days,
    format_order_symbol_days_csv,
    format_order_symbol_days_markdown,
    load_order_symbol_days,
)


def _write(path, record) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


def _rows(df) -> dict:
    return {
        (r["route"], r["kind"], r["symbol"]): (
            r["days"],
            r["first_date"],
            r["last_date"],
            r["recorded_days"],
            None if pd.isna(r["last_detail"]) else r["last_detail"],
        )
        for _, r in df.iterrows()
    }


def _write_days(tmp_path) -> None:
    # 8:50: 11-12 は約定待ちの飛ばしが辞書の一覧、11-13 は null（走査に入らなかった朝）
    _write(
        tmp_path / "2026-11-12.json",
        {
            "date": "2026-11-12",
            "pending_exit_skipped_symbols": [{"symbol": "7203", "step": "sl_tp"}],
            "held_without_prediction_symbols": ["9984"],
        },
    )
    _write(
        tmp_path / "2026-11-13.json",
        {
            "date": "2026-11-13",
            "pending_exit_skipped_symbols": None,
            "held_without_prediction_symbols": ["9984"],
        },
    )
    # 16:30: 文字の一覧（unjudged_held）と辞書の一覧（stopped_buy）
    _write(
        tmp_path / "rule" / "2026-11-12.json",
        {
            "date": "2026-11-12",
            "unjudged_held_symbols": ["3350", "9432"],
            "stopped_buy_symbols": [{"symbol": "9766", "reason": "correlation"}],
        },
    )
    _write(
        tmp_path / "rule" / "2026-11-13.json",
        {
            "date": "2026-11-13",
            "unjudged_held_symbols": ["3350"],
            "stopped_buy_symbols": [],
        },
    )


def test_text_and_dict_lists_per_route_kind_symbol(tmp_path):
    _write_days(tmp_path)
    df = load_order_symbol_days(str(tmp_path))

    assert list(df.columns) == ORDER_SYMBOL_DAYS_COLUMNS
    assert _rows(df) == {
        ("0850", "held_without_prediction", "9984"): (2, "2026-11-12", "2026-11-13", 2, None),
        # 11-13 は null なので recorded_days に数えない
        ("0850", "pending_exit_skipped", "7203"): (1, "2026-11-12", "2026-11-12", 1, "sl_tp"),
        ("1630", "unjudged_held", "3350"): (2, "2026-11-12", "2026-11-13", 2, None),
        ("1630", "unjudged_held", "9432"): (1, "2026-11-12", "2026-11-12", 2, None),
        # 11-13 の空のリストは recorded_days に数える
        ("1630", "stopped_buy", "9766"): (1, "2026-11-12", "2026-11-12", 2, "correlation"),
    }
    # 道の順（0850 → 1630）、道の中は種類の決まった順、その中は銘柄の順
    assert list(zip(df["route"], df["kind"], df["symbol"])) == [
        ("0850", "held_without_prediction", "9984"),
        ("0850", "pending_exit_skipped", "7203"),
        ("1630", "unjudged_held", "3350"),
        ("1630", "unjudged_held", "9432"),
        ("1630", "stopped_buy", "9766"),
    ]


def test_duplicates_in_one_day_count_once_and_bad_entries_are_skipped():
    record = {
        "date": "2026-11-12",
        "route": "0850",
        "order_exception_symbols": [
            {"symbol": "7203", "step": "sl_tp"},
            {"symbol": "7203", "step": "predict"},
            {"step": "predict"},
            {"symbol": None, "step": "predict"},
            42,
            None,
        ],
    }
    df = build_order_symbol_days([record])
    # 同じ日の2度は1日。最後の項目の step を出す
    assert _rows(df) == {
        ("0850", "order_exception", "7203"): (1, "2026-11-12", "2026-11-12", 1, "predict"),
    }


def test_missing_or_null_key_not_counted_and_empty_list_counted():
    records = [
        {"date": "2026-11-10", "route": "1630"},  # 鍵が無い（古い形）
        {"date": "2026-11-11", "route": "1630", "failed_symbols": None},
        {"date": "2026-11-12", "route": "1630", "failed_symbols": []},
        {
            "date": "2026-11-13",
            "route": "1630",
            "failed_symbols": [{"symbol": "6758", "side": "BUY", "kind": "rejected"}],
        },
    ]
    df = build_order_symbol_days(records)
    # step も reason も無い辞書は last_detail が null
    assert _rows(df) == {
        ("1630", "failed", "6758"): (1, "2026-11-13", "2026-11-13", 2, None),
    }


def test_step_is_preferred_over_reason_and_last_day_wins():
    records = [
        {
            "date": "2026-11-13",
            "route": "0850",
            "zero_qty_exit_skipped_symbols": [{"symbol": "7203", "step": "sell", "reason": "x"}],
        },
        {
            "date": "2026-11-12",
            "route": "0850",
            "zero_qty_exit_skipped_symbols": [{"symbol": "7203", "step": "sl_tp"}],
        },
    ]
    df = build_order_symbol_days(records)
    assert _rows(df) == {
        ("0850", "zero_qty_exit_skipped", "7203"): (2, "2026-11-12", "2026-11-13", 2, "sell"),
    }


def test_broken_json_is_skipped_with_warning(tmp_path, caplog):
    _write_days(tmp_path)
    (tmp_path / "rule" / "2026-11-14.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-11-11.json").write_text("[1, 2]", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        df = load_order_symbol_days(str(tmp_path))

    assert any(r.levelno == logging.WARNING for r in caplog.records)
    assert _rows(df)[("1630", "unjudged_held", "3350")] == (
        2,
        "2026-11-12",
        "2026-11-13",
        2,
        None,
    )


def test_no_rows_gives_data_nashi(tmp_path):
    df = load_order_symbol_days(str(tmp_path / "missing"))
    assert df.empty and list(df.columns) == ORDER_SYMBOL_DAYS_COLUMNS
    assert format_order_symbol_days_markdown(df) == "データなし"

    df = build_order_symbol_days([{"date": "2026-11-12", "route": "1630", "failed_symbols": []}])
    assert df.empty
    assert format_order_symbol_days_markdown(df) == "データなし"


def test_tail_keeps_last_days_per_route(tmp_path):
    _write_days(tmp_path)
    df = load_order_symbol_days(str(tmp_path), tail=1)
    assert _rows(df) == {
        ("0850", "held_without_prediction", "9984"): (1, "2026-11-13", "2026-11-13", 1, None),
        ("1630", "unjudged_held", "3350"): (1, "2026-11-13", "2026-11-13", 1, None),
    }


def test_formats():
    records = [{"date": "2026-11-13", "route": "1630", "unjudged_held_symbols": ["3350"]}]
    df = build_order_symbol_days(records)
    csv_lines = format_order_symbol_days_csv(df).splitlines()
    assert csv_lines[0].split(",") == ORDER_SYMBOL_DAYS_COLUMNS
    assert csv_lines[1] == "1630,unjudged_held,3350,1,2026-11-13,2026-11-13,1,null"
    assert "| 1630 | unjudged_held | 3350 | 1 | 2026-11-13 | 2026-11-13 | 1 |" in (
        format_order_symbol_days_markdown(df)
    )


def test_morning_stopped_buy_symbols_row_with_reason():
    # 8:50 のゲートで止めた新規買い（#3821）。行は symbol・reason
    records = [
        {
            "date": "2026-12-23",
            "route": "0850",
            "stopped_buy_symbols": [{"symbol": "9766", "reason": "correlation"}],
        },
        {
            "date": "2026-12-24",
            "route": "0850",
            "zero_qty_symbols": ["7203"],
            "stopped_buy_symbols": [
                {"symbol": "9766", "reason": "risk"},
                {"symbol": "6758", "reason": "correlation"},
            ],
        },
    ]
    df = build_order_symbol_days(records)
    assert _rows(df) == {
        ("0850", "zero_qty", "7203"): (1, "2026-12-24", "2026-12-24", 1, None),
        ("0850", "stopped_buy", "6758"): (1, "2026-12-24", "2026-12-24", 2, "correlation"),
        ("0850", "stopped_buy", "9766"): (2, "2026-12-23", "2026-12-24", 2, "risk"),
    }
    # stopped_buy は 8:50 の並びの末尾（zero_qty の後ろ）
    assert list(zip(df["kind"], df["symbol"])) == [
        ("zero_qty", "7203"),
        ("stopped_buy", "6758"),
        ("stopped_buy", "9766"),
    ]


def test_rule_correlation_excluded_lists_rows_and_null_not_counted():
    # 16:30 の相関ゲートから外した保有（#3817・#3836）。文字の一覧、評価しなかった日は null
    records = [
        {
            "date": "2026-12-22",
            "route": "1630",
            "correlation_excluded_sells": None,
            "correlation_excluded_horizon_exits": None,
            "correlation_excluded_pending_sells": None,
        },
        {
            "date": "2026-12-23",
            "route": "1630",
            "failed_symbols": [{"symbol": "6758", "side": "BUY", "kind": "rejected"}],
            "correlation_excluded_sells": ["7203"],
            "correlation_excluded_horizon_exits": [],
            "correlation_excluded_pending_sells": ["9984"],
        },
        {
            "date": "2026-12-24",
            "route": "1630",
            "correlation_excluded_sells": ["7203"],
            "correlation_excluded_horizon_exits": ["8306"],
            "correlation_excluded_pending_sells": [],
        },
    ]
    df = build_order_symbol_days(records)
    assert _rows(df) == {
        ("1630", "failed", "6758"): (1, "2026-12-23", "2026-12-23", 1, None),
        # 12-22 の null は recorded_days に数えない（空のリストは数える）
        ("1630", "correlation_excluded_sell", "7203"): (2, "2026-12-23", "2026-12-24", 2, None),
        ("1630", "correlation_excluded_horizon_exit", "8306"): (
            1,
            "2026-12-24",
            "2026-12-24",
            2,
            None,
        ),
        ("1630", "correlation_excluded_pending_sell", "9984"): (
            1,
            "2026-12-23",
            "2026-12-23",
            2,
            None,
        ),
    }
    # 16:30 の並びの末尾（failed の後ろ）に、sell → horizon_exit → pending_sell の順
    assert list(df["kind"]) == [
        "failed",
        "correlation_excluded_sell",
        "correlation_excluded_horizon_exit",
        "correlation_excluded_pending_sell",
    ]


def test_morning_correlation_excluded_lists_rows_and_null_not_counted():
    # 8:50 の相関ゲートから外した保有（#3945）。鍵は 16:30 と同じ、評価しなかった朝は null
    records = [
        {
            "date": "2026-12-29",
            "route": "0850",
            "correlation_excluded_sells": None,
            "correlation_excluded_pending_sells": None,
        },
        {
            "date": "2026-12-30",
            "route": "0850",
            "stopped_buy_symbols": [{"symbol": "9766", "reason": "correlation_gate"}],
            "correlation_excluded_sells": ["3659"],
            "correlation_excluded_pending_sells": [],
        },
        {
            "date": "2026-12-31",
            "route": "0850",
            "correlation_excluded_sells": ["3659"],
            "correlation_excluded_pending_sells": ["9984"],
        },
    ]
    df = build_order_symbol_days(records)
    day30, day31 = "2026-12-30", "2026-12-31"
    assert _rows(df) == {
        ("0850", "stopped_buy", "9766"): (1, day30, day30, 1, "correlation_gate"),
        # 12-29 の null は recorded_days に数えない（空のリストは数える）
        ("0850", "correlation_excluded_sell", "3659"): (2, day30, day31, 2, None),
        ("0850", "correlation_excluded_pending_sell", "9984"): (1, day31, day31, 2, None),
    }
    # 8:50 の並びの末尾（stopped_buy の後ろ）に、sell → pending_sell の順
    assert list(df["kind"]) == [
        "stopped_buy",
        "correlation_excluded_sell",
        "correlation_excluded_pending_sell",
    ]


def test_cli_markdown_and_csv(tmp_path, monkeypatch, capsys):
    import run_order_symbol_days as cli

    _write_days(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_order_symbol_days.py", "--orders-dir", str(tmp_path)])
    cli.main()
    text = capsys.readouterr().out
    assert "| 1630 | unjudged_held | 3350 | 2 | 2026-11-12 | 2026-11-13 | 2 |" in text
    assert text.endswith("\n")

    out = tmp_path / "out" / "symbols.csv"
    out.parent.mkdir()
    argv = ["run_order_symbol_days.py", "--orders-dir", str(tmp_path), "--tail", "1"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert capsys.readouterr().out == ""
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == ORDER_SYMBOL_DAYS_COLUMNS
    assert "1630,unjudged_held,3350,1,2026-11-13,2026-11-13,1,null" in lines
    assert len(lines) == 3
