"""results/settle の記録を注文ごとに1行で読む表（#3413）のテスト。"""

import json
import logging
import sys

from src.reporting.settle_order_days import (
    SETTLE_ORDER_DAYS_COLUMNS,
    build_settle_order_days,
    format_settle_order_days_csv,
    format_settle_order_days_markdown,
    load_settle_order_days,
)

ORDER_7201 = "70d10424-66d"
ORDER_6753 = "16194269-5a8"


def _write(path, record) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


def _order(order_id, symbol, outcome, reason="", side=-1) -> dict:
    return {
        "order_id": order_id,
        "symbol": symbol,
        "side": side,
        "outcome": outcome,
        "reason": reason,
    }


def _run(date: str, hhmmss: str, orders) -> dict:
    counts = None
    if isinstance(orders, list):
        counts = {}
        for o in orders:
            if not isinstance(o, dict):
                continue
            counts[o["outcome"]] = counts.get(o["outcome"], 0) + 1
    return {
        "date": date,
        "run_at_jst": f"{date}T{hhmmss[:2]}:{hhmmss[2:4]}:{hhmmss[4:]}+09:00",
        "counts": counts,
        "orders": orders,
        "error": None,
        "recorded_at": f"{date}T00:00:00+00:00",
    }


def _write_dec15(tmp_path) -> None:
    # 12-15 の6回と同じ形: 7201 は 9:05・9:15 が held_no_bar、9:25 で filled。
    # 6753 は 9:05・9:15 が held_no_bar、9:25〜9:55 が held_limit（指値 422.0 未達）
    no_bar = "今日の足がまだ無い"
    limit = "指値 422.0 未達"
    runs = [
        ("090500", "433058", [("held_no_bar", no_bar), ("held_no_bar", no_bar)]),
        ("091500", "100001", [("held_no_bar", no_bar), ("held_no_bar", no_bar)]),
        ("092503", "196086", [("filled", "約定"), ("held_limit", limit)]),
        ("093500", "100001", [None, ("held_limit", limit)]),
        ("094500", "100001", [None, ("held_limit", limit)]),
        ("095500", "896739", [None, ("held_limit", limit)]),
    ]
    for hhmmss, micro, (o7201, o6753) in runs:
        orders = []
        if o7201 is not None:
            orders.append(_order(ORDER_7201, "7201", o7201[0], o7201[1]))
        orders.append(_order(ORDER_6753, "6753", o6753[0], o6753[1]))
        _write(tmp_path / f"2026-12-15_{hhmmss}_{micro}.json", _run("2026-12-15", hhmmss, orders))


def _rows(df) -> dict:
    return {
        r["order_id"]: (
            r["symbol"],
            r["side"],
            r["runs"],
            r["days"],
            r["first_run_at_jst"],
            r["last_run_at_jst"],
            r["last_outcome"],
            r["last_reason"],
            r["held_runs"],
        )
        for _, r in df.iterrows()
    }


def test_dec15_six_runs_one_row_per_order(tmp_path):
    _write_dec15(tmp_path)
    df = load_settle_order_days(str(tmp_path))

    assert list(df.columns) == SETTLE_ORDER_DAYS_COLUMNS
    assert _rows(df) == {
        ORDER_7201: (
            "7201",
            -1,
            3,
            1,
            "2026-12-15T09:05:00+09:00",
            "2026-12-15T09:25:03+09:00",
            "filled",
            "約定",
            2,
        ),
        ORDER_6753: (
            "6753",
            -1,
            6,
            1,
            "2026-12-15T09:05:00+09:00",
            "2026-12-15T09:55:00+09:00",
            "held_limit",
            "指値 422.0 未達",
            6,
        ),
    }


def test_rows_without_order_id_are_skipped():
    orders = [
        {"symbol": "7203", "side": 1, "outcome": "filled", "reason": ""},
        _order("", "7203", "filled"),
        _order(None, "7203", "filled"),
        "not a dict",
        _order("a1", "9984", "expired", "指値未達", side=1),
    ]
    df = build_settle_order_days([("2026-12-15", _run("2026-12-15", "090500", orders))])
    assert _rows(df) == {
        "a1": (
            "9984",
            1,
            1,
            1,
            "2026-12-15T09:05:00+09:00",
            "2026-12-15T09:05:00+09:00",
            "expired",
            "指値未達",
            0,
        )
    }


def test_run_without_orders_list_is_skipped():
    failed = _run("2026-12-15", "091500", None)
    failed["error"] = "boom"
    records = [
        ("2026-12-15", _run("2026-12-15", "090500", [_order("a1", "7201", "held_no_bar")])),
        ("2026-12-15", failed),
        ("2026-12-15", {"orders": {"a1": "x"}}),
        ("2026-12-15", _run("2026-12-15", "092500", [_order("a1", "7201", "filled")])),
    ]
    df = build_settle_order_days(records)
    row = _rows(df)["a1"]
    # 処理ごと落ちた回と orders が一覧でない回は数えない
    assert row[2:4] == (2, 1)
    assert row[4:7] == ("2026-12-15T09:05:00+09:00", "2026-12-15T09:25:00+09:00", "filled")
    assert row[8] == 1


def test_order_spanning_two_days(tmp_path):
    _write(
        tmp_path / "2026-12-15_095500_000001.json",
        _run("2026-12-15", "095500", [_order("a1", "6753", "held_limit", "指値未達")]),
    )
    _write(
        tmp_path / "2026-12-16_090500_000001.json",
        _run("2026-12-16", "090500", [_order("a1", "6753", "held_after_close")]),
    )
    _write(
        tmp_path / "2026-12-16_091500_000001.json",
        _run("2026-12-16", "091500", [_order("a1", "6753", "filled", "約定")]),
    )
    df = load_settle_order_days(str(tmp_path))
    assert _rows(df)["a1"] == (
        "6753",
        -1,
        3,
        2,
        "2026-12-15T09:55:00+09:00",
        "2026-12-16T09:15:00+09:00",
        "filled",
        "約定",
        2,
    )

    # 直近1日だけ読めば 12-16 の2回だけ
    tail = load_settle_order_days(str(tmp_path), tail=1)
    assert _rows(tail)["a1"][2:5] == (2, 1, "2026-12-16T09:05:00+09:00")
    assert load_settle_order_days(str(tmp_path), tail=0).empty


def test_broken_files_are_skipped_with_warning(tmp_path, caplog):
    _write_dec15(tmp_path)
    (tmp_path / "2026-12-15_100000_000001.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-12-15_100500_000001.json").write_text("[1, 2]", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        df = load_settle_order_days(str(tmp_path))

    assert any(r.levelno == logging.WARNING for r in caplog.records)
    assert _rows(df)[ORDER_6753][2] == 6


def test_empty_dir_gives_data_nashi(tmp_path):
    df = load_settle_order_days(str(tmp_path / "missing"))
    assert df.empty and list(df.columns) == SETTLE_ORDER_DAYS_COLUMNS
    assert format_settle_order_days_markdown(df) == "データなし"

    empty = tmp_path / "empty"
    empty.mkdir()
    assert format_settle_order_days_markdown(load_settle_order_days(str(empty))) == "データなし"


def test_formats():
    record = _run("2026-12-15", "090500", [_order("a1", "7201", "filled", "約定")])
    df = build_settle_order_days([("2026-12-15", record)])
    csv_lines = format_settle_order_days_csv(df).splitlines()
    assert csv_lines[0].split(",") == SETTLE_ORDER_DAYS_COLUMNS
    assert csv_lines[1] == (
        "a1,7201,-1,1,1,2026-12-15T09:05:00+09:00,2026-12-15T09:05:00+09:00,filled,約定,0"
    )
    assert "| a1 | 7201 | -1 | 1 | 1 |" in format_settle_order_days_markdown(df)


def test_cli_markdown_and_csv(tmp_path, monkeypatch, capsys):
    import run_settle_order_days as cli

    _write_dec15(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_settle_order_days.py", "--dir", str(tmp_path)])
    cli.main()
    text = capsys.readouterr().out
    assert f"| {ORDER_6753} | 6753 | -1 | 6 | 1 |" in text
    assert text.endswith("\n")

    out = tmp_path / "out" / "orders.csv"
    out.parent.mkdir()
    argv = ["run_settle_order_days.py", "--dir", str(tmp_path), "--tail", "1"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert capsys.readouterr().out == ""
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == SETTLE_ORDER_DAYS_COLUMNS
    assert len(lines) == 3


def test_same_order_twice_in_one_run_counts_once_and_uses_later_row():
    # 1回の orders に同じ order_id が held_no_bar・filled の順に載る
    orders = [
        _order("d1", "7201", "held_no_bar", "今日の足がまだ無い"),
        _order("d1", "7201", "filled", "約定"),
    ]
    df = build_settle_order_days([("2026-12-15", _run("2026-12-15", "090500", orders))])
    assert len(df) == 1
    assert _rows(df)["d1"] == (
        "7201",
        -1,
        1,
        1,
        "2026-12-15T09:05:00+09:00",
        "2026-12-15T09:05:00+09:00",
        "filled",
        "約定",
        0,
    )


def test_non_text_symbol_and_non_int_side_are_missing():
    orders = [
        _order("s1", 7201, "filled", side="1"),
        _order("s2", 7201, "filled", side=1.0),
        _order("s3", 7201, "filled", side=True),
    ]
    df = build_settle_order_days([("2026-12-15", _run("2026-12-15", "090500", orders))])
    assert list(df["order_id"]) == ["s1", "s2", "s3"]
    assert df["symbol"].isna().all()
    assert df["side"].isna().all()
    assert str(df["side"].dtype) == "Int64"

    csv_lines = format_settle_order_days_csv(df).splitlines()
    assert len(csv_lines) == 4
    for order_id, line in zip(["s1", "s2", "s3"], csv_lines[1:]):
        assert line.split(",")[:4] == [order_id, "null", "null", "1"]


def test_missing_run_at_and_non_text_outcome():
    no_time = {"orders": [_order("t1", "7201", None)]}
    int_time = {"run_at_jst": 905, "orders": [_order("t1", "7201", 3)]}
    timed = _run("2026-12-15", "091500", [_order("t1", "7201", "held_no_bar")])
    records = [
        ("2026-12-15", no_time),
        ("2026-12-15", int_time),
        ("2026-12-15", timed),
    ]

    row = _rows(build_settle_order_days(records[:2]))["t1"]
    # 時刻が文字でない回は first・last が欠け、outcome が文字でない行は据え置きに数えない
    assert row[2:4] == (2, 1)
    assert row[4] is None and row[5] is None
    assert row[6] is None
    assert row[8] == 0

    row = _rows(build_settle_order_days(records))["t1"]
    assert row[2:4] == (3, 1)
    assert row[4] is None
    assert row[5:7] == ("2026-12-15T09:15:00+09:00", "held_no_bar")
    assert row[8] == 1
