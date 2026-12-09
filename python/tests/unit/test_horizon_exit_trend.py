"""ホライズン決済の内訳の記録の流れの表（#2687）のテスト。"""

import json
import logging
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

from src.orchestration.jobs.horizon_exit_record import write_horizon_exit_record
from src.reporting.horizon_exit_trend import (
    COLUMNS,
    format_horizon_exit_csv,
    format_horizon_exit_markdown,
    load_horizon_exit_trend,
    tail_days,
)

_MODULE_LOGGER = "src.reporting.horizon_exit_trend"
_JST = timezone(timedelta(hours=9))


def _write(tmp_path, day: int, hour: int, minute: int, **lists: list[str]) -> None:
    # 書く側の関数でそのままの形を作る
    write_horizon_exit_record(
        long_symbols=lists.get("long", []),
        short_symbols=lists.get("short", []),
        exited=lists.get("exited", []),
        no_position=lists.get("no_position", []),
        zero_qty=lists.get("zero_qty", []),
        pending=lists.get("pending", []),
        failed=lists.get("failed", []),
        out_dir=str(tmp_path),
        now=datetime(2026, 12, day, hour, minute, tzinfo=_JST),
    )


def _fill_two_days(tmp_path) -> None:
    # 12-02 の 9:00 を先に書いても、名前の順に読む
    _write(
        tmp_path,
        2,
        9,
        0,
        long=["7203.T", "6758.T"],
        short=["9984.T"],
        exited=["7203.T"],
        no_position=["6758.T", "9984.T"],
    )
    _write(
        tmp_path,
        2,
        8,
        50,
        long=["7203.T", "6758.T"],
        short=["9984.T"],
        pending=["7203.T"],
        failed=["6758.T"],
        zero_qty=["9984.T"],
    )
    _write(tmp_path, 1, 8, 50)


def test_two_runs_same_day_are_separate_rows_and_empty_day_is_one_row(tmp_path):
    _fill_two_days(tmp_path)

    df = load_horizon_exit_trend(str(tmp_path))

    assert list(df.columns) == COLUMNS
    assert df["date"].tolist() == ["2026-12-01", "2026-12-02", "2026-12-02"]
    assert [s[11:16] for s in df["run_at_jst"]] == ["08:50", "08:50", "09:00"]
    # 対象なしの日も、件数0の1行で出る
    assert df.iloc[0][COLUMNS[2:9]].tolist() == [0] * 7
    assert df.iloc[0]["failed_symbols"] == "" and df.iloc[0]["no_position_symbols"] == ""
    assert df["targets_long"].tolist() == [0, 2, 2]
    assert df["targets_short"].tolist() == [0, 1, 1]
    assert df["exited"].tolist() == [0, 0, 1]
    assert df["no_position"].tolist() == [0, 0, 2]
    assert df["zero_qty"].tolist() == [0, 1, 0]
    assert df["pending"].tolist() == [0, 1, 0]
    assert df["failed"].tolist() == [0, 1, 0]
    assert df["failed_symbols"].tolist() == ["", "6758.T", ""]
    assert df["no_position_symbols"].tolist() == ["", "", "6758.T;9984.T"]

    text = format_horizon_exit_markdown(df)
    assert "| 2026-12-02 | 2026-12-02T09:00:00+09:00 | 2 | 1 | 1 | 2 | 0 | 0 | 0 |  |" in text


def test_tail_keeps_last_days(tmp_path):
    _fill_two_days(tmp_path)

    df = load_horizon_exit_trend(str(tmp_path))

    assert tail_days(df, 1)["date"].tolist() == ["2026-12-02", "2026-12-02"]
    assert tail_days(df, 0).empty


def test_bad_name_broken_and_non_object_are_skipped_with_warnings(tmp_path, caplog):
    _write(tmp_path, 1, 8, 50)
    (tmp_path / "notes.json").write_text(json.dumps({"counts": {}}), encoding="utf-8")
    (tmp_path / "2026-12-01.json").write_text(json.dumps({"counts": {}}), encoding="utf-8")
    (tmp_path / "2026-12-02_085000_000000.json").write_text("{broken", encoding="utf-8")
    (tmp_path / "2026-12-03_085000_000000.json").write_text(json.dumps([1]), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger=_MODULE_LOGGER):
        df = load_horizon_exit_trend(str(tmp_path))

    assert df["date"].tolist() == ["2026-12-01"]
    messages = [r.getMessage() for r in caplog.records if r.name == _MODULE_LOGGER]
    assert len(messages) == 4
    assert any("名前の形が違うため飛ばす" in m and "notes.json" in m for m in messages)
    assert any("名前の形が違うため飛ばす" in m and "2026-12-01.json" in m for m in messages)
    assert any("読めず飛ばす" in m and "2026-12-02_085000_000000.json" in m for m in messages)
    assert any("形が違うため飛ばす" in m and "2026-12-03_085000_000000.json" in m for m in messages)


def test_missing_count_keys_and_non_values_are_null_not_zero(tmp_path):
    payload = {
        "run_at_jst": 5,
        "targets": {"long": ["7203.T"], "short": "x"},
        "counts": {"exited": 0, "no_position": True, "pending": "1", "failed": 2},
        "failed": "6758.T",
    }
    (tmp_path / "2026-12-01_085000_000000.json").write_text(json.dumps(payload), encoding="utf-8")
    payload2 = {"counts": [1], "targets": None}
    (tmp_path / "2026-12-01_090000_000000.json").write_text(json.dumps(payload2), encoding="utf-8")

    df = load_horizon_exit_trend(str(tmp_path))

    first = df.iloc[0]
    assert first["run_at_jst"] is None
    assert first["targets_long"] == 1 and first["targets_short"] is pd.NA
    assert first["exited"] == 0 and first["failed"] == 2
    # 鍵が無い zero_qty、数でない no_position・pending は 0 でなく欠け
    assert first["zero_qty"] is pd.NA
    assert first["no_position"] is pd.NA and first["pending"] is pd.NA
    assert first["failed_symbols"] is None and first["no_position_symbols"] is None
    second = df.iloc[1]
    assert all(second[c] is pd.NA for c in COLUMNS[2:9])

    csv_lines = format_horizon_exit_csv(df).splitlines()
    assert csv_lines[0] == ",".join(COLUMNS)
    # date から no_position_symbols までの11列（#2878 で足した列はその後ろ）
    expected = "2026-12-01,null,1,null,0,null,null,null,2,null,null"
    assert csv_lines[1].split(",")[:11] == expected.split(",")
    text = format_horizon_exit_markdown(df)
    assert "| 2026-12-01 | null | 1 | null | 0 | null | null | null | 2 | null | null |" in text


def test_exited_zero_qty_pending_symbols_are_joined_and_last_columns(tmp_path):
    _fill_two_days(tmp_path)

    df = load_horizon_exit_trend(str(tmp_path))

    added = ["exited_symbols", "zero_qty_symbols", "pending_symbols"]
    assert COLUMNS[-3:] == added
    assert COLUMNS[-5:-3] == ["failed_symbols", "no_position_symbols"]
    # 12-01 は空のリストで空の文字列、12-02 は名前を ; でつなぐ
    assert df["exited_symbols"].tolist() == ["", "", "7203.T"]
    assert df["zero_qty_symbols"].tolist() == ["", "9984.T", ""]
    assert df["pending_symbols"].tolist() == ["", "7203.T", ""]

    payload = {"counts": {}, "exited": ["7203.T", "6758.T"], "zero_qty": "9984.T", "pending": None}
    (tmp_path / "2026-12-03_085000_000000.json").write_text(json.dumps(payload), encoding="utf-8")
    (tmp_path / "2026-12-03_090000_000000.json").write_text(json.dumps({}), encoding="utf-8")

    df = load_horizon_exit_trend(str(tmp_path))

    third, fourth = df.iloc[3], df.iloc[4]
    assert third["exited_symbols"] == "7203.T;6758.T"
    # リストでない値は欠け
    assert pd.isna(third["zero_qty_symbols"]) and pd.isna(third["pending_symbols"])
    # 鍵の無い記録も欠け
    assert all(pd.isna(fourth[c]) for c in added)
    csv_lines = format_horizon_exit_csv(df).splitlines()
    assert csv_lines[4].endswith(",7203.T;6758.T,null,null")
    assert csv_lines[5].endswith(",null,null,null")


def test_empty_dir_gives_no_data(tmp_path):
    df = load_horizon_exit_trend(str(tmp_path))
    assert df.empty and list(df.columns) == COLUMNS
    assert format_horizon_exit_markdown(df) == "データなし"


def test_cli_markdown_and_csv_tail_output(tmp_path, monkeypatch, capsys):
    import run_horizon_exit_trend as cli

    _fill_two_days(tmp_path)
    monkeypatch.setattr(sys, "argv", ["x.py", "--dir", str(tmp_path)])
    cli.main()
    text = capsys.readouterr().out
    assert text.startswith("| date | run_at_jst |")
    assert "| 2026-12-01 |" in text and text.count("| 2026-12-02 |") == 2

    out = tmp_path / "out" / "trend.csv"
    out.parent.mkdir()
    argv = ["x.py", "--dir", str(tmp_path), "--tail", "1", "--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert capsys.readouterr().out == ""
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(COLUMNS)
    assert len(lines) == 3 and all(line.startswith("2026-12-02,") for line in lines[1:])


def test_cli_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    import run_horizon_exit_trend as cli

    monkeypatch.setattr(sys, "argv", ["x.py", "--dir", str(tmp_path)])
    cli.main()
    assert capsys.readouterr().out == "データなし\n"
