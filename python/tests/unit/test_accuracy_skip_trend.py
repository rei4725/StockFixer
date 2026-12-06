"""採点で飛ばした理由の記録の流れの表（#2674）のテスト。"""

import json
import logging
import sys
from datetime import datetime, timezone

import pandas as pd

from src.prediction.accuracy_skip_record import write_accuracy_skip_record
from src.reporting.accuracy_skip_trend import (
    BASE_COLUMNS,
    format_accuracy_skip_csv,
    format_accuracy_skip_markdown,
    load_accuracy_skip_trend,
    tail_days,
)

_MODULE_LOGGER = "src.reporting.accuracy_skip_trend"


def _write(tmp_path, model_name: str, day: int, loaded: int, skipped: dict[str, int]) -> None:
    # 書く側の関数でそのままの形を作る（JST の日付は UTC の 03:00 なら同じ日）
    write_accuracy_skip_record(
        model_name=model_name,
        horizon=5,
        loaded=loaded,
        scored=loaded - sum(skipped.values()),
        saved=loaded - sum(skipped.values()),
        skipped=skipped,
        out_dir=str(tmp_path),
        now=datetime(2026, 12, day, 3, 0, tzinfo=timezone.utc),
    )


def _fill_two_days(tmp_path) -> None:
    _write(tmp_path, "unified_all", 2, 30, {"足なし": 4})
    _write(tmp_path, "unified", 2, 20, {"足なし": 1, "分割の比が合わない": 2})
    _write(tmp_path, "unified", 1, 10, {"足なし": 0})
    _write(tmp_path, "unified_all", 1, 12, {})


def test_rows_in_date_and_model_order_with_reason_columns(tmp_path):
    _fill_two_days(tmp_path)

    df = load_accuracy_skip_trend(str(tmp_path))

    assert list(df.columns) == BASE_COLUMNS + ["skipped_足なし", "skipped_分割の比が合わない"]
    assert list(zip(df["date"], df["model_name"])) == [
        ("2026-12-01", "unified"),
        ("2026-12-01", "unified_all"),
        ("2026-12-02", "unified"),
        ("2026-12-02", "unified_all"),
    ]
    assert df["horizon"].tolist() == [5, 5, 5, 5]
    assert df["loaded"].tolist() == [10, 12, 20, 30]
    assert df["scored"].tolist() == [10, 12, 17, 26]
    assert df["saved"].tolist() == [10, 12, 17, 26]


def test_missing_reason_is_null_not_zero(tmp_path):
    _fill_two_days(tmp_path)

    df = load_accuracy_skip_trend(str(tmp_path))

    no_bar = df["skipped_足なし"].tolist()
    # 12-01 の unified は 0 と書かれ、unified_all は鍵が無い
    assert no_bar[0] == 0
    assert no_bar[1] is pd.NA
    assert no_bar[2:] == [1, 4]
    split = df["skipped_分割の比が合わない"].tolist()
    assert split[0] is pd.NA and split[1] is pd.NA and split[3] is pd.NA
    assert split[2] == 2

    text = format_accuracy_skip_markdown(df)
    assert "| 2026-12-01 | unified | 5 | 10 | 10 | 10 | 0 | null |" in text
    assert "| 2026-12-01 | unified_all | 5 | 12 | 12 | 12 | null | null |" in text
    csv_lines = format_accuracy_skip_csv(df).splitlines()
    assert csv_lines[2] == "2026-12-01,unified_all,5,12,12,12,null,null"


def test_model_filter_and_tail(tmp_path):
    _fill_two_days(tmp_path)

    df = load_accuracy_skip_trend(str(tmp_path), model_name="unified")
    assert df["model_name"].tolist() == ["unified", "unified"]
    # unified だけなら分割の列は 12-02 の値で、足なしは 12-01 の 0 を持つ
    assert df["skipped_足なし"].tolist() == [0, 1]

    tailed = tail_days(load_accuracy_skip_trend(str(tmp_path)), 1)
    assert tailed["date"].tolist() == ["2026-12-02", "2026-12-02"]
    assert tail_days(df, 0).empty


def test_bad_name_broken_and_non_object_are_skipped_with_warnings(tmp_path, caplog):
    _write(tmp_path, "unified", 1, 10, {"足なし": 1})
    (tmp_path / "notes.json").write_text(json.dumps({"loaded": 1}), encoding="utf-8")
    (tmp_path / "2026-12-02_unified.json").write_text("{broken", encoding="utf-8")
    (tmp_path / "2026-12-03_unified.json").write_text(json.dumps([1, 2]), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger=_MODULE_LOGGER):
        df = load_accuracy_skip_trend(str(tmp_path))

    assert df["date"].tolist() == ["2026-12-01"]
    messages = [r.getMessage() for r in caplog.records if r.name == _MODULE_LOGGER]
    assert len(messages) == 3
    assert any("名前の形が違うため飛ばす" in m and "notes.json" in m for m in messages)
    assert any("読めず飛ばす" in m and "2026-12-02_unified.json" in m for m in messages)
    assert any("形が違うため飛ばす" in m and "2026-12-03_unified.json" in m for m in messages)


def test_non_number_values_and_non_dict_skipped_become_null(tmp_path):
    payload = {"horizon": "5", "loaded": True, "scored": 3, "saved": None, "skipped": [1]}
    (tmp_path / "2026-12-01_unified.json").write_text(json.dumps(payload), encoding="utf-8")

    df = load_accuracy_skip_trend(str(tmp_path))

    assert list(df.columns) == BASE_COLUMNS
    row = df.iloc[0]
    assert row["horizon"] is pd.NA and row["loaded"] is pd.NA and row["saved"] is pd.NA
    assert row["scored"] == 3


def test_empty_dir_gives_no_data(tmp_path):
    df = load_accuracy_skip_trend(str(tmp_path))
    assert df.empty and list(df.columns) == BASE_COLUMNS
    assert format_accuracy_skip_markdown(df) == "データなし"


def test_cli_markdown_and_csv(tmp_path, monkeypatch, capsys):
    import run_accuracy_skip_trend as cli

    _fill_two_days(tmp_path)
    monkeypatch.setattr(sys, "argv", ["x.py", "--dir", str(tmp_path), "--model", "unified"])
    cli.main()
    text = capsys.readouterr().out
    assert "| 2026-12-01 | unified |" in text and "unified_all" not in text

    out = tmp_path / "out" / "trend.csv"
    out.parent.mkdir()
    argv = ["x.py", "--dir", str(tmp_path), "--tail", "1", "--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",")[: len(BASE_COLUMNS)] == BASE_COLUMNS
    assert len(lines) == 3 and all(line.startswith("2026-12-02,") for line in lines[1:])


def test_cli_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    import run_accuracy_skip_trend as cli

    monkeypatch.setattr(sys, "argv", ["x.py", "--dir", str(tmp_path)])
    cli.main()
    assert capsys.readouterr().out == "データなし\n"
