"""採点の付け直しの記録の流れの表（#2911）のテスト。"""

import json
import logging
import sys
from datetime import datetime, timezone

import pandas as pd

from src.prediction.accuracy_rescore_record import write_accuracy_rescore_record
from src.reporting.accuracy_rescore_trend import (
    BASE_COLUMNS,
    MISMATCH_COLUMNS,
    format_accuracy_rescore_csv,
    format_accuracy_rescore_markdown,
    load_accuracy_rescore_trend,
)

_MODULE_LOGGER = "src.reporting.accuracy_rescore_trend"

_MISMATCH = "基準の足が合わない"


def _row(symbol: str) -> dict:
    return {"market": "jp", "symbol": symbol, "predicted_at": "2026-11-28T06:00:00Z"}


def _write(
    tmp_path,
    model_name: str,
    day: int,
    loaded: int,
    skipped: dict[str, int],
    symbols: list[str],
) -> None:
    # 書く側の関数でそのままの形を作る（JST の日付は UTC の 03:00 なら同じ日）
    write_accuracy_rescore_record(
        model_name=model_name,
        horizon=5,
        loaded=loaded,
        seen=loaded - 1,
        fixed=loaded - 2,
        skipped=skipped,
        base_mismatch_rows=[_row(s) for s in symbols],
        out_dir=str(tmp_path),
        now=datetime(2026, 12, day, 3, 0, tzinfo=timezone.utc),
    )


def _fill_two_days(tmp_path) -> None:
    _write(tmp_path, "unified_all", 2, 30, {"足なし": 4}, [])
    _write(tmp_path, "unified", 2, 20, {"足なし": 1, _MISMATCH: 2}, ["7203", "6758"])
    _write(tmp_path, "unified", 1, 10, {"足なし": 0}, [])
    _write(tmp_path, "unified_all", 1, 12, {}, [])


def test_rows_in_date_and_model_order_with_reason_columns(tmp_path):
    _fill_two_days(tmp_path)

    df = load_accuracy_rescore_trend(str(tmp_path))

    assert list(df.columns) == (
        BASE_COLUMNS + ["skipped_足なし", "skipped_" + _MISMATCH] + MISMATCH_COLUMNS
    )
    assert list(zip(df["date"], df["model_name"])) == [
        ("2026-12-01", "unified"),
        ("2026-12-01", "unified_all"),
        ("2026-12-02", "unified"),
        ("2026-12-02", "unified_all"),
    ]
    assert df["horizon"].tolist() == [5, 5, 5, 5]
    assert df["loaded"].tolist() == [10, 12, 20, 30]
    assert df["seen"].tolist() == [9, 11, 19, 29]
    assert df["fixed"].tolist() == [8, 10, 18, 28]
    assert df["base_mismatch_count"].tolist() == [0, 0, 2, 0]
    assert df["base_mismatch_symbols"].tolist() == ["", "", "6758,7203", ""]


def test_missing_reason_is_null_not_zero(tmp_path):
    _fill_two_days(tmp_path)

    df = load_accuracy_rescore_trend(str(tmp_path))

    no_bar = df["skipped_足なし"].tolist()
    # 12-01 の unified は 0 と書かれ、unified_all は鍵が無い
    assert no_bar[0] == 0
    assert no_bar[1] is pd.NA
    assert no_bar[2:] == [1, 4]
    mismatch = df["skipped_" + _MISMATCH].tolist()
    assert mismatch[0] is pd.NA and mismatch[1] is pd.NA and mismatch[3] is pd.NA
    assert mismatch[2] == 2

    text = format_accuracy_rescore_markdown(df)
    assert "| 2026-12-01 | unified_all | 5 | 12 | 11 | 10 | null | null | 0 |" in text
    csv_lines = format_accuracy_rescore_csv(df).splitlines()
    assert csv_lines[3] == '2026-12-02,unified,5,20,19,18,1,2,2,"6758,7203"'


def test_non_list_mismatch_rows_are_null(tmp_path):
    payload = {
        "horizon": 5,
        "loaded": True,
        "seen": "3",
        "fixed": 2,
        "skipped": [1],
        "base_mismatch_rows": {"symbol": "7203"},
    }
    (tmp_path / "2026-12-01_unified.json").write_text(json.dumps(payload), encoding="utf-8")
    (tmp_path / "2026-12-02_unified.json").write_text(json.dumps({"fixed": 1}), encoding="utf-8")

    df = load_accuracy_rescore_trend(str(tmp_path))

    assert list(df.columns) == BASE_COLUMNS + MISMATCH_COLUMNS
    first, second = df.iloc[0], df.iloc[1]
    assert first["loaded"] is pd.NA and first["seen"] is pd.NA
    assert first["horizon"] == 5 and first["fixed"] == 2
    for row in (first, second):
        assert row["base_mismatch_count"] is pd.NA
        assert pd.isna(row["base_mismatch_symbols"])
    assert "| 2026-12-01 | unified | 5 | null | null | 2 | null | null |" in (
        format_accuracy_rescore_markdown(df)
    )


def test_mismatch_symbols_skip_rows_without_symbol(tmp_path):
    rows = [_row("7203"), {"predicted_at": "x"}, "bad", _row("7203"), _row("9984")]
    payload = {"date": "2026-12-01", "skipped": {_MISMATCH: 4}, "base_mismatch_rows": rows}
    (tmp_path / "2026-12-01_unified.json").write_text(json.dumps(payload), encoding="utf-8")

    df = load_accuracy_rescore_trend(str(tmp_path))

    # 件数は一覧の長さのまま、銘柄は重ねずに並べる
    assert df["base_mismatch_count"].tolist() == [5]
    assert df["base_mismatch_symbols"].tolist() == ["7203,9984"]


def test_model_filter(tmp_path):
    _fill_two_days(tmp_path)

    df = load_accuracy_rescore_trend(str(tmp_path), model_name="unified")

    assert df["model_name"].tolist() == ["unified", "unified"]
    assert df["skipped_足なし"].tolist() == [0, 1]


def test_bad_name_broken_and_non_object_are_skipped_with_warnings(tmp_path, caplog):
    _write(tmp_path, "unified", 1, 10, {"足なし": 1}, [])
    (tmp_path / "notes.json").write_text(json.dumps({"loaded": 1}), encoding="utf-8")
    (tmp_path / "2026-12-02_unified.json").write_text("{broken", encoding="utf-8")
    (tmp_path / "2026-12-03_unified.json").write_text(json.dumps([1, 2]), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger=_MODULE_LOGGER):
        df = load_accuracy_rescore_trend(str(tmp_path))

    assert df["date"].tolist() == ["2026-12-01"]
    messages = [r.getMessage() for r in caplog.records if r.name == _MODULE_LOGGER]
    assert len(messages) == 3
    assert any("名前の形が違うため飛ばす" in m and "notes.json" in m for m in messages)
    assert any("読めず飛ばす" in m and "2026-12-02_unified.json" in m for m in messages)
    assert any("形が違うため飛ばす" in m and "2026-12-03_unified.json" in m for m in messages)
    assert all("採点の付け直しの記録" in m for m in messages)


def test_missing_dir_gives_empty_table(tmp_path):
    df = load_accuracy_rescore_trend(str(tmp_path / "nothing"))
    assert df.empty and list(df.columns) == BASE_COLUMNS + MISMATCH_COLUMNS
    assert format_accuracy_rescore_markdown(df) == "データなし"


def test_cli_markdown_and_csv(tmp_path, monkeypatch, capsys):
    import run_accuracy_rescore_trend as cli

    _fill_two_days(tmp_path)
    monkeypatch.setattr(sys, "argv", ["x.py", "--dir", str(tmp_path), "--model", "unified"])
    cli.main()
    text = capsys.readouterr().out
    assert "| 2026-12-01 | unified |" in text and "unified_all" not in text
    assert "| 6758,7203 |" in text

    out = tmp_path / "out" / "trend.csv"
    out.parent.mkdir()
    argv = ["x.py", "--dir", str(tmp_path), "--tail", "1", "--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",")[: len(BASE_COLUMNS)] == BASE_COLUMNS
    assert len(lines) == 3 and all(line.startswith("2026-12-02,") for line in lines[1:])


def test_cli_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    import run_accuracy_rescore_trend as cli

    monkeypatch.setattr(sys, "argv", ["x.py", "--dir", str(tmp_path)])
    cli.main()
    assert capsys.readouterr().out == "データなし\n"
