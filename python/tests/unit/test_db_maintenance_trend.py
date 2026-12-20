"""週次の DB の手入れの記録の流れの表（#2560）のテスト。"""

import json
import logging
import sys
from datetime import datetime, timezone

import pandas as pd

from src.orchestration.jobs.db_maintenance_record import write_db_maintenance_record
from src.reporting.db_maintenance_trend import (
    BASE_COLUMNS,
    format_db_maintenance_csv,
    format_db_maintenance_markdown,
    load_db_maintenance_trend,
    read_db_maintenance_files,
)


def _write_runs(tmp_path) -> None:
    # 書く側の関数でそのままの形を作る。12-01 は retention が落ちた回（deleted_rows が None）
    write_db_maintenance_record(
        size_before_mb=1200.0,
        size_after_mb=1100.5,
        deleted_rows=None,
        vacuumed=False,
        elapsed_seconds=3.5,
        error="retention failed",
        out_dir=str(tmp_path),
        now=datetime(2026, 12, 1, 3, 0, tzinfo=timezone.utc),
    )
    write_db_maintenance_record(
        size_before_mb=1000.0,
        size_after_mb=900.0,
        deleted_rows={"stock_features": 30, "prediction_results": 0},
        vacuumed=True,
        elapsed_seconds=12.25,
        error=None,
        out_dir=str(tmp_path),
        now=datetime(2026, 11, 24, 3, 0, tzinfo=timezone.utc),
    )
    write_db_maintenance_record(
        size_before_mb=1050.0,
        size_after_mb=1050.0,
        deleted_rows={"api_logs": 5},
        vacuumed=False,
        elapsed_seconds=1.0,
        error=None,
        out_dir=str(tmp_path),
        now=datetime(2026, 11, 17, 3, 0, tzinfo=timezone.utc),
    )


def test_runs_in_date_order_with_table_columns(tmp_path):
    _write_runs(tmp_path)
    df = load_db_maintenance_trend(str(tmp_path))

    assert list(df.columns) == BASE_COLUMNS + [
        "deleted_api_logs",
        "deleted_prediction_results",
        "deleted_stock_features",
    ]
    assert list(df["date"]) == ["2026-11-17", "2026-11-24", "2026-12-01"]
    first, second, third = df.iloc[0], df.iloc[1], df.iloc[2]

    assert second["size_before_mb"] == 1000.0 and second["size_after_mb"] == 900.0
    assert second["size_change_mb"] == -100.0
    assert second["deleted_total"] == 30
    assert bool(second["vacuumed"]) is True
    assert second["elapsed_seconds"] == 12.25
    assert pd.isna(second["error"])
    assert second["deleted_stock_features"] == 30
    # 0 行の削除は 0 のままで、空と分ける
    assert second["deleted_prediction_results"] == 0
    # その回に無い表は空
    assert pd.isna(second["deleted_api_logs"])

    assert first["deleted_api_logs"] == 5 and first["size_change_mb"] == 0.0
    assert pd.isna(first["deleted_stock_features"])

    # deleted_rows が None の回は削除の列がすべて空で、0 にならない
    assert pd.isna(third["deleted_total"])
    for column in ("deleted_api_logs", "deleted_prediction_results", "deleted_stock_features"):
        assert pd.isna(third[column]), column
    assert third["error"] == "retention failed"
    assert bool(third["vacuumed"]) is False


def test_missing_keys_are_null_not_zero(tmp_path):
    (tmp_path / "2026-11-10.json").write_text(json.dumps({"date": "2026-11-10"}), encoding="utf-8")
    partial = {"date": "2026-11-11", "size_before_mb": 10, "deleted_total": 0}
    (tmp_path / "2026-11-11.json").write_text(json.dumps(partial), encoding="utf-8")

    df = load_db_maintenance_trend(str(tmp_path))

    assert list(df.columns) == BASE_COLUMNS
    empty, part = df.iloc[0], df.iloc[1]
    for column in BASE_COLUMNS[1:]:
        assert pd.isna(empty[column]), column
    assert part["size_before_mb"] == 10.0
    assert pd.isna(part["size_after_mb"]) and pd.isna(part["size_change_mb"])
    assert part["deleted_total"] == 0
    assert pd.isna(part["vacuumed"])

    csv_rows = format_db_maintenance_csv(df).splitlines()
    assert csv_rows[1] == "2026-11-10," + ",".join(["null"] * (len(BASE_COLUMNS) - 1))
    assert csv_rows[2].startswith("2026-11-11,10.0,null,null,0,null,")
    markdown = format_db_maintenance_markdown(df)
    assert "| 2026-11-11 | 10 | null | null | 0 | null |" in markdown


def test_date_from_file_name_when_key_missing(tmp_path):
    (tmp_path / "2026-11-12.json").write_text(json.dumps({"vacuumed": True}), encoding="utf-8")
    df = load_db_maintenance_trend(str(tmp_path))
    assert list(df["date"]) == ["2026-11-12"]


def test_skips_bad_names_and_broken_json(tmp_path):
    _write_runs(tmp_path)
    (tmp_path / "2026-11-03.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-11-04.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "20261105T120000Z.json").write_text(json.dumps({"x": 1}), encoding="utf-8")
    (tmp_path / "latest.json").write_text(json.dumps({"date": "2026-11-06"}), encoding="utf-8")
    (tmp_path / "2026-11-07.txt").write_text("{}", encoding="utf-8")
    extra = {"date": "2026-11-02", "deleted_rows": {"zz_table": 7}, "deleted_total": 7}
    (tmp_path / "2026-11-02.json").write_text(json.dumps(extra), encoding="utf-8")

    df = load_db_maintenance_trend(str(tmp_path))

    assert list(df["date"]) == ["2026-11-02", "2026-11-17", "2026-11-24", "2026-12-01"]
    assert list(df.columns)[-1] == "deleted_zz_table"
    assert df.iloc[0]["deleted_zz_table"] == 7
    assert pd.isna(df.iloc[1]["deleted_zz_table"])


def test_read_files_in_date_order_with_module_warnings(tmp_path, caplog):
    # 名前の形の写しを json_reports に寄せても、値と警告の文が変わらない（#3737）
    for name in ("2026-11-24.json", "2026-11-10.json"):
        (tmp_path / name).write_text(json.dumps({"n": name}), encoding="utf-8")
    (tmp_path / "2026-11-17.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-11-03.json").write_text("[1]", encoding="utf-8")
    (tmp_path / "latest.json").write_text("{}", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="src.reporting.db_maintenance_trend"):
        records = read_db_maintenance_files(str(tmp_path))

    assert [d for d, _ in records] == ["2026-11-10", "2026-11-24"]
    assert records[0][1] == {"n": "2026-11-10.json"}
    warned = [
        r.getMessage()
        for r in caplog.records
        if r.name == "src.reporting.db_maintenance_trend" and r.levelno == logging.WARNING
    ]
    assert len(warned) == 3
    assert any(m.startswith("週次の DB の手入れの記録を読めず飛ばす: ") for m in warned)
    assert any(m.startswith("週次の DB の手入れの記録の形が違うため飛ばす: ") for m in warned)
    assert any(m.startswith("週次の DB の手入れの記録の名前の形が違うため飛ばす: ") for m in warned)


def test_cli_tail_and_csv(tmp_path, monkeypatch, capsys):
    import run_db_maintenance_trend as cli

    _write_runs(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_db_maintenance_trend.py", "--dir", str(tmp_path)])
    cli.main()
    text = capsys.readouterr().out
    assert "| 2026-11-17 |" in text and "| 2026-12-01 |" in text

    out = tmp_path / "out" / "trend.csv"
    out.parent.mkdir()
    argv = ["run_db_maintenance_trend.py", "--dir", str(tmp_path), "--tail", "1"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",")[: len(BASE_COLUMNS)] == BASE_COLUMNS
    assert len(lines) == 2 and lines[1].startswith("2026-12-01,1200.0,1100.5,-99.5,null,False,")


def test_cli_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    import run_db_maintenance_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_db_maintenance_trend.py", "--dir", str(tmp_path)])
    cli.main()
    assert capsys.readouterr().out == "データなし\n"


def test_missing_dir_is_empty(tmp_path):
    df = load_db_maintenance_trend(str(tmp_path / "nothing"))
    assert df.empty and list(df.columns) == BASE_COLUMNS
    assert format_db_maintenance_markdown(df) == "データなし"
