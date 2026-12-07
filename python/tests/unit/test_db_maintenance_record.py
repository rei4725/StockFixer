"""週次の DB の手入れの記録（results/db_maintenance/<JST の日付>.json）のテスト（#2532）。"""

import json
import os
from datetime import datetime, timezone
from unittest.mock import MagicMock

from src.orchestration.jobs.db_maintenance_record import (
    get_db_maintenance_record_dir,
    write_db_maintenance_record,
)
from src.utils.data_path_utils import get_results_dir

# UTC 2026-12-06 16:00 は JST 2026-12-07 01:00（ファイル名は JST の日付）
_NOW = datetime(2026, 12, 6, 16, 0, tzinfo=timezone.utc)


def _read(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_success_run_is_written_with_jst_date(tmp_path):
    path = write_db_maintenance_record(
        size_before_mb=1024.5,
        size_after_mb=1000.25,
        deleted_rows={"training_logs": 10, "prediction_logs": 5},
        vacuumed=True,
        elapsed_seconds=12.5,
        error=None,
        out_dir=str(tmp_path),
        now=_NOW,
    )

    assert path == os.path.join(str(tmp_path), "2026-12-07.json")
    data = _read(path)
    assert data["date"] == "2026-12-07"
    assert data["size_before_mb"] == 1024.5
    assert data["size_after_mb"] == 1000.25
    assert data["deleted_rows"] == {"training_logs": 10, "prediction_logs": 5}
    assert data["deleted_total"] == 15
    assert data["vacuumed"] is True
    assert data["elapsed_seconds"] == 12.5
    assert data["error"] is None
    assert data["recorded_at"]


def test_error_run_keeps_error_and_partial_values(tmp_path):
    path = write_db_maintenance_record(
        size_before_mb=500.0,
        size_after_mb=500.0,
        deleted_rows={"training_logs": 3},
        vacuumed=False,
        elapsed_seconds=1.0,
        error="connection lost",
        out_dir=str(tmp_path),
        now=_NOW,
    )

    data = _read(path)
    assert data["error"] == "connection lost"
    assert data["vacuumed"] is False
    assert data["deleted_total"] == 3


def test_deleted_rows_none_gives_none_total(tmp_path):
    path = write_db_maintenance_record(
        size_before_mb=500.0,
        size_after_mb=500.0,
        deleted_rows=None,
        vacuumed=False,
        elapsed_seconds=0.5,
        error="retention failed",
        out_dir=str(tmp_path),
        now=_NOW,
    )

    data = _read(path)
    assert data["deleted_rows"] is None
    assert data["deleted_total"] is None


def test_same_day_rerun_overwrites(tmp_path):
    for size in (100.0, 200.0):
        path = write_db_maintenance_record(
            size_before_mb=size,
            size_after_mb=size,
            deleted_rows={},
            vacuumed=False,
            elapsed_seconds=0.1,
            error=None,
            out_dir=str(tmp_path),
            now=_NOW,
        )
    assert os.listdir(str(tmp_path)) == ["2026-12-07.json"]
    assert _read(path)["size_before_mb"] == 200.0


def test_write_failure_returns_none_without_raising(tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")

    path = write_db_maintenance_record(
        size_before_mb=1.0,
        size_after_mb=1.0,
        deleted_rows={},
        vacuumed=False,
        elapsed_seconds=0.1,
        error=None,
        out_dir=str(blocker),
        now=_NOW,
    )

    assert path is None


def test_default_dir_is_under_results():
    assert get_db_maintenance_record_dir() == os.path.join(get_results_dir(), "db_maintenance")


def test_top_tables_are_written_in_same_order(tmp_path):
    top = [
        {"table": "public.training_logs", "size_mb": 20480.5},
        {"table": "public.stock_features", "size_mb": 9000.0},
    ]
    path = write_db_maintenance_record(
        size_before_mb=1.0,
        size_after_mb=1.0,
        deleted_rows={},
        vacuumed=False,
        elapsed_seconds=0.1,
        error=None,
        out_dir=str(tmp_path),
        now=_NOW,
        top_tables=top,
    )

    assert _read(path)["top_tables"] == top


def test_top_tables_omitted_is_null_and_other_keys_unchanged(tmp_path):
    path = write_db_maintenance_record(
        size_before_mb=1024.5,
        size_after_mb=1000.25,
        deleted_rows={"training_logs": 10, "prediction_logs": 5},
        vacuumed=True,
        elapsed_seconds=12.5,
        error=None,
        out_dir=str(tmp_path),
        now=_NOW,
    )

    data = _read(path)
    assert "top_tables" in data
    assert data["top_tables"] is None
    assert data["size_before_mb"] == 1024.5
    assert data["size_after_mb"] == 1000.25
    assert data["deleted_rows"] == {"training_logs": 10, "prediction_logs": 5}
    assert data["deleted_total"] == 15
    assert data["vacuumed"] is True
    assert data["elapsed_seconds"] == 12.5
    assert data["error"] is None


def test_fetch_top_tables_converts_bytes_to_mb_in_order():
    from src.orchestration.jobs.db_maintenance_record import fetch_top_tables

    con = MagicMock()
    con.execute.return_value.fetchall.return_value = [
        ("public.training_logs", 2 * 1024 * 1024),
        ("public.stock_features", 1024 * 1024),
    ]

    assert fetch_top_tables(con) == [
        {"table": "public.training_logs", "size_mb": 2.0},
        {"table": "public.stock_features", "size_mb": 1.0},
    ]


def test_fetch_top_tables_returns_none_when_connection_raises():
    from src.orchestration.jobs.db_maintenance_record import fetch_top_tables

    con = MagicMock()
    con.execute.side_effect = RuntimeError("connection lost")

    assert fetch_top_tables(con) is None
