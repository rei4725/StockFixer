"""日次の DB バックアップの結果を results/backup に残すテスト（#2848）。"""

import json
import os
from datetime import datetime
from unittest.mock import patch

import pytest

from src.orchestration.jobs import backup_job
from src.orchestration.jobs.backup_record import write_backup_record
from src.utils.data_path_utils import get_results_dir

_RUN = "src.orchestration.backup_pipeline.run_db_backup"
_SEND = "src.reporting.discord.discord_utils.send_backup_completion"
_WRITE = "src.orchestration.jobs.backup_record.write_json_atomic"
_SECRET = "pg_dump: error: connection to server failed password=hunter2"


def _result(error=None, size_mb=636.49):
    return {
        "backup_path": os.path.join("data", "backups", "20261203_000000", "stockfixer.dump"),
        "size_mb": size_mb,
        "elapsed_seconds": 97.3,
        "pruned_count": 1,
        "error": error,
    }


def _record_files() -> list[str]:
    record_dir = os.path.join(get_results_dir(), "backup")
    if not os.path.isdir(record_dir):
        return []
    return sorted(os.path.join(record_dir, f) for f in os.listdir(record_dir))


def _load_only_record() -> tuple[str, str, dict]:
    files = _record_files()
    assert len(files) == 1
    with open(files[0], encoding="utf-8") as f:
        text = f.read()
    return files[0], text, json.loads(text)


def test_success_writes_five_items_under_date_name():
    now = datetime(2026, 12, 3, 0, 1, 0)
    path = write_backup_record(_result(), now=now)

    files = _record_files()
    assert files == [path]
    assert os.path.basename(path) == "2026-12-03.json"
    _, _, record = _load_only_record()
    assert record["date"] == "2026-12-03"
    assert record["size_mb"] == pytest.approx(636.49)
    assert record["elapsed_seconds"] == pytest.approx(97.3)
    assert record["pruned_count"] == 1
    assert record["failed"] is False
    assert record["backup_dir"] == "20261203_000000"


def test_error_marks_failed_without_error_text():
    write_backup_record(_result(error=_SECRET, size_mb=0.0), now=datetime(2026, 12, 3))

    _, text, record = _load_only_record()
    assert record["failed"] is True
    assert "error" not in record
    assert "hunter2" not in text
    assert "pg_dump" not in text


def test_same_day_second_run_overwrites():
    now = datetime(2026, 12, 4, 0, 1, 0)
    write_backup_record(_result(error=_SECRET, size_mb=0.0), now=now)
    write_backup_record(_result(size_mb=636.78), now=now)

    _, _, record = _load_only_record()
    assert record["failed"] is False
    assert record["size_mb"] == pytest.approx(636.78)


def test_write_failure_returns_none_without_raising():
    with patch(_WRITE, side_effect=OSError("disk full")):
        assert write_backup_record(_result(), now=datetime(2026, 12, 3)) is None


def test_run_daily_backup_records_once_on_success_and_failure():
    with (
        patch(_RUN, return_value=_result()),
        patch(_SEND),
        patch("src.orchestration.jobs.backup_record.write_backup_record") as mock_rec,
    ):
        backup_job.run_daily_backup()
    mock_rec.assert_called_once()

    with (
        patch(_RUN, return_value=_result(error="boom")),
        patch(_SEND),
        patch("src.orchestration.jobs.backup_record.write_backup_record") as mock_rec,
    ):
        with pytest.raises(RuntimeError, match="boom"):
            backup_job.run_daily_backup()
    mock_rec.assert_called_once()


def test_run_daily_backup_writes_real_record_then_raises_on_failure():
    with patch(_RUN, return_value=_result(error=_SECRET)), patch(_SEND):
        with pytest.raises(RuntimeError):
            backup_job.run_daily_backup()

    _, text, record = _load_only_record()
    assert record["failed"] is True
    assert "hunter2" not in text
