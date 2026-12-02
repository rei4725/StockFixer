"""load_weekly_shadow_record と carry_over_weekly_shadow_record の直のテスト（#2253）。"""

import json
from datetime import datetime, timezone

import pytest

from src.prediction.shadow_record import (
    ShadowRecordUnreadableError,
    carry_over_weekly_shadow_record,
    load_weekly_shadow_record,
    new_weekly_shadow_record,
    save_weekly_shadow_record,
    weekly_shadow_record_path,
)

# 2026-11-25（水）は ISO 週 2026-W48。同じ週の中の2つの時刻を使う
_WRITTEN = datetime(2026, 11, 25, 16, 0, tzinfo=timezone.utc)
_NOW = datetime(2026, 11, 26, 9, 30, tzinfo=timezone.utc)


def _write_raw(tmp_path, text: str) -> None:
    path = weekly_shadow_record_path(_NOW, str(tmp_path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_load_returns_none_when_file_missing(tmp_path):
    assert load_weekly_shadow_record(now=_NOW, results_dir=str(tmp_path)) is None


def test_load_raises_on_broken_json(tmp_path):
    """在るのに読めない記録は、無いときの None と分けて投げる（#2449）。"""
    _write_raw(tmp_path, '{"promoted": fal')
    with pytest.raises(ShadowRecordUnreadableError):
        load_weekly_shadow_record(now=_NOW, results_dir=str(tmp_path))


def test_load_raises_when_content_is_a_list(tmp_path):
    _write_raw(tmp_path, json.dumps([{"promoted": False}]))
    with pytest.raises(ShadowRecordUnreadableError):
        load_weekly_shadow_record(now=_NOW, results_dir=str(tmp_path))


def test_saved_record_reads_back_in_same_week(tmp_path):
    record = new_weekly_shadow_record(days=20)
    record["shadow_evaluated"] = True
    record["challenger_hit_rate"] = 0.454
    record["fresh_challengers"] = ["UnifiedStockXGBoost_challenger"]
    save_weekly_shadow_record(record, now=_WRITTEN, results_dir=str(tmp_path))

    loaded = load_weekly_shadow_record(now=_NOW, results_dir=str(tmp_path))

    assert loaded == {"week": "2026-W48", "written_at": _WRITTEN.isoformat(), **record}


def test_carry_over_first_retry_uses_written_at():
    earlier = {
        "week": "2026-W48",
        "written_at": _WRITTEN.isoformat(),
        "promoted": False,
        "challenger_hit_rate": 0.454,
    }

    carried = carry_over_weekly_shadow_record(earlier, now=_NOW)

    assert "week" not in carried
    assert "written_at" not in carried
    assert carried["compared_at"] == _WRITTEN.isoformat()
    assert carried["retry_count"] == 1
    assert carried["last_run_at"] == _NOW.isoformat()
    assert carried["promoted"] is False
    assert carried["challenger_hit_rate"] == 0.454


def test_carry_over_second_retry_keeps_compared_at_and_counts_up():
    compared_at = "2026-11-24T16:00:00+00:00"
    earlier = {
        "week": "2026-W48",
        "written_at": _WRITTEN.isoformat(),
        "compared_at": compared_at,
        "retry_count": 1,
        "last_run_at": _WRITTEN.isoformat(),
        "promoted": True,
    }

    carried = carry_over_weekly_shadow_record(earlier, now=_NOW)

    assert "week" not in carried
    assert "written_at" not in carried
    assert carried["compared_at"] == compared_at
    assert carried["retry_count"] == 2
    assert carried["last_run_at"] == _NOW.isoformat()
    assert carried["promoted"] is True
