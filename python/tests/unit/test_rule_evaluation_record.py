"""週次ルール評価の回ごとの記録（results/rule_evaluation）のテスト（#2533）"""

import json
import os
from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from src.orchestration.job_errors import NonRetryableJobError
from src.orchestration.jobs.rule_evaluation import finish_rule_evaluation
from src.orchestration.jobs.rule_evaluation_record import (
    get_rule_evaluation_dir,
    write_rule_evaluation_record,
)

# 日曜 03:00 JST の回と、4時間後の補完の回
_FIRST = datetime(2026, 12, 5, 18, 0, 0, tzinfo=timezone.utc)
_RETRY = datetime(2026, 12, 5, 22, 0, 0, tzinfo=timezone.utc)


def _read(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_writes_counts_and_failed_symbols(tmp_path):
    """落ちた銘柄のある回の数と一覧が JST の日付と時刻の名前のファイルに入ること"""
    summary = {
        "evaluated": 50,
        "effective": 31,
        "skipped": 2,
        "errors": 3,
        "symbol_errors": 2,
        "other_errors": 1,
        "failed_symbols": ["7203", "6758"],
    }
    path = write_rule_evaluation_record(summary, "jp", out_dir=str(tmp_path), now=_FIRST)

    assert path is not None
    assert os.path.basename(path) == "2026-12-06_030000.json"
    assert _read(path) == {
        "market": "jp",
        "evaluated": 50,
        "effective": 31,
        "skipped": 2,
        "errors": 3,
        "symbol_errors": 2,
        "other_errors": 1,
        "failed_symbols": ["7203", "6758"],
        "skipped_kept_sell_only": None,
        "best_rule_counts": None,
        "skipped_deleted_symbols": None,
        "skipped_kept_sell_only_symbols": None,
        "recorded_at": "2026-12-05T18:00:00+00:00",
    }


def test_missing_keys_are_null(tmp_path):
    """summary に無い鍵は null で残ること"""
    summary = {"evaluated": 10, "effective": 4, "skipped": 0}
    path = write_rule_evaluation_record(summary, "us", out_dir=str(tmp_path), now=_FIRST)

    assert path is not None
    data = _read(path)
    assert data["market"] == "us"
    assert data["evaluated"] == 10
    assert data["effective"] == 4
    assert data["skipped"] == 0
    assert data["errors"] is None
    assert data["symbol_errors"] is None
    assert data["other_errors"] is None
    assert data["failed_symbols"] is None


def test_same_day_runs_are_separate_files(tmp_path):
    """同じ日の補完の回が前の回を上書きしないこと"""
    first = write_rule_evaluation_record(
        {"evaluated": 5, "effective": 2, "skipped": 0, "errors": 1},
        "jp",
        out_dir=str(tmp_path),
        now=_FIRST,
    )
    retry = write_rule_evaluation_record(
        {"evaluated": 5, "effective": 3, "skipped": 0, "errors": 0},
        "jp",
        out_dir=str(tmp_path),
        now=_RETRY,
    )

    assert first is not None and retry is not None
    assert first != retry
    assert sorted(os.listdir(tmp_path)) == ["2026-12-06_030000.json", "2026-12-06_070000.json"]
    assert _read(first)["errors"] == 1
    assert _read(retry)["errors"] == 0


def test_write_failure_returns_none(tmp_path):
    """書けないときは例外を出さず None を返すこと"""
    with patch(
        "src.orchestration.jobs.rule_evaluation_record.write_json_atomic",
        side_effect=OSError("disk full"),
    ):
        path = write_rule_evaluation_record(
            {"evaluated": 1, "effective": 1, "skipped": 0}, "jp", out_dir=str(tmp_path)
        )
    assert path is None


def test_bad_summary_returns_none(tmp_path):
    """summary が dict でなくても例外を出さず None を返すこと"""
    bad: dict = None  # type: ignore[assignment]
    assert write_rule_evaluation_record(bad, "jp", out_dir=str(tmp_path)) is None


def test_finish_rule_evaluation_writes_record_before_raise():
    """finish_rule_evaluation は失敗の回でも記録を残してから NonRetryableJobError を投げること"""
    summary = {
        "evaluated": 3,
        "effective": 1,
        "skipped": 0,
        "errors": 1,
        "failed_symbols": ["AAPL"],
    }
    with patch("src.reporting.discord.discord_utils.send_rule_evaluation_completion"):
        with pytest.raises(NonRetryableJobError):
            finish_rule_evaluation(summary, "us")

    files = os.listdir(get_rule_evaluation_dir())
    assert len(files) == 1
    data = _read(os.path.join(get_rule_evaluation_dir(), files[0]))
    assert data["market"] == "us"
    assert data["failed_symbols"] == ["AAPL"]
