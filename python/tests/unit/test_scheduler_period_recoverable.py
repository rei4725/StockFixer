"""period_still_recoverable の枝と warn_interrupted_runs を直に確かめる（#3368）。"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import datetime, timezone
from typing import Any

import pytest

from src.orchestration.scheduler_interrupted import (
    PeriodCalendar,
    period_still_recoverable,
    warn_interrupted_runs,
)

JOB = "daily_job"
WEEKDAYS = {0, 1, 2, 3, 4}
# 2026-11-16 は月曜日。03:00 UTC は 12:00 JST で、UTC と JST の日付が同じになる
MONDAY_NOON_JST = datetime(2026, 11, 16, 3, 0, tzinfo=timezone.utc)
# 2026-11-15 は日曜日（休みの曜日）
SUNDAY_NOON_JST = datetime(2026, 11, 15, 3, 0, tzinfo=timezone.utc)
# 2026-11-18 は水曜日。2日遡ると火曜・月曜で、どちらも定時の曜日
WEDNESDAY_NOON_JST = datetime(2026, 11, 18, 3, 0, tzinfo=timezone.utc)

DAILY: dict[str, Any] = {"period": "daily", "hour": 9, "minute": 0}
BACKFILL_DAILY: dict[str, Any] = {**DAILY, "backfill": True}


def _calendar(counts: dict[str, int] | None = None) -> PeriodCalendar:
    table = counts or {}
    return PeriodCalendar(
        weekdays=WEEKDAYS,
        is_scheduled_day=lambda dt: dt.weekday() in WEEKDAYS,
        period_key_at=lambda dt: dt.strftime("%Y-%m-%d"),
        count_at=lambda key: table.get(key, 0),
    )


def _key(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d")


class TestCronJob:
    def test_job_without_hour_and_minute_is_recoverable(self) -> None:
        config: dict[str, Any] = {"period": "daily", "cron": "*/5 * * * *"}
        assert (
            period_still_recoverable(config, [], JOB, "2020-01-01", MONDAY_NOON_JST, _calendar())
            is True
        )

    def test_non_int_hour_or_minute_is_recoverable(self) -> None:
        bases: list[dict[str, Any]] = [
            {"period": "daily", "hour": "*/2", "minute": 0},
            {"period": "daily", "hour": 9, "minute": "*/10"},
        ]
        for base in bases:
            # 締めを過ぎた設定でも、cron 式の枝が先に True を返す
            config = {**base, "recovery_until": (0, 0)}
            assert (
                period_still_recoverable(
                    config, [], JOB, _key(MONDAY_NOON_JST), MONDAY_NOON_JST, _calendar()
                )
                is True
            )


class TestCurrentPeriod:
    def test_not_scheduled_day_is_not_recoverable(self) -> None:
        result = period_still_recoverable(
            DAILY, [], JOB, _key(SUNDAY_NOON_JST), SUNDAY_NOON_JST, _calendar()
        )
        assert result is False

    def test_past_recovery_until_is_not_recoverable(self) -> None:
        config = {**DAILY, "recovery_until": (10, 0)}
        result = period_still_recoverable(
            config, [], JOB, _key(MONDAY_NOON_JST), MONDAY_NOON_JST, _calendar()
        )
        assert result is False

    def test_before_recovery_until_is_recoverable(self) -> None:
        config = {**DAILY, "recovery_until": (15, 0)}
        result = period_still_recoverable(
            config, [], JOB, _key(MONDAY_NOON_JST), MONDAY_NOON_JST, _calendar()
        )
        assert result is True

    def test_without_recovery_until_is_recoverable(self) -> None:
        result = period_still_recoverable(
            DAILY, [], JOB, _key(MONDAY_NOON_JST), MONDAY_NOON_JST, _calendar()
        )
        assert result is True


class TestPastPeriod:
    def test_job_without_backfill_is_not_recoverable(self) -> None:
        result = period_still_recoverable(
            DAILY, [], JOB, "2026-11-17", WEDNESDAY_NOON_JST, _calendar()
        )
        assert result is False

    def test_backfill_job_matching_latest_missed_is_recoverable(self) -> None:
        result = period_still_recoverable(
            BACKFILL_DAILY, [], JOB, "2026-11-17", WEDNESDAY_NOON_JST, _calendar()
        )
        assert result is True

    def test_backfill_job_older_than_latest_missed_is_not_recoverable(self) -> None:
        # 抜けた最も新しい日は 2026-11-17 なので、その前の 11-16 は補完しない
        result = period_still_recoverable(
            BACKFILL_DAILY, [], JOB, "2026-11-16", WEDNESDAY_NOON_JST, _calendar()
        )
        assert result is False

    def test_backfill_job_outside_lookback_is_not_recoverable(self) -> None:
        # 前の2日が上限に届いて latest_missed_past_period が None を返す
        calendar = _calendar({"2026-11-17": 1, "2026-11-16": 1})
        result = period_still_recoverable(
            BACKFILL_DAILY, [], JOB, "2026-11-13", WEDNESDAY_NOON_JST, calendar
        )
        assert result is False


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def scheduler_records() -> Iterator[list[logging.LogRecord]]:
    scheduler_logger = logging.getLogger("scheduler")
    handler = _ListHandler()
    old_level = scheduler_logger.level
    scheduler_logger.addHandler(handler)
    scheduler_logger.setLevel(logging.DEBUG)
    try:
        yield handler.records
    finally:
        scheduler_logger.removeHandler(handler)
        scheduler_logger.setLevel(old_level)


class TestWarnInterruptedRuns:
    def test_one_warning_per_run_id(self, scheduler_records: list[logging.LogRecord]) -> None:
        warn_interrupted_runs(JOB, "2026-11-16", ["r1", "r2"], "あり（1期間に1回まで）")
        assert len(scheduler_records) == 2
        for record, run_id in zip(scheduler_records, ["r1", "r2"]):
            assert record.levelno == logging.WARNING
            message = record.getMessage()
            assert f"job_id={JOB}" in message
            assert "period_key=2026-11-16" in message
            assert f"run_id={run_id}" in message
            assert "補完の対象=あり（1期間に1回まで）" in message

    def test_empty_run_ids_logs_nothing(self, scheduler_records: list[logging.LogRecord]) -> None:
        warn_interrupted_runs(JOB, "2026-11-16", [], "なし")
        assert scheduler_records == []
