"""scheduler_cap_notice の週と日の判定の部品を直に呼ぶテスト（#3338）"""

from __future__ import annotations

from datetime import date, datetime
from types import SimpleNamespace
from typing import Any

from src.orchestration.scheduler_cap_notice import (
    _MAX_EVENTS,
    _business_days_before,
    _oldest_event_day,
    _run_outcome,
    _week_recovery_ended,
    _week_retained,
)
from src.orchestration.scheduler_weekdays import parse_day_of_week

# 2026-12-14 は月曜
_WEEK = datetime(2026, 12, 16, 12, 0)
_MONDAY = date(2026, 12, 14)


def _manager(events: list[dict[str, Any]] | None = None) -> Any:
    return SimpleNamespace(
        _state={"events": events if events is not None else []},
        _parse_day_of_week=parse_day_of_week,
    )


class TestBusinessDaysBefore:
    def test_skips_holiday_and_weekend_oldest_first(self) -> None:
        # 2026-11-03 は休場日、10-31・11-01 は土日
        assert _business_days_before(date(2026, 11, 4), 3) == [
            date(2026, 10, 29),
            date(2026, 10, 30),
            date(2026, 11, 2),
        ]


class TestOldestEventDay:
    def test_reads_finished_at_before_started_at(self) -> None:
        manager = _manager(
            [
                {
                    "finished_at": "2026-12-10T01:00:00+00:00",
                    "started_at": "2026-12-08T01:00:00+00:00",
                }
            ]
        )
        assert _oldest_event_day(manager) == date(2026, 12, 10)

    def test_reads_started_at_only(self) -> None:
        manager = _manager([{"started_at": "2026-12-08T01:00:00+00:00"}])
        assert _oldest_event_day(manager) == date(2026, 12, 8)

    def test_reads_timestamp_only(self) -> None:
        manager = _manager([{"timestamp": "2026-12-07T01:00:00+00:00"}])
        assert _oldest_event_day(manager) == date(2026, 12, 7)

    def test_skips_head_without_any_time(self) -> None:
        manager = _manager(
            [
                {"job_id": "weekly_job", "status": "started"},
                {"started_at": "2026-12-09T01:00:00+00:00"},
            ]
        )
        assert _oldest_event_day(manager) == date(2026, 12, 9)

    def test_empty_events_is_none(self) -> None:
        assert _oldest_event_day(_manager([])) is None

    def test_utc_converted_to_jst_day(self) -> None:
        manager = _manager([{"finished_at": "2026-10-31T16:00:00+00:00"}])
        assert _oldest_event_day(manager) == date(2026, 11, 1)


class TestWeekRetained:
    def test_monday_after_oldest_is_true(self) -> None:
        assert _week_retained(_manager([]), "job", "2026-W51", _WEEK, date(2026, 12, 13))

    def test_full_events_is_false(self) -> None:
        events = [{"job_id": "job", "period_key": "2026-W51"}] * _MAX_EVENTS
        assert not _week_retained(_manager(events), "job", "2026-W51", _WEEK, _MONDAY)

    def test_empty_events_is_false(self) -> None:
        assert not _week_retained(_manager([]), "job", "2026-W51", _WEEK, _MONDAY)

    def test_head_of_same_job_and_period_is_true(self) -> None:
        events = [{"job_id": "job", "period_key": "2026-W51"}, {"job_id": "other"}]
        assert _week_retained(_manager(events), "job", "2026-W51", _WEEK, _MONDAY)

    def test_head_of_other_job_is_false(self) -> None:
        events = [{"job_id": "other", "period_key": "2026-W51"}]
        assert not _week_retained(_manager(events), "job", "2026-W51", _WEEK, _MONDAY)

    def test_head_of_other_period_is_false(self) -> None:
        events = [{"job_id": "job", "period_key": "2026-W50"}]
        assert not _week_retained(_manager(events), "job", "2026-W51", _WEEK, _MONDAY)


class TestWeekRecoveryEnded:
    def test_not_weekly_is_false(self) -> None:
        config = {"period": "daily", "day_of_week": "tue"}
        assert not _week_recovery_ended(_manager(), config, _WEEK, date(2027, 1, 31))

    def test_recover_rest_of_week_ends_after_sunday(self) -> None:
        config = {"period": "weekly", "day_of_week": "tue", "recover_rest_of_week": True}
        manager = _manager()
        assert not _week_recovery_ended(manager, config, _WEEK, date(2026, 12, 20))
        assert _week_recovery_ended(manager, config, _WEEK, date(2026, 12, 21))

    def test_last_scheduled_weekday_ends_next_day(self) -> None:
        config = {"period": "weekly", "day_of_week": "tue,thu"}
        manager = _manager()
        assert not _week_recovery_ended(manager, config, _WEEK, date(2026, 12, 17))
        assert _week_recovery_ended(manager, config, _WEEK, date(2026, 12, 18))


class TestRunOutcome:
    def test_not_started(self) -> None:
        assert _run_outcome(0, 0) == "動かなかった"

    def test_failed(self) -> None:
        assert _run_outcome(1, 1) == "失敗した"

    def test_vanished(self) -> None:
        assert _run_outcome(1, 0) == "途中で消えた"
