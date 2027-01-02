"""scheduler_cap_notice の判定と文面の部品を直に呼ぶテスト（#3338, #3950）"""

from __future__ import annotations

from datetime import date, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from src.orchestration import scheduler_cap_notice
from src.orchestration.scheduler_cap_notice import (
    _MAX_EVENTS,
    CAP_NOTICE_STATUS,
    _build_message,
    _build_past_days_message,
    _business_days_before,
    _oldest_event_day,
    _period_events,
    _reached_cap,
    _run_outcome,
    _still_unreported,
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


def _event(job_id: str, period_key: str, status: str) -> dict[str, Any]:
    return {"job_id": job_id, "period_key": period_key, "status": status}


def _notice_manager(
    events: list[dict[str, Any]] | None = None,
    *,
    sent: set[tuple[str, str]] | None = None,
    succeeded: set[tuple[str, str]] | None = None,
    config: dict[str, dict[str, Any]] | None = None,
    counts: dict[tuple[str, str], int] | None = None,
) -> Any:
    """知らせの判定と文面が読むものだけを持つ manager を、呼ぶたびに新しく作る。"""
    successes = succeeded or set()
    execution_counts = counts or {}
    return SimpleNamespace(
        _state={"events": list(events or [])},
        _cap_notices_sent=set(sent or ()),
        has_success=lambda job_id, period_key: (job_id, period_key) in successes,
        schedule_config=config or {},
        get_execution_count=lambda job_id, period_key: execution_counts.get(
            (job_id, period_key), 0
        ),
    )


class TestStillUnreported:
    def test_nothing_reported_is_true(self) -> None:
        # ほかの期間の送信・成功・印と、この期間の印でない event は数えない
        manager = _notice_manager(
            [_event("job", "2026-W50", CAP_NOTICE_STATUS), _event("job", "2026-W51", "error")],
            sent={("job", "2026-W50")},
            succeeded={("job", "2026-W50")},
        )
        assert _still_unreported(manager, "job", "2026-W51") is True

    def test_sent_in_this_process_is_false(self) -> None:
        manager = _notice_manager(sent={("job", "2026-W51")})
        assert _still_unreported(manager, "job", "2026-W51") is False

    def test_success_is_false(self) -> None:
        manager = _notice_manager(succeeded={("job", "2026-W51")})
        assert _still_unreported(manager, "job", "2026-W51") is False

    def test_mark_in_state_file_is_false(self) -> None:
        manager = _notice_manager([_event("job", "2026-W51", CAP_NOTICE_STATUS)])
        assert _still_unreported(manager, "job", "2026-W51") is False


class TestPeriodEvents:
    def test_keeps_only_events_matching_all_three(self) -> None:
        first = {**_event("job", "2026-W51", "started"), "started_at": "first"}
        second = {**_event("job", "2026-W51", "started"), "started_at": "second"}
        manager = _notice_manager(
            [
                first,
                _event("other", "2026-W51", "started"),
                _event("job", "2026-W50", "started"),
                _event("job", "2026-W51", "error"),
                second,
            ]
        )
        assert _period_events(manager, "job", "2026-W51", "started") == [first, second]

    def test_state_without_events_is_empty(self) -> None:
        manager = _notice_manager()
        manager._state = {}
        assert _period_events(manager, "job", "2026-W51", "started") == []


class TestReachedCap:
    @pytest.mark.parametrize(
        ("config", "count", "expected"),
        [
            # 上限の設定が無ければ1回を上限に読む
            ({}, 0, False),
            ({}, 1, True),
            ({"max_executions_per_period": 3}, 2, False),
            ({"max_executions_per_period": 3}, 3, True),
        ],
    )
    def test_count_against_cap(self, config: dict[str, Any], count: int, expected: bool) -> None:
        manager = _notice_manager(config={"job": config}, counts={("job", "2026-W51"): count})
        assert _reached_cap(manager, "job", "2026-W51") is expected


class TestBuildMessage:
    def test_daily_job_says_recovery_finished(self) -> None:
        job_id, day = "daily_auto_order", "2026-12-16"
        manager = _notice_manager(
            [_event(job_id, day, "started"), _event(job_id, day, "started")]
            + [_event(job_id, day, "error"), _event(job_id, "2026-12-15", "started")]
        )
        lines = _build_message(manager, job_id, day).splitlines()
        assert lines[0] == "⚠️ 自動発注の回が成功しないまま補完を終えた（2026-12-16）"
        assert lines[1] == "開始 2 回・失敗 1 回で、成功の回が無い"
        assert lines[2].startswith("発注の回はやり直さない")

    def test_weekly_job_at_cap_says_stopped_by_cap(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            scheduler_cap_notice, "_load_backlog", lambda: (50, 100, date(2026, 12, 1))
        )
        job_id, week = "weekly_optimization", "2026-W51"
        manager = _notice_manager(
            [_event(job_id, week, "started")] * 3 + [_event(job_id, week, "error")],
            config={job_id: {"max_executions_per_period": 3}},
            counts={(job_id, week): 3},
        )
        lines = _build_message(manager, job_id, week).splitlines()
        assert lines[0] == "⚠️ 週の最適化の補完が回数の上限で止まった（2026-W51）"
        assert lines[1] == "開始 3 回・失敗 1 回で、成功の回が無い"
        # 全銘柄で29時間なので、半分の残りは切り上げて15時間
        assert lines[2] == (
            "残り 50 / 100 銘柄（あと約 15 時間の見込み）、いちばん古い最適化は 2026-12-01"
        )

    @pytest.mark.parametrize(
        ("statuses", "runs"),
        [
            ([], "動かなかった（開始 0 回・失敗 0 回）"),
            (["started"], "途中で消えた（開始 1 回・失敗 0 回）"),
            (["started", "error"], "失敗した（開始 1 回・失敗 1 回）"),
        ],
    )
    def test_weekly_job_below_cap_says_days_ran_out(self, statuses: list[str], runs: str) -> None:
        job_id, week = "weekly_walk_forward_report", "2026-W51"
        manager = _notice_manager(
            [_event(job_id, week, status) for status in statuses],
            config={job_id: {"max_executions_per_period": 2}},
            counts={(job_id, week): statuses.count("started")},
        )
        lines = _build_message(manager, job_id, week).splitlines()
        assert lines[0] == (
            "⚠️ 週の Walk-Forward レポートの回が成功しないまま補完の日が尽きた（2026-W51）"
        )
        assert lines[1] == f"{runs}で、成功の回が無い"
        assert lines[2].startswith("Walk-Forward の比べはこの週の分が無い")


class TestBuildPastDaysMessage:
    def test_counts_days_and_lists_outcome_of_each_day(self) -> None:
        job_id = "daily_rule_signals"
        manager = _notice_manager(
            [
                _event(job_id, "2026-12-15", "started"),
                _event(job_id, "2026-12-15", "error"),
                _event(job_id, "2026-12-16", "started"),
                _event("daily_auto_order", "2026-12-14", "started"),
            ]
        )
        days = ["2026-12-14", "2026-12-15", "2026-12-16"]
        lines = _build_past_days_message(manager, job_id, days).splitlines()
        assert lines[:4] == [
            "⚠️ ルールシグナルの発注の回の成功が無いまま過ぎた営業日がある（3 日）",
            "- 2026-12-14: 動かなかった（開始 0 回・失敗 0 回）",
            "- 2026-12-15: 失敗した（開始 1 回・失敗 1 回）",
            "- 2026-12-16: 途中で消えた（開始 1 回・失敗 0 回）",
        ]
        assert "16:30 の定時の回" in lines[4]
