"""週の学習を火曜の日次の道の採点の後・予想の前に回す段2のテスト（#2845）。

影の比べの窓が5営業日（火〜月の 07:30 の予想）になること、日次の道で学習を飛ばした週も
cron の回が学ぶこと、cron の回が日次の道と重ならないことを示す。
"""

import inspect
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd
import run_scheduler

from src.orchestration.jobs import daily
from src.orchestration.jobs import weekly_training_guarded as guarded
from src.orchestration.types import GuardedWeeklyTrainingOutcome, GuardedWeeklyTrainingResult
from src.prediction.challenger_window import filter_comparable_challenger

_JST = timezone(timedelta(hours=9))
# 日次の道の時刻（JST）。[2/6] の採点は 07:30 の道の中で、[3/6] の予想の前に済む
_DAILY_START = (7, 30)
_SCORED_OFFSET = timedelta(minutes=5)
_PREDICTED_OFFSET = timedelta(minutes=20)
# 火曜 2026-12-08 から次の火曜 12-15 まで
_TUESDAY = datetime(2026, 12, 8, tzinfo=_JST)
_BUSINESS_DAYS = [_TUESDAY + timedelta(days=d) for d in (0, 1, 2, 3, 6, 7)]


def _at(day: datetime, hm: tuple[int, int]) -> datetime:
    return day.replace(hour=hm[0], minute=hm[1])


def _first_training_time(week_tuesday: datetime) -> datetime:
    """その週の学習が最初に走る時刻（JST）。日次の道の呼び口と cron の早い方。"""
    cfg = run_scheduler.SCHEDULE_CONFIG["weekly_model_training"]
    times = [_at(week_tuesday, (int(cfg["hour"]), int(cfg["minute"])))]
    stage = getattr(guarded, "weekly_training_stage_in_daily_run", None)
    if stage is not None:
        daily_scored = _at(week_tuesday, _DAILY_START) + _SCORED_OFFSET
        with patch.object(
            guarded,
            "try_weekly_training_in_daily_run",
            return_value=GuardedWeeklyTrainingResult(GuardedWeeklyTrainingOutcome.TRAINED),
        ) as tried:
            stage(now=daily_scored)
        if tried.called:
            times.append(daily_scored)
    return min(times)


def _window_days_at_next_comparison() -> int:
    """challenger を学んだ後の予想を次の営業日に採点し、次の週の比べの窓の日数を返す。"""
    trained_at = _first_training_time(_BUSINESS_DAYS[0])
    compare_at = _first_training_time(_BUSINESS_DAYS[-1])
    rows = []
    for i, day in enumerate(_BUSINESS_DAYS[:-1]):
        predicted = _at(day, _DAILY_START) + _PREDICTED_OFFSET
        scored = _at(_BUSINESS_DAYS[i + 1], _DAILY_START) + _SCORED_OFFSET
        if predicted <= trained_at or scored > compare_at:
            continue
        rows.append(
            {
                "predicted_at": predicted.astimezone(timezone.utc).strftime("%Y%m%d_%H%M%S"),
                "market": "jp",
                "symbol": "7203",
            }
        )
    with (
        patch(
            "src.prediction.challenger_window.current_challenger_trained_at",
            return_value=trained_at.astimezone(timezone.utc),
        ),
        patch(
            "src.prediction.challenger_window.current_production_changed_at",
            return_value=None,
        ),
    ):
        _, window = filter_comparable_challenger(pd.DataFrame(rows))
    return len(window.days)


def test_shadow_window_sees_five_business_days():
    """火曜の日次の道で学ぶと、次の火曜の比べは火〜月の5回の予想を見る。"""
    assert _window_days_at_next_comparison() == 5


def test_daily_stage_runs_only_on_tuesday_jst():
    """呼び口は JST の火曜だけ呼ぶ。月曜 07:30 JST は UTC の日曜なので呼ばない。"""
    for day, expected in ((datetime(2026, 12, 7, 7, 35, tzinfo=_JST), False), (_TUESDAY, True)):
        now = day.replace(hour=7, minute=35)
        with patch.object(guarded, "try_weekly_training_in_daily_run") as tried:
            guarded.weekly_training_stage_in_daily_run(now=now)
        assert tried.called is expected


def test_daily_stage_does_not_raise():
    """呼び口が落ちても日次の予想へ進めるよう、例外を外に投げない。"""
    with patch.object(guarded, "try_weekly_training_in_daily_run", side_effect=RuntimeError("x")):
        assert guarded.weekly_training_stage_in_daily_run(now=_TUESDAY.replace(hour=7)) is None


def test_daily_pipeline_calls_stage_between_scoring_and_prediction():
    """日次の道は [2/6] の採点の後・[3/6] の予想の前で呼び口を呼ぶ。"""
    src = inspect.getsource(daily.run_daily_pipeline)
    scoring = src.index("write_accuracy_json_without_sectors()")
    stage = src.index("weekly_training_stage_in_daily_run(")
    prediction = src.index("[3/6] 予測開始")
    assert scoring < stage < prediction


def test_cron_trains_when_daily_run_skipped():
    """日次の道で学習を飛ばした週は、cron の回が今までどおり学ぶ。"""
    with (
        patch.object(guarded, "_weekly_training_done_this_week", return_value=False),
        patch("src.orchestration.jobs.weekly_training.run_weekly_training") as train,
    ):
        assert guarded.run_weekly_training_unless_done() is True
    train.assert_called_once()


def test_cron_does_nothing_when_done_this_week():
    """その週の学習が日次の道で済んでいれば、cron の回は何もしない。"""
    with (
        patch.object(guarded, "_weekly_training_done_this_week", return_value=True),
        patch("src.orchestration.jobs.weekly_training.run_weekly_training") as train,
    ):
        assert guarded.run_weekly_training_unless_done() is False
    train.assert_not_called()


def test_cron_job_uses_unless_done_entry():
    """スケジューラの weekly_model_training は済んだかを見る入口を呼ぶ。"""
    with patch.object(guarded, "run_weekly_training_unless_done") as entry:
        run_scheduler.SCHEDULE_CONFIG["weekly_model_training"]["func"]()
    entry.assert_called_once()


def test_cron_registered_after_daily_run_and_orders():
    """cron の回は火曜の日次の道と 8:50 の発注・9:55 までのやり直しより後に置く。"""
    cfg = run_scheduler.SCHEDULE_CONFIG["weekly_model_training"]
    assert cfg["trigger"] == "cron"
    assert cfg["day_of_week"] == "tue"
    start = int(cfg["hour"]) * 60 + int(cfg["minute"])
    daily_cfg = run_scheduler.SCHEDULE_CONFIG["daily_pipeline"]
    daily_start = int(daily_cfg["hour"]) * 60 + int(daily_cfg["minute"])
    assert start > daily_start
    assert start >= 10 * 60
    # 学習の約20.5分と補完の間を足しても、同じ火曜のうちに終わり翌朝の日次の道に届かない
    assert start + int(cfg["recovery_min_gap_minutes"]) + 30 < 24 * 60
