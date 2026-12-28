"""日次の道から週の学習を試みる関数のテスト（#2844）。

済んでいる・時刻を過ぎた・ロックが取れない・学習が落ちるの4つで学習せずに戻り、
どの場合も日次の予想を続けられることを返り値で示す。
"""

import logging
import os
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest
from filelock import Timeout

from src.orchestration.jobs import weekly_training_guarded as guarded
from src.orchestration.types import GuardedWeeklyTrainingOutcome
from src.prediction.shadow_record import (
    ShadowRecordUnreadableError,
    save_weekly_shadow_record,
    weekly_shadow_record_path,
)

_CHALLENGERS = ["UnifiedStockXGBoost_challenger", "UnifiedStockLightGBM_challenger"]
_JST = timezone(timedelta(hours=9))
# 火曜 07:55 JST（月曜 22:55 UTC）。08:10 の線より前
_BEFORE_DEADLINE = datetime(2026, 12, 8, 7, 55, tzinfo=_JST)


def _write_challenger(unified_dir, name: str, when: datetime) -> None:
    path = os.path.join(str(unified_dir), f"{name}.joblib")
    with open(path, "wb") as f:
        f.write(b"model")
    ts = when.timestamp()
    os.utime(path, (ts, ts))


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    (tmp_path / "models" / "unified").mkdir(parents=True)
    (tmp_path / "results").mkdir()
    # 試みた印（#3915）も本物の results/ に書かない
    monkeypatch.setenv("STOCKFIXER_RESULTS_DIR", str(tmp_path / "results"))
    with (
        patch("src.utils.data_path_utils.get_models_dir", return_value=str(tmp_path / "models")),
        patch(
            "src.prediction.shadow_record.get_results_dir", return_value=str(tmp_path / "results")
        ),
    ):
        yield tmp_path


def _lock_mock(acquire_side_effect=None) -> MagicMock:
    lock = MagicMock()
    lock.acquire.side_effect = acquire_side_effect
    return lock


def test_already_done_this_week_skips_training(models_dir):
    """今週の学び直しが済んでいれば、ロックも学習も触らずに戻る。"""
    now = datetime.now(timezone.utc)
    for name in _CHALLENGERS:
        _write_challenger(models_dir / "models" / "unified", name, now)
    lock = _lock_mock()
    with (
        patch("src.prediction.backtest_promotion.state.unified_model_lock", return_value=lock),
        patch("src.orchestration.jobs.weekly_training._run_weekly_training_locked") as train,
    ):
        result = guarded.try_weekly_training_in_daily_run(now=_BEFORE_DEADLINE)
    assert result.outcome is GuardedWeeklyTrainingOutcome.ALREADY_DONE
    assert result.continue_daily_prediction is True
    train.assert_not_called()
    lock.acquire.assert_not_called()


def test_retrain_skipped_week_counts_as_done(models_dir):
    """入れ替えで学び直しを飛ばすと決めた週（retrain_skipped）も済んだと数える。"""
    old = datetime.now(timezone.utc) - timedelta(days=10)
    for name in _CHALLENGERS:
        _write_challenger(models_dir / "models" / "unified", name, old)
    save_weekly_shadow_record({"retrain_skipped": True})
    with patch("src.orchestration.jobs.weekly_training._run_weekly_training_locked") as train:
        result = guarded.try_weekly_training_in_daily_run(now=_BEFORE_DEADLINE)
    assert result.outcome is GuardedWeeklyTrainingOutcome.ALREADY_DONE
    assert result.continue_daily_prediction is True
    train.assert_not_called()


def test_only_one_challenger_trained_this_week_is_not_done(models_dir):
    """片方の challenger だけが今週学び直され、記録が無い週は済んでいないと数える（#3132）。"""
    now = datetime.now(timezone.utc)
    unified = models_dir / "models" / "unified"
    _write_challenger(unified, _CHALLENGERS[0], now)
    _write_challenger(unified, _CHALLENGERS[1], now - timedelta(days=10))
    assert guarded._weekly_training_done_this_week() is False


def test_only_one_challenger_trained_proceeds_to_training(models_dir):
    """片方だけ学んだ週は、日次の道の入口が学習へ進む（#3132）。"""
    now = datetime.now(timezone.utc)
    unified = models_dir / "models" / "unified"
    _write_challenger(unified, _CHALLENGERS[0], now)
    _write_challenger(unified, _CHALLENGERS[1], now - timedelta(days=10))
    lock = _lock_mock()
    with (
        patch("src.prediction.backtest_promotion.state.unified_model_lock", return_value=lock),
        patch("src.orchestration.jobs.weekly_training._run_weekly_training_locked") as train,
    ):
        result = guarded.try_weekly_training_in_daily_run(now=_BEFORE_DEADLINE)
    assert result.outcome is GuardedWeeklyTrainingOutcome.TRAINED
    train.assert_called_once_with()


def test_unreadable_shadow_record_is_not_done_and_warns(models_dir, caplog):
    """記録のファイルが在るのに壊れていれば、WARNING を出して済んでいないと数える（#3132）。"""
    old = datetime.now(timezone.utc) - timedelta(days=10)
    for name in _CHALLENGERS:
        _write_challenger(models_dir / "models" / "unified", name, old)
    path = weekly_shadow_record_path(datetime.now(timezone.utc))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert guarded._weekly_training_done_this_week() is False
    warnings = [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING and "影の比べの記録で確かめられず" in r.getMessage()
    ]
    assert warnings
    assert warnings[-1].exc_info is not None
    assert isinstance(warnings[-1].exc_info[1], ShadowRecordUnreadableError)


@pytest.mark.parametrize(
    "record",
    [{"retrain_skipped": False}, {"shadow_evaluated": True}],
    ids=["retrain_skipped_false", "retrain_skipped_missing"],
)
def test_record_without_retrain_skipped_is_not_done(models_dir, record):
    """記録があっても retrain_skipped が真でなければ済んでいないと数える（#3132）。"""
    old = datetime.now(timezone.utc) - timedelta(days=10)
    for name in _CHALLENGERS:
        _write_challenger(models_dir / "models" / "unified", name, old)
    save_weekly_shadow_record(record)
    assert guarded._weekly_training_done_this_week() is False


def test_past_deadline_skips_training(models_dir):
    """08:10 JST を過ぎていれば、ロックも学習も触らずに戻る。"""
    lock = _lock_mock()
    past = datetime(2026, 12, 8, 8, 10, tzinfo=_JST)
    with (
        patch("src.prediction.backtest_promotion.state.unified_model_lock", return_value=lock),
        patch("src.orchestration.jobs.weekly_training._run_weekly_training_locked") as train,
    ):
        result = guarded.try_weekly_training_in_daily_run(now=past)
    assert result.outcome is GuardedWeeklyTrainingOutcome.PAST_DEADLINE
    assert result.continue_daily_prediction is True
    train.assert_not_called()
    lock.acquire.assert_not_called()


def test_deadline_is_compared_in_jst_not_utc(models_dir):
    """UTC の 23:15 は JST の 08:15 なので、時刻を過ぎたと見る（コンテナの時刻は UTC）。"""
    utc_now = datetime(2026, 12, 7, 23, 15, tzinfo=timezone.utc)
    with patch("src.orchestration.jobs.weekly_training._run_weekly_training_locked") as train:
        result = guarded.try_weekly_training_in_daily_run(now=utc_now)
    assert result.outcome is GuardedWeeklyTrainingOutcome.PAST_DEADLINE
    train.assert_not_called()


def test_lock_busy_skips_training_without_waiting(models_dir):
    """ロックが取れなければ待たずに学習せず戻る。取りにいくときの待ちは0秒。"""
    lock = _lock_mock(Timeout("busy"))
    with (
        patch("src.prediction.backtest_promotion.state.unified_model_lock", return_value=lock),
        patch("src.orchestration.jobs.weekly_training._run_weekly_training_locked") as train,
    ):
        result = guarded.try_weekly_training_in_daily_run(now=_BEFORE_DEADLINE)
    assert result.outcome is GuardedWeeklyTrainingOutcome.LOCK_BUSY
    assert result.continue_daily_prediction is True
    train.assert_not_called()
    lock.acquire.assert_called_once_with(timeout=0)
    lock.release.assert_not_called()


def test_training_failure_is_logged_and_not_raised(models_dir, caplog):
    """学習が落ちても外に投げず、error で記してロックを返して戻る。"""
    lock = _lock_mock()
    with (
        patch("src.prediction.backtest_promotion.state.unified_model_lock", return_value=lock),
        patch(
            "src.orchestration.jobs.weekly_training._run_weekly_training_locked",
            side_effect=RuntimeError("boom"),
        ),
        caplog.at_level(logging.ERROR),
    ):
        result = guarded.try_weekly_training_in_daily_run(now=_BEFORE_DEADLINE)
    assert result.outcome is GuardedWeeklyTrainingOutcome.FAILED
    assert result.continue_daily_prediction is True
    lock.release.assert_called_once()
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors and errors[-1].exc_info is not None


def _attempt_dir(models_dir):
    return models_dir / "results" / "weekly_training_attempt"


def _write_attempt(models_dir, date_key: str, text: str = "{}") -> None:
    """その日に学習を試みた印を置く。学習の途中でプロセスが消えた前の回の跡にあたる。"""
    _attempt_dir(models_dir).mkdir(parents=True, exist_ok=True)
    (_attempt_dir(models_dir) / f"{date_key}.json").write_text(text, encoding="utf-8")


def _try_training(now=_BEFORE_DEADLINE, train_error=None, lock=None):
    """ロックと学習を差し替えて入口を呼び、（結果, 学習のモック）を返す。"""
    lock = lock if lock is not None else _lock_mock()
    with (
        patch("src.prediction.backtest_promotion.state.unified_model_lock", return_value=lock),
        patch(
            "src.orchestration.jobs.weekly_training._run_weekly_training_locked",
            side_effect=train_error,
        ) as train,
    ):
        return guarded.try_weekly_training_in_daily_run(now=now), train


@pytest.mark.parametrize("text", ["{}", '{"attempted', ""], ids=["ok", "half_written", "empty"])
def test_attempted_today_skips_training_and_warns(models_dir, caplog, text):
    """同じ日の印があり済んでいなければ、08:10 の前でも学び直さない。中身が壊れていても同じ（#3915）。"""
    _write_attempt(models_dir, "2026-12-08", text)
    with caplog.at_level(logging.WARNING):
        result, train = _try_training()
    train.assert_not_called()
    assert result.continue_daily_prediction is True
    assert result.outcome is GuardedWeeklyTrainingOutcome.ALREADY_ATTEMPTED
    assert any(
        r.levelno == logging.WARNING and "今日はもう試みた" in r.getMessage()
        for r in caplog.records
    )


def test_attempt_date_is_jst_not_utc(models_dir):
    """印の日付は JST で決める。火曜の朝の回は UTC では月曜である（#3915）。"""
    utc_now = datetime(2026, 12, 7, 22, 55, tzinfo=timezone.utc)
    result, train = _try_training(now=utc_now)
    train.assert_called_once_with()
    assert [p.name for p in _attempt_dir(models_dir).iterdir()] == ["2026-12-08.json"]


@pytest.mark.parametrize("date_key", ["2026-12-01", "2026-12-07", None])
def test_no_attempt_today_trains(models_dir, date_key):
    """印が前の週・前の日のもの、または無いときは今までどおり学習する（#3915）。"""
    if date_key is not None:
        _write_attempt(models_dir, date_key)
    result, train = _try_training()
    assert result.outcome is GuardedWeeklyTrainingOutcome.TRAINED
    train.assert_called_once_with()


def test_attempt_is_marked_before_training_starts(models_dir):
    """学習が始まった時点で印がもうある。途中でプロセスが消えても次の回に残る（#3915）。"""
    seen = []

    def _train():
        seen.append((_attempt_dir(models_dir) / "2026-12-08.json").exists())

    _try_training(train_error=_train)
    assert seen == [True]


def test_no_mark_when_training_is_not_entered(models_dir):
    """済んでいる・時刻を過ぎた・ロックが取れない回は学習に入らないので、印を書かない（#3915）。"""
    _try_training(now=datetime(2026, 12, 8, 8, 10, tzinfo=_JST))
    _try_training(lock=_lock_mock(Timeout("busy")))
    with patch.object(guarded, "_weekly_training_done_this_week", return_value=True):
        _try_training()
    assert not _attempt_dir(models_dir).exists()


def test_failed_training_is_not_retried_on_the_same_day(models_dir):
    """学習が例外で落ちた後も、同じ日の日次の道では学び直さない（#3915）。"""
    first, _ = _try_training(train_error=RuntimeError("boom"))
    second, train = _try_training(now=_BEFORE_DEADLINE + timedelta(minutes=10))
    assert first.outcome is GuardedWeeklyTrainingOutcome.FAILED
    train.assert_not_called()
    assert second.continue_daily_prediction is True


def test_unreadable_attempt_skips_training_and_continues(models_dir, caplog):
    """印が在るか確かめられなければ、予想を守る側に倒して学習せずに進む（#3915）。"""
    with (
        patch.object(guarded, "_attempt_path", side_effect=PermissionError("denied")),
        caplog.at_level(logging.WARNING),
    ):
        result, train = _try_training()
    train.assert_not_called()
    assert result.continue_daily_prediction is True
    assert any("印を読めず" in r.getMessage() and r.exc_info for r in caplog.records)


def test_unwritable_attempt_still_trains_and_continues(models_dir, caplog):
    """印が無いと分かっていて書けないだけなら、WARNING を出して今までどおり学習する（#3915）。"""
    lock = _lock_mock()
    with (
        patch.object(guarded, "write_json_atomic", side_effect=OSError("disk full")),
        caplog.at_level(logging.WARNING),
    ):
        result, train = _try_training(lock=lock)
    train.assert_called_once_with()
    assert result.outcome is GuardedWeeklyTrainingOutcome.TRAINED
    assert result.continue_daily_prediction is True
    lock.release.assert_called_once()
    assert any("印を書けず" in r.getMessage() and r.exc_info for r in caplog.records)


def test_cron_trains_even_if_attempted_today(models_dir):
    """cron の回は印を見ない。同じ日の印があっても、済んでいなければ学習する（#3915）。"""
    _write_attempt(models_dir, guarded.now_jst().strftime("%Y-%m-%d"))
    with patch("src.orchestration.jobs.weekly_training.run_weekly_training") as train:
        assert guarded.run_weekly_training_unless_done() is True
    train.assert_called_once_with()


def test_trains_when_not_done_before_deadline_and_lock_free(models_dir):
    """済んでおらず、時刻の前で、ロックが取れれば学習してロックを返す。"""
    lock = _lock_mock()
    with (
        patch("src.prediction.backtest_promotion.state.unified_model_lock", return_value=lock),
        patch("src.orchestration.jobs.weekly_training._run_weekly_training_locked") as train,
    ):
        result = guarded.try_weekly_training_in_daily_run(now=_BEFORE_DEADLINE)
    assert result.outcome is GuardedWeeklyTrainingOutcome.TRAINED
    assert result.continue_daily_prediction is True
    train.assert_called_once_with()
    lock.acquire.assert_called_once_with(timeout=0)
    lock.release.assert_called_once()
