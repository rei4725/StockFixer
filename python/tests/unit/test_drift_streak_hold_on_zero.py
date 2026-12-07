"""判定した銘柄が0の日は、ドリフト Warn の連続回数を据え置き、解けたと知らせないことのテスト（#2796）。"""

import unittest
from contextlib import ExitStack
from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd

from src.utils.alert_service import DRIFT_WARN_THRESHOLD, check_drift_warn_rule

_KEY_DRIFT = "alert.drift_warn_streak"
_KEY_STATS = "alert.drift_warn_streak.stats"
_KEY_NOTIFIED = "alert.drift_warn_streak.notified"
_BOUNDARY = datetime(2026, 11, 23, 13, 35, 13, tzinfo=timezone.utc)


def _summary(n_samples: int, mae_bad: float = 0.01, hit_bad: float = 0.55) -> pd.DataFrame:
    peers = [
        {
            "market": "jp",
            "symbol": f"P{i}",
            "mean_abs_error": 0.01,
            "direction_accuracy": 0.55,
            "n_samples": n_samples,
        }
        for i in range(4)
    ]
    bad = {
        "market": "jp",
        "symbol": "7203",
        "mean_abs_error": mae_bad,
        "direction_accuracy": hit_bad,
        "n_samples": n_samples,
    }
    return pd.DataFrame([bad] + peers)


class TestDriftStreakHoldOnZero(unittest.TestCase):
    def setUp(self):
        self.store: dict[str, str] = {}
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.days = iter(f"202612{d:02d}" for d in range(1, 32))
        self.day = "20261130"
        stack.enter_context(
            patch(
                "src.orchestration.jobs.alert_streaks.today_jst_key",
                side_effect=lambda: self.day,
            )
        )
        stack.enter_context(
            patch(
                "src.utils.db.system_config.get_config_value",
                side_effect=lambda key, default=None: self.store.get(key, default),
            )
        )
        stack.enter_context(
            patch(
                "src.utils.db.system_config.set_config_value",
                side_effect=lambda key, value: self.store.__setitem__(key, value),
            )
        )
        stack.enter_context(
            patch(
                "src.prediction.challenger_window.current_production_changed_at",
                return_value=_BOUNDARY,
            )
        )

    def _run(self, summary: pd.DataFrame, next_day: bool = True) -> None:
        from src.orchestration.jobs.drift_check import run_daily_drift_check

        if next_day:
            self.day = next(self.days)
        with patch("src.prediction.db.load_drift_summary", return_value=summary), patch(
            "src.reporting.discord.discord_utils.send_drift_retrain_notification"
        ), patch("src.watchlist.batch_runner.load_target_symbols", return_value=[]), patch(
            "src.prediction.training_pipeline.train_models_for_symbol_task"
        ), patch(
            "src.orchestration.jobs.drift_check._is_recently_retrained", return_value=False
        ):
            run_daily_drift_check()

    def test_zero_evaluated_day_holds_streak_and_does_not_resolve(self):
        """Warn が続いて知らせた後、判定0銘柄の日は連続回数を据え置き、解けたと知らせない。"""
        self.store[_KEY_DRIFT] = "3"
        self.store[_KEY_NOTIFIED] = "2|0.200000"
        self._run(_summary(n_samples=5))

        self.assertEqual(self.store[_KEY_DRIFT], "3")
        result = check_drift_warn_rule()
        self.assertEqual(result.details["notice"], "")
        self.assertFalse(result.triggered)
        self.assertEqual(result.consecutive_count, 3)
        self.assertIn("判定していない", result.details["notes"][0])

    def test_zero_evaluated_day_below_line_does_not_resolve(self):
        """線より下の回数で前の知らせが残っていても、判定0銘柄の日は解けたと知らせない。"""
        self.store[_KEY_DRIFT] = "1"
        self.store[_KEY_NOTIFIED] = "2|0.200000"
        self._run(_summary(n_samples=5))

        self.assertEqual(self.store[_KEY_DRIFT], "1")
        self.assertEqual(check_drift_warn_rule().details["notice"], "")

    def test_all_stale_day_holds_streak(self):
        """最後の予想が古い銘柄を外して何も残らない日も、判定0銘柄として据え置く。"""
        self.store[_KEY_DRIFT] = "3"
        self.store[_KEY_NOTIFIED] = "2|0.200000"
        stale = _summary(n_samples=20)
        stale["last_predicted_at"] = "20260101_000000"
        self._run(stale)

        self.assertEqual(self.store[_KEY_DRIFT], "3")
        self.assertEqual(check_drift_warn_rule().details["notice"], "")

    def test_evaluated_day_after_hold_continues_from_held_value(self):
        """据え置いた後に判定できた日は、据え置いた値から数え、解けた日は resolved を出す。"""
        self.store[_KEY_DRIFT] = "3"
        self.store[_KEY_NOTIFIED] = "3|0.200000"
        self._run(_summary(n_samples=5))
        self._run(_summary(n_samples=20, mae_bad=0.05, hit_bad=0.3))
        self.assertEqual(self.store[_KEY_DRIFT], "4")
        self.assertNotIn("判定していない", check_drift_warn_rule().details["notes"][0])

        self._run(_summary(n_samples=20))
        self.assertEqual(self.store[_KEY_DRIFT], "0")
        self.assertEqual(check_drift_warn_rule().details["notice"], "resolved")

    def test_zero_evaluated_rerun_keeps_same_day_value(self):
        """同じ日に判定できた回の後で判定0銘柄の回が走っても、その日の値を消さない。"""
        self.store[_KEY_DRIFT] = str(DRIFT_WARN_THRESHOLD - 1)
        self._run(_summary(n_samples=20, mae_bad=0.05, hit_bad=0.3))
        self.assertEqual(self.store[_KEY_DRIFT], str(DRIFT_WARN_THRESHOLD))
        self._run(_summary(n_samples=5), next_day=False)
        self.assertEqual(self.store[_KEY_DRIFT], str(DRIFT_WARN_THRESHOLD))

    def test_stats_marks_not_evaluated(self):
        """判定0銘柄の日は .stats の4つ目に印 1 を置き、判定した日は今の3つの形のまま。"""
        self._run(_summary(n_samples=5))
        self.assertEqual(self.store[_KEY_STATS].split("|")[3], "1")
        self._run(_summary(n_samples=20))
        self.assertEqual(len(self.store[_KEY_STATS].split("|")), 3)
