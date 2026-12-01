"""運用アラートの連続回数を DB から読めない日の扱い（#2413）。

読めない日を「連続 0 回」と数えず、NF-303-2〜4 は triggered=True の「連続回数を読めない」
結果にし、_update_daily_streak は連続回数を書き直さず例外を呼び手に渡す。
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

_GET = "src.utils.db.system_config.get_config_value"
_SET = "src.utils.db.system_config.set_config_value"


class TestRulesWhenStreakUnreadable(unittest.TestCase):
    def _assert_unreadable(self, result, rule_id: str) -> None:
        self.assertEqual(result.rule_id, rule_id)
        self.assertTrue(result.triggered)
        self.assertIn("連続回数を読めない", result.name)
        self.assertIn("streak_error", result.details)

    def test_loss_limit_rule_triggers_when_unreadable(self):
        from src.utils.alert_service import check_loss_limit_rule

        with patch(_GET, side_effect=RuntimeError("db down")):
            result = check_loss_limit_rule()
        self._assert_unreadable(result, "NF-303-2")

    def test_drift_warn_rule_triggers_when_unreadable(self):
        from src.utils.alert_service import check_drift_warn_rule

        with patch(_GET, side_effect=RuntimeError("db down")):
            result = check_drift_warn_rule()
        self._assert_unreadable(result, "NF-303-3")
        # 読めない日の知らせで「前の知らせ」の印を書き換えない
        self.assertNotIn("notified_mark", result.details)

    def test_health_degraded_rule_triggers_when_unreadable(self):
        from src.utils.alert_service import check_health_degraded_rule

        with patch(_GET, side_effect=RuntimeError("db down")):
            result = check_health_degraded_rule()
        self._assert_unreadable(result, "NF-303-4")

    def test_unreadable_result_lines_say_why(self):
        from src.utils.alert_service import check_loss_limit_rule

        with patch(_GET, side_effect=RuntimeError("db down")):
            lines = check_loss_limit_rule().as_discord_lines()
        self.assertTrue(any("連続回数を読めない" in line for line in lines))


class TestRulesWhenStreakMissing(unittest.TestCase):
    """行が無い（None）ときは今までどおり 0 で triggered=False。"""

    def test_loss_limit_rule_zero_when_missing(self):
        from src.utils.alert_service import check_loss_limit_rule

        with patch(_GET, return_value=None):
            result = check_loss_limit_rule()
        self.assertFalse(result.triggered)
        self.assertEqual(result.consecutive_count, 0)

    def test_drift_warn_rule_zero_when_missing(self):
        from src.utils.alert_service import check_drift_warn_rule

        with patch(_GET, return_value=None):
            result = check_drift_warn_rule()
        self.assertFalse(result.triggered)
        self.assertEqual(result.consecutive_count, 0)

    def test_health_degraded_rule_zero_when_missing(self):
        from src.utils.alert_service import check_health_degraded_rule

        with patch(_GET, return_value=None):
            result = check_health_degraded_rule()
        self.assertFalse(result.triggered)
        self.assertEqual(result.consecutive_count, 0)


class TestUpdateDailyStreakWhenUnreadable(unittest.TestCase):
    def test_day_read_failure_does_not_write_and_raises(self):
        from src.utils.alert_service import _update_daily_streak

        with (
            patch(_GET, side_effect=RuntimeError("db down")),
            patch(_SET) as mock_set,
        ):
            with self.assertRaises(Exception):
                _update_daily_streak("alert.loss_limit_streak", True, "20261201")
        mock_set.assert_not_called()

    def test_value_read_failure_on_new_day_does_not_write_and_raises(self):
        from src.utils.alert_service import _update_daily_streak

        def fake_get(key, default=None):
            if key.endswith(".day"):
                return "20261130"
            raise RuntimeError("db down")

        with patch(_GET, side_effect=fake_get), patch(_SET) as mock_set:
            with self.assertRaises(Exception):
                _update_daily_streak("alert.loss_limit_streak", True, "20261201")
        mock_set.assert_not_called()

    def test_prev_read_failure_on_same_day_does_not_write_and_raises(self):
        from src.utils.alert_service import _update_daily_streak

        def fake_get(key, default=None):
            if key.endswith(".day"):
                return "20261201"
            raise RuntimeError("db down")

        with patch(_GET, side_effect=fake_get), patch(_SET) as mock_set:
            with self.assertRaises(Exception):
                _update_daily_streak("alert.loss_limit_streak", True, "20261201")
        mock_set.assert_not_called()

    def test_update_loss_limit_streak_propagates(self):
        from src.utils.alert_service import update_loss_limit_streak

        with (
            patch(_GET, side_effect=RuntimeError("db down")),
            patch(_SET) as mock_set,
        ):
            with self.assertRaises(Exception):
                update_loss_limit_streak(True, "20261201")
        mock_set.assert_not_called()

    def test_record_functions_log_and_do_not_raise(self):
        from src.orchestration.jobs import alert_streaks

        with (
            patch(_GET, side_effect=RuntimeError("db down")),
            patch(_SET) as mock_set,
            patch("src.orchestration.jobs.alert_streaks.is_degraded_for_daily", return_value=True),
            patch.object(alert_streaks.logger, "error") as mock_error,
        ):
            alert_streaks.record_loss_limit_streak({"reason_code": "daily_loss_limit"})
            alert_streaks.record_health_degraded_streak()
        self.assertEqual(mock_error.call_count, 2)
        mock_set.assert_not_called()

    def test_missing_rows_still_count_from_zero(self):
        from src.utils.alert_service import _update_daily_streak

        with patch(_GET, return_value=None), patch(_SET) as mock_set:
            base, new_value = _update_daily_streak("alert.loss_limit_streak", True, "20261201")
        self.assertEqual((base, new_value), (0, 1))
        mock_set.assert_any_call("alert.loss_limit_streak", "1")


if __name__ == "__main__":
    unittest.main()
