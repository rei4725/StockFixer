"""損失上限を見ていない朝は NF-303-2 の連続回数を据え置くことのテスト（#2813）。"""

import unittest
from contextlib import ExitStack
from unittest.mock import patch

from src.orchestration.jobs import alert_streaks
from src.utils.alert_service import check_loss_limit_rule

_KEY_LOSS = "alert.loss_limit_streak"

_HIT = {"reason_code": "daily_loss_limit", "consecutive_losses": 0}
_TOKEN_ERROR = {"reason_code": None, "consecutive_losses": None}
_SOURCE_UNAVAILABLE = {"reason_code": "daily_loss_source_unavailable", "consecutive_losses": 0}


class TestLossLimitStreakHold(unittest.TestCase):
    def setUp(self):
        self.store: dict[str, str] = {}
        self.day_no = 0
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(
            patch.object(
                alert_streaks, "today_jst_key", side_effect=lambda: f"202612{self.day_no:02d}"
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

    def _morning(self, stats: dict) -> None:
        self.day_no += 1
        alert_streaks.record_loss_limit_streak(stats)

    def test_token_error_morning_holds_and_third_hit_triggers(self):
        self._morning(_HIT)
        self._morning(_HIT)
        with patch.object(alert_streaks.logger, "info") as mock_info:
            self._morning(_TOKEN_ERROR)
        self.assertEqual(self.store[_KEY_LOSS], "2")
        mock_info.assert_called_once()
        self._morning(_HIT)
        self.assertEqual(self.store[_KEY_LOSS], "3")
        self.assertTrue(check_loss_limit_rule().triggered)

    def test_source_unavailable_morning_holds(self):
        self._morning(_HIT)
        self._morning(_HIT)
        with patch.object(alert_streaks.logger, "info") as mock_info:
            self._morning(_SOURCE_UNAVAILABLE)
        self.assertEqual(self.store[_KEY_LOSS], "2")
        mock_info.assert_called_once()
        self._morning(_HIT)
        self.assertEqual(self.store[_KEY_LOSS], "3")

    def test_gate_error_morning_with_daily_loss_key_holds(self):
        # 評価が落ちた朝（#2825 の後の stats の初期値）: 日次損失も連続損失も数えていない
        self._morning(_HIT)
        self._morning(_HIT)
        self._morning({"reason_code": None, "daily_loss": None, "consecutive_losses": None})
        self.assertEqual(self.store[_KEY_LOSS], "2")

    def test_daily_loss_unreadable_morning_with_daily_loss_key_holds(self):
        self._morning(_HIT)
        self._morning(_HIT)
        self._morning(
            {
                "reason_code": "daily_loss_source_unavailable",
                "daily_loss": None,
                "consecutive_losses": None,
            }
        )
        self.assertEqual(self.store[_KEY_LOSS], "2")

    def test_consecutive_loss_unreadable_morning_resets(self):
        # 日次損失は数えて上限未満、連続損失だけを読めない朝（#2833）
        for daily_loss in (1_000.0, None):
            with self.subTest(daily_loss=daily_loss):
                self._morning(_HIT)
                self._morning(_HIT)
                self._morning(
                    {
                        "reason_code": "consecutive_loss_source_unavailable",
                        "daily_loss": daily_loss,
                        "consecutive_losses": None,
                    }
                )
                self.assertEqual(self.store[_KEY_LOSS], "0")

    def test_hit_morning_without_consecutive_count_counts(self):
        # 損失上限で止めた朝は連続損失を数えない（#2825）が、上限に届いた朝として数える
        self._morning(
            {"reason_code": "daily_loss_limit", "daily_loss": None, "consecutive_losses": None}
        )
        self.assertEqual(self.store[_KEY_LOSS], "1")

    def test_evaluated_mornings_below_limit_reset(self):
        for stats in (
            {"reason_code": None, "consecutive_losses": 0},
            {"reason_code": "consecutive_losses", "consecutive_losses": 5},
            {"reason_code": "max_positions", "consecutive_losses": 1},
        ):
            with self.subTest(stats=stats):
                self._morning(_HIT)
                self._morning(_HIT)
                self._morning(stats)
                self.assertEqual(self.store[_KEY_LOSS], "0")


if __name__ == "__main__":
    unittest.main()
