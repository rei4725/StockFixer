"""数えなかった日次損失・連続損失を 0 で補わず None にするテスト（#2825）

日次損失の数える元が無い・読めない朝、日次損失の上限で止めた朝、連続損失を読めなかった朝、
上限が無く日次損失を数えなかった朝のゲートの値と、止めた日の完了の知らせを確かめる。
ゲートの判定（通す・止める・reason_code）は変えない。
"""

import unittest
from unittest.mock import MagicMock, patch

from tests.unit.test_nonpaper_loss_gate import _FakeTradePnlCon, _gate

from src.reporting.discord.discord_utils import send_daily_order_completion
from src.trading.risk_manager import MAX_DAILY_LOSS_RATE
from src.trading.types import TradingGateStatus


class TestRiskGateUnmeasuredNone(unittest.TestCase):
    def test_daily_loss_source_unavailable_gives_none(self):
        status = _gate(_FakeTradePnlCon(broken=True))
        self.assertEqual(status.reason_code, "daily_loss_source_unavailable")
        self.assertFalse(status.is_allowed)
        self.assertIsNone(status.daily_loss)
        self.assertIsNone(status.consecutive_losses)

    def test_daily_loss_limit_stop_keeps_loss_and_none_consecutive(self):
        balance = 1_000_000.0
        loss = balance * MAX_DAILY_LOSS_RATE + 1.0
        status = _gate(_FakeTradePnlCon(daily_loss_sum=loss), balance=balance)
        self.assertEqual(status.reason_code, "daily_loss_limit")
        self.assertFalse(status.is_allowed)
        self.assertAlmostEqual(status.daily_loss or 0.0, loss)
        self.assertIsInstance(status.daily_loss, float)
        self.assertIsNone(status.consecutive_losses)

    def test_consecutive_source_unavailable_gives_none_consecutive(self):
        status = _gate(_FakeTradePnlCon(exists=False), env={"DISABLE_DAILY_LOSS_GUARD": "1"})
        self.assertEqual(status.reason_code, "consecutive_loss_source_unavailable")
        self.assertIsNone(status.consecutive_losses)
        # 上限が無い朝は日次損失を数えないので None
        self.assertIsNone(status.daily_loss)

    def test_measured_morning_keeps_numbers(self):
        status = _gate(_FakeTradePnlCon(daily_loss_sum=100.0, recent_pnls=[-1.0, 2.0]))
        self.assertTrue(status.is_allowed)
        self.assertEqual(status.daily_loss, 100.0)
        self.assertIsInstance(status.consecutive_losses, int)

    def test_default_gate_has_none(self):
        gate = TradingGateStatus(is_allowed=False, stop_active=False)
        self.assertIsNone(gate.daily_loss)
        self.assertIsNone(gate.consecutive_losses)


class TestStoppedNotificationWithoutDailyLoss(unittest.TestCase):
    @patch(
        "src.reporting.discord.webhook_sender._rate_limiter.check_and_record",
        return_value=(True, None),
    )
    @patch("src.reporting.discord.webhook_sender._post_webhook")
    def test_unreadable_daily_loss_stop_has_no_daily_loss_line(self, mock_post, _mock_rl):
        mock_post.return_value = MagicMock(raise_for_status=MagicMock(return_value=None))
        status = _gate(_FakeTradePnlCon(broken=True))

        result = send_daily_order_completion(
            buy_orders=0,
            sell_orders=0,
            mode="paper",
            trading_stopped=status.stop_active,
            stop_reason=status.reason,
            daily_loss=status.daily_loss,
            daily_loss_limit=status.daily_loss_limit,
        )

        self.assertTrue(result)
        embed = mock_post.call_args.kwargs["json_payload"]["embeds"][0]
        names = [f["name"] for f in embed["fields"]]
        self.assertIn("⛔ 停止理由", names)
        self.assertNotIn("💰 当日損失", names)


if __name__ == "__main__":
    unittest.main()
