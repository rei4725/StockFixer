"""
ユニットテスト: 8:50 の自動発注の手順が例外で落ちた朝も、出した売りを知らせてから投げる（#3121）

リスクのゲート・予想の読み出し・SL/TP の手順のどれかが落ちた朝も、その朝に出した SL/TP と
予想の売りの件数を完了の知らせに載せ、損失の止めの連続回数を数えてから、同じ例外でジョブを
失敗にする。ホライズン決済も落ちた朝は、どちらの失敗もログか例外の文に残す。
"""

import unittest
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import pandas as pd

from src.trading.brokers.base import BrokerBase, OrderSide
from src.trading.types import CorrelationGateResult, TradingGateStatus

_CORR = CorrelationGateResult(
    is_allowed=True, enc=5.0, enc_threshold=2.0, avg_correlation=0.1, n_symbols=2
)

_ALLOWED_GATE = TradingGateStatus(
    is_allowed=True,
    stop_active=False,
    reason_code=None,
    reason=None,
    daily_loss=0.0,
    daily_loss_limit=20_000.0,
)

_SL_PCT = 0.05


def _predictions(diff_9001: float) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "market": "jp",
                "symbol": "7000",
                "diff_ratio": 0.05,
                "current_price": 1000.0,
                "predicted_at": "2026-12-11",
            },
            {
                "market": "jp",
                "symbol": "9001",
                "diff_ratio": diff_9001,
                "current_price": 1000.0,
                "predicted_at": "2026-12-11",
            },
        ]
    )


def _sl_check(avg_price, current_price):
    pnl = (current_price - avg_price) / avg_price
    triggered = pnl <= -_SL_PCT
    return triggered, False, "SL発動" if triggered else ""


def _make_broker():
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "paper"
    broker.get_balance.return_value = 1_000_000.0
    broker.get_positions.return_value = [
        {"symbol": "9000", "qty": 100, "avg_price": 1000.0, "current_price": 900.0},
        {"symbol": "9001", "qty": 100, "avg_price": 1000.0, "current_price": 1000.0},
    ]
    broker.get_short_positions = MagicMock(return_value=[])
    broker.send_order.return_value = {"order_id": "test-001", "status": "pending"}
    return broker


class TestOrderRunNotifyBeforeRaise(unittest.TestCase):
    def setUp(self):
        from src.orchestration.jobs import daily

        self.daily = daily
        self.broker = _make_broker()
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.stack = stack

        stack.enter_context(
            patch(
                "src.trading.brokers.account.factory.make_order_broker",
                return_value=self.broker,
            )
        )
        repo_cls = stack.enter_context(
            patch(
                "src.infrastructure.persistence.prediction_result_repository."
                "PostgresPredictionResultRepository"
            )
        )
        self.repo = repo_cls.return_value
        self.repo.get_latest_by_market.return_value = _predictions(0.05)
        for target in (
            "src.infrastructure.yfinance_market_data_adapter.YFinanceMarketDataAdapter",
            "src.infrastructure.discord_notification_adapter.DiscordNotificationAdapter",
            "src.infrastructure.persistence.order_run_repository.PostgresOrderRunSink",
            "src.infrastructure.persistence.trade_diff_repository.PostgresTradeDiffSink",
            "src.trading.execution.runner._record_order",
            "src.trading.execution.sl_tp._record_order",
            "src.reporting.discord.discord_utils.send_correlation_alert",
        ):
            stack.enter_context(patch(target))
        self.completion = stack.enter_context(
            patch("src.reporting.discord.discord_utils.send_daily_order_completion")
        )
        stack.enter_context(patch("src.trading.execution.RiskManager.update_peak_balance"))
        sl_risk = stack.enter_context(patch("src.trading.execution.sl_tp.RiskManager"))
        sl_risk.return_value.check_sl_tp.side_effect = _sl_check
        self.gate = stack.enter_context(
            patch(
                "src.trading.execution.RiskManager.evaluate_trading_gate",
                return_value=_ALLOWED_GATE,
            )
        )
        stack.enter_context(
            patch("src.trading.execution.RiskManager.calc_position_size", return_value=100)
        )
        stack.enter_context(patch("src.trading.execution.runner.ENABLE_SHORT_SIDE", False))
        stack.enter_context(
            patch("src.trading.execution.runner._load_exit_model", return_value=None)
        )
        stack.enter_context(
            patch("src.trading.execution.runner.evaluate_correlation_gate", return_value=_CORR)
        )
        self.streak = stack.enter_context(patch.object(daily, "record_loss_limit_streak"))
        self.horizon_exit = stack.enter_context(patch.object(daily, "run_horizon_exit_check"))

    def _run_and_check(self, error: Exception, expected_sell: str) -> None:
        with self.assertLogs("src.orchestration.jobs.daily", level="ERROR"):
            with self.assertRaises(type(error)) as cm:
                self.daily.run_daily_auto_order()

        self.assertIs(cm.exception, error)
        sent = [(c.args[0], c.args[1]) for c in self.broker.send_order.call_args_list]
        self.assertEqual(sent, [(expected_sell, OrderSide.SELL)])
        # 出した売りの件数で、完了の知らせが1回だけ送られる
        self.completion.assert_called_once()
        self.assertEqual(self.completion.call_args.kwargs["sell_orders"], 1)
        self.assertEqual(self.completion.call_args.kwargs["buy_orders"], 0)
        self.streak.assert_called_once()

    def test_risk_gate_error_notifies_sl_exit_then_raises(self):
        error = RuntimeError("日次損失の SQL が落ちた")
        self.gate.side_effect = error
        self._run_and_check(error, "9000")

    def test_predictions_unreadable_notifies_sl_exit_then_raises(self):
        error = RuntimeError("予測が読めない")
        self.repo.get_latest_by_market.side_effect = error
        self._run_and_check(error, "9000")

    def test_sl_tp_step_error_notifies_predicted_sell_then_raises(self):
        error = RuntimeError("SL/TP の手順が落ちた")
        self.repo.get_latest_by_market.return_value = _predictions(-0.05)
        self.stack.enter_context(
            patch("src.trading.execution.runner._check_sl_tp_exits", side_effect=error)
        )
        self._run_and_check(error, "9001")

    def test_horizon_exit_and_order_run_both_fail(self):
        error = RuntimeError("日次損失の SQL が落ちた")
        self.gate.side_effect = error
        self.horizon_exit.side_effect = RuntimeError("ホライズンの DB が落ちた")

        with self.assertLogs("src.orchestration.jobs.daily", level="ERROR") as logs:
            with self.assertRaises(RuntimeError) as cm:
                self.daily.run_daily_auto_order()

        self.assertIs(cm.exception, error)
        text = "\n".join(logs.output)
        self.assertIn("ホライズンの DB が落ちた", text)
        self.assertIn("日次損失の SQL が落ちた", text)
        # 投げる例外の文にも、ホライズン決済の失敗を書き添える
        notes = "\n".join(getattr(cm.exception, "__notes__", []))
        self.assertIn("ホライズンの DB が落ちた", notes)
        self.completion.assert_called_once()


if __name__ == "__main__":
    unittest.main()
