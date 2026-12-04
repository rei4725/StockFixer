"""ユニットテスト: optimal_params.json が読めない朝の SL/TP の既定の線を段つきで残す（#2548）

SL/TP の判定で params が読めず既定の損切りの線にした保有は、errors に数えるのは今までどおりで、
銘柄を order_exception_symbols に sl_tp_params_default の段で足し、8:50 の記録にも写す。
ジョブの失敗の文は、注文の失敗とその保有の数を分けて書く。
"""

import json
import tempfile
import unittest
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd
from tests.unit.test_params_unreadable import (
    _make_broker,
    _order_patches,
    _unreadable_everywhere,
)

from src.infrastructure.in_memory import (
    InMemoryOrderRunSink,
    InMemoryPredictionRepository,
    InMemoryTradeDiffSink,
)
from src.trading.execution import run_daily_orders

_STEP = "sl_tp_params_default"
_EXPECTED_ROWS = [{"symbol": "7203", "step": _STEP}, {"symbol": "9002", "step": _STEP}]


def _readable():
    return [
        patch("src.trading.risk_manager.get_optimal_params", return_value={}),
        patch(
            "src.trading.execution.params.get_optimal_params",
            return_value={"threshold": 0.012},
        ),
    ]


class _RecordCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "orders" / "2026-12-04.json"
        for target, value in (
            ("get_results_dir", tmp.name),
            ("now_jst", datetime(2026, 12, 4, 8, 50, tzinfo=ZoneInfo("Asia/Tokyo"))),
        ):
            started = patch(f"src.trading.execution.gate_record.{target}", return_value=value)
            started.start()
            self.addCleanup(started.stop)

    def _record(self):
        return json.loads(self.dest.read_text(encoding="utf-8"))

    def _run(self, params_patches, predictions=None):
        repo = InMemoryPredictionRepository()
        order_patches = _order_patches(repo)
        if predictions is not None:
            # 予想の差し替えだけを入れ替える（同じ属性を2度差し替えない）
            order_patches = [
                patch.object(repo, "get_latest_by_market", return_value=predictions)
            ] + order_patches[1:]
        with ExitStack() as stack:
            for p in params_patches + order_patches:
                stack.enter_context(p)
            return run_daily_orders(
                _make_broker(),
                order_run_sink=InMemoryOrderRunSink(),
                trade_diff_sink=InMemoryTradeDiffSink(),
                prediction_repo=repo,
                market="jp",
                mode="paper",
            )


class TestSlTpParamsDefaultIsRecorded(_RecordCase):
    def test_unreadable_morning_records_two_holdings_with_step(self):
        with self.assertLogs("src.trading.execution", level="ERROR"):
            stats = self._run(_unreadable_everywhere())

        rows = [r for r in stats["order_exception_symbols"] if r["step"] == _STEP]
        self.assertEqual(rows, _EXPECTED_ROWS)
        record_rows = [r for r in self._record()["order_exception_symbols"] if r["step"] == _STEP]
        self.assertEqual(record_rows, _EXPECTED_ROWS)

    def test_no_predictions_morning_records_two_holdings_with_step(self):
        """予想が0件の朝は _sl_tp_exits_only の道で、記録に2銘柄が出る"""
        with self.assertLogs("src.trading.execution", level="ERROR"):
            stats = self._run(_unreadable_everywhere(), predictions=pd.DataFrame())

        self.assertIsNone(stats["params_unreadable_reason"])
        self.assertEqual(stats["errors"], 2)
        record = self._record()
        self.assertEqual(record["order_exception_symbols"], _EXPECTED_ROWS)
        self.assertEqual(record["errors"], 2)

    def test_readable_morning_adds_no_row(self):
        stats = self._run(_readable())

        self.assertEqual(stats["order_exception_symbols"], [])
        self.assertEqual(self._record()["order_exception_symbols"], [])


class TestJobMessageSeparatesDefaultLine(_RecordCase):
    """run_daily_orders を本物で流し、ジョブの失敗の文を見る"""

    def setUp(self):
        super().setUp()
        from src.orchestration.jobs import daily

        self.daily = daily
        self.broker = _make_broker()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(
            patch("src.trading.execution.run_daily_orders", side_effect=self._run_real)
        )
        stack.enter_context(
            patch(
                "src.trading.brokers.account.factory.make_order_broker",
                return_value=self.broker,
            )
        )
        for target in (
            "src.infrastructure.yfinance_market_data_adapter.YFinanceMarketDataAdapter",
            "src.infrastructure.discord_notification_adapter.DiscordNotificationAdapter",
            "src.infrastructure.persistence.order_run_repository.PostgresOrderRunSink",
            "src.infrastructure.persistence.trade_diff_repository.PostgresTradeDiffSink",
            "src.infrastructure.persistence.prediction_result_repository."
            "PostgresPredictionResultRepository",
            "src.reporting.discord.discord_utils.send_daily_order_completion",
            "src.reporting.discord.discord_utils.send_correlation_alert",
        ):
            stack.enter_context(patch(target))
        stack.enter_context(patch.object(daily, "record_loss_limit_streak"))
        stack.enter_context(patch.object(daily, "run_horizon_exit_check"))
        stack.enter_context(patch.object(daily, "_skip_if_jp_market_closed", return_value=False))

    def _run_real(self, **kwargs):
        self.stats = self._run(_unreadable_everywhere())
        return self.stats

    def test_unreadable_morning_message_splits_orders_and_default_line(self):
        with self.assertLogs(level="ERROR"):
            with self.assertRaises(RuntimeError) as ctx:
                self.daily.run_daily_auto_order()

        message = str(ctx.exception)
        self.assertIn("注文の失敗が 0 件", message)
        self.assertIn("SL/TP を既定の損切りの線で判定した保有 2 件", message)
        self.assertIn("optimal_params.json が読めず新規を止めた", message)
        self.assertEqual(
            [r for r in self._record()["order_exception_symbols"] if r["step"] == _STEP],
            _EXPECTED_ROWS,
        )


if __name__ == "__main__":
    unittest.main()
