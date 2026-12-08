"""
ユニットテスト: 8:50 の記録に、リスクゲートの連続損失の数と上限を写す（#2239）

16:30 の RuleGateRecord（#2221）と同じ鍵 consecutive_losses・consecutive_loss_limit を
results/orders/<JST の日付>.json に入れる。ゲートを評価した朝は gate の値どおり（SL/TP だけの朝も）、
評価が落ちた朝とトークンを取れず手前で終えた朝は null。ゲートの判定と注文は変えない。
"""

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd

from src.infrastructure.in_memory import (
    InMemoryOrderRunSink,
    InMemoryPredictionRepository,
    InMemoryTradeDiffSink,
)
from src.trading.brokers.base import BrokerBase, BrokerError, OrderSide, OrderType
from src.trading.execution import run_daily_orders
from src.trading.types import CorrelationGateResult, TradingGateStatus

_NOW = datetime(2026, 11, 27, 8, 50, tzinfo=ZoneInfo("Asia/Tokyo"))

_ALLOWED = TradingGateStatus(
    is_allowed=True,
    stop_active=False,
    daily_loss=1_000.0,
    daily_loss_limit=15_630.0,
    consecutive_losses=2,
    consecutive_loss_limit=5,
)
_CONSECUTIVE_STOP = TradingGateStatus(
    is_allowed=False,
    stop_active=True,
    reason_code="consecutive_losses",
    reason="連続損失が上限に到達: 5回 / 上限=5回",
    daily_loss=0.0,
    daily_loss_limit=15_630.0,
    consecutive_losses=5,
    consecutive_loss_limit=5,
)
_CORR_OK = CorrelationGateResult(
    is_allowed=True, enc=3.0, enc_threshold=2.0, avg_correlation=0.1, n_symbols=2
)
_HELD = {"symbol": "9000", "qty": 100, "avg_price": 1000.0, "current_price": 1000.0}


def _predictions():
    return pd.DataFrame(
        [
            {
                "market": "jp",
                "symbol": symbol,
                "predicted_at": "20261127_083000",
                "current_price": 1000.0,
                "diff_ratio": diff,
                "confidence_ratio": 1.0,
            }
            for symbol, diff in (("9000", -0.03), ("7200", 0.03))
        ]
    )


def _make_broker():
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "paper"
    broker.get_balance.return_value = 1_000_000.0
    broker.get_positions.return_value = [dict(_HELD)]
    broker.get_short_positions = MagicMock(return_value=[])
    broker.send_order.return_value = {"order_id": "test-001", "status": "pending"}
    return broker


class TestOrderGateRecordConsecutiveLosses(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "orders" / "2026-11-27.json"
        for target, value in (("get_results_dir", tmp.name), ("now_jst", _NOW)):
            started = patch(f"src.trading.execution.gate_record.{target}", return_value=value)
            started.start()
            self.addCleanup(started.stop)
        self.predictions = InMemoryPredictionRepository()

    def _run(self, gate, predictions=None, broker=None):
        sl_risk = MagicMock()
        sl_risk.return_value.check_sl_tp.return_value = (False, False, "")
        frame = _predictions() if predictions is None else predictions
        gate_patch = (
            {"side_effect": gate} if isinstance(gate, Exception) else {"return_value": gate}
        )
        patches = [
            patch.object(self.predictions, "get_latest_by_market", return_value=frame),
            patch("src.trading.execution.runner._record_order"),
            patch("src.trading.execution.sl_tp._record_order"),
            patch(
                "src.trading.execution.runner._choose_order_params",
                return_value=(OrderType.MARKET, 0.0, "market", "open"),
            ),
            patch("src.trading.execution.sl_tp.RiskManager", sl_risk),
            patch("src.trading.execution.RiskManager.evaluate_trading_gate", **gate_patch),
            patch("src.trading.execution.RiskManager.calc_position_size", return_value=100),
            patch("src.trading.execution.RiskManager.update_peak_balance"),
            patch("src.trading.execution.runner.evaluate_correlation_gate", return_value=_CORR_OK),
            patch("src.trading.execution.runner._load_exit_model", return_value=None),
            patch("src.trading.execution.params.get_optimal_params", return_value={}),
            patch(
                "src.trading.execution.selection.get_symbol_sector",
                side_effect=lambda market, symbol: f"UNKNOWN:{market}:{symbol}",
            ),
        ]
        for p in patches:
            p.start()
        broker = broker or _make_broker()
        try:
            stats = run_daily_orders(
                broker,
                order_run_sink=InMemoryOrderRunSink(),
                trade_diff_sink=InMemoryTradeDiffSink(),
                prediction_repo=self.predictions,
                market="jp",
                mode="paper",
            )
        finally:
            for p in reversed(patches):
                p.stop()
        return stats, broker

    def _read(self):
        return json.loads(self.dest.read_text(encoding="utf-8"))

    @staticmethod
    def _sent(broker):
        return [(c.args[0], c.args[1]) for c in broker.send_order.call_args_list]

    def test_consecutive_loss_stop_day_records_gate_values(self):
        """連続損失で止めた朝は、数と上限が gate の値どおりに入り、新規は出ない"""
        stats, broker = self._run(_CONSECUTIVE_STOP)
        record = self._read()
        self.assertEqual(record["reason_code"], "consecutive_losses")
        self.assertTrue(record["trading_stopped"])
        self.assertEqual(record["consecutive_losses"], 5)
        self.assertEqual(record["consecutive_loss_limit"], 5)
        self.assertEqual(stats["consecutive_losses"], 5)
        self.assertEqual(self._sent(broker), [("9000", OrderSide.SELL)])

    def test_allowed_day_records_gate_values(self):
        """通った朝も、そこまでの連続損失の数と上限が入り、注文は変わらない"""
        _, broker = self._run(_ALLOWED)
        record = self._read()
        self.assertFalse(record["trading_stopped"])
        self.assertEqual(record["consecutive_losses"], 2)
        self.assertEqual(record["consecutive_loss_limit"], 5)
        self.assertIn(("7200", OrderSide.BUY), self._sent(broker))

    def test_exits_only_day_records_gate_values(self):
        """予測の無い SL/TP だけの朝も、ゲートを評価したので値が入る"""
        self._run(_CONSECUTIVE_STOP, predictions=pd.DataFrame())
        record = self._read()
        self.assertEqual(record["consecutive_losses"], 5)
        self.assertEqual(record["consecutive_loss_limit"], 5)

    def test_unset_values_are_recorded_as_null(self):
        """数を数えられなかった値（None）は null のまま入る"""
        gate = TradingGateStatus(
            is_allowed=True,
            stop_active=False,
            consecutive_losses=None,  # type: ignore[arg-type]
            consecutive_loss_limit=None,
        )
        self._run(gate)
        record = self._read()
        self.assertIsNone(record["consecutive_losses"])
        self.assertIsNone(record["consecutive_loss_limit"])

    def test_gate_error_day_records_null(self):
        """ゲートの評価が落ちた朝は、仮の不合格の 0 を写さず null にする"""
        with self.assertRaises(RuntimeError):
            self._run(RuntimeError("gate down"))
        record = self._read()
        self.assertIsNone(record["consecutive_losses"])
        self.assertIsNone(record["consecutive_loss_limit"])

    def test_token_failure_day_records_null(self):
        """トークンを取れず手前で終えた朝は、2つとも null になる"""
        broker = _make_broker()
        broker.get_token.side_effect = BrokerError("token error")
        with self.assertLogs(level="ERROR"):
            self._run(_CONSECUTIVE_STOP, broker=broker)
        record = self._read()
        self.assertIn("token error", record["token_error"])
        self.assertIn("consecutive_losses", record)
        self.assertIn("consecutive_loss_limit", record)
        self.assertIsNone(record["consecutive_losses"])
        self.assertIsNone(record["consecutive_loss_limit"])

    def test_gate_error_day_records_null_daily_loss(self):
        """ゲートの評価が落ちた朝は、日次損失も 0 で補わず null にする（#2825）"""
        with self.assertRaises(RuntimeError):
            self._run(RuntimeError("gate down"))
        record = self._read()
        self.assertIn("daily_loss", record)
        self.assertIsNone(record["daily_loss"])

    def test_token_failure_day_records_null_daily_loss(self):
        """トークンを取れず手前で終えた朝は、日次損失も null になる（#2825）"""
        broker = _make_broker()
        broker.get_token.side_effect = BrokerError("token error")
        with self.assertLogs(level="ERROR"):
            self._run(_CONSECUTIVE_STOP, broker=broker)
        record = self._read()
        self.assertIn("daily_loss", record)
        self.assertIsNone(record["daily_loss"])

    def test_measured_day_records_daily_loss_number(self):
        """ゲートを評価して数えた朝は、日次損失が数のまま入る（#2825）"""
        self._run(_ALLOWED)
        record = self._read()
        self.assertEqual(record["daily_loss"], 1_000.0)
        self.assertEqual(record["consecutive_losses"], 2)


if __name__ == "__main__":
    unittest.main()
