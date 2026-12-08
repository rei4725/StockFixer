"""
ユニットテスト: 8:50 の記録に、相関ゲートが ENC を数えた銘柄の一覧を写す（#2594）

鍵は correlation_symbols（16:30 の #2595 と同じ名前）。評価した朝は保有と約定待ちの BUY を
銘柄の順で入れ、数は correlation_n_symbols と一致する。評価できなかった朝は null にし、
correlation_n_symbols の null とそろえる（#2835）。ゲートの判定と注文は変えない。
"""

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.infrastructure.in_memory import (
    InMemoryOrderRunSink,
    InMemoryPredictionRepository,
    InMemoryTradeDiffSink,
)
from src.reporting.order_gate_trend import format_order_gate_markdown, load_order_gate_trend
from src.trading.brokers.base import BrokerBase, OrderType
from src.trading.execution import run_daily_orders
from src.trading.execution.stats import _new_stats
from src.trading.types import TradingGateStatus

_NOW = datetime(2026, 12, 4, 8, 50, tzinfo=ZoneInfo("Asia/Tokyo"))
_GATE_OK = TradingGateStatus(is_allowed=True, stop_active=False, reason_code=None, reason=None)


def _returns(symbols, market, window):
    """銘柄ごとに少しずつ違う値動きのリターン（相関の値はこのテストで問わない）"""
    days = np.arange(20)
    return pd.DataFrame(
        {s: np.where((days + i) % (i + 2) == 0, 0.01, -0.01) for i, s in enumerate(symbols)}
    )


def _make_broker(held, pending):
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "paper"
    broker.get_balance.return_value = 1_000_000.0
    broker.get_positions.return_value = [
        {"symbol": s, "qty": 100, "avg_price": 1000.0, "current_price": 1000.0} for s in held
    ]
    broker.get_short_positions = MagicMock(return_value=[])
    broker.get_pending_buy_symbols = MagicMock(return_value=set(pending))
    broker.send_order.return_value = {"order_id": "test-001", "status": "pending"}
    return broker


def _predictions():
    return pd.DataFrame(
        [
            {
                "market": "jp",
                "symbol": "7200",
                "predicted_at": "20261204_083000",
                "current_price": 1000.0,
                "diff_ratio": 0.03,
                "confidence_ratio": 1.0,
            }
        ]
    )


class TestOrderGateRecordCorrelationSymbols(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "orders" / "2026-12-04.json"
        for target, value in (("get_results_dir", tmp.name), ("now_jst", _NOW)):
            started = patch(f"src.trading.execution.gate_record.{target}", return_value=value)
            started.start()
            self.addCleanup(started.stop)
        self.predictions = InMemoryPredictionRepository()

    def _run(self, broker, corr_patch):
        sl_risk = MagicMock()
        sl_risk.return_value.check_sl_tp.return_value = (False, False, "")
        patches = [
            patch.object(self.predictions, "get_latest_by_market", return_value=_predictions()),
            patch("src.trading.execution.runner._record_order"),
            patch("src.trading.execution.sl_tp._record_order"),
            patch(
                "src.trading.execution.runner._choose_order_params",
                return_value=(OrderType.MARKET, 0.0, "market", "open"),
            ),
            patch("src.trading.execution.sl_tp.RiskManager", sl_risk),
            patch("src.trading.execution.RiskManager.evaluate_trading_gate", return_value=_GATE_OK),
            patch("src.trading.execution.RiskManager.calc_position_size", return_value=100),
            patch("src.trading.execution.RiskManager.update_peak_balance"),
            corr_patch,
            patch("src.trading.execution.runner._load_exit_model", return_value=None),
            patch("src.trading.execution.params.get_optimal_params", return_value={}),
            patch(
                "src.trading.execution.selection.get_symbol_sector",
                side_effect=lambda market, symbol: f"UNKNOWN:{market}:{symbol}",
            ),
        ]
        for p in patches:
            p.start()
        try:
            return run_daily_orders(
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

    def _read(self):
        return json.loads(self.dest.read_text(encoding="utf-8"))

    def test_initial_value_is_none(self):
        """stats の初期値は None（評価しなかった朝、#2835）"""
        self.assertIsNone(_new_stats()["correlation_symbols"])

    def test_held_and_pending_symbols_in_order(self):
        """保有2・約定待ちの BUY 1 の朝は、ゲートに渡した3銘柄が銘柄の順で記録に入る"""
        broker = _make_broker(["9001", "9000"], ["0100"])
        stats = self._run(
            broker,
            patch("src.trading.correlation_risk._load_recent_returns", side_effect=_returns),
        )
        record = self._read()
        self.assertEqual(record["correlation_symbols"], ["0100", "9000", "9001"])
        self.assertEqual(len(record["correlation_symbols"]), record["correlation_n_symbols"])
        self.assertEqual(stats["correlation_symbols"], ["0100", "9000", "9001"])
        self.assertEqual(stats["held_symbols_list"], ["9000", "9001"])  # 約定待ちを含まない

    def test_gate_error_day_records_null(self):
        """約定待ち・相関ゲートの評価が落ちた朝は、一覧も数も null（#2835）"""
        broker = _make_broker(["9000", "9001"], [])
        broker.get_pending_buy_symbols = MagicMock(side_effect=RuntimeError("db down"))
        with self.assertRaises(RuntimeError):
            self._run(broker, patch("src.trading.execution.runner.evaluate_correlation_gate"))
        record = self._read()
        self.assertIsNone(record["correlation_symbols"])
        self.assertIsNone(record["correlation_n_symbols"])

    def test_order_gate_trend_reads_record_with_new_key(self):
        """run_order_gate_trend の読み手が新しい鍵の入った記録で落ちない"""
        broker = _make_broker(["9000", "9001"], ["0100"])
        self._run(
            broker,
            patch("src.trading.correlation_risk._load_recent_returns", side_effect=_returns),
        )
        df = load_order_gate_trend(str(self.root / "orders"))
        self.assertEqual(len(df), 1)
        self.assertEqual(int(df.iloc[0]["correlation_n_symbols"]), 3)
        self.assertIn("2026-12-04", format_order_gate_markdown(df))


if __name__ == "__main__":
    unittest.main()
