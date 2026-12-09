"""
ユニットテスト: 8:50 の道で売れる株数・返せる株数が0で飛ばした決済を記録に写す（#2901）

SL/TP（sl_tp）・予想の売り（sell）・SHORT_COVER（short_cover）の3か所で株数0のため飛ばした
保有を、step と株数つきで results/orders の記録の zero_qty_exit_skipped_symbols と数に写す。
どの道の走査にも入らなかった朝（保有を読めずに落ちた朝）は null にする。発注の数は変えない。
"""

import json
import os
import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd

from src.infrastructure.in_memory import (
    InMemoryOrderRunSink,
    InMemoryPredictionRepository,
    InMemoryTradeDiffSink,
)
from src.trading.brokers.base import BrokerBase, OrderSide, OrderType
from src.trading.execution import run_daily_orders
from src.trading.types import CorrelationGateResult, TradingGateStatus
from src.utils.data_path_utils import get_results_dir

_PREDICTIONS = InMemoryPredictionRepository()
_NOW = datetime(2026, 12, 9, 8, 50, tzinfo=ZoneInfo("Asia/Tokyo"))
_ALLOWED = TradingGateStatus(
    is_allowed=True, stop_active=False, daily_loss=0.0, daily_loss_limit=15_630.0
)
_CORR_OK = CorrelationGateResult(
    is_allowed=True, enc=3.0, enc_threshold=2.0, avg_correlation=0.1, n_symbols=2
)


def _long(symbol, hold_qty=None):
    pos = {"symbol": symbol, "qty": 100, "avg_price": 1000.0, "current_price": 1000.0}
    if hold_qty is not None:
        pos["hold_qty"] = hold_qty
    return pos


def _short(symbol, pending_qty):
    return {
        "symbol": symbol,
        "qty": 100,
        "pending_qty": pending_qty,
        "avg_short_price": 1000.0,
        "current_price": 1000.0,
        "unrealized_pnl": 0.0,
    }


def _broker(positions, shorts=()):
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "paper"
    broker.get_balance.return_value = 1_000_000.0
    broker.get_positions.return_value = [dict(p) for p in positions]
    broker.get_short_positions = MagicMock(return_value=[dict(p) for p in shorts])
    broker.send_order.return_value = {"order_id": "ord-2901", "status": "pending"}
    return broker


def _predictions(rows):
    return pd.DataFrame(
        [
            {
                "market": "jp",
                "symbol": symbol,
                "predicted_at": "20261209_083000",
                "current_price": 1000.0,
                "diff_ratio": diff,
                "confidence_ratio": 1.0,
            }
            for symbol, diff in rows
        ]
    )


class TestZeroQtyExitRecord(unittest.TestCase):
    def _run(self, broker, predictions, short_side=False):
        sl_risk = MagicMock()
        sl_risk.return_value.check_sl_tp.return_value = (False, False, "")
        patches = [
            patch.object(_PREDICTIONS, "get_latest_by_market", return_value=predictions),
            patch("src.trading.execution.runner._record_order"),
            patch("src.trading.execution.sl_tp._record_order"),
            patch(
                "src.trading.execution.runner._choose_order_params",
                return_value=(OrderType.MARKET, 0.0, "market", "open"),
            ),
            patch("src.trading.execution.sl_tp.RiskManager", sl_risk),
            patch(
                "src.trading.execution.RiskManager.evaluate_trading_gate",
                return_value=_ALLOWED,
            ),
            patch("src.trading.execution.RiskManager.calc_position_size", return_value=0),
            patch("src.trading.execution.RiskManager.update_peak_balance"),
            patch("src.trading.execution.runner.evaluate_correlation_gate", return_value=_CORR_OK),
            patch("src.trading.execution.runner._load_exit_model", return_value=None),
            patch("src.trading.execution.params.get_optimal_params", return_value={}),
            patch(
                "src.trading.execution.selection.get_symbol_sector",
                side_effect=lambda market, symbol: f"UNKNOWN:{market}:{symbol}",
            ),
            patch("src.trading.execution.gate_record.now_jst", return_value=_NOW),
            patch("src.trading.execution.runner.ENABLE_SHORT_SIDE", short_side),
        ]
        for p in patches:
            p.start()
        try:
            return run_daily_orders(
                broker,
                order_run_sink=InMemoryOrderRunSink(),
                trade_diff_sink=InMemoryTradeDiffSink(),
                prediction_repo=_PREDICTIONS,
                market="jp",
                mode="paper",
            )
        finally:
            for p in reversed(patches):
                p.stop()

    @staticmethod
    def _read():
        path = os.path.join(get_results_dir(), "orders", "2026-12-09.json")
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def test_fully_held_long_is_recorded_on_sl_tp_and_sell_paths(self):
        """hold_qty が qty と等しい買い持ちは、SL/TP と予想の売りの道で step つきで入る"""
        broker = _broker([_long("7203", hold_qty=100), _long("6758")])
        stats = self._run(broker, _predictions([("7203", -0.03), ("6758", -0.03)]))
        record = self._read()
        expected = [
            {"symbol": "7203", "step": "sl_tp", "qty": 100, "hold_qty": 100},
            {"symbol": "7203", "step": "sell", "qty": 100, "hold_qty": 100},
        ]
        self.assertEqual(record["zero_qty_exit_skipped_symbols"], expected)
        self.assertEqual(record["zero_qty_exit_skipped_count"], 2)
        # 発注の流れは変えない: 拘束の無い 6758 だけ売る
        sells = [c.args[0] for c in broker.send_order.call_args_list if c.args[1] == OrderSide.SELL]
        self.assertEqual(sells, ["6758"])
        self.assertEqual(stats["sell_orders"], 1)
        self.assertEqual(record["sell_orders"], 1)
        # 既存の鍵は残る
        self.assertEqual(record["sl_tp_unevaluable_symbols"], [])
        self.assertEqual(record["order_exception_symbols"], [])

    def test_fully_pending_short_is_recorded_on_short_cover_path(self):
        """pending_qty が qty と等しい空売りに SHORT_COVER の条件が出たら short_cover の行が入る"""
        broker = _broker([], shorts=[_short("6758", pending_qty=100)])
        self._run(broker, _predictions([("6758", 0.03)]), short_side=True)
        record = self._read()
        rows = record["zero_qty_exit_skipped_symbols"]
        self.assertIn(
            {"symbol": "6758", "step": "short_cover", "qty": 100, "pending_qty": 100}, rows
        )
        self.assertIn({"symbol": "6758", "step": "sl_tp", "qty": 100, "pending_qty": 100}, rows)
        self.assertEqual(record["zero_qty_exit_skipped_count"], len(rows))
        covers = [c for c in broker.send_order.call_args_list if c.args[1] == OrderSide.SHORT_COVER]
        self.assertEqual(covers, [])

    def test_no_skip_morning_records_empty_list_and_zero(self):
        """飛ばしの無い朝は空の一覧と 0 が入る"""
        for predictions in (_predictions([("6758", -0.03)]), pd.DataFrame()):
            with self.subTest(exits_only=predictions.empty):
                self._run(_broker([_long("6758")]), predictions)
                record = self._read()
                self.assertEqual(record["zero_qty_exit_skipped_symbols"], [])
                self.assertEqual(record["zero_qty_exit_skipped_count"], 0)

    def test_positions_read_failure_records_null(self):
        """保有を読めずに落ちた朝は一覧と数を null にする"""
        for predictions in (_predictions([("6758", -0.03)]), pd.DataFrame()):
            with self.subTest(exits_only=predictions.empty):
                broker = _broker([_long("6758")])
                broker.get_positions.side_effect = RuntimeError("positions down")
                with self.assertRaises(RuntimeError):
                    self._run(broker, predictions)
                record = self._read()
                self.assertIn("positions down", record["entry_error"])
                self.assertIsNone(record["zero_qty_exit_skipped_symbols"])
                self.assertIsNone(record["zero_qty_exit_skipped_count"])


if __name__ == "__main__":
    unittest.main()
