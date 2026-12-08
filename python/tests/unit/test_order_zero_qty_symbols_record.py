"""
ユニットテスト: 8:50 の記録に、株数0で飛ばした新規の候補を銘柄ごとに写す（#2610）

記録の JSON の zero_qty_symbols に、銘柄ごとに side（buy か short）・reason（skip_reasons の鍵）・
price・lot_cost（price×lot）を1行ずつ入れ、zero_qty_count はその数で、skip_reasons の
zero_qty* の鍵の和と一致する。行の形は 16:30 の zero_qty_symbols（#1997）にそろえる。
株数の計算・飛ばす判定・数え方・発注は変わらない。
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
from src.trading.execution.entry_sizing import _sized_entry_qty
from src.trading.execution.gate_record import record_failed_run
from src.trading.execution.stats import _new_stats
from src.trading.risk_manager import RiskManager
from src.trading.types import CorrelationGateResult, TradingGateStatus
from src.utils.data_path_utils import get_results_dir

_PREDICTIONS = InMemoryPredictionRepository()
_NOW = datetime(2026, 11, 20, 8, 50, tzinfo=ZoneInfo("Asia/Tokyo"))
_ALLOWED = TradingGateStatus(
    is_allowed=True, stop_active=False, daily_loss=0.0, daily_loss_limit=15_630.0
)
_STOPPED = TradingGateStatus(
    is_allowed=False,
    stop_active=True,
    daily_loss=20_000.0,
    daily_loss_limit=15_630.0,
    reason="日次損失の上限",
    reason_code="daily_loss",
)
_CORR_OK = CorrelationGateResult(
    is_allowed=True, enc=3.0, enc_threshold=2.0, avg_correlation=0.1, n_symbols=1
)

# 株数を 0 にする銘柄と、そのときの risk.zero_reason
_ZERO = {
    "1002": "単元未満 投資額=50000 1単元の代金=300000 lot=100",
    "1003": None,
    "2002": "kelly<=0 kelly=-0.100",
}


def _row(symbol, score, *, diff=0.05, price=1000.0):
    return {
        "market": "jp",
        "symbol": symbol,
        "predicted_at": "20261120_083000",
        "current_price": price,
        "diff_ratio": diff,
        "confidence_ratio": 1.0,
        "score": score,
    }


def _attach(df):
    out = df.copy()
    out["base_threshold"] = 0.001
    out["threshold_scale"] = 1.0
    out["effective_buy_threshold"] = 0.001
    out["effective_sell_threshold"] = -0.001
    return out


def _score(df):
    out = df.copy()
    out["multi_horizon_score"] = out["score"]
    return out


def _size(self, symbol, price, **kwargs):
    if symbol in _ZERO:
        self.zero_reason = _ZERO[symbol]
        return 0
    self.zero_reason = None
    return 100


def _record_path():
    return os.path.join(get_results_dir(), "orders", "2026-11-20.json")


def _zero_sum(record):
    return sum(n for k, n in record["skip_reasons"].items() if k.startswith("zero_qty"))


class TestOrderZeroQtySymbolsRecord(unittest.TestCase):
    def _run(self, frame, *, gate=_ALLOWED):
        sl_risk = MagicMock()
        sl_risk.return_value.check_sl_tp.return_value = (False, False, "")
        broker = MagicMock(spec=BrokerBase)
        broker.broker_name = "paper"
        broker.get_balance.return_value = 1_000_000.0
        broker.get_positions.return_value = []
        broker.get_short_positions = MagicMock(return_value=[])
        broker.send_order.return_value = {"order_id": "test-001", "status": "pending"}
        patches = [
            patch.object(_PREDICTIONS, "get_latest_by_market", return_value=frame),
            patch("src.trading.execution.runner._record_order"),
            patch("src.trading.execution.sl_tp._record_order"),
            patch(
                "src.trading.execution.runner._choose_order_params",
                return_value=(OrderType.MARKET, 0.0, "market", "open"),
            ),
            patch("src.trading.execution.sl_tp.RiskManager", sl_risk),
            patch("src.trading.execution.RiskManager.evaluate_trading_gate", return_value=gate),
            patch.object(RiskManager, "calc_position_size", autospec=True, side_effect=_size),
            patch("src.trading.execution.RiskManager.update_peak_balance"),
            patch("src.trading.execution.runner.evaluate_correlation_gate", return_value=_CORR_OK),
            patch("src.trading.execution.runner._load_exit_model", return_value=None),
            patch("src.trading.execution.params.get_optimal_params", return_value={}),
            patch("src.trading.execution.runner._attach_dynamic_thresholds", side_effect=_attach),
            patch(
                "src.trading.execution.runner.apply_multi_horizon_score_column",
                side_effect=_score,
            ),
            patch(
                "src.trading.execution.selection.get_symbol_sector",
                side_effect=lambda market, symbol: f"UNKNOWN:{market}:{symbol}",
            ),
            patch("src.trading.execution.runner.MAX_POSITIONS", 10),
            patch("src.trading.execution.selection.MAX_ORDERS_PER_RUN", 20),
            patch("src.trading.execution.runner.ENABLE_SHORT_SIDE", True),
            patch("src.trading.execution.gate_record.now_jst", return_value=_NOW),
        ]
        for p in patches:
            p.start()
        try:
            stats = run_daily_orders(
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
        with open(_record_path(), encoding="utf-8") as f:
            record = json.load(f)
        sent = [(c.args[0], c.args[1]) for c in broker.send_order.call_args_list]
        return stats, record, sent

    def test_zero_qty_buys_and_shorts_are_listed_with_side_reason_and_lot_cost(self):
        """新規買いと新規ショートの株数0が、向き・理由・値段・1単元の額つきで入る"""
        frame = pd.DataFrame(
            [
                _row("1002", 0.18, price=3000.0),  # 買い 株数0 単元未満
                _row("1003", 0.17, price=1500.0),  # 買い 株数0 理由が分からない
                _row("1006", 0.14),  # 買う
                _row("2002", -0.18, diff=-0.05, price=820.5),  # ショート 株数0 kelly<=0
                _row("2004", -0.16, diff=-0.05),  # ショートする
            ]
        )
        stats, record, sent = self._run(frame)
        self.assertEqual(
            record["zero_qty_symbols"],
            [
                {
                    "symbol": "1002",
                    "side": "buy",
                    "reason": "zero_qty_under_lot",
                    "price": 3000.0,
                    "lot_cost": 300000.0,
                },
                {
                    "symbol": "1003",
                    "side": "buy",
                    "reason": "zero_qty",
                    "price": 1500.0,
                    "lot_cost": 150000.0,
                },
                {
                    "symbol": "2002",
                    "side": "short",
                    "reason": "zero_qty_kelly",
                    "price": 820.5,
                    "lot_cost": 82050.0,
                },
            ],
        )
        self.assertEqual(record["zero_qty_count"], 3)
        self.assertEqual(record["zero_qty_count"], _zero_sum(record))
        # 数え方と発注は変わらない
        self.assertEqual(
            record["skip_reasons"],
            {"zero_qty_under_lot": 1, "zero_qty": 1, "zero_qty_kelly": 1},
        )
        self.assertEqual(record["skipped"], 3)
        self.assertEqual(sent, [("1006", OrderSide.BUY), ("2004", OrderSide.SHORT)])
        self.assertEqual(record["buy_orders"], 1)
        self.assertEqual(record["short_orders"], 1)
        self.assertEqual(stats["zero_qty_symbols"], record["zero_qty_symbols"])

    def test_morning_without_zero_qty_has_empty_list_and_zero(self):
        """株数0の候補が無い朝は空の一覧と 0"""
        _, record, _ = self._run(pd.DataFrame([_row("1006", 0.14)]))
        self.assertEqual(record["zero_qty_symbols"], [])
        self.assertEqual(record["zero_qty_count"], 0)
        self.assertEqual(record["zero_qty_count"], _zero_sum(record))

    def test_stopped_morning_has_null_list_and_count(self):
        """新規を止めた朝は株数の判定まで来ないので一覧と数は null（#2870）"""
        frame = pd.DataFrame([_row("1002", 0.18), _row("1003", 0.17)])
        _, record, sent = self._run(frame, gate=_STOPPED)
        self.assertTrue(record["trading_stopped"])
        self.assertIsNone(record["zero_qty_symbols"])
        self.assertIsNone(record["zero_qty_count"])
        self.assertEqual(sent, [])

    def test_failed_run_has_null_list_and_count(self):
        """走査より前に例外で落ちた朝（record_failed_run）は一覧と数は null（#2870）"""
        with patch("src.trading.execution.gate_record.now_jst", return_value=_NOW):
            record_failed_run(_new_stats(), RuntimeError("boom"), market="jp", mode="paper")
        with open(_record_path(), encoding="utf-8") as f:
            record = json.load(f)
        self.assertEqual(record["entry_error"], "RuntimeError('boom')")
        self.assertIsNone(record["zero_qty_symbols"])
        self.assertIsNone(record["zero_qty_count"])


@patch(
    "src.trading.execution.entry_sizing._resolve_kelly_params",
    return_value=(0.55, 0.015, 0.008),
)
class TestSizedEntryQtyZeroRow(unittest.TestCase):
    def test_zero_qty_adds_row_next_to_count(self, _kelly):
        risk = MagicMock()
        risk.calc_position_size.return_value = 0
        risk.zero_reason = "kelly<=0 kelly=-0.100"
        stats = _new_stats()
        row = pd.Series({"symbol": "7203", "market": "jp"})
        qty = _sized_entry_qty(
            risk, row, "7203", 2500.0, 0.9, 1.0, 100, stats, ("a", "b"), side="short"
        )
        self.assertEqual(qty, 0)
        self.assertEqual(stats["skip_reasons"], {"zero_qty_kelly": 1})
        self.assertEqual(
            stats["zero_qty_symbols"],
            [
                {
                    "symbol": "7203",
                    "side": "short",
                    "reason": "zero_qty_kelly",
                    "price": 2500.0,
                    "lot_cost": 250000.0,
                }
            ],
        )

    def test_positive_qty_adds_no_row(self, _kelly):
        risk = MagicMock()
        risk.calc_position_size.return_value = 300
        stats = _new_stats()
        row = pd.Series({"symbol": "7203", "market": "jp"})
        _sized_entry_qty(risk, row, "7203", 1000.0, 0.9, 1.0, 100, stats, ("a", "b"))
        self.assertEqual(stats["zero_qty_symbols"], [])


if __name__ == "__main__":
    unittest.main()
