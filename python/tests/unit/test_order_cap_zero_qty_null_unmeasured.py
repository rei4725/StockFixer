"""
ユニットテスト: 8:50 の記録で、業種の上限と株数の計算に入らなかった朝は null で書く（#2870）

業種の上限は _select_buy_signals に入る朝だけ、株数0の一覧は新規買いか空売りの新規の候補の
走査に入る朝だけ測る。入らなかった朝（ゲートで新規を止めた・トークンを取れなかった・予想が
無かった・例外で落ちた）は sector_cap_by_sector・zero_qty_symbols・zero_qty_count を null にし、
測って0件だった朝の {}・[]・0 と分ける。16:30 の #2858 と同じ形。
読む側の order_sector_cap_trend は null の記録を recorded_days に数えない。
選ぶ候補・株数・ゲートの判定は変えない。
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
from src.reporting.order_sector_cap_trend import build_sector_cap_summary, to_sector_cap_days
from src.trading.brokers.base import BrokerBase, BrokerError, OrderSide, OrderType
from src.trading.execution import run_daily_orders
from src.trading.execution.gate_record import record_failed_run
from src.trading.execution.stats import _new_stats
from src.trading.risk_manager import RiskManager
from src.trading.types import CorrelationGateResult, TradingGateStatus
from src.utils.data_path_utils import get_results_dir

_PREDICTIONS = InMemoryPredictionRepository()
_NOW = datetime(2026, 12, 9, 8, 50, tzinfo=ZoneInfo("Asia/Tokyo"))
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
_CORR_BLOCKED = CorrelationGateResult(
    is_allowed=False, enc=1.2, enc_threshold=2.0, avg_correlation=0.8, n_symbols=3
)
_NULL_KEYS = ("sector_cap_by_sector", "zero_qty_symbols", "zero_qty_count")


def _row(symbol, score, *, diff=0.05, price=1000.0):
    return {
        "market": "jp",
        "symbol": symbol,
        "predicted_at": "20261209_083000",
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


def _record_path():
    return os.path.join(get_results_dir(), "orders", "2026-12-09.json")


def _frame():
    return pd.DataFrame([_row("1002", 0.18), _row("1003", 0.17), _row("2002", -0.18, diff=-0.05)])


class TestNullWhenUnmeasured(unittest.TestCase):
    def _run(self, frame, *, gate=_ALLOWED, corr=_CORR_OK, short=False, token_error=None):
        sl_risk = MagicMock()
        sl_risk.return_value.check_sl_tp.return_value = (False, False, "")
        broker = MagicMock(spec=BrokerBase)
        broker.broker_name = "paper"
        broker.get_balance.return_value = 1_000_000.0
        broker.get_positions.return_value = []
        broker.get_short_positions = MagicMock(return_value=[])
        broker.send_order.return_value = {"order_id": "test-001", "status": "pending"}
        if token_error is not None:
            broker.get_token.side_effect = token_error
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
            patch.object(RiskManager, "calc_position_size", return_value=100),
            patch("src.trading.execution.RiskManager.update_peak_balance"),
            patch("src.trading.execution.runner.evaluate_correlation_gate", return_value=corr),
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
            patch("src.trading.execution.runner.ENABLE_SHORT_SIDE", short),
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

    def _assert_null(self, record):
        for key in _NULL_KEYS:
            self.assertIn(key, record)
            self.assertIsNone(record[key], key)

    def test_risk_gate_stopped_morning_is_null(self):
        """リスクのゲートで新規を止めた朝（空売りの新規も走らない）は3つとも null"""
        _, record, sent = self._run(_frame(), gate=_STOPPED, short=True)
        self.assertTrue(record["trading_stopped"])
        self._assert_null(record)
        self.assertEqual(sent, [])

    def test_correlation_blocked_morning_is_null(self):
        """相関ゲートで新規買いを止め、空売りの新規も無い朝は3つとも null"""
        _, record, sent = self._run(_frame(), corr=_CORR_BLOCKED)
        self.assertTrue(record["correlation_blocked"])
        self._assert_null(record)
        self.assertEqual(sent, [])

    def test_correlation_blocked_with_short_side_measures_zero_qty_only(self):
        """相関ゲートで買いを止めても空売りの新規の走査に入る朝は、株数0の一覧だけ測る"""
        _, record, sent = self._run(_frame(), corr=_CORR_BLOCKED, short=True)
        self.assertIsNone(record["sector_cap_by_sector"])
        self.assertEqual(record["zero_qty_symbols"], [])
        self.assertEqual(record["zero_qty_count"], 0)
        self.assertEqual(sent, [("2002", OrderSide.SHORT)])

    def test_token_error_morning_is_null(self):
        """トークンを取れなかった朝は3つとも null"""
        _, record, _ = self._run(_frame(), token_error=BrokerError("token"))
        self.assertIsNotNone(record["token_error"])
        self._assert_null(record)

    def test_no_prediction_morning_is_null(self):
        """予想が無かった朝は3つとも null"""
        _, record, _ = self._run(pd.DataFrame())
        self._assert_null(record)

    def test_failed_run_before_scan_is_null(self):
        """走査より前に例外で落ちた朝（record_failed_run）は3つとも null"""
        with patch("src.trading.execution.gate_record.now_jst", return_value=_NOW):
            record_failed_run(_new_stats(), RuntimeError("boom"), market="jp", mode="paper")
        with open(_record_path(), encoding="utf-8") as f:
            record = json.load(f)
        self._assert_null(record)

    def test_allowed_morning_without_drops_is_empty(self):
        """ゲートが通り落ちた件の無い朝は、今までどおり {}・[]・0"""
        _, record, sent = self._run(_frame())
        self.assertEqual(record["sector_cap_by_sector"], {})
        self.assertEqual(record["zero_qty_symbols"], [])
        self.assertEqual(record["zero_qty_count"], 0)
        self.assertEqual(sent, [("1002", OrderSide.BUY), ("1003", OrderSide.BUY)])


class TestSectorCapTrendSkipsNull(unittest.TestCase):
    def test_null_record_is_not_counted_in_recorded_days(self):
        """null の記録は鍵の無い記録と同じく飛ばし、recorded_days に数えない"""
        records = [
            {"date": "2026-12-01", "sector_cap_by_sector": {"A": 2}},
            {"date": "2026-12-02", "sector_cap_by_sector": None},
            {"date": "2026-12-03", "sector_cap_by_sector": {}},
        ]
        days = to_sector_cap_days(records)
        self.assertEqual([d.date for d in days], ["2026-12-01", "2026-12-03"])
        summary = build_sector_cap_summary(days)
        self.assertEqual(int(summary.loc[0, "recorded_days"]), 2)


if __name__ == "__main__":
    unittest.main()
