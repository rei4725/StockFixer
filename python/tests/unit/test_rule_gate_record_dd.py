"""
ユニットテスト: 16:30 のルールの道の記録に、DD の率と株数の倍率を写す（#3374）

8:50 の記録（#3349）と同じ entry_gates._dd_values の読み方で、
results/orders/rule/<JST の日付>.json の dd_ratio・dd_scale に入れる。
読めない日とゲートの評価が落ちた日は両方 null で、戻り値と投げる例外は変わらない。
"""

import json
import os
import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

from config.trading_policy import MAX_ACCEPTABLE_DRAWDOWN
from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import BrokerBase
from src.trading.risk_manager import compute_dd_capital_scale
from src.trading.rule_execution import execute_rule_paper_trades
from src.trading.types import CorrelationGateResult, TradingGateStatus
from src.utils.data_path_utils import get_results_dir

_NOW = datetime(2026, 12, 15, 16, 30, tzinfo=ZoneInfo("Asia/Tokyo"))
_ALLOWED = TradingGateStatus(is_allowed=True, stop_active=False)
_CORR_OK = CorrelationGateResult(
    is_allowed=True, enc=3.0, enc_threshold=2.0, avg_correlation=0.1, n_symbols=1
)
_SIGNALS = [
    {"symbol": "1000", "signal": -1, "price": 1000.0},
    {"symbol": "3000", "signal": 1, "price": 1000.0},
]


def _broker() -> MagicMock:
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "mock"
    broker.get_positions.return_value = [
        {"symbol": "1000", "qty": 100, "avg_price": 1000.0, "current_price": 1000.0}
    ]
    broker.get_short_positions = MagicMock(return_value=[])
    broker.send_order.return_value = {"order_id": "ord-3374", "status": "pending"}
    return broker


def _read() -> dict:
    path = os.path.join(get_results_dir(), "orders", "rule", "2026-12-15.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class TestRuleGateRecordDd(unittest.TestCase):
    def _run(self, *, dd=None, gate=_ALLOWED):
        """dd は get_current_dd_ratio の戻り値か例外。None なら差し替えない（今までのテストの形）"""
        risk = MagicMock()
        if isinstance(gate, Exception):
            risk.evaluate_trading_gate.side_effect = gate
        else:
            risk.evaluate_trading_gate.return_value = gate
        if isinstance(dd, Exception):
            risk.get_current_dd_ratio.side_effect = dd
        elif dd is not None:
            risk.get_current_dd_ratio.return_value = dd
        risk.calc_position_size.return_value = 100
        broker = _broker()
        patches = [
            patch("src.trading.rule_execution.RiskManager", return_value=risk),
            patch("src.trading.rule_execution.evaluate_correlation_gate", return_value=_CORR_OK),
            patch("src.trading.rule_execution.get_symbol_sector", return_value="sec"),
            patch("src.trading.rule_execution.MAX_POSITIONS", 10),
            patch("src.trading.rule_execution.MAX_SECTOR_POSITIONS", 10),
            patch(
                "src.trading.rule_execution.get_ticker",
                side_effect=lambda market, symbol: f"{symbol}.T",
            ),
            patch("src.trading.execution.gate_record.now_jst", return_value=_NOW),
        ]
        for p in patches:
            p.start()
        try:
            result = execute_rule_paper_trades(
                _SIGNALS,
                "jp",
                trade_diff_sink=InMemoryTradeDiffSink(),
                broker=broker,
                record_gate=True,
            )
        finally:
            for p in reversed(patches):
                p.stop()
        return result, broker

    def test_zero_dd_day_records_ratio_and_scale(self):
        """DD の率が 0 の日は、率 0 と compute_dd_capital_scale の倍率が入る"""
        self._run(dd=0.0)
        record = _read()
        self.assertEqual(record["dd_ratio"], 0.0)
        self.assertEqual(record["dd_scale"], compute_dd_capital_scale(0.0, MAX_ACCEPTABLE_DRAWDOWN))

    def test_half_limit_dd_day_records_ratio_and_scale(self):
        """DD の率が上限の半ばの日は、その率と compute_dd_capital_scale の倍率が入る"""
        half = MAX_ACCEPTABLE_DRAWDOWN / 2
        result, _ = self._run(dd=half)
        record = _read()
        self.assertEqual(record["dd_ratio"], half)
        self.assertEqual(
            record["dd_scale"], compute_dd_capital_scale(half, MAX_ACCEPTABLE_DRAWDOWN)
        )
        # 判定と注文は変わらない
        self.assertEqual(result["buy_orders"], 1)
        self.assertEqual(result["sell_orders"], 1)

    def test_dd_read_failure_day_records_null_and_keeps_result(self):
        """DD の率を読めない日は両方 null で、戻り値と注文は読めた日と同じ"""
        result_ok, broker_ok = self._run()
        with self.assertLogs("src.trading.execution.entry_gates", level="WARNING"):
            result_ng, broker_ng = self._run(dd=RuntimeError("dd down"))
        record = _read()
        self.assertIsNone(record["dd_ratio"])
        self.assertIsNone(record["dd_scale"])
        self.assertTrue(record["risk_gate_allowed"])
        self.assertEqual(result_ng, result_ok)
        self.assertEqual(broker_ng.send_order.call_args_list, broker_ok.send_order.call_args_list)

    def test_gate_failure_day_records_null_and_raises_same_error(self):
        """ゲートの評価が落ちた日は両方 null で、同じ例外を投げる"""
        error = RuntimeError("gate down")
        with self.assertRaises(RuntimeError) as caught:
            self._run(dd=0.1, gate=error)
        self.assertIs(caught.exception, error)
        record = _read()
        self.assertIsNone(record["dd_ratio"])
        self.assertIsNone(record["dd_scale"])
        self.assertEqual(record["sell_orders"], 1)
        self.assertEqual(record["buy_orders"], 0)


if __name__ == "__main__":
    unittest.main()
