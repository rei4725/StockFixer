"""ユニットテスト: 16:30 のルールの道で約定待ちのため飛ばした売りを記録に写す（#2900）

保有中の売りシグナルの銘柄に約定待ちの SELL があると、ルールの道は売りを飛ばして
skip_reasons["pending_sell"] に数える。その銘柄を results/orders/rule/<JST の日付>.json の
pending_exit_skipped_symbols に、数を pending_exit_skipped_count に写す（8:50 の道の #2888 と
同じ鍵）。保有を読めなかった日は両方 null。判定・発注・skip_reasons・戻り値は変えない。
"""

import json
import os
import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import BrokerBase, OrderSide, OrderType
from src.trading.rule_execution import execute_rule_paper_trades
from src.trading.types import CorrelationGateResult, TradingGateStatus
from src.utils.data_path_utils import get_results_dir

_NOW = datetime(2026, 12, 9, 16, 30, tzinfo=ZoneInfo("Asia/Tokyo"))
_ALLOWED = TradingGateStatus(is_allowed=True, stop_active=False)
_CORR_OK = CorrelationGateResult(
    is_allowed=True, enc=3.0, enc_threshold=2.0, avg_correlation=0.1, n_symbols=2
)


def _long(symbol: str) -> dict:
    return {"symbol": symbol, "qty": 100, "avg_price": 1000.0, "current_price": 900.0}


def _broker(pending_sells: list[str]) -> MagicMock:
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "mock"
    broker.get_positions.return_value = [_long("9000"), _long("7203"), _long("8001")]
    broker.get_short_positions = MagicMock(return_value=[])
    broker.get_pending_sell_symbols = MagicMock(return_value=pending_sells)
    broker.send_order.return_value = {"order_id": "ord-2900", "status": "pending"}
    return broker


_SIGNALS = [
    {"symbol": "9000", "signal": -1, "price": 900.0},
    {"symbol": "7203", "signal": -1, "price": 900.0},
    {"symbol": "8001", "signal": -1, "price": 900.0},
]


def _read() -> dict:
    path = os.path.join(get_results_dir(), "orders", "rule", "2026-12-09.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class TestRulePendingExitSkippedRecord(unittest.TestCase):
    def _run(self, broker: MagicMock, *, record_gate: bool = True) -> dict:
        risk = MagicMock()
        risk.evaluate_trading_gate.return_value = _ALLOWED
        risk.calc_position_size.return_value = 100
        with (
            patch("src.trading.rule_execution.RiskManager", return_value=risk),
            patch("src.trading.rule_execution.evaluate_correlation_gate", return_value=_CORR_OK),
            patch("src.trading.rule_execution.get_symbol_sector", return_value="sec"),
            patch(
                "src.trading.rule_execution.get_ticker",
                side_effect=lambda market, symbol: f"{symbol}.T",
            ),
            patch("src.trading.execution.gate_record.now_jst", return_value=_NOW),
        ):
            return execute_rule_paper_trades(
                _SIGNALS,
                "jp",
                trade_diff_sink=InMemoryTradeDiffSink(),
                broker=broker,
                record_gate=record_gate,
            )

    @staticmethod
    def _sold(broker: MagicMock) -> list[str]:
        return [c.kwargs["symbol"] for c in broker.send_order.call_args_list]

    def test_pending_sell_symbols_are_recorded(self):
        """約定待ちの SELL がある保有の売りを飛ばした日は、銘柄と数が入る"""
        broker = _broker(["9000", "8001.T"])

        result = self._run(broker)

        record = _read()
        self.assertEqual(record["pending_exit_skipped_symbols"], ["9000", "8001"])
        self.assertEqual(record["pending_exit_skipped_count"], 2)
        self.assertEqual(
            record["pending_exit_skipped_count"], record["skip_reasons"]["pending_sell"]
        )
        # 判定・発注・戻り値は今までどおり
        self.assertEqual(self._sold(broker), ["7203.T"])
        broker.send_order.assert_called_once_with(
            symbol="7203.T", side=OrderSide.SELL, qty=100, order_type=OrderType.MARKET
        )
        self.assertEqual(result["sell_orders"], 1)
        self.assertEqual(result["skipped"], 2)

    def test_no_pending_day_is_empty_and_zero(self):
        """飛ばしの無い日は空の一覧と 0 で、null と分ける"""
        broker = _broker([])

        result = self._run(broker)

        record = _read()
        self.assertEqual(record["pending_exit_skipped_symbols"], [])
        self.assertEqual(record["pending_exit_skipped_count"], 0)
        self.assertNotIn("pending_sell", record["skip_reasons"])
        self.assertEqual(result["sell_orders"], 3)

    def test_positions_unreadable_day_is_null(self):
        """保有を読めなかった日は両方 null"""
        broker = _broker(["9000"])
        broker.get_positions.side_effect = RuntimeError("positions down")

        with self.assertRaisesRegex(RuntimeError, "positions down"):
            self._run(broker)

        record = _read()
        self.assertIsNone(record["pending_exit_skipped_symbols"])
        self.assertIsNone(record["pending_exit_skipped_count"])
        broker.send_order.assert_not_called()


if __name__ == "__main__":
    unittest.main()
