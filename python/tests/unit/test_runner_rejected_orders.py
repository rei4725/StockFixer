"""ユニットテスト: 8:50 の4つの送りで、断られた注文を発注と数えない（#2297）

予想の売り・新規買い・SHORT_COVER・新規の空売りで、send_order が断りを答えで返したら、
発注の数・回転・保有の数に入れず、errors に1つ足し、断られた銘柄を stats に残す。
"""

import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

from src.infrastructure.in_memory import (
    InMemoryOrderRunSink,
    InMemoryPredictionRepository,
    InMemoryTradeDiffSink,
)
from src.trading.brokers.base import BrokerBase, OrderSide, OrderType
from src.trading.execution import run_daily_orders
from src.trading.types import CorrelationGateResult, TradingGateStatus

_GATE = TradingGateStatus(
    is_allowed=True,
    stop_active=False,
    reason_code=None,
    reason=None,
    daily_loss=0.0,
    daily_loss_limit=None,
)
_CORR = CorrelationGateResult(
    is_allowed=True, enc=5.0, enc_threshold=2.0, avg_correlation=0.1, n_symbols=1
)
_REJECTED = {"order_id": None, "status": "rejected", "reason_code": "x", "message": "断り"}
_ACCEPTED = {"order_id": "ord-2297", "status": "accepted"}
_PENDING = {"order_id": "ord-2297", "status": "pending"}


def _row(symbol: str, diff_ratio: float) -> dict:
    return {
        "market": "jp",
        "symbol": symbol,
        "current_price": 1000.0,
        "diff_ratio": diff_ratio,
        "confidence_ratio": 1.0,
    }


def _broker(positions=None, short_positions=None) -> MagicMock:
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "paper"
    broker.get_balance.return_value = 1_000_000.0
    broker.get_positions.return_value = positions or []
    broker.get_short_positions.return_value = short_positions or []
    broker.send_order.return_value = _PENDING
    return broker


def _long(symbol: str) -> dict:
    return {"symbol": symbol, "qty": 100, "avg_price": 1000.0, "current_price": 1000.0}


def _short(symbol: str) -> dict:
    return {"symbol": symbol, "qty": 100, "avg_short_price": 1000.0, "current_price": 1000.0}


class _RunnerCase(unittest.TestCase):
    def _run(self, broker, predictions, *, short_side=False, max_positions=10):
        repo = InMemoryPredictionRepository()
        patches = [
            patch.object(repo, "get_latest_by_market", return_value=predictions),
            patch("src.trading.execution.runner._record_order"),
            patch(
                "src.trading.execution.runner._choose_order_params",
                return_value=(OrderType.MARKET, 0.0, "market", "open"),
            ),
            patch("src.trading.execution.RiskManager.update_peak_balance"),
            patch("src.trading.execution.RiskManager.evaluate_trading_gate", return_value=_GATE),
            patch("src.trading.execution.RiskManager.calc_position_size", return_value=100),
            patch("src.trading.execution.runner.evaluate_correlation_gate", return_value=_CORR),
            patch("src.trading.execution.sl_tp.RiskManager"),
            patch(
                "src.trading.execution.selection.get_symbol_sector",
                side_effect=lambda market, symbol: f"UNKNOWN:{market}:{symbol}",
            ),
            patch("src.trading.execution.runner.ENABLE_SHORT_SIDE", short_side),
            patch("src.trading.execution.runner.MAX_POSITIONS", max_positions),
            patch("src.trading.execution.runner._load_pending_exits"),
            patch("src.trading.execution.runner._get_pending_buy_symbols", return_value=set()),
            patch("src.trading.execution.runner._load_exit_model", return_value=None),
        ]
        for p in patches:
            mock = p.start()
            self.addCleanup(p.stop)
            if p.attribute == "RiskManager":
                mock.return_value.check_sl_tp.return_value = (False, False, "")
            if p.attribute == "_load_pending_exits":
                mock.return_value.has.return_value = False
        return run_daily_orders(
            broker,
            order_run_sink=InMemoryOrderRunSink(),
            trade_diff_sink=InMemoryTradeDiffSink(),
            prediction_repo=repo,
            market="jp",
            mode="paper",
        )

    @staticmethod
    def _sent(broker: MagicMock) -> list[tuple[str, OrderSide]]:
        return [(c.args[0], c.args[1]) for c in broker.send_order.call_args_list]


class TestRejectedSellAndBuy(_RunnerCase):
    def test_rejected_sell_is_not_counted(self):
        broker = _broker(positions=[_long("7203")])
        broker.send_order.return_value = _REJECTED

        stats = self._run(broker, pd.DataFrame([_row("7203", -0.05)]))

        self.assertEqual(self._sent(broker), [("7203", OrderSide.SELL)])
        self.assertEqual(stats["sell_orders"], 0)
        self.assertEqual(stats["total_turnover"], 0.0)
        self.assertEqual(stats["errors"], 1)
        self.assertEqual(stats["order_rejected_symbols"], ["7203"])
        self.assertEqual(stats["order_details"], [])

    def test_rejected_buy_is_not_counted(self):
        broker = _broker()
        broker.send_order.return_value = _REJECTED

        stats = self._run(broker, pd.DataFrame([_row("7000", 0.05)]))

        self.assertEqual(self._sent(broker), [("7000", OrderSide.BUY)])
        self.assertEqual(stats["buy_orders"], 0)
        self.assertEqual(stats["total_turnover"], 0.0)
        self.assertEqual(stats["errors"], 1)
        self.assertEqual(stats["order_rejected_symbols"], ["7000"])

    def test_rejected_buy_does_not_use_max_positions_slot(self):
        broker = _broker()
        broker.send_order.side_effect = [_REJECTED, _PENDING]
        predictions = pd.DataFrame([_row("7000", 0.06), _row("8000", 0.05)])

        stats = self._run(broker, predictions, max_positions=1)

        self.assertEqual(self._sent(broker), [("7000", OrderSide.BUY), ("8000", OrderSide.BUY)])
        self.assertEqual(stats["buy_orders"], 1)
        self.assertEqual(stats["skip_reasons"].get("max_positions", 0), 0)
        self.assertEqual(stats["errors"], 1)
        self.assertEqual(stats["order_rejected_symbols"], ["7000"])

    def test_pending_and_accepted_are_counted(self):
        broker = _broker(positions=[_long("7203")])
        broker.send_order.side_effect = [_ACCEPTED, _PENDING]
        predictions = pd.DataFrame([_row("7203", -0.05), _row("7000", 0.05)])

        stats = self._run(broker, predictions)

        self.assertEqual(stats["sell_orders"], 1)
        self.assertEqual(stats["buy_orders"], 1)
        self.assertEqual(stats["total_turnover"], 200_000.0)
        self.assertEqual(stats["errors"], 0)
        self.assertEqual(stats["order_rejected_symbols"], [])


class TestRejectedShortSide(_RunnerCase):
    def test_rejected_short_cover_is_not_counted(self):
        broker = _broker(short_positions=[_short("6758")])
        broker.send_order.return_value = _REJECTED

        stats = self._run(broker, pd.DataFrame([_row("6758", 0.05)]), short_side=True)

        self.assertEqual(self._sent(broker), [("6758", OrderSide.SHORT_COVER)])
        self.assertEqual(stats["short_orders"], 0)
        self.assertEqual(stats["total_turnover"], 0.0)
        self.assertEqual(stats["errors"], 1)
        self.assertEqual(stats["order_rejected_symbols"], ["6758"])

    def test_rejected_short_entry_is_not_counted_and_frees_slot(self):
        broker = _broker()
        broker.send_order.side_effect = [_REJECTED, _PENDING]
        predictions = pd.DataFrame([_row("8306", -0.06), _row("4063", -0.05)])

        stats = self._run(broker, predictions, short_side=True, max_positions=1)

        self.assertEqual(self._sent(broker), [("8306", OrderSide.SHORT), ("4063", OrderSide.SHORT)])
        self.assertEqual(stats["short_orders"], 1)
        self.assertEqual(stats["total_turnover"], 100_000.0)
        self.assertEqual(stats["errors"], 1)
        self.assertEqual(stats["order_rejected_symbols"], ["8306"])


if __name__ == "__main__":
    unittest.main()
