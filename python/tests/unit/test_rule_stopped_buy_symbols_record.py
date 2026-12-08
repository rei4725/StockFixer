"""ユニットテスト: 16:30 のルールの道の記録に、止めた新規買いの銘柄と理由の一覧を写す（#2829）

記録の JSON の stopped_buy_symbols に、手順の手前・空売り中・相関ゲート・業種の枠・保有の上限・
1回の発注の上限で止めた新規買いを、銘柄ごとに symbol と reason（skip_reasons の鍵）で1行ずつ入れ、
stopped_buy_count はその数。reason ごとの数は skip_reasons の同じ鍵の数と一致する。
株数0の新規買いは今までどおり zero_qty_symbols に入れ、この一覧には入れない。
"""

import json
import os
import unittest
from collections import Counter
from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import BrokerBase
from src.trading.rule_execution import execute_rule_paper_trades
from src.utils.data_path_utils import get_results_dir

_NOW = datetime(2026, 12, 8, 16, 30, tzinfo=ZoneInfo("Asia/Tokyo"))


def _broker(positions: list[dict] | None = None) -> MagicMock:
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "mock"
    broker.get_positions.return_value = positions or []
    broker.get_short_positions = MagicMock(return_value=[])
    broker.get_pending_buy_symbols = MagicMock(return_value=set())
    broker.send_order.return_value = {"order_id": "ord-2829", "status": "pending"}
    return broker


def _long(symbol: str) -> dict:
    return {"symbol": symbol, "qty": 100, "avg_price": 100.0, "current_price": 100.0}


def _buys(*symbols: str) -> list[dict]:
    return [{"symbol": s, "signal": 1, "price": 100.0} for s in symbols]


def _read() -> dict:
    path = os.path.join(get_results_dir(), "orders", "rule", "2026-12-08.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class TestRuleStoppedBuySymbolsRecord(unittest.TestCase):
    def _run(
        self,
        signals: list[dict],
        *,
        broker: MagicMock | None = None,
        risk_allowed: bool = True,
        corr_allowed: bool = True,
        max_positions: int = 10,
        max_sector: int = 10,
        sizes: int = 100,
    ):
        risk = MagicMock()
        risk.evaluate_trading_gate.return_value = MagicMock(
            is_allowed=risk_allowed, reason=None if risk_allowed else "日次損失"
        )
        risk.calc_position_size.return_value = sizes
        risk.zero_reason = None
        corr = MagicMock(
            return_value=MagicMock(
                is_allowed=corr_allowed, reason=None if corr_allowed else "ENC閾値未満", enc=None
            )
        )
        with (
            patch("src.trading.rule_execution.RiskManager", return_value=risk),
            patch("src.trading.rule_execution.evaluate_correlation_gate", corr),
            patch("src.trading.rule_execution.get_symbol_sector", return_value="A"),
            patch("src.trading.rule_execution.MAX_POSITIONS", max_positions),
            patch("src.trading.rule_execution.MAX_SECTOR_POSITIONS", max_sector),
            patch("src.trading.rule_execution.MAX_ORDERS_PER_RUN", 10),
            patch(
                "src.trading.rule_execution.get_ticker",
                side_effect=lambda market, symbol: f"{symbol}.T",
            ),
            patch("src.trading.execution.gate_record.now_jst", return_value=_NOW),
        ):
            result = execute_rule_paper_trades(
                signals,
                "jp",
                trade_diff_sink=InMemoryTradeDiffSink(),
                broker=broker or _broker(),
                initial_budget_per_trade=100_000,
                record_gate=True,
            )
        return result, _read()

    def _assert_counts_match(self, record: dict) -> None:
        by_reason = Counter(row["reason"] for row in record["stopped_buy_symbols"])
        for reason, n in by_reason.items():
            self.assertEqual(record["skip_reasons"][reason], n, reason)
        self.assertEqual(record["stopped_buy_count"], len(record["stopped_buy_symbols"]))

    def test_correlation_gate_blocked_lists_every_buy(self):
        result, record = self._run(_buys("1001", "1002"), corr_allowed=False)

        self.assertEqual(
            record["stopped_buy_symbols"],
            [
                {"symbol": "1001", "reason": "correlation_gate"},
                {"symbol": "1002", "reason": "correlation_gate"},
            ],
        )
        self.assertEqual(record["stopped_buy_count"], 2)
        self.assertEqual(result["skip_reasons"], {"correlation_gate": 2})
        self.assertEqual(result["buy_orders"], 0)
        self._assert_counts_match(record)

    def test_risk_gate_blocked_lists_every_buy(self):
        result, record = self._run(_buys("1001", "1002", "1003"), risk_allowed=False)

        self.assertEqual(
            record["stopped_buy_symbols"],
            [{"symbol": s, "reason": "risk_gate"} for s in ("1001", "1002", "1003")],
        )
        self.assertEqual(record["stopped_buy_count"], 3)
        self.assertEqual(result["skip_reasons"], {"risk_gate": 3})
        self._assert_counts_match(record)

    def test_sector_cap_lists_only_dropped_buys(self):
        result, record = self._run(_buys("1001", "1002", "1003"), max_sector=2)

        self.assertEqual(
            record["stopped_buy_symbols"], [{"symbol": "1003", "reason": "sector_cap"}]
        )
        self.assertEqual(record["stopped_buy_count"], 1)
        self.assertEqual(result["buy_orders"], 2)
        self.assertEqual(result["skip_reasons"], {"sector_cap": 1})
        self._assert_counts_match(record)

    def test_max_positions_lists_buys_over_the_limit(self):
        broker = _broker([_long("2000")])
        result, record = self._run(_buys("1001", "1002", "1003"), broker=broker, max_positions=2)

        self.assertEqual(
            record["stopped_buy_symbols"],
            [
                {"symbol": "1002", "reason": "max_positions"},
                {"symbol": "1003", "reason": "max_positions"},
            ],
        )
        self.assertEqual(record["stopped_buy_count"], 2)
        self.assertEqual(result["buy_orders"], 1)
        self.assertEqual(result["skip_reasons"], {"max_positions": 2})
        self._assert_counts_match(record)

    def test_zero_qty_buys_stay_out_of_the_list(self):
        result, record = self._run(_buys("1001"), sizes=0)

        self.assertEqual(record["stopped_buy_symbols"], [])
        self.assertEqual(record["stopped_buy_count"], 0)
        self.assertEqual(record["zero_qty_count"], 1)
        self.assertEqual(result["skipped"], 1)


if __name__ == "__main__":
    unittest.main()
