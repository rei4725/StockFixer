"""ユニットテスト: 16:30 の相関ゲートを、新規買いの候補を1件足すごとに測り直す（#3845）

8:50 の道（#3599）と同じく、残る保有（手放す保有を外した集合）とこの回に買った銘柄に
候補を足して測り直し、線を割る候補だけ correlation_gate で飛ばして stopped_buy_symbols に
行を残す。断られた買いは次の候補の測り直しに数えない。
"""

import unittest
from unittest.mock import MagicMock, patch

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import BrokerBase, OrderSide
from src.trading.execution.pending import PendingExits
from src.trading.rule_execution import execute_rule_paper_trades

_PRICE = 500.0
# 1001 と 1002 は同じ値動き、1003 と保有の 2000 はどれとも相関が無い
_SAME_MOVES = {"1001", "1002"}


def _long(symbol: str) -> dict:
    return {"symbol": symbol, "qty": 100, "avg_price": 1000.0, "current_price": 1000.0}


def _broker(positions: list[dict], *, rejected: frozenset[str] = frozenset()):
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "paper"
    broker.get_positions.return_value = positions
    broker.get_short_positions = MagicMock(return_value=[])

    def send(symbol, side, qty, order_type):
        if symbol.replace(".T", "") in rejected:
            return {"order_id": None, "status": "rejected"}
        return {"order_id": f"ord-{symbol}", "status": "pending"}

    broker.send_order.side_effect = send
    return broker


def _corr(symbols, market, **_kwargs):
    # 同じ値動きの2件がそろうと線を割る相関ゲート
    blocked = _SAME_MOVES <= set(symbols)
    return MagicMock(
        is_allowed=not blocked,
        reason="ENC閾値未満" if blocked else None,
        enc=None,
        avg_correlation=None,
        n_symbols=len(symbols),
        symbols=list(symbols),
    )


class TestRuleCorrelationGatePerCandidate(unittest.TestCase):
    def _run(self, broker):
        signals = [
            {"symbol": "1001", "signal": 1, "price": _PRICE},
            {"symbol": "1002", "signal": 1, "price": _PRICE},
            {"symbol": "1003", "signal": 1, "price": _PRICE},
        ]
        risk = MagicMock()
        risk.evaluate_trading_gate.return_value = MagicMock(is_allowed=True, reason=None)
        risk.calc_position_size.return_value = 100
        corr = MagicMock(side_effect=_corr)
        saved: list = []
        with (
            patch("src.trading.rule_execution._load_pending_exits", return_value=PendingExits()),
            patch("src.trading.rule_execution.RiskManager", return_value=risk),
            patch("src.trading.rule_execution.evaluate_correlation_gate", corr),
            patch("src.trading.rule_execution.get_symbol_sector", side_effect=lambda m, s: s),
            patch("src.trading.rule_execution.MAX_POSITIONS", 10),
            patch("src.trading.rule_execution.MAX_SECTOR_POSITIONS", 10),
            patch("src.trading.rule_execution.MAX_ORDERS_PER_RUN", 10),
            patch(
                "src.trading.rule_execution.get_ticker",
                side_effect=lambda market, symbol: f"{symbol}.T",
            ),
            patch("src.trading.execution.horizon_held._read_due_codes", return_value=set()),
            patch("src.trading.rule_execution._get_pending_buy_symbols", return_value=set()),
            patch("src.trading.rule_execution._get_rule_buy_symbols_placed_today", return_value=[]),
            patch(
                "src.trading.rule_execution.save_rule_gate_record",
                side_effect=lambda record, **_: saved.append(record),
            ),
        ):
            result = execute_rule_paper_trades(
                signals,
                "jp",
                trade_diff_sink=InMemoryTradeDiffSink(),
                broker=broker,
                record_gate=True,
            )
        return result, saved[0], corr

    def _bought(self, broker) -> list[str]:
        return [
            c.kwargs["symbol"]
            for c in broker.send_order.call_args_list
            if c.kwargs["side"] == OrderSide.BUY
        ]

    def _assert_second_correlated_skipped(self, broker):
        result, record, _corr_mock = self._run(broker)

        self.assertEqual(self._bought(broker), ["1001.T", "1003.T"])
        self.assertEqual(result["buy_orders"], 2)
        self.assertEqual(result["skip_reasons"], {"correlation_gate": 1})
        self.assertEqual(
            record.stopped_buy_symbols, [{"symbol": "1002", "reason": "correlation_gate"}]
        )
        self.assertEqual(record.placed_buy_symbols and len(record.placed_buy_symbols), 2)

    def test_no_holdings_skips_only_second_correlated_candidate(self):
        self._assert_second_correlated_skipped(_broker([]))

    def test_one_holding_skips_only_second_correlated_candidate(self):
        broker = _broker([_long("2000")])
        self._assert_second_correlated_skipped(broker)

    def test_remeasure_counts_kept_holdings_and_bought_symbols(self):
        broker = _broker([_long("2000")])
        _result, _record, corr = self._run(broker)

        measured = [c.args[0] for c in corr.call_args_list]
        self.assertEqual(
            measured,
            [["2000"], ["1001", "2000"], ["1001", "1002", "2000"], ["1001", "1003", "2000"]],
        )

    def test_rejected_buy_is_not_counted_in_remeasure(self):
        broker = _broker([], rejected=frozenset({"1001"}))
        result, record, corr = self._run(broker)

        self.assertEqual(self._bought(broker), ["1001.T", "1002.T", "1003.T"])
        self.assertEqual(result["buy_orders"], 2)
        self.assertEqual(result["errors"], 1)
        self.assertNotIn("correlation_gate", result["skip_reasons"])
        self.assertEqual(record.stopped_buy_symbols, [])
        measured = [c.args[0] for c in corr.call_args_list]
        self.assertNotIn("1001", [s for syms in measured for s in syms])


if __name__ == "__main__":
    unittest.main()
