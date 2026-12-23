"""ユニットテスト: 16:30 のルールの道の業種の枠が、同じ回に全株を売る保有を数えない（#3834）

8:50 の道（#3824）と同じく、売りシグナルで全株の売りを出し、断られなかった銘柄（run.exited）を
業種の枠の初めの数から外す。売りが断られた・約定待ちの売りで2本目を出さなかった・
返済の拘束で売れる株数が0だった銘柄は、今までどおり数える。
"""

import unittest
from unittest.mock import MagicMock, patch

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import OrderSide, OrderType
from src.trading.execution.pending import PendingExits
from src.trading.rule_execution import execute_rule_paper_trades

from .test_rule_execution_corr_exits import _PRICE, _broker, _long

# 保有 2000・2001 と候補 1001 を同じ業種 S に置き、業種の上限を 2 にする
_SECTORS = {"2000": "S", "2001": "S", "1001": "S"}
_SIGNALS = [
    {"symbol": "1001", "signal": 1, "price": _PRICE},
    {"symbol": "2000", "signal": -1, "price": _PRICE},
]


def _sector(market, symbol):
    return _SECTORS.get(symbol, f"U:{symbol}")


def _corr_ok(symbols, market, **_kwargs):
    return MagicMock(
        is_allowed=True,
        reason=None,
        enc=None,
        avg_correlation=None,
        n_symbols=len(symbols),
        symbols=list(symbols),
    )


class TestRuleSectorCapIgnoresExits(unittest.TestCase):
    def _run(self, broker, signals, *extra, sector=_sector):
        risk = MagicMock()
        risk.evaluate_trading_gate.return_value = MagicMock(is_allowed=True, reason=None)
        risk.calc_position_size.return_value = 100
        patches = [
            patch("src.trading.rule_execution.RiskManager", return_value=risk),
            patch("src.trading.rule_execution.evaluate_correlation_gate", side_effect=_corr_ok),
            patch("src.trading.rule_execution.get_symbol_sector", side_effect=sector),
            patch("src.trading.rule_execution.MAX_POSITIONS", 10),
            patch("src.trading.rule_execution.MAX_SECTOR_POSITIONS", 2),
            patch("src.trading.rule_execution.MAX_ORDERS_PER_RUN", 10),
            patch(
                "src.trading.rule_execution.get_ticker",
                side_effect=lambda market, symbol: f"{symbol}.T",
            ),
            patch("src.trading.execution.horizon_held._read_due_codes", return_value=set()),
            patch("src.trading.rule_execution.save_rule_gate_record"),
            *extra,
        ]
        for p in patches:
            p.start()
        try:
            return execute_rule_paper_trades(
                signals,
                "jp",
                trade_diff_sink=InMemoryTradeDiffSink(),
                broker=broker,
                record_gate=True,
            )
        finally:
            for p in reversed(patches):
                p.stop()

    def _sent(self, broker) -> list[tuple[str, OrderSide]]:
        return [(c.kwargs["symbol"], c.kwargs["side"]) for c in broker.send_order.call_args_list]

    def test_sell_signal_exit_frees_sector_slot(self):
        """売りシグナルで全株を売る保有の業種は数えず、同じ業種の 1001 を買う"""
        broker = _broker([_long("2000"), _long("2001")])
        result = self._run(broker, _SIGNALS)
        sent = self._sent(broker)
        self.assertIn(("2000.T", OrderSide.SELL), sent)
        self.assertIn(("1001.T", OrderSide.BUY), sent)
        self.assertNotIn("sector_cap", result["skip_reasons"])

    def test_no_exit_still_counts_sector(self):
        """売りの無い回は今までどおり業種の枠で 1001 を落とす"""
        broker = _broker([_long("2000"), _long("2001")])
        result = self._run(broker, _SIGNALS[:1])
        self.assertNotIn(("1001.T", OrderSide.BUY), self._sent(broker))
        self.assertEqual(result["skip_reasons"].get("sector_cap"), 1)

    def test_rejected_sell_still_counts_sector(self):
        """売りが断られた保有は業種の枠に数え、1001 を落とす"""
        broker = _broker([_long("2000"), _long("2001")], rejected={"2000.T"})
        result = self._run(broker, _SIGNALS)
        sent = self._sent(broker)
        self.assertIn(("2000.T", OrderSide.SELL), sent)
        self.assertNotIn(("1001.T", OrderSide.BUY), sent)
        self.assertEqual(result["skip_reasons"].get("sector_cap"), 1)

    def test_pending_sell_skip_still_counts_sector(self):
        """約定待ちの売りがあり2本目を出さなかった保有は業種の枠に数え、1001 を落とす"""
        broker = _broker([_long("2000"), _long("2001")])
        pending = patch(
            "src.trading.rule_execution._load_pending_exits",
            return_value=PendingExits(sells=frozenset({"2000"})),
        )
        no_cancel = patch(
            "src.trading.rule_execution.cancel_unreached_limit_sells", return_value=False
        )
        result = self._run(broker, _SIGNALS, pending, no_cancel)
        sent = self._sent(broker)
        self.assertNotIn(("2000.T", OrderSide.SELL), sent)
        self.assertNotIn(("1001.T", OrderSide.BUY), sent)
        self.assertEqual(result["skip_reasons"].get("pending_sell"), 1)
        self.assertEqual(result["skip_reasons"].get("sector_cap"), 1)

    def test_zero_sellable_qty_still_counts_sector(self):
        """返済の拘束で売れる株数が0だった保有は業種の枠に数え、1001 を落とす"""
        held = {**_long("2000"), "hold_qty": 100}
        broker = _broker([held, _long("2001")])
        result = self._run(broker, _SIGNALS)
        sent = self._sent(broker)
        self.assertNotIn(("2000.T", OrderSide.SELL), sent)
        self.assertNotIn(("1001.T", OrderSide.BUY), sent)
        self.assertEqual(result["skip_reasons"].get("sell_zero_qty"), 1)
        self.assertEqual(result["skip_reasons"].get("sector_cap"), 1)

    def test_buy_step_error_still_sells_then_reraises(self):
        """業種を引く手順が落ちた回は、売りを出してから同じ例外を投げ直す"""
        error = RuntimeError("sector lookup down")
        broker = _broker([_long("2000"), _long("2001")])

        def _fail(market, symbol):
            raise error

        with self.assertRaises(RuntimeError) as caught:
            self._run(broker, _SIGNALS, sector=_fail)
        self.assertIs(caught.exception, error)
        broker.send_order.assert_called_once_with(
            symbol="2000.T", side=OrderSide.SELL, qty=100, order_type=OrderType.MARKET
        )


if __name__ == "__main__":
    unittest.main()
