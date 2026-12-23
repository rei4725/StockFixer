"""ユニットテスト: 16:30 のルールの道の業種の枠が、翌朝に手放す保有を数えない（#3846）

相関ゲート（#3817・#3836）と同じ集合（同じ回の全株の売り・翌朝のホライズン決済・
約定待ちの成行 SELL）を、業種の枠の初めの数から外す。8:50 の道（#3824・#3831、
test_order_sector_cap_exits.py）と同じ形。指値だけ・一部の株だけの約定待ち・紙でない
口座・約定待ちを読めない晩は今までどおり数える。業種の上限の値と保有の上限は変えない。
同じ回の売りシグナルの売りの形は test_rule_execution_sector_cap_exits.py（#3834）にある。
"""

import unittest
from unittest.mock import MagicMock, patch

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import BrokerBase, OrderSide
from src.trading.execution.pending import PendingExits
from src.trading.rule_execution import execute_rule_paper_trades

_PRICE = 500.0
_UNSET = object()
# 保有 2000・2001 と候補 1001 を同じ業種 S に置き、業種の上限を保有の数にする
_HELD = ["2000", "2001"]
_SECTOR_CAP = len(_HELD)


def _long(symbol: str) -> dict:
    return {"symbol": symbol, "qty": 100, "avg_price": 1000.0, "current_price": 1000.0}


def _broker(*, name: str = "paper"):
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = name
    broker.get_positions.return_value = [_long(s) for s in _HELD]
    broker.get_short_positions = MagicMock(return_value=[])
    broker.send_order.side_effect = lambda symbol, side, qty, order_type: {
        "order_id": f"ord-{symbol}",
        "status": "pending",
    }
    return broker


def _corr_ok(symbols, market, **_kwargs):
    # 相関ゲートはいつも通し、業種の枠だけを見る
    return MagicMock(
        is_allowed=True,
        reason=None,
        enc=None,
        avg_correlation=None,
        n_symbols=len(symbols),
        symbols=list(symbols),
    )


def _market_sell(qty: int) -> PendingExits:
    return PendingExits(sells=frozenset({"2000"}), market_sell_qty={"2000": qty})


class TestRuleSectorCapIgnoresExits(unittest.TestCase):
    def _run(self, broker, pending=_UNSET, *, due=frozenset(), signals=None):
        if signals is None:
            signals = [{"symbol": "1001", "signal": 1, "price": _PRICE}]
        risk = MagicMock()
        risk.evaluate_trading_gate.return_value = MagicMock(is_allowed=True, reason=None)
        risk.calc_position_size.return_value = 100
        saved: list = []
        if pending is _UNSET:
            # 約定待ちを読めない晩: paper_orders の読み込みが落ちる
            load = patch(
                "src.trading.execution.pending.db_connection",
                side_effect=RuntimeError("db down"),
            )
        else:
            load = patch("src.trading.rule_execution._load_pending_exits", return_value=pending)
        with (
            load,
            patch("src.trading.rule_execution.RiskManager", return_value=risk),
            patch(
                "src.trading.rule_execution.evaluate_correlation_gate",
                MagicMock(side_effect=_corr_ok),
            ),
            patch("src.trading.rule_execution.get_symbol_sector", side_effect=lambda m, s: "S"),
            patch("src.trading.rule_execution.MAX_POSITIONS", 10),
            patch("src.trading.rule_execution.MAX_SECTOR_POSITIONS", _SECTOR_CAP),
            patch("src.trading.rule_execution.MAX_ORDERS_PER_RUN", 10),
            patch(
                "src.trading.rule_execution.get_ticker",
                side_effect=lambda market, symbol: f"{symbol}.T",
            ),
            patch(
                "src.trading.execution.horizon_held._read_due_codes",
                return_value=set(due),
            ),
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
        return result

    def _bought(self, broker) -> list[str]:
        return [
            c.kwargs["symbol"]
            for c in broker.send_order.call_args_list
            if c.kwargs["side"] == OrderSide.BUY
        ]

    def _assert_frees(self, broker, result):
        self.assertEqual(self._bought(broker), ["1001.T"])
        self.assertNotIn("sector_cap", result["skip_reasons"])
        self.assertEqual(result["buy_orders"], 1)

    def _assert_counted(self, broker, result):
        self.assertEqual(self._bought(broker), [])
        self.assertEqual(result["skip_reasons"], {"sector_cap": 1})

    def test_full_pending_market_sell_frees_sector_slot(self):
        """全株に約定待ちの成行 SELL が付いた紙の保有の業種は数えず、1001 を買う"""
        broker = _broker()
        self._assert_frees(broker, self._run(broker, _market_sell(100)))

    def test_horizon_exit_frees_sector_slot(self):
        """翌朝のホライズン決済に当たる紙の保有の業種は数えず、1001 を買う"""
        broker = _broker()
        result = self._run(broker, PendingExits(), due={"2000"})
        self._assert_frees(broker, result)

    def test_sold_holding_frees_sector_slot(self):
        """同じ回に全株を売る保有の業種は今までどおり数えず、1001 を買う（#3834）"""
        broker = _broker()
        signals = [
            {"symbol": "1001", "signal": 1, "price": _PRICE},
            {"symbol": "2000", "signal": -1, "price": _PRICE},
        ]
        result = self._run(broker, PendingExits(), signals=signals)
        self._assert_frees(broker, result)

    def test_no_exit_still_counts_sector(self):
        """手放す保有の無い晩は今までどおり業種の枠で 1001 を落とす"""
        broker = _broker()
        self._assert_counted(broker, self._run(broker, PendingExits()))

    def test_limit_only_pending_sell_still_counts_sector(self):
        pending = PendingExits(
            sells=frozenset({"2000"}), limit_only_sells={"2000": ("ord-1",)}, market_sell_qty={}
        )
        broker = _broker()
        self._assert_counted(broker, self._run(broker, pending))

    def test_partial_pending_market_sell_still_counts_sector(self):
        broker = _broker()
        self._assert_counted(broker, self._run(broker, _market_sell(50)))

    def test_not_paper_broker_still_counts_sector(self):
        """紙でない口座は約定待ちの成行 SELL もホライズン決済の期限も読まず、数える"""
        broker = _broker(name="account")
        self._assert_counted(broker, self._run(broker, _market_sell(100), due={"2001"}))

    def test_unreadable_pending_still_counts_sector(self):
        broker = _broker()
        self._assert_counted(broker, self._run(broker))


if __name__ == "__main__":
    unittest.main()
