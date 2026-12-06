"""
ユニットテスト: 8:50 の道の相関ゲートを、同じ回の SL/TP と売りシグナルの決済の後に測る（#2396）

この回に全株の売りを出して断られなかった銘柄は、相関ゲートに数えない。
断られた売りの銘柄は今までどおり数える。SL/TP の手順が落ちた朝は今までどおり新規を出さない。
"""

import unittest
from unittest.mock import MagicMock, patch

import pandas as pd
from tests.unit.test_order_corr_gate_pending import _make_broker, _row, _run, _sent

from src.trading.brokers.base import OrderSide
from src.trading.types import CorrelationGateResult


def _gate_by_count(symbols, market, window, enc_threshold):
    """2銘柄以上は ENC=1.85 で止め、1銘柄以下は通す（12-01 の朝の形）"""
    n = len(symbols)
    blocked = n >= 2
    return CorrelationGateResult(
        is_allowed=not blocked,
        enc=1.85 if blocked else float(n),
        enc_threshold=enc_threshold,
        avg_correlation=0.08 if blocked else 0.0,
        n_symbols=n,
        symbols=tuple(symbols),
        reason="ENC閾値未満" if blocked else None,
    )


_POSITIONS = [
    # 7211 は SL に当たる（-10%）、9001 は動かない
    {"symbol": "7211", "qty": 300, "avg_price": 1000.0, "current_price": 900.0},
    {"symbol": "9001", "qty": 100, "avg_price": 1000.0, "current_price": 1000.0},
]


class TestCorrelationGateAfterSells(unittest.TestCase):
    def test_sl_sold_symbol_not_counted(self):
        """保有2銘柄のうち1銘柄を SL で売った朝は、残り1銘柄で判定して新規買いを出す"""
        broker = _make_broker([dict(p) for p in _POSITIONS])
        gate = MagicMock(side_effect=_gate_by_count)
        stats = _run(
            broker,
            pd.DataFrame([_row("7200", 0.03)]),
            patch("src.trading.execution.runner.evaluate_correlation_gate", gate),
        )
        self.assertEqual(gate.call_args.args[0], ["9001"])
        self.assertIn(("7211", OrderSide.SELL), _sent(broker))
        self.assertIn(("7200", OrderSide.BUY), _sent(broker))
        self.assertFalse(stats["correlation_blocked"])
        self.assertEqual(stats["correlation_n_symbols"], 1)
        self.assertEqual(stats["n_held_symbols"], 2)

    def test_sell_signal_sold_symbol_not_counted(self):
        """売りシグナルで全株を売った銘柄も数えない"""
        positions = [
            {"symbol": "9000", "qty": 100, "avg_price": 1000.0, "current_price": 1000.0},
            {"symbol": "9001", "qty": 100, "avg_price": 1000.0, "current_price": 1000.0},
        ]
        broker = _make_broker(positions)
        gate = MagicMock(side_effect=_gate_by_count)
        predictions = pd.DataFrame([_row("9001", -0.03), _row("7200", 0.03)])
        _run(
            broker,
            predictions,
            patch("src.trading.execution.runner.evaluate_correlation_gate", gate),
        )
        self.assertEqual(gate.call_args.args[0], ["9000"])
        self.assertIn(("7200", OrderSide.BUY), _sent(broker))

    def test_rejected_sl_sell_still_counted(self):
        """SL の売りが断られた銘柄は、今までどおり相関ゲートに数える"""
        broker = _make_broker([dict(p) for p in _POSITIONS])
        broker.send_order.return_value = {"order_id": "x", "status": "rejected", "message": "ng"}
        gate = MagicMock(side_effect=_gate_by_count)
        stats = _run(
            broker,
            pd.DataFrame([_row("7200", 0.03)]),
            patch("src.trading.execution.runner.evaluate_correlation_gate", gate),
        )
        self.assertEqual(gate.call_args.args[0], ["7211", "9001"])
        self.assertTrue(stats["correlation_blocked"])
        self.assertEqual(stats["buy_orders"], 0)

    def test_partial_sell_still_counted(self):
        """返済で拘束された分を残して一部だけ売った銘柄は、数えたままにする"""
        positions = [
            {
                "symbol": "7211",
                "qty": 300,
                "locked_qty": 100,
                "avg_price": 1000.0,
                "current_price": 900.0,
            },
            {"symbol": "9001", "qty": 100, "avg_price": 1000.0, "current_price": 1000.0},
        ]
        broker = _make_broker(positions)
        gate = MagicMock(side_effect=_gate_by_count)
        with patch("src.trading.execution.sl_tp.sellable_long_qty", return_value=200):
            _run(
                broker,
                pd.DataFrame([_row("7200", 0.03)]),
                patch("src.trading.execution.runner.evaluate_correlation_gate", gate),
            )
        self.assertEqual(gate.call_args.args[0], ["7211", "9001"])

    def test_sl_tp_error_still_blocks_new(self):
        """SL/TP の手順が落ちた朝は、今までどおり新規を出さずに投げ直す"""
        broker = _make_broker([dict(p) for p in _POSITIONS])
        err = RuntimeError("short read failed")
        broker.get_short_positions = MagicMock(side_effect=err)
        gate = MagicMock(side_effect=_gate_by_count)
        with self.assertRaises(RuntimeError):
            _run(
                broker,
                pd.DataFrame([_row("7200", 0.03)]),
                patch("src.trading.execution.runner.evaluate_correlation_gate", gate),
            )
        self.assertNotIn(("7200", OrderSide.BUY), _sent(broker))


if __name__ == "__main__":
    unittest.main()
