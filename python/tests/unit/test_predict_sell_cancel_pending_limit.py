"""ユニットテスト: 8:50 の予想の売りが約定待ちの指値の SELL を取り消して売りを出す（#2981）

前の朝の 8:50 の売りシグナルが出した指値の SELL が届かないと、翌朝の 8:50 にはまだ
約定待ちで、今朝も売りシグナルが出ても飛ばされていた。その指値は直後の 9:05 に失効し、
保有は売り無しで1日残る。紙の口座で約定待ちの SELL が指値だけなら、取り消してから
今日の売りを出す。成行が混じる・紙でない・取り消しが落ちたときは今までどおり飛ばす。
SHORT_COVER の道は変えない。
"""

import unittest
from unittest.mock import MagicMock, patch

from tests.unit import test_order_gate_record as base
from tests.unit.test_order_gate_record import _ALLOWED, _CORR_OK, _HELD, _make_broker

from src.trading.brokers.base import OrderSide
from src.trading.execution.pending import PendingExits

_SHORT = {
    "symbol": "7200",
    "qty": 100,
    "avg_short_price": 1000.0,
    "current_price": 1000.0,
    "unrealized_pnl": 0.0,
}


def _pending(sells=(), covers=(), limit_only=None):
    pending = PendingExits(
        sells=frozenset(sells), covers=frozenset(covers), limit_only_sells=limit_only or {}
    )
    return (
        patch("src.trading.execution.sl_tp._load_pending_exits", return_value=pending),
        patch("src.trading.execution.runner._load_pending_exits", return_value=pending),
    )


class TestPredictSellCancelsPendingLimit(unittest.TestCase):
    """8:50 の記録のテスト（#1511）の流し方を使い回す。"""

    _run = base.TestOrderGateRecord._run
    _sent = staticmethod(base.TestOrderGateRecord._sent)

    def test_limit_only_pending_sell_is_cancelled_and_sell_is_sent(self):
        """約定待ちの SELL が前の朝の指値だけなら、取り消して今日の売りを出す"""
        patches = _pending(sells={"9000"}, limit_only={"9000": ("lim-9000",)})
        stats, broker = self._run(_ALLOWED, _CORR_OK, extra_patches=patches)

        broker.cancel_order.assert_called_once_with("lim-9000")
        self.assertIn(("9000", OrderSide.SELL), self._sent(broker))
        self.assertEqual(stats["pending_exit_skipped_symbols"], [])
        self.assertEqual(stats["sell_orders"], 1)

    def test_market_pending_sell_still_skips(self):
        """成行の SELL が約定待ちの銘柄は、取り消さず sell の行で飛ばす"""
        stats, broker = self._run(_ALLOWED, _CORR_OK, extra_patches=_pending(sells={"9000"}))

        broker.cancel_order.assert_not_called()
        self.assertNotIn(("9000", OrderSide.SELL), self._sent(broker))
        self.assertEqual(
            stats["pending_exit_skipped_symbols"], [{"symbol": "9000", "step": "sell"}]
        )

    def test_non_paper_broker_still_skips(self):
        """紙でない broker は、指値だけの約定待ちでも取り消さず飛ばす"""
        broker = _make_broker()
        broker.broker_name = "other"
        patches = _pending(sells={"9000"}, limit_only={"9000": ("lim-9000",)})
        stats, broker = self._run(_ALLOWED, _CORR_OK, extra_patches=patches, broker=broker)

        broker.cancel_order.assert_not_called()
        self.assertNotIn(("9000", OrderSide.SELL), self._sent(broker))
        self.assertEqual(
            stats["pending_exit_skipped_symbols"], [{"symbol": "9000", "step": "sell"}]
        )

    def test_cancel_error_still_skips(self):
        """取り消しが落ちた銘柄は、売りを出さず sell の行で飛ばす"""
        broker = _make_broker()
        broker.cancel_order.side_effect = RuntimeError("cancel down")
        patches = _pending(sells={"9000"}, limit_only={"9000": ("lim-9000",)})
        stats, broker = self._run(_ALLOWED, _CORR_OK, extra_patches=patches, broker=broker)

        broker.cancel_order.assert_called_once_with("lim-9000")
        self.assertNotIn(("9000", OrderSide.SELL), self._sent(broker))
        self.assertEqual(
            stats["pending_exit_skipped_symbols"], [{"symbol": "9000", "step": "sell"}]
        )

    def test_short_cover_path_is_unchanged(self):
        """約定待ちの SHORT_COVER がある空売りは、指値だけの SELL の印があっても取り消さず飛ばす"""
        broker = _make_broker(positions=(_HELD,))
        broker.get_short_positions = MagicMock(return_value=[dict(_SHORT)])
        short_side = patch("src.trading.execution.runner.ENABLE_SHORT_SIDE", True)
        patches = _pending(covers={"7200"}, limit_only={"7200": ("lim-7200",)})
        stats, broker = self._run(
            _ALLOWED, _CORR_OK, extra_patches=(short_side, *patches), broker=broker
        )

        broker.cancel_order.assert_not_called()
        self.assertNotIn(("7200", OrderSide.SHORT_COVER), self._sent(broker))
        self.assertEqual(
            stats["pending_exit_skipped_symbols"], [{"symbol": "7200", "step": "short_cover"}]
        )


if __name__ == "__main__":
    unittest.main()
