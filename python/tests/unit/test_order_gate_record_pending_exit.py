"""
ユニットテスト: 8:50 の道で約定待ちの決済のため飛ばした銘柄を記録に写す（#2888）

SL/TP・予想の売りシグナル・SHORT_COVER の3つの道で、同じ銘柄に約定待ちの決済があると
決済を出さずに飛ばす。その銘柄を道の名前（step）つきで results/orders/<日付>.json の
pending_exit_skipped_symbols と pending_exit_skipped_count に写す。判定と発注は変えない。
"""

import unittest
from unittest.mock import MagicMock, patch

import pandas as pd
from tests.unit import test_order_gate_record as base
from tests.unit.test_order_gate_record import _ALLOWED, _CORR_OK, _HELD, _make_broker

from src.trading.brokers.base import BrokerError, OrderSide
from src.trading.execution.pending import PendingExits

_SHORT = {
    "symbol": "7200",
    "qty": 100,
    "avg_short_price": 1000.0,
    "current_price": 1000.0,
    "unrealized_pnl": 0.0,
}


def _pending(sells=(), covers=()):
    pending = PendingExits(sells=frozenset(sells), covers=frozenset(covers))
    return (
        patch("src.trading.execution.sl_tp._load_pending_exits", return_value=pending),
        patch("src.trading.execution.runner._load_pending_exits", return_value=pending),
    )


class TestPendingExitSkippedRecord(unittest.TestCase):
    """8:50 の記録のテスト（#1511）の流し方を使い回す。そちらのテストはここで流さない。"""

    _run = base.TestOrderGateRecord._run
    _read = staticmethod(base.TestOrderGateRecord._read)
    _sent = staticmethod(base.TestOrderGateRecord._sent)

    def test_sl_tp_and_sell_skips_are_recorded_with_step(self):
        """SL が発動したが約定待ちの SELL がある保有は、sl_tp と sell の行で記録に入る"""
        stats, broker = self._run(
            _ALLOWED, _CORR_OK, extra_patches=_pending(sells={"9000"}), stop_hit=True
        )
        record = self._read()
        rows = [
            {"symbol": "9000", "step": "sl_tp"},
            {"symbol": "9000", "step": "sell"},
        ]
        self.assertEqual(record["pending_exit_skipped_symbols"], rows)
        self.assertEqual(record["pending_exit_skipped_count"], 2)
        self.assertNotIn(("9000", OrderSide.SELL), self._sent(broker))
        self.assertEqual(record["sell_orders"], 0)

    def test_sl_tp_skip_on_exits_only_day(self):
        """予想の無い SL/TP だけの朝も、sl_tp の行だけが入る"""
        self._run(
            _ALLOWED,
            _CORR_OK,
            extra_patches=_pending(sells={"9000"}),
            predictions=pd.DataFrame(),
            stop_hit=True,
        )
        record = self._read()
        self.assertEqual(
            record["pending_exit_skipped_symbols"], [{"symbol": "9000", "step": "sl_tp"}]
        )
        self.assertEqual(record["pending_exit_skipped_count"], 1)

    def test_sell_signal_skip_without_sl_tp(self):
        """SL/TP が発動しない朝の予想の売りの飛ばしは、sell の行だけが入る"""
        self._run(_ALLOWED, _CORR_OK, extra_patches=_pending(sells={"9000"}))
        record = self._read()
        self.assertEqual(
            record["pending_exit_skipped_symbols"], [{"symbol": "9000", "step": "sell"}]
        )
        self.assertEqual(record["pending_exit_skipped_count"], 1)

    def test_short_cover_skip_is_recorded(self):
        """約定待ちの SHORT_COVER がある空売りに買いシグナルが出た朝は、short_cover の行が入る"""
        broker = _make_broker(positions=(_HELD,))
        broker.get_short_positions = MagicMock(return_value=[dict(_SHORT)])
        short_side = patch("src.trading.execution.runner.ENABLE_SHORT_SIDE", True)
        self._run(
            _ALLOWED,
            _CORR_OK,
            extra_patches=(short_side, *_pending(covers={"7200"})),
            broker=broker,
        )
        record = self._read()
        self.assertEqual(
            record["pending_exit_skipped_symbols"], [{"symbol": "7200", "step": "short_cover"}]
        )
        self.assertEqual(record["pending_exit_skipped_count"], 1)
        self.assertNotIn(("7200", OrderSide.SHORT_COVER), self._sent(broker))

    def test_no_pending_records_empty_list_and_zero(self):
        """走査に入って飛ばしが無い朝は、空の一覧と 0 が入る"""
        for predictions in (None, pd.DataFrame()):
            with self.subTest(exits_only=predictions is not None):
                self._run(_ALLOWED, _CORR_OK, predictions=predictions, extra_patches=_pending())
                record = self._read()
                self.assertEqual(record["pending_exit_skipped_symbols"], [])
                self.assertEqual(record["pending_exit_skipped_count"], 0)

    def test_token_error_morning_records_null(self):
        """トークンの不備で走査に入らなかった朝は、一覧と数を null にする"""
        broker = _make_broker()
        broker.get_token.side_effect = BrokerError("token down")
        self._run(_ALLOWED, _CORR_OK, broker=broker)
        record = self._read()
        self.assertIsNone(record["pending_exit_skipped_symbols"])
        self.assertIsNone(record["pending_exit_skipped_count"])

    def test_counts_and_existing_keys_do_not_change(self):
        """飛ばしを積んでも、発注の数・skipped・errors・skip_reasons は変わらない"""
        stats, broker = self._run(_ALLOWED, _CORR_OK, extra_patches=_pending(sells={"9000"}))
        record = self._read()
        self.assertEqual(self._sent(broker), [("7200", OrderSide.BUY)])
        self.assertEqual(record["sell_orders"], 0)
        self.assertEqual(record["buy_orders"], 1)
        self.assertEqual(record["skipped"], 0)
        self.assertEqual(record["errors"], 0)
        self.assertEqual(record["skip_reasons"], {})
        self.assertEqual(
            stats["pending_exit_skipped_symbols"], [{"symbol": "9000", "step": "sell"}]
        )


if __name__ == "__main__":
    unittest.main()
