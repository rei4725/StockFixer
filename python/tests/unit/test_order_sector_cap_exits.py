"""
ユニットテスト: 8:50 の新規買いの業種の枠が、同じ回に全株を売る保有を数えない（#3824）

相関ゲート（#2396・#3816）と同じく、SL/TP・売りシグナルで全株の売りを出し、断られなかった
銘柄を業種の枠の初めの数から外す。売りが断られた・約定待ちの売りで2本目を出さなかった・
返済の拘束で売れる株数が0だった銘柄は、今までどおり数える。
"""

import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

from config.settings import MAX_SECTOR_POSITIONS
from src.trading.brokers.base import OrderSide
from src.trading.execution.pending import PendingExits

from .test_order_corr_gate_pending import _CORR_OK, _make_broker, _row, _run, _sent

# 保有は業種の上限の数だけ同じ業種 S に置き、候補 8000 も S に置く
_HELD = [f"900{i}" for i in range(MAX_SECTOR_POSITIONS)]
_SECTORS = {**{s: "S" for s in _HELD}, "8000": "S"}


def _positions(sl_symbol=None, hold_symbol=None):
    """_HELD の保有。sl_symbol は含み損 10% で SL、hold_symbol は全株が返済の注文で拘束"""
    rows = []
    for s in _HELD:
        row = {"symbol": s, "qty": 100, "avg_price": 1000.0, "current_price": 1000.0}
        if s == sl_symbol:
            row["current_price"] = 900.0
        if s == hold_symbol:
            row["hold_qty"] = 100
        rows.append(row)
    return rows


def _predictions(sell_symbol=None):
    """候補 8000 は買い、sell_symbol は売りシグナル、ほかの保有は動きなし"""
    rows = [_row("8000", 0.03)]
    rows += [_row(s, -0.03 if s == sell_symbol else 0.0) for s in _HELD]
    return pd.DataFrame(rows)


def _sector(market, symbol):
    return _SECTORS.get(symbol, f"U:{symbol}")


class TestSectorCapIgnoresExits(unittest.TestCase):
    def setUp(self):
        # _run は業種を銘柄ごとに別の値にするので、業種の枠を当てる間だけ _SECTORS で引く
        from src.trading.execution import selection

        real = selection._apply_buy_sector_limit

        def apply(*args, **kwargs):
            with patch("src.trading.execution.selection.get_symbol_sector", side_effect=_sector):
                return real(*args, **kwargs)

        apply_patch = patch(
            "src.trading.execution.selection._apply_buy_sector_limit", side_effect=apply
        )
        apply_patch.start()
        self.addCleanup(apply_patch.stop)

    def _check(self, broker, predictions, *extra):
        """相関ゲートは通して 8:50 の回を流し、stats と送った注文を返す"""
        gate = patch(
            "src.trading.execution.runner.evaluate_correlation_gate",
            MagicMock(return_value=_CORR_OK),
        )
        for p in extra:
            p.start()
        try:
            stats = _run(broker, predictions, gate)
        finally:
            for p in extra:
                p.stop()
        return stats, _sent(broker)

    def test_sl_exit_frees_sector_slot(self):
        """SL で全株を売る保有の業種は数えず、同じ業種の 8000 を買う"""
        broker = _make_broker(_positions(sl_symbol=_HELD[0]))
        stats, sent = self._check(broker, _predictions())
        self.assertIn((_HELD[0], OrderSide.SELL), sent)
        self.assertIn(("8000", OrderSide.BUY), sent)
        self.assertNotIn("sector_cap", stats["skip_reasons"])

    def test_sell_signal_exit_frees_sector_slot(self):
        """売りシグナルで全株を売る保有の業種は数えず、同じ業種の 8000 を買う"""
        broker = _make_broker(_positions())
        stats, sent = self._check(broker, _predictions(sell_symbol=_HELD[1]))
        self.assertIn((_HELD[1], OrderSide.SELL), sent)
        self.assertIn(("8000", OrderSide.BUY), sent)
        self.assertNotIn("sector_cap", stats["skip_reasons"])

    def test_no_exit_still_counts_sector(self):
        """売りの無い朝は今までどおり業種の枠で 8000 を落とす"""
        broker = _make_broker(_positions())
        stats, sent = self._check(broker, _predictions())
        self.assertNotIn(("8000", OrderSide.BUY), sent)
        self.assertEqual(stats["skip_reasons"].get("sector_cap"), 1)

    def test_rejected_sell_still_counts_sector(self):
        """売りが断られた保有は業種の枠に数え、8000 を落とす"""
        broker = _make_broker(_positions())

        def send(symbol, side, qty, price=None, order_type=None):
            if side == OrderSide.SELL:
                return {"order_id": "", "status": "rejected"}
            return {"order_id": "test-001", "status": "pending"}

        broker.send_order.side_effect = send
        stats, sent = self._check(broker, _predictions(sell_symbol=_HELD[1]))
        self.assertIn((_HELD[1], OrderSide.SELL), sent)
        self.assertNotIn(("8000", OrderSide.BUY), sent)
        self.assertEqual(stats["skip_reasons"].get("sector_cap"), 1)

    def test_pending_sell_skip_still_counts_sector(self):
        """約定待ちの売りがあり2本目を出さなかった保有は業種の枠に数え、8000 を落とす"""
        broker = _make_broker(_positions())
        pending = patch(
            "src.trading.execution.runner._load_pending_exits",
            return_value=PendingExits(sells=frozenset({_HELD[1]})),
        )
        stats, sent = self._check(broker, _predictions(sell_symbol=_HELD[1]), pending)
        self.assertNotIn((_HELD[1], OrderSide.SELL), sent)
        self.assertNotIn(("8000", OrderSide.BUY), sent)
        self.assertEqual(stats["skip_reasons"].get("sector_cap"), 1)

    def test_pending_market_sell_frees_sector_slot(self):
        """全株に約定待ちの成行 SELL が付いた保有の業種は数えず、同じ業種の 8000 を買う（#3831）"""
        from .test_order_corr_gate_pending_market_sells import _MARKET, _order, _pending_rows

        broker = _make_broker(_positions())
        pending = _pending_rows([_order(_HELD[1], "h1", _MARKET, 100)])
        stats, sent = self._check(broker, _predictions(), pending)
        self.assertIn(("8000", OrderSide.BUY), sent)
        self.assertNotIn("sector_cap", stats["skip_reasons"])

    def test_zero_sellable_qty_still_counts_sector(self):
        """返済の拘束で売れる株数が0だった保有は業種の枠に数え、8000 を落とす"""
        broker = _make_broker(_positions(hold_symbol=_HELD[1]))
        stats, sent = self._check(broker, _predictions(sell_symbol=_HELD[1]))
        self.assertNotIn((_HELD[1], OrderSide.SELL), sent)
        self.assertNotIn(("8000", OrderSide.BUY), sent)
        self.assertEqual(stats["skip_reasons"].get("sector_cap"), 1)

    def test_sl_tp_error_blocks_new_buys(self):
        """SL/TP の手順が落ちた朝は、売りシグナルの売りは出し、新規は出さずに投げ直す"""
        broker = _make_broker(_positions())
        err = RuntimeError("sl_tp down")
        sl_tp = patch("src.trading.execution.runner._check_sl_tp_exits", side_effect=err)
        with self.assertRaises(RuntimeError) as ctx:
            self._check(broker, _predictions(sell_symbol=_HELD[1]), sl_tp)
        self.assertIs(ctx.exception, err)
        sent = _sent(broker)
        self.assertIn((_HELD[1], OrderSide.SELL), sent)
        self.assertNotIn(("8000", OrderSide.BUY), sent)


if __name__ == "__main__":
    unittest.main()
