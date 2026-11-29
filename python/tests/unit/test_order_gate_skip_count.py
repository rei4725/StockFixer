"""
ユニットテスト: 8:50 の発注で新規を止めた朝も、閾値を超えた買いの候補を数える（#2248）

リスク・相関のゲートで新規を止めた朝、保有・約定待ち・空売り中を除いた
multi_horizon_score >= effective_buy_threshold の行を、16:30 と同じ鍵
（risk_gate・correlation_gate）で skip_reasons と skipped に入れる。注文は出さない。
"""

import unittest

import pandas as pd
from tests.unit import test_order_gate_record as base

from src.trading.brokers.base import OrderSide

_ALLOWED = base._ALLOWED
_CORR_BLOCKED = base._CORR_BLOCKED
_CORR_OK = base._CORR_OK
_LOSS_LIMIT = base._LOSS_LIMIT
_BUY_SYMBOLS = ("7200", "7201", "7202")


def _frame():
    """保有の 9000 は売り、ほかの3銘柄は買いの閾値を超える"""
    rows = [("9000", -0.03)] + [(s, 0.03) for s in _BUY_SYMBOLS]
    return pd.DataFrame(
        [
            {
                "market": "jp",
                "symbol": symbol,
                "predicted_at": "20261028_083000",
                "current_price": 1000.0,
                "diff_ratio": diff,
                "confidence_ratio": 1.0,
            }
            for symbol, diff in rows
        ]
    )


class TestOrderGateSkipCount(unittest.TestCase):
    # 回し方は test_order_gate_record と同じものを借りる（その試験は二度流さない）
    _run = base.TestOrderGateRecord._run
    _read = staticmethod(base.TestOrderGateRecord._read)
    _sent = staticmethod(base.TestOrderGateRecord._sent)

    def test_correlation_blocked_counts_candidates(self):
        """相関ゲートで止めた朝は、買いの候補 N 件を correlation_gate に数える"""
        stats, broker = self._run(_ALLOWED, _CORR_BLOCKED, predictions=_frame())
        record = self._read()
        self.assertEqual(record["skip_reasons"].get("correlation_gate"), len(_BUY_SYMBOLS))
        self.assertGreaterEqual(record["skipped"], len(_BUY_SYMBOLS))
        self.assertEqual(record["skipped"], sum(record["skip_reasons"].values()))
        self.assertEqual(record["buy_orders"], 0)
        self.assertNotIn(OrderSide.BUY, [side for _, side in self._sent(broker)])
        self.assertEqual(record["enc"], 1.2)

    def test_risk_gate_blocked_counts_candidates(self):
        """リスクのゲートで止めた朝は、買いの候補を risk_gate に数える"""
        stats, broker = self._run(_LOSS_LIMIT, _CORR_OK, predictions=_frame())
        record = self._read()
        self.assertEqual(record["skip_reasons"].get("risk_gate"), len(_BUY_SYMBOLS))
        self.assertNotIn("correlation_gate", record["skip_reasons"])
        self.assertGreaterEqual(record["skipped"], len(_BUY_SYMBOLS))
        self.assertEqual(record["buy_orders"], 0)
        self.assertEqual(record["daily_loss"], 30_500.0)

    def test_allowed_morning_does_not_count_gate(self):
        """ゲートが通った朝は、ゲートの鍵に数えず注文を出す"""
        stats, broker = self._run(_ALLOWED, _CORR_OK, predictions=_frame())
        record = self._read()
        self.assertNotIn("correlation_gate", record["skip_reasons"])
        self.assertNotIn("risk_gate", record["skip_reasons"])
        self.assertEqual(record["buy_orders"], len(_BUY_SYMBOLS))
