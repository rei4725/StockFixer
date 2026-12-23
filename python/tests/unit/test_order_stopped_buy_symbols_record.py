"""
ユニットテスト: 8:50 の記録が、ゲートで止めた新規買いの銘柄を残す（#3821）

リスクのゲートか相関ゲートで新規買いを止めた候補を、16:30 の記録（#2829）と同じ鍵
stopped_buy_symbols（symbol・reason の行。reason は skip_reasons の鍵）と stopped_buy_count で
書く。相関ゲートが候補ごとに線を割る候補だけ飛ばした分（#3599）も行にする。
走査に入らなかった朝（#2908）は2つとも null。ゲートの判定・skip_reasons の数・発注は変えない。
"""

import unittest
from unittest.mock import patch

import pandas as pd
from tests.unit import test_order_gate_record as base
from tests.unit.test_order_corr_gate_exits_and_candidates import _moves
from tests.unit.test_order_corr_gate_pending import _make_broker, _row, _run
from tests.unit.test_order_gate_skip_count import _frame

from src.trading.brokers.base import BrokerError, OrderSide

_ALLOWED = base._ALLOWED
_CORR_BLOCKED = base._CORR_BLOCKED
_CORR_OK = base._CORR_OK
_LOSS_LIMIT = base._LOSS_LIMIT


def _two_buys():
    """保有の 9000 は売り、7200・7201 の2件が買いの候補"""
    return _frame().iloc[:3].reset_index(drop=True)


class TestOrderStoppedBuySymbolsRecord(unittest.TestCase):
    _run = base.TestOrderGateRecord._run
    _read = staticmethod(base.TestOrderGateRecord._read)
    _sent = staticmethod(base.TestOrderGateRecord._sent)

    def test_correlation_blocked_records_two_rows(self):
        """相関ゲートが不合格で候補2件の朝は、2行・2件で skip_reasons の correlation_gate と同じ数"""
        _, broker = self._run(_ALLOWED, _CORR_BLOCKED, predictions=_two_buys())
        record = self._read()
        self.assertEqual(
            record["stopped_buy_symbols"],
            [
                {"symbol": "7200", "reason": "correlation_gate"},
                {"symbol": "7201", "reason": "correlation_gate"},
            ],
        )
        self.assertEqual(record["stopped_buy_count"], 2)
        self.assertEqual(record["skip_reasons"]["correlation_gate"], 2)
        self.assertNotIn(OrderSide.BUY, [side for _, side in self._sent(broker)])

    def test_risk_gate_rows_use_skip_reason_key(self):
        """リスクのゲートで止めた朝は、行の reason が skip_reasons の鍵と同じ"""
        self._run(_LOSS_LIMIT, _CORR_OK, predictions=_frame())
        record = self._read()
        reasons = {row["reason"] for row in record["stopped_buy_symbols"]}
        self.assertEqual(len(reasons), 1)
        (reason,) = reasons
        self.assertIn(reason, record["skip_reasons"])
        self.assertEqual(record["stopped_buy_count"], record["skip_reasons"][reason])
        self.assertEqual(
            [row["symbol"] for row in record["stopped_buy_symbols"]], ["7200", "7201", "7202"]
        )

    def test_allowed_morning_records_empty(self):
        """ゲートが通った朝は [] と 0"""
        self._run(_ALLOWED, _CORR_OK, predictions=_frame())
        record = self._read()
        self.assertEqual(record["stopped_buy_symbols"], [])
        self.assertEqual(record["stopped_buy_count"], 0)

    def test_unscanned_morning_records_null(self):
        """走査に入らなかった朝（トークンの失敗・予想0件）は null と null"""
        broker = base._make_broker()
        broker.get_token.side_effect = BrokerError("token down")
        self._run(_ALLOWED, _CORR_OK, broker=broker)
        record = self._read()
        self.assertIsNone(record["stopped_buy_symbols"])
        self.assertIsNone(record["stopped_buy_count"])
        self._run(_ALLOWED, _CORR_OK, predictions=pd.DataFrame())
        record = self._read()
        self.assertIsNone(record["stopped_buy_symbols"])
        self.assertIsNone(record["stopped_buy_count"])


class TestPerCandidateCorrelationRows(unittest.TestCase):
    def test_only_skipped_candidate_is_row(self):
        """候補ごとの測り直しで飛ばした 7201 だけが行になる（#3599 の形）"""
        positions = [
            {"symbol": "9001", "qty": 100, "avg_price": 1000.0, "current_price": 1000.0},
            {"symbol": "9002", "qty": 100, "avg_price": 1000.0, "current_price": 1000.0},
        ]
        broker = _make_broker(positions)
        predictions = pd.DataFrame(
            [
                _row("7200", 0.05),
                _row("7201", 0.04),
                _row("8000", 0.03),
                _row("9001", 0.0),
                _row("9002", 0.0),
            ]
        )
        with patch("src.trading.execution.runner.CORRELATION_ENC_THRESHOLD", 3.0):
            stats = _run(
                broker,
                predictions,
                patch("src.trading.correlation_risk._load_recent_returns", side_effect=_moves),
            )
        self.assertEqual(
            stats["stopped_buy_symbols"], [{"symbol": "7201", "reason": "correlation_gate"}]
        )
        self.assertEqual(stats["skip_reasons"].get("correlation_gate"), 1)


if __name__ == "__main__":
    unittest.main()
