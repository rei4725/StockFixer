"""
ユニットテスト: 8:50 の道で売りシグナルと新規の走査に入らなかった朝の飛ばしの数（#2908）

トークンの失敗・予想が0件・予想か保有を読めない朝は、count_skip を呼ぶ所に届かない。
記録の skip_reasons・skipped・skipped_min_change を null にし、走査して飛ばしが0件の朝と分ける。
16:30 の #2894 と同じ形。stats の値・判定・発注は変えない。
"""

import unittest
from unittest.mock import patch

import pandas as pd
from tests.unit import test_order_gate_record as base
from tests.unit.test_order_gate_record import _ALLOWED, _CORR_OK, _PREDICTIONS, _make_broker

from src.reporting.order_gate_trend import build_order_gate_trend
from src.trading.brokers.base import BrokerError

_KEYS = ("skip_reasons", "skipped", "skipped_min_change")


class TestOrderGateUnscannedNull(unittest.TestCase):
    """8:50 の記録のテスト（#1511）の流し方を使い回す。"""

    _run = base.TestOrderGateRecord._run
    _read = staticmethod(base.TestOrderGateRecord._read)

    def _assert_null(self, record):
        for key in _KEYS:
            self.assertIsNone(record[key], key)

    def test_token_error_morning_records_null(self):
        """トークンの失敗の朝は3つが null、stats は 0 と {} のまま"""
        broker = _make_broker()
        broker.get_token.side_effect = BrokerError("token down")
        stats, _ = self._run(_ALLOWED, _CORR_OK, broker=broker)
        self._assert_null(self._read())
        self.assertEqual(stats["skipped"], 0)
        self.assertEqual(stats["skip_reasons"], {})

    def test_empty_predictions_morning_records_null(self):
        """予想が0件の朝は3つが null"""
        self._run(_ALLOWED, _CORR_OK, predictions=pd.DataFrame())
        self._assert_null(self._read())

    def test_read_failure_morning_records_null(self):
        """予想の読み込みが落ちた朝は3つが null"""
        failing = patch.object(
            _PREDICTIONS, "get_latest_by_market", side_effect=RuntimeError("read down")
        )
        with self.assertRaises(RuntimeError):
            self._run(_ALLOWED, _CORR_OK, extra_patches=(failing,))
        record = self._read()
        self.assertIn("read down", record["entry_error"])
        self._assert_null(record)

    def test_scanned_morning_records_dict_and_numbers(self):
        """走査して飛ばしが0件の朝は {} と 0 のまま"""
        self._run(_ALLOWED, _CORR_OK)
        record = self._read()
        self.assertIsInstance(record["skip_reasons"], dict)
        self.assertIsInstance(record["skipped"], int)
        self.assertIsInstance(record["skipped_min_change"], int)

    def test_sl_tp_failure_after_scan_records_dict(self):
        """走査に入った後に SL/TP が落ちた朝は dict と数のまま"""
        failing = patch(
            "src.trading.execution.runner._check_sl_tp_exits",
            side_effect=RuntimeError("sl tp down"),
        )
        with self.assertRaises(RuntimeError):
            self._run(_ALLOWED, _CORR_OK, extra_patches=(failing,))
        record = self._read()
        self.assertIsInstance(record["skip_reasons"], dict)
        self.assertIsInstance(record["skipped"], int)


def _record(date, **values):
    record = {
        "date": date,
        "route": "order",
        "skip_reasons": {"min_change": 2},
        "skipped": 2,
        "skipped_min_change": 2,
    }
    record.update(values)
    return record


def test_trend_reads_null_skip_counts_as_missing():
    """null の朝の skip_<理由>・skipped・skipped_min_change は欠け、走査した0件の朝は 0"""
    records = [
        _record("2026-12-01"),
        _record("2026-12-02", skip_reasons=None, skipped=None, skipped_min_change=None),
        _record("2026-12-03", skip_reasons={}, skipped=0, skipped_min_change=0),
    ]
    df = build_order_gate_trend(records).set_index("date")
    unscanned = df.loc["2026-12-02"]
    assert pd.isna(unscanned["skip_min_change"])
    assert pd.isna(unscanned["skipped"])
    assert pd.isna(unscanned["skipped_min_change"])
    zero = df.loc["2026-12-03"]
    assert zero["skip_min_change"] == 0
    assert zero["skipped"] == 0
    assert zero["skipped_min_change"] == 0
    assert df.loc["2026-12-01", "skip_min_change"] == 2


if __name__ == "__main__":
    unittest.main()
