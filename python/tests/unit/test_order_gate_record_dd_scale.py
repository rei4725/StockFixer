"""
ユニットテスト: 8:50 の記録に、DD の率と株数を縮める倍率を写す（#3349）

ゲートを評価できた朝は get_current_dd_ratio の値と、それに calc_position_size と同じ
compute_dd_capital_scale と上限を当てた倍率を dd_ratio・dd_scale として stats と
results/orders/<JST の日付>.json に書く。測れなかった朝は None で、ゲートの判定は変えない。
"""

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

from config.trading_policy import MAX_ACCEPTABLE_DRAWDOWN
from src.trading.execution.entry_gates import _GATE_ERROR_REASON, _evaluate_entry_gate
from src.trading.execution.gate_record import save_order_gate_record
from src.trading.execution.stats import _new_stats
from src.trading.risk_manager import RiskManager, compute_dd_capital_scale
from src.trading.types import TradingGateStatus

_NOW = datetime(2026, 12, 15, 8, 50, tzinfo=ZoneInfo("Asia/Tokyo"))
_ALLOWED = TradingGateStatus(is_allowed=True, stop_active=False)
_STOPPED = TradingGateStatus(
    is_allowed=False, stop_active=True, reason_code="daily_loss", reason="日次の損失が上限"
)


class _DdRisk:
    """ゲートと DD の率だけを持つ偽の RiskManager"""

    def __init__(
        self,
        gate: TradingGateStatus = _ALLOWED,
        dd: object = 0.0,
        dd_error: Exception | None = None,
        gate_error: Exception | None = None,
    ) -> None:
        self._gate = gate
        self._dd = dd
        self._dd_error = dd_error
        self._gate_error = gate_error
        self.dd_calls = 0

    def update_peak_balance(self) -> None:
        return None

    def evaluate_trading_gate(self) -> TradingGateStatus:
        if self._gate_error is not None:
            raise self._gate_error
        return self._gate

    def get_current_dd_ratio(self) -> object:
        self.dd_calls += 1
        if self._dd_error is not None:
            raise self._dd_error
        return self._dd


def _risk(fake: object) -> RiskManager:
    return cast(RiskManager, fake)


class TestEvaluateEntryGateDdScale(unittest.TestCase):
    def test_zero_dd_records_ratio_and_full_scale(self):
        stats = _new_stats()
        gate, exc = _evaluate_entry_gate(_risk(_DdRisk(dd=0.0)), stats)
        self.assertIsNone(exc)
        self.assertIs(gate, _ALLOWED)
        self.assertEqual(stats["dd_ratio"], 0.0)
        self.assertEqual(stats["dd_scale"], compute_dd_capital_scale(0.0, MAX_ACCEPTABLE_DRAWDOWN))
        self.assertEqual(stats["dd_scale"], 1.0)

    def test_half_of_max_dd_records_scale_of_risk_manager(self):
        half = MAX_ACCEPTABLE_DRAWDOWN / 2
        stats = _new_stats()
        _evaluate_entry_gate(_risk(_DdRisk(dd=half)), stats)
        self.assertEqual(stats["dd_ratio"], half)
        expected = compute_dd_capital_scale(half, MAX_ACCEPTABLE_DRAWDOWN)
        self.assertEqual(stats["dd_scale"], expected)
        self.assertLess(expected, 1.0)

    def test_stopped_gate_still_records_dd(self):
        """ゲートを評価して不合格の朝も、測れた DD は写す。止めの鍵は今のまま"""
        stats = _new_stats()
        gate, exc = _evaluate_entry_gate(_risk(_DdRisk(gate=_STOPPED, dd=0.05)), stats)
        self.assertIsNone(exc)
        self.assertIs(gate, _STOPPED)
        self.assertTrue(stats["trading_stopped"])
        self.assertEqual(stats["reason_code"], "daily_loss")
        self.assertEqual(stats["dd_ratio"], 0.05)

    def test_dd_error_is_none_and_gate_unchanged(self):
        fake = _DdRisk(dd_error=RuntimeError("dd down"))
        stats = _new_stats()
        with self.assertLogs("src.trading.execution.entry_gates", level="WARNING"):
            gate, exc = _evaluate_entry_gate(_risk(fake), stats)
        self.assertIsNone(exc)
        self.assertIs(gate, _ALLOWED)
        self.assertTrue(gate.is_allowed)
        self.assertEqual(fake.dd_calls, 1)
        self.assertIsNone(stats["dd_ratio"])
        self.assertIsNone(stats["dd_scale"])
        self.assertFalse(stats["trading_stopped"])

    def test_gate_error_is_none_and_dd_not_read(self):
        err = ValueError("gate")
        fake = _DdRisk(gate_error=err)
        stats = _new_stats()
        gate, exc = _evaluate_entry_gate(_risk(fake), stats)
        self.assertIs(exc, err)
        self.assertFalse(gate.is_allowed)
        self.assertEqual(gate.reason, _GATE_ERROR_REASON)
        self.assertEqual(fake.dd_calls, 0)
        self.assertIsNone(stats["dd_ratio"])
        self.assertIsNone(stats["dd_scale"])

    def test_non_number_is_none(self):
        """MagicMock など数でない値は None にする"""
        for value in (MagicMock(), None, True, "0.1"):
            with self.subTest(value=value):
                stats = _new_stats()
                gate, exc = _evaluate_entry_gate(_risk(_DdRisk(dd=value)), stats)
                self.assertIsNone(exc)
                self.assertIs(gate, _ALLOWED)
                self.assertIsNone(stats["dd_ratio"])
                self.assertIsNone(stats["dd_scale"])

    def test_risk_without_dd_method_is_none(self):
        """get_current_dd_ratio を持たない偽のものも、判定を変えず None にする"""
        fake = MagicMock(spec=["update_peak_balance", "evaluate_trading_gate"])
        fake.evaluate_trading_gate.return_value = _ALLOWED
        stats = _new_stats()
        with self.assertLogs("src.trading.execution.entry_gates", level="WARNING"):
            gate, exc = _evaluate_entry_gate(_risk(fake), stats)
        self.assertIsNone(exc)
        self.assertIs(gate, _ALLOWED)
        self.assertIsNone(stats["dd_ratio"])
        self.assertIsNone(stats["dd_scale"])


class TestOrderGateRecordDdScale(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "orders" / "2026-12-15.json"
        for target, value in (("get_results_dir", tmp.name), ("now_jst", _NOW)):
            started = patch(f"src.trading.execution.gate_record.{target}", return_value=value)
            started.start()
            self.addCleanup(started.stop)

    def _record(self, stats):
        self.assertEqual(save_order_gate_record(stats, market="jp", mode="paper"), str(self.dest))
        return json.loads(self.dest.read_text(encoding="utf-8"))

    def test_measured_day_writes_ratio_and_scale(self):
        half = MAX_ACCEPTABLE_DRAWDOWN / 2
        stats = _new_stats()
        _evaluate_entry_gate(_risk(_DdRisk(dd=half)), stats)
        record = self._record(stats)
        self.assertEqual(record["dd_ratio"], half)
        self.assertEqual(
            record["dd_scale"], compute_dd_capital_scale(half, MAX_ACCEPTABLE_DRAWDOWN)
        )

    def test_unmeasured_day_writes_null(self):
        stats = _new_stats()
        _evaluate_entry_gate(_risk(_DdRisk(gate_error=RuntimeError("gate"))), stats)
        record = self._record(stats)
        self.assertIn("dd_ratio", record)
        self.assertIn("dd_scale", record)
        self.assertIsNone(record["dd_ratio"])
        self.assertIsNone(record["dd_scale"])


if __name__ == "__main__":
    unittest.main()
