"""
ユニットテスト: 8:50 の道の新規にだけ使うゲート（trading/execution/entry_gates.py、#2346）

_int_or_none・_evaluate_entry_gate・_stopped_buy_key・_block_entries を直接呼んで確かめる。
RiskManager は偽のものを使い、DB・口座・ネットワークには触れない。
"""

import unittest
from typing import Any, cast

from config.settings import CORRELATION_ENC_THRESHOLD
from src.trading.execution.entry_gates import (
    _GATE_ERROR_REASON,
    _block_entries,
    _evaluate_entry_gate,
    _int_or_none,
    _stopped_buy_key,
)
from src.trading.execution.stats import OrderExecutionStats, _new_stats
from src.trading.risk_manager import RiskManager
from src.trading.types import TradingGateStatus


class _FakeRisk:
    """update_peak_balance と evaluate_trading_gate だけを持つ偽の RiskManager"""

    def __init__(
        self,
        gate: TradingGateStatus | None = None,
        peak_error: Exception | None = None,
        gate_error: Exception | None = None,
    ) -> None:
        self._gate = gate
        self._peak_error = peak_error
        self._gate_error = gate_error
        self.peak_calls = 0
        self.gate_calls = 0

    def update_peak_balance(self) -> None:
        self.peak_calls += 1
        if self._peak_error is not None:
            raise self._peak_error

    def evaluate_trading_gate(self) -> TradingGateStatus:
        self.gate_calls += 1
        if self._gate_error is not None:
            raise self._gate_error
        assert self._gate is not None
        return self._gate


def _risk(fake: _FakeRisk) -> RiskManager:
    return cast(RiskManager, fake)


class TestIntOrNone(unittest.TestCase):
    def test_int_is_kept(self):
        self.assertEqual(_int_or_none(3), 3)
        self.assertEqual(_int_or_none(0), 0)
        self.assertIs(type(_int_or_none(3)), int)

    def test_bool_is_none(self):
        """bool は int の子だが回数ではないので None にする"""
        self.assertIsNone(_int_or_none(True))
        self.assertIsNone(_int_or_none(False))

    def test_none_is_none(self):
        self.assertIsNone(_int_or_none(None))

    def test_string_is_none(self):
        self.assertIsNone(_int_or_none("3"))
        self.assertIsNone(_int_or_none(""))

    def test_float_is_none(self):
        self.assertIsNone(_int_or_none(3.0))


class TestStoppedBuyKey(unittest.TestCase):
    def _stats(self, params: str | None = None, stale: str | None = None) -> OrderExecutionStats:
        stats = _new_stats()
        stats["params_unreadable_reason"] = params
        stats["stale_prediction_reason"] = stale
        return stats

    def test_entry_error_is_new_buy_step_error(self):
        key = _stopped_buy_key(self._stats(), True, RuntimeError("x"))
        self.assertEqual(key, "new_buy_step_error")

    def test_risk_not_allowed_is_risk_gate(self):
        self.assertEqual(_stopped_buy_key(self._stats(), False, None), "risk_gate")

    def test_params_unreadable(self):
        key = _stopped_buy_key(self._stats(params="読めない"), True, None)
        self.assertEqual(key, "params_unreadable")

    def test_stale_predictions(self):
        key = _stopped_buy_key(self._stats(stale="古い"), True, None)
        self.assertEqual(key, "stale_predictions")

    def test_rest_is_correlation_gate(self):
        self.assertEqual(_stopped_buy_key(self._stats(), True, None), "correlation_gate")

    def test_empty_reason_strings_fall_through(self):
        """空の理由は立っていないと見なし、相関ゲートの鍵になる"""
        key = _stopped_buy_key(self._stats(params="", stale=""), True, None)
        self.assertEqual(key, "correlation_gate")

    def test_all_flags_prefer_step_error(self):
        stats = self._stats(params="読めない", stale="古い")
        key = _stopped_buy_key(stats, False, RuntimeError("x"))
        self.assertEqual(key, "new_buy_step_error")

    def test_step_error_over_risk_gate(self):
        key = _stopped_buy_key(self._stats(), False, RuntimeError("x"))
        self.assertEqual(key, "new_buy_step_error")

    def test_risk_gate_over_params_and_stale(self):
        key = _stopped_buy_key(self._stats(params="読めない", stale="古い"), False, None)
        self.assertEqual(key, "risk_gate")

    def test_params_over_stale(self):
        key = _stopped_buy_key(self._stats(params="読めない", stale="古い"), True, None)
        self.assertEqual(key, "params_unreadable")


class TestEvaluateEntryGate(unittest.TestCase):
    def test_peak_update_error_returns_blocked_gate_and_exception(self):
        err = RuntimeError("peak")
        fake = _FakeRisk(peak_error=err)
        stats = _new_stats()
        gate, exc = _evaluate_entry_gate(_risk(fake), stats)
        self.assertIs(exc, err)
        self.assertFalse(gate.is_allowed)
        self.assertFalse(gate.stop_active)
        self.assertEqual(gate.reason, _GATE_ERROR_REASON)
        self.assertEqual(fake.gate_calls, 0)
        # 評価できなかった朝は連続損失を写さない
        self.assertIsNone(stats["consecutive_losses"])
        self.assertIsNone(stats["consecutive_loss_limit"])
        self.assertFalse(stats["trading_stopped"])

    def test_gate_error_returns_blocked_gate_and_exception(self):
        err = ValueError("gate")
        fake = _FakeRisk(gate_error=err)
        stats = _new_stats()
        gate, exc = _evaluate_entry_gate(_risk(fake), stats)
        self.assertIs(exc, err)
        self.assertFalse(gate.is_allowed)
        self.assertEqual(gate.reason, _GATE_ERROR_REASON)
        self.assertEqual(fake.peak_calls, 1)
        self.assertIsNone(stats["stop_reason"])

    def test_blocked_gate_writes_stop_keys(self):
        gate_in = TradingGateStatus(
            is_allowed=False,
            stop_active=True,
            reason_code="consecutive_losses",
            reason="連続損失が上限に達した",
            consecutive_losses=5,
            consecutive_loss_limit=5,
        )
        fake = _FakeRisk(gate=gate_in)
        stats = _new_stats()
        gate, exc = _evaluate_entry_gate(_risk(fake), stats)
        self.assertIsNone(exc)
        self.assertIs(gate, gate_in)
        self.assertEqual(fake.peak_calls, 1)
        self.assertTrue(stats["trading_stopped"])
        self.assertEqual(stats["stop_reason"], "連続損失が上限に達した")
        self.assertEqual(stats["reason_code"], "consecutive_losses")
        self.assertEqual(stats["consecutive_losses"], 5)
        self.assertEqual(stats["consecutive_loss_limit"], 5)

    def test_allowed_gate_writes_only_loss_counts(self):
        gate_in = TradingGateStatus(
            is_allowed=True,
            stop_active=False,
            reason="通らないはずの理由",
            consecutive_losses=2,
            consecutive_loss_limit=None,
        )
        stats = _new_stats()
        gate, exc = _evaluate_entry_gate(_risk(_FakeRisk(gate=gate_in)), stats)
        self.assertIsNone(exc)
        self.assertTrue(gate.is_allowed)
        self.assertEqual(stats["consecutive_losses"], 2)
        self.assertIsNone(stats["consecutive_loss_limit"])
        self.assertFalse(stats["trading_stopped"])
        self.assertIsNone(stats["stop_reason"])
        self.assertIsNone(stats["reason_code"])

    def test_bool_loss_count_is_recorded_as_none(self):
        gate_in = TradingGateStatus(is_allowed=True, stop_active=False)
        gate_in.consecutive_losses = cast(Any, True)
        stats = _new_stats()
        _evaluate_entry_gate(_risk(_FakeRisk(gate=gate_in)), stats)
        self.assertIsNone(stats["consecutive_losses"])


class TestBlockEntries(unittest.TestCase):
    def test_empty_reason_uses_default(self):
        gate_in = TradingGateStatus(is_allowed=True, stop_active=False, reason=None)
        gate, corr = _block_entries(gate_in)
        self.assertFalse(gate.is_allowed)
        self.assertEqual(gate.reason, _GATE_ERROR_REASON)
        # 元のゲートは書き換えない
        self.assertTrue(gate_in.is_allowed)

    def test_empty_string_reason_uses_default(self):
        gate_in = TradingGateStatus(is_allowed=True, stop_active=False, reason="")
        gate, _ = _block_entries(gate_in)
        self.assertEqual(gate.reason, _GATE_ERROR_REASON)

    def test_existing_reason_and_fields_are_kept(self):
        gate_in = TradingGateStatus(
            is_allowed=False,
            stop_active=True,
            reason_code="daily_loss",
            reason="日次の損失が上限",
            consecutive_losses=1,
        )
        gate, _ = _block_entries(gate_in)
        self.assertFalse(gate.is_allowed)
        self.assertEqual(gate.reason, "日次の損失が上限")
        self.assertEqual(gate.reason_code, "daily_loss")
        self.assertTrue(gate.stop_active)
        self.assertEqual(gate.consecutive_losses, 1)

    def test_correlation_gate_is_blocked(self):
        _, corr = _block_entries(TradingGateStatus(is_allowed=True, stop_active=False))
        self.assertFalse(corr.is_allowed)
        self.assertIsNone(corr.enc)  # 測っていない値は補わない（#2820）
        self.assertEqual(corr.enc_threshold, CORRELATION_ENC_THRESHOLD)
        self.assertIsNone(corr.avg_correlation)
        self.assertIsNone(corr.n_symbols)  # 数えていない値も補わない（#2835）
        self.assertIsNone(corr.symbols)
        self.assertEqual(corr.reason, _GATE_ERROR_REASON)


if __name__ == "__main__":
    unittest.main()
