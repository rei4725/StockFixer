"""
ユニットテスト: 8:50 と 16:30 の記録に、VIX の値と新規の株数を縮める倍率を写す（#3382）

calc_position_size と同じ RiskManager の VIX のキャッシュから読み、compute_vix_position_scale の
倍率と一緒に vix・vix_scale として results/orders/<日付>.json と
results/orders/rule/<日付>.json に書く。リスクのゲートが落ちた日・新規を止めた日は
VIX を取りに行かず null で、読みが例外の日も null。判定・戻り値・例外は変わらない。
"""

import json
import os
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd

from src.infrastructure.in_memory import InMemoryTradeDiffSink
from src.trading.brokers.base import BrokerBase
from src.trading.execution.entry_gates import _evaluate_entry_gate, _vix_values
from src.trading.execution.gate_record import save_order_gate_record
from src.trading.execution.stats import _new_stats
from src.trading.risk_manager import VIX_POSITION_SCALE, VIX_SPIKE_THRESHOLD, RiskManager
from src.trading.rule_execution import execute_rule_paper_trades
from src.trading.types import CorrelationGateResult, TradingGateStatus
from src.utils.data_path_utils import get_results_dir

_MORNING = datetime(2026, 12, 15, 8, 50, tzinfo=ZoneInfo("Asia/Tokyo"))
_EVENING = datetime(2026, 12, 15, 16, 30, tzinfo=ZoneInfo("Asia/Tokyo"))
_ALLOWED = TradingGateStatus(is_allowed=True, stop_active=False)
_STOPPED = TradingGateStatus(
    is_allowed=False, stop_active=True, reason_code="daily_loss", reason="日次の損失が上限"
)
_CORR_OK = CorrelationGateResult(
    is_allowed=True, enc=3.0, enc_threshold=2.0, avg_correlation=0.1, n_symbols=1
)
_SIGNALS = [
    {"symbol": "1000", "signal": -1, "price": 1000.0},
    {"symbol": "3000", "signal": 1, "price": 1000.0},
]
# しきい値より下・ちょうど・None の日の、記録に入る値と倍率
_CASES = (
    (VIX_SPIKE_THRESHOLD - 5.0, VIX_SPIKE_THRESHOLD - 5.0, 1.0),
    (VIX_SPIKE_THRESHOLD, VIX_SPIKE_THRESHOLD, VIX_POSITION_SCALE),
    (VIX_SPIKE_THRESHOLD + 10.0, VIX_SPIKE_THRESHOLD + 10.0, VIX_POSITION_SCALE),
    (None, None, VIX_POSITION_SCALE),
)


class _Cache:
    """VixRunCache の形の偽のもの。読んだ回数を数える"""

    def __init__(self, value: object = None, error: Exception | None = None) -> None:
        self.value = value
        self.error = error
        self.calls = 0

    def get(self) -> object:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.value


class _VixRisk:
    """ゲートと DD の率と VIX のキャッシュだけを持つ偽の RiskManager"""

    def __init__(
        self,
        cache: _Cache,
        gate: TradingGateStatus = _ALLOWED,
        gate_error: Exception | None = None,
    ) -> None:
        self._vix_cache = cache
        self._gate = gate
        self._gate_error = gate_error

    def update_peak_balance(self) -> None:
        return None

    def evaluate_trading_gate(self) -> TradingGateStatus:
        if self._gate_error is not None:
            raise self._gate_error
        return self._gate

    def get_current_dd_ratio(self) -> float:
        return 0.0


def _risk(fake: object) -> RiskManager:
    return cast(RiskManager, fake)


class TestVixValues(unittest.TestCase):
    def test_values_and_scale_by_level(self):
        for raw, vix, scale in _CASES:
            with self.subTest(raw=raw):
                self.assertEqual(_vix_values(_risk(_VixRisk(_Cache(raw)))), (vix, scale))

    def test_error_and_non_number_are_none(self):
        with self.assertLogs("src.trading.execution.entry_gates", level="WARNING"):
            got = _vix_values(_risk(_VixRisk(_Cache(error=RuntimeError("vix down")))))
        self.assertEqual(got, (None, None))
        for value in (MagicMock(), True, "31.0"):
            with self.subTest(value=value):
                self.assertEqual(_vix_values(_risk(_VixRisk(_Cache(value)))), (None, None))

    def test_mock_risk_is_none(self):
        """既存のテストの MagicMock の RiskManager は両方 None で書かれる"""
        self.assertEqual(_vix_values(_risk(MagicMock())), (None, None))


def _real_risk() -> RiskManager:
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "paper"
    broker.get_balance.return_value = 10_000_000.0
    broker.get_positions.return_value = []
    risk = RiskManager(broker, market="us")
    risk.get_current_dd_ratio = MagicMock(return_value=0.0)  # type: ignore[method-assign]
    return risk


class TestSameCacheAsPositionSize(unittest.TestCase):
    def test_record_and_position_size_fetch_vix_once(self):
        """記録の VIX と calc_position_size は同じキャッシュを読み、^VIX の取得は1回だけ"""
        ticker = MagicMock()
        idx = pd.bdate_range(end=date.today(), periods=1)
        ticker.history.return_value = pd.DataFrame({"Close": [35.0]}, index=idx)
        risk = _real_risk()
        with patch("yfinance.Ticker", return_value=ticker) as ticker_cls:
            got = _vix_values(risk)
            qty = risk.calc_position_size(
                "AAPL", price=100.0, win_rate=0.6, avg_win=0.02, avg_loss=0.01
            )
        self.assertEqual(got, (35.0, VIX_POSITION_SCALE))
        self.assertGreater(qty, 0)
        self.assertEqual(ticker_cls.call_count, 1)
        self.assertEqual(ticker.history.call_count, 1)


class TestMorningRecord(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "orders" / "2026-12-15.json"
        for target, value in (("get_results_dir", tmp.name), ("now_jst", _MORNING)):
            started = patch(f"src.trading.execution.gate_record.{target}", return_value=value)
            started.start()
            self.addCleanup(started.stop)

    def _record(self, stats):
        self.assertEqual(save_order_gate_record(stats, market="jp", mode="paper"), str(self.dest))
        return json.loads(self.dest.read_text(encoding="utf-8"))

    def test_allowed_morning_writes_vix_and_scale(self):
        for raw, vix, scale in _CASES:
            with self.subTest(raw=raw):
                cache = _Cache(raw)
                stats = _new_stats()
                gate, exc = _evaluate_entry_gate(_risk(_VixRisk(cache)), stats)
                self.assertIs(gate, _ALLOWED)
                self.assertIsNone(exc)
                self.assertEqual(cache.calls, 1)
                record = self._record(stats)
                self.assertEqual(record["vix"], vix)
                self.assertEqual(record["vix_scale"], scale)

    def test_vix_error_morning_writes_null_and_gate_unchanged(self):
        cache = _Cache(error=RuntimeError("vix down"))
        stats = _new_stats()
        with self.assertLogs("src.trading.execution.entry_gates", level="WARNING"):
            gate, exc = _evaluate_entry_gate(_risk(_VixRisk(cache)), stats)
        self.assertIs(gate, _ALLOWED)
        self.assertIsNone(exc)
        self.assertFalse(stats["trading_stopped"])
        record = self._record(stats)
        self.assertIsNone(record["vix"])
        self.assertIsNone(record["vix_scale"])

    def test_stopped_morning_does_not_read_vix(self):
        cache = _Cache(15.0)
        stats = _new_stats()
        gate, exc = _evaluate_entry_gate(_risk(_VixRisk(cache, gate=_STOPPED)), stats)
        self.assertIs(gate, _STOPPED)
        self.assertIsNone(exc)
        self.assertTrue(stats["trading_stopped"])
        self.assertEqual(cache.calls, 0)
        record = self._record(stats)
        self.assertIn("vix", record)
        self.assertIsNone(record["vix"])
        self.assertIsNone(record["vix_scale"])

    def test_gate_error_morning_does_not_read_vix(self):
        err = ValueError("gate")
        cache = _Cache(15.0)
        stats = _new_stats()
        gate, exc = _evaluate_entry_gate(_risk(_VixRisk(cache, gate_error=err)), stats)
        self.assertIs(exc, err)
        self.assertFalse(gate.is_allowed)
        self.assertEqual(cache.calls, 0)
        record = self._record(stats)
        self.assertIsNone(record["vix"])
        self.assertIsNone(record["vix_scale"])


def _broker() -> MagicMock:
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = "mock"
    broker.get_positions.return_value = [
        {"symbol": "1000", "qty": 100, "avg_price": 1000.0, "current_price": 1000.0}
    ]
    broker.get_short_positions = MagicMock(return_value=[])
    broker.send_order.return_value = {"order_id": "ord-3382", "status": "pending"}
    return broker


def _read_rule() -> dict:
    path = os.path.join(get_results_dir(), "orders", "rule", "2026-12-15.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class TestRuleRecord(unittest.TestCase):
    def _run(self, *, vix=None, gate=_ALLOWED, allow_new_buys=True, set_vix=True):
        """vix は VIX のキャッシュの戻り値か例外。set_vix=False なら MagicMock のまま"""
        risk = MagicMock()
        if isinstance(gate, Exception):
            risk.evaluate_trading_gate.side_effect = gate
        else:
            risk.evaluate_trading_gate.return_value = gate
        risk.get_current_dd_ratio.return_value = 0.0
        if set_vix:
            if isinstance(vix, Exception):
                risk._vix_cache.get.side_effect = vix
            else:
                risk._vix_cache.get.return_value = vix
        risk.calc_position_size.return_value = 100
        broker = _broker()
        patches = [
            patch("src.trading.rule_execution.RiskManager", return_value=risk),
            patch("src.trading.rule_execution.evaluate_correlation_gate", return_value=_CORR_OK),
            patch("src.trading.rule_execution.get_symbol_sector", return_value="sec"),
            patch("src.trading.rule_execution.MAX_POSITIONS", 10),
            patch("src.trading.rule_execution.MAX_SECTOR_POSITIONS", 10),
            patch(
                "src.trading.rule_execution.get_ticker",
                side_effect=lambda market, symbol: f"{symbol}.T",
            ),
            patch("src.trading.execution.gate_record.now_jst", return_value=_EVENING),
        ]
        for p in patches:
            p.start()
        try:
            result = execute_rule_paper_trades(
                _SIGNALS,
                "jp",
                trade_diff_sink=InMemoryTradeDiffSink(),
                broker=broker,
                record_gate=True,
                allow_new_buys=allow_new_buys,
            )
        finally:
            for p in reversed(patches):
                p.stop()
        return result, broker, risk

    def test_allowed_day_writes_vix_and_scale(self):
        base, base_broker, _ = self._run(set_vix=False)
        for raw, vix, scale in _CASES:
            with self.subTest(raw=raw):
                result, broker, risk = self._run(vix=raw)
                record = _read_rule()
                self.assertEqual(record["vix"], vix)
                self.assertEqual(record["vix_scale"], scale)
                self.assertEqual(risk._vix_cache.get.call_count, 1)
                self.assertEqual(result, base)
                self.assertEqual(
                    broker.send_order.call_args_list, base_broker.send_order.call_args_list
                )

    def test_vix_error_day_writes_null_and_keeps_result(self):
        base, base_broker, _ = self._run(set_vix=False)
        with self.assertLogs("src.trading.execution.entry_gates", level="WARNING"):
            result, broker, _ = self._run(vix=RuntimeError("vix down"))
        record = _read_rule()
        self.assertIsNone(record["vix"])
        self.assertIsNone(record["vix_scale"])
        self.assertTrue(record["risk_gate_allowed"])
        self.assertEqual(result, base)
        self.assertEqual(broker.send_order.call_args_list, base_broker.send_order.call_args_list)

    def test_stopped_day_does_not_read_vix(self):
        for kwargs in ({"gate": _STOPPED}, {"allow_new_buys": False}):
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
                result, _, risk = self._run(vix=15.0, **kwargs)
                record = _read_rule()
                self.assertIn("vix", record)
                self.assertIsNone(record["vix"])
                self.assertIsNone(record["vix_scale"])
                self.assertEqual(risk._vix_cache.get.call_count, 0)
                self.assertEqual(result["buy_orders"], 0)

    def test_gate_failure_day_writes_null_and_raises_same_error(self):
        error = RuntimeError("gate down")
        with self.assertRaises(RuntimeError) as caught:
            self._run(vix=15.0, gate=error)
        self.assertIs(caught.exception, error)
        record = _read_rule()
        self.assertIsNone(record["vix"])
        self.assertIsNone(record["vix_scale"])
        self.assertEqual(record["sell_orders"], 1)
        self.assertEqual(record["buy_orders"], 0)


if __name__ == "__main__":
    unittest.main()
