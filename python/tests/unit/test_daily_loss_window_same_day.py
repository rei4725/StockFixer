"""16:30 の回は当日の 0:00 JST から、8:50 の回は前の営業日から損失を数える（#2234）"""

import unittest
from contextlib import contextmanager
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from src.trading.brokers.base import BrokerBase
from src.trading.daily_loss_window import daily_loss_window_start
from src.trading.risk_manager import MAX_CONSECUTIVE_LOSSES, RiskManager

# 祝日（勤労感謝の日）の月曜の次の火曜 2026-11-24
_MORNING_0850 = datetime(2026, 11, 23, 23, 50, tzinfo=timezone.utc)  # 11-24 08:50 JST
_EVENING_1630 = datetime(2026, 11, 24, 7, 30, tzinfo=timezone.utc)  # 11-24 16:30 JST
_SAME_DAY_1630 = datetime(2026, 11, 20, 7, 30, tzinfo=timezone.utc)  # 11-20 16:30 JST

# 本番の 11-20 の形: 前の営業日（金曜）の朝 09:25〜09:35 JST に3本の損
_FRIDAY_MORNING_LOSSES = [
    (-20000.0, datetime(2026, 11, 20, 0, 25, 0)),
    (-15000.0, datetime(2026, 11, 20, 0, 30, 0)),
    (-20000.0, datetime(2026, 11, 20, 0, 35, 0)),
]


class _FakeClosedTradesCon:
    """決済の (realized_pnl, 時刻 naive UTC) を持ち、渡された時刻の下限と件数で絞って返す"""

    def __init__(self, trades: list[tuple[float, datetime]]) -> None:
        self._trades = trades

    def execute(self, query: str, params: list) -> MagicMock:
        result = MagicMock()
        if "information_schema.tables" in query:
            result.fetchone.return_value = (1,)
            return result
        starts = [p for p in params if isinstance(p, datetime)]
        limit = [p for p in params if isinstance(p, int) and not isinstance(p, bool)][-1]
        rows = [t for t in self._trades if not starts or t[1] >= starts[0]]
        rows.sort(key=lambda t: t[1], reverse=True)
        result.fetchall.return_value = [(pnl,) for pnl, _ in rows[:limit]]
        return result


def _gate(now_utc: datetime, trades: list[tuple[float, datetime]], broker_name: str = "paper"):
    broker = MagicMock(spec=BrokerBase)
    broker.broker_name = broker_name
    broker.get_balance.return_value = 1_000_000.0
    broker.get_positions.return_value = []
    risk = RiskManager(broker)
    risk._get_daily_realized_loss = MagicMock(return_value=0.0)
    con = _FakeClosedTradesCon(trades)

    @contextmanager
    def fake_db():
        yield con

    with (
        patch("src.trading.risk_manager._db_connection", new=fake_db),
        patch("src.trading.daily_loss_window._utc_now", return_value=now_utc),
    ):
        return risk.evaluate_trading_gate()


class TestDailyLossWindowSameDay(unittest.TestCase):
    def test_evening_window_starts_today(self):
        # 11-24 16:30 JST → 11-24 00:00 JST = 11-23 15:00 UTC
        self.assertEqual(daily_loss_window_start(_EVENING_1630), datetime(2026, 11, 23, 15, 0))

    def test_morning_window_keeps_previous_business_day(self):
        # 11-24 08:50 JST → 金曜 11-20 00:00 JST = 11-19 15:00 UTC（#1050）
        self.assertEqual(daily_loss_window_start(_MORNING_0850), datetime(2026, 11, 19, 15, 0))

    def test_evening_after_previous_day_losses_is_not_blocked(self):
        for broker_name in ("paper", "other"):
            with self.subTest(broker=broker_name):
                status = _gate(_EVENING_1630, _FRIDAY_MORNING_LOSSES, broker_name)
                self.assertTrue(status.is_allowed)
                self.assertEqual(status.consecutive_losses, 0)

    def test_morning_after_previous_day_losses_is_blocked(self):
        for broker_name in ("paper", "other"):
            with self.subTest(broker=broker_name):
                status = _gate(_MORNING_0850, _FRIDAY_MORNING_LOSSES, broker_name)
                self.assertFalse(status.is_allowed)
                self.assertEqual(status.reason_code, "consecutive_losses")
                self.assertEqual(status.consecutive_losses, MAX_CONSECUTIVE_LOSSES)

    def test_evening_same_day_losses_still_block(self):
        # 当日の朝の3本の損は、当日の 16:30 の回で今までどおり止める
        for broker_name in ("paper", "other"):
            with self.subTest(broker=broker_name):
                status = _gate(_SAME_DAY_1630, _FRIDAY_MORNING_LOSSES, broker_name)
                self.assertFalse(status.is_allowed)
                self.assertEqual(status.reason_code, "consecutive_losses")
