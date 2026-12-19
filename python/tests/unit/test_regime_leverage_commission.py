"""ユニットテスト: レジームレバレッジ戦略の建てた回の手数料と評価額（#3108）。

decide_weekly_entry の手数料（建玉の 0.33%、上限 16.5 ドル）と建てた回の評価額、
compute_equity_now の手数料の差し引きと保有中でない snapshot の例外を確かめる。
期待値は REGIME_LEVERAGE_RATIO=2.0・REGIME_LEVERAGE_SLIPPAGE_PCT=0.001 で手計算した。
既定の倍率は 1.0 になった（#3631）ため、手数料の上限の道を通すよう倍率を 2.0 に差し替える。
"""

import unittest
from datetime import datetime
from unittest.mock import patch

import pytest

from src.trading.regime_leverage_strategy.service import (
    compute_equity_now,
    decide_weekly_entry,
)
from src.trading.regime_leverage_strategy.types import RegimeLeverageSnapshot


def _entry(cash_jpy: float):
    return decide_weekly_entry(
        cash_jpy=cash_jpy,
        week_close_usd=500.0,
        ma200_usd=480.0,  # close > ma200 → 上昇レジーム
        atr14_usd=5.0,
        usdjpy_rate=145.0,
        now=datetime(2026, 1, 9),
    )


def _snapshot(**overrides):
    base = dict(
        id=1,
        executed_at=datetime(2026, 1, 2),
        action="entry",
        reason="regime_entry",
        spy_price_usd=500.0,
        usdjpy_rate=145.0,
        shares=27.0,
        entry_date=datetime(2026, 1, 2),
        entry_price_jpy=72572.5,  # 500.5 * 145.0
        entry_commission_jpy=2392.5,  # 16.5 * 145.0
        equity_at_entry_jpy=1_000_000.0,
        stop_price_jpy=70325.0,
        equity_now_jpy=997_607.5,
        maintenance_ratio=None,
    )
    base.update(overrides)
    return RegimeLeverageSnapshot(**base)


@patch("src.trading.regime_leverage_strategy.service.REGIME_LEVERAGE_RATIO", 2.0)
class TestDecideWeeklyEntryCommission(unittest.TestCase):
    def test_commission_capped_at_16_5_usd(self):
        # entry_price_usd = 500.0 * 1.001 = 500.5
        # shares = floor((1,000,000 / 145.0) * 2.0 / 500.5) = floor(27.5586...) = 27
        # 建玉 = 500.5 * 27 = 13,513.5 ドル、0.33% = 44.59455 ドル > 上限 16.5 ドル
        # entry_commission_jpy = 16.5 * 145.0 = 2,392.5
        # equity_now_jpy = 1,000,000 - 2,392.5 = 997,607.5
        decision = _entry(1_000_000.0)
        self.assertEqual(decision.action, "entry")
        self.assertEqual(decision.shares, 27)
        self.assertEqual(decision.entry_commission_jpy, pytest.approx(2392.5))
        self.assertEqual(decision.equity_now_jpy, pytest.approx(997_607.5))
        self.assertEqual(decision.equity_at_entry_jpy, pytest.approx(1_000_000.0))

    def test_commission_below_cap_is_0_33_pct(self):
        # shares = floor((200,000 / 145.0) * 2.0 / 500.5) = floor(5.5117...) = 5
        # 建玉 = 500.5 * 5 = 2,502.5 ドル、0.33% = 8.25825 ドル < 上限 16.5 ドル
        # entry_commission_jpy = 8.25825 * 145.0 = 1,197.44625
        # equity_now_jpy = 200,000 - 1,197.44625 = 198,802.55375
        decision = _entry(200_000.0)
        self.assertEqual(decision.action, "entry")
        self.assertEqual(decision.shares, 5)
        self.assertEqual(decision.entry_commission_jpy, pytest.approx(1197.44625))
        self.assertEqual(decision.equity_now_jpy, pytest.approx(198_802.55375))
        self.assertEqual(decision.equity_at_entry_jpy, pytest.approx(200_000.0))


class TestComputeEquityNowCommission(unittest.TestCase):
    def test_commission_is_subtracted(self):
        # 建てた日・建値のまま: 含み損益0・保有日数0で金利0 → 1,000,000 - 2,392.5
        snap = _snapshot()
        equity = compute_equity_now(
            snap, current_price_jpy=snap.entry_price_jpy, now=snap.entry_date
        )
        self.assertEqual(equity, pytest.approx(997_607.5))

    def test_none_commission_treated_as_zero(self):
        snap_none = _snapshot(entry_commission_jpy=None)
        snap_zero = _snapshot(entry_commission_jpy=0.0)
        equity_none = compute_equity_now(
            snap_none, current_price_jpy=snap_none.entry_price_jpy, now=snap_none.entry_date
        )
        equity_zero = compute_equity_now(
            snap_zero, current_price_jpy=snap_zero.entry_price_jpy, now=snap_zero.entry_date
        )
        self.assertEqual(equity_none, pytest.approx(equity_zero))
        self.assertEqual(equity_none, pytest.approx(1_000_000.0))

    def test_raises_when_not_holding(self):
        for field in ("entry_price_jpy", "entry_date", "equity_at_entry_jpy"):
            with self.subTest(field=field):
                snap = _snapshot(**{field: None})
                with pytest.raises(ValueError, match="保有中でない"):
                    compute_equity_now(snap, current_price_jpy=72572.5, now=datetime(2026, 1, 2))
