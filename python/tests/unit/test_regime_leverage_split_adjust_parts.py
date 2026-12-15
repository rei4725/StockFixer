"""レジームレバレッジ戦略の split_adjust の部品を直に呼ぶテスト（#3384）

split_adjusted_snapshot は holding_split_factor を patch して比を決め、keep_entry_units は
decision と snapshot を手で作って渡す。判定の道を通す間接のテストは
test_regime_leverage_split_adjust.py にある。
"""

import unittest
from dataclasses import replace
from datetime import datetime
from unittest.mock import MagicMock, patch

from src.trading.regime_leverage_strategy.split_adjust import (
    keep_entry_units,
    split_adjusted_snapshot,
)
from src.trading.regime_leverage_strategy.types import (
    RegimeLeverageDecision,
    RegimeLeverageSnapshot,
)

_FACTOR = "src.trading.regime_leverage_strategy.split_adjust.holding_split_factor"
_ENTRY_DATE = datetime(2026, 7, 1, 7, 0)


def _snapshot(**overrides) -> RegimeLeverageSnapshot:
    # 建てた日の単位: 27 株・建値 72,500 円・損切りの線 65,000 円
    snap = RegimeLeverageSnapshot(
        id=1,
        executed_at=datetime(2026, 7, 16, 22, 0),
        action="noop",
        reason="daily_noop",
        spy_price_usd=500.0,
        usdjpy_rate=145.0,
        shares=27.0,
        entry_date=_ENTRY_DATE,
        entry_price_jpy=72500.0,
        entry_commission_jpy=0.0,
        equity_at_entry_jpy=1_000_000.0,
        stop_price_jpy=65000.0,
        equity_now_jpy=1_000_000.0,
        maintenance_ratio=None,
    )
    return replace(snap, **overrides)


def _decision(action: str, reason: str, shares: float) -> RegimeLeverageDecision:
    # 1:2 の分割で直した単位の値（株数×2、建値・線÷2）を持つ判定の結果
    return RegimeLeverageDecision(
        action=action,
        reason=reason,
        spy_price_usd=250.0,
        usdjpy_rate=145.0,
        shares=shares,
        entry_date=_ENTRY_DATE if shares > 0 else None,
        entry_price_jpy=36250.0 if shares > 0 else None,
        entry_commission_jpy=0.0,
        equity_at_entry_jpy=1_000_000.0,
        stop_price_jpy=32500.0 if shares > 0 else None,
        equity_now_jpy=1_000_000.0,
        maintenance_ratio=None,
    )


class TestKeepEntryUnits(unittest.TestCase):
    def test_daily_noop_with_shares_returns_snapshot_units(self):
        snap = _snapshot()
        decision = _decision("noop", "daily_noop", 54.0)

        result = keep_entry_units(decision, snap)

        self.assertEqual(result.shares, 27.0)
        self.assertEqual(result.entry_price_jpy, 72500.0)
        self.assertEqual(result.stop_price_jpy, 65000.0)
        # 建玉の3つの欄のほかは decision のまま
        self.assertEqual(result.reason, "daily_noop")
        self.assertEqual(result.spy_price_usd, 250.0)
        self.assertEqual(result.entry_date, _ENTRY_DATE)

    def test_weekly_noop_with_shares_returns_snapshot_units(self):
        snap = _snapshot(reason="weekly_noop")
        decision = _decision("noop", "weekly_noop", 54.0)

        result = keep_entry_units(decision, snap)

        self.assertEqual(result.shares, 27.0)
        self.assertEqual(result.entry_price_jpy, 72500.0)
        self.assertEqual(result.stop_price_jpy, 65000.0)
        self.assertEqual(result.reason, "weekly_noop")

    def test_exit_row_is_returned_as_is(self):
        decision = _decision("exit", "regime_flip", 54.0)

        result = keep_entry_units(decision, _snapshot())

        self.assertIs(result, decision)
        self.assertEqual(result.shares, 54.0)
        self.assertEqual(result.entry_price_jpy, 36250.0)

    def test_noop_without_shares_is_returned_as_is(self):
        decision = _decision("noop", "weekly_noop", 0.0)

        result = keep_entry_units(decision, _snapshot())

        self.assertIs(result, decision)
        self.assertEqual(result.shares, 0.0)
        self.assertIsNone(result.entry_price_jpy)
        self.assertIsNone(result.stop_price_jpy)


class TestSplitAdjustedSnapshot(unittest.TestCase):
    def test_none_factor_raises_with_symbol_entry_date_and_shares(self):
        port = MagicMock()
        snap = _snapshot()
        with patch(_FACTOR, return_value=None) as mock_factor:
            with self.assertRaises(RuntimeError) as ctx:
                split_adjusted_snapshot(port, "1570.T", snap)

        mock_factor.assert_called_once_with(port, "1570.T", _ENTRY_DATE)
        message = str(ctx.exception)
        self.assertIn("symbol=1570.T", message)
        self.assertIn(f"entry_date={_ENTRY_DATE}", message)
        self.assertIn("shares=27.0", message)

    def test_factor_one_returns_same_snapshot(self):
        snap = _snapshot()
        with patch(_FACTOR, return_value=1.0):
            result = split_adjusted_snapshot(MagicMock(), "1570.T", snap)

        self.assertIs(result, snap)

    def test_factor_two_scales_shares_and_prices(self):
        snap = _snapshot()
        with patch(_FACTOR, return_value=2.0):
            result = split_adjusted_snapshot(MagicMock(), "1570.T", snap)

        self.assertEqual(result.shares, 54.0)
        self.assertEqual(result.entry_price_jpy, 36250.0)
        self.assertEqual(result.stop_price_jpy, 32500.0)
        # 直すのは3つの欄だけ
        self.assertEqual(result.entry_date, _ENTRY_DATE)
        self.assertEqual(result.equity_at_entry_jpy, 1_000_000.0)
        # 元の snapshot は変わらない
        self.assertEqual(snap.shares, 27.0)

    def test_factor_two_keeps_none_prices_as_none(self):
        snap = _snapshot(entry_price_jpy=None, stop_price_jpy=None)
        with patch(_FACTOR, return_value=2.0):
            result = split_adjusted_snapshot(MagicMock(), "1570.T", snap)

        self.assertEqual(result.shares, 54.0)
        self.assertIsNone(result.entry_price_jpy)
        self.assertIsNone(result.stop_price_jpy)


if __name__ == "__main__":
    unittest.main()
