"""レジームレバレッジ戦略の、建てた後の株式分割の直し（#3367）

建てた日の単位の shares・entry_price_jpy・stop_price_jpy を、entry_date より後に権利落ちした
分割の比で直してから評価と判定をする。分割の記録が取れないときと記録待ちの段差があるときは、
判定も行の書き込みもしない。
"""

import unittest
from datetime import datetime
from typing import Any, Optional
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd

from config.settings import REGIME_LEVERAGE_SLIPPAGE_PCT
from src.trading.regime_leverage_strategy.service import compute_equity_now
from src.trading.regime_leverage_strategy.types import RegimeLeverageSnapshot

_JST = ZoneInfo("Asia/Tokyo")
_SERVICE = "src.trading.regime_leverage_strategy.service"
_SPLIT_DAY = "2026-07-15"
# 金曜 7/17 の足が引けた後の土曜の回
_NOW = datetime(2026, 7, 18, 7, 30, tzinfo=_JST)
_RATE = 145.0


def _fixed_datetime(now_jst: datetime):
    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return now_jst.replace(tzinfo=None)
            return now_jst.astimezone(tz)

    return _FixedDatetime


def _snapshot(reason: str = "daily_noop") -> RegimeLeverageSnapshot:
    # 7/1 に 500 ドル・145 円で 27 株を建てた。損切りの線は 65,000 円
    return RegimeLeverageSnapshot(
        id=1,
        executed_at=datetime(2026, 7, 16, 22, 0),
        action="noop",
        reason=reason,
        spy_price_usd=500.0,
        usdjpy_rate=_RATE,
        shares=27.0,
        entry_date=datetime(2026, 7, 1, 7, 0),
        entry_price_jpy=72500.0,
        entry_commission_jpy=0.0,
        equity_at_entry_jpy=1_000_000.0,
        stop_price_jpy=65000.0,
        equity_now_jpy=1_000_000.0,
        maintenance_ratio=None,
    )


def _bars(split: bool) -> pd.DataFrame:
    """7/17 までの日足。split なら 7/15 から値段が半分（1:2 の分割の後の値段）"""
    idx = pd.bdate_range(end="2026-07-17", periods=260)
    close = pd.Series(500.0, index=idx)
    if split:
        close[idx >= pd.Timestamp(_SPLIT_DAY)] = 250.0
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": 1_000_000,
        },
        index=idx,
    )


def _port(bars: pd.DataFrame, splits: Any, splits_error: bool = False) -> MagicMock:
    port = MagicMock()
    port.get_stock_data.return_value = bars
    port.get_ohlcv.return_value = bars
    port.get_forex_data.return_value = pd.DataFrame({"Close": [_RATE]}, index=[bars.index[-1]])
    if splits_error:
        port.get_splits.side_effect = RuntimeError("splits unavailable")
    else:
        port.get_splits.return_value = splits
    return port


def _recorded_split() -> pd.Series:
    return pd.Series([2.0], index=[pd.Timestamp(_SPLIT_DAY)])


def _run(kind: str, port: MagicMock, snapshot: RegimeLeverageSnapshot):
    from src.trading.regime_leverage_strategy.service import (
        run_regime_leverage_daily_margin_check,
        run_regime_leverage_weekly_check,
    )

    run = run_regime_leverage_daily_margin_check
    if kind == "weekly":
        run = run_regime_leverage_weekly_check
    with patch(f"{_SERVICE}.get_latest_snapshot", return_value=snapshot), patch(
        f"{_SERVICE}.get_last_daily_check_at", return_value=None
    ), patch(f"{_SERVICE}.insert_snapshot") as mock_insert, patch(
        f"{_SERVICE}.datetime", _fixed_datetime(_NOW)
    ):
        error: Optional[Exception] = None
        decision = None
        try:
            decision = run(port)
        except RuntimeError as exc:
            error = exc
    return decision, mock_insert, error


class TestDailyCheckAdjustsForSplit(unittest.TestCase):
    def test_split_after_entry_neither_margin_call_nor_stop(self):
        snap = _snapshot()
        decision, mock_insert, error = _run("daily", _port(_bars(True), _recorded_split()), snap)

        self.assertIsNone(error)
        self.assertEqual(decision.action, "noop")
        self.assertEqual(decision.reason, "daily_noop")
        # 分割の後の安値 249 ドルは、分割の前の 498 ドルと同じ評価額になる
        before_split = compute_equity_now(snap, 498.0 * _RATE, _NOW)
        self.assertAlmostEqual(decision.equity_now_jpy, before_split, places=6)
        self.assertGreater(decision.maintenance_ratio, 0.4)
        mock_insert.assert_called_once_with(decision)

    def test_written_row_keeps_entry_date_units(self):
        # 行は entry_date と同じ建てた日の単位で残し、次の回が同じ分割をもう一度掛けない
        snap = _snapshot()
        decision, _, _ = _run("daily", _port(_bars(True), _recorded_split()), snap)

        self.assertEqual(decision.shares, 27.0)
        self.assertEqual(decision.entry_price_jpy, 72500.0)
        self.assertEqual(decision.stop_price_jpy, 65000.0)
        self.assertEqual(decision.entry_date, snap.entry_date)

    def test_no_split_keeps_previous_judgment(self):
        snap = _snapshot()
        decision, mock_insert, error = _run(
            "daily", _port(_bars(False), pd.Series(dtype=float)), snap
        )

        self.assertIsNone(error)
        self.assertEqual(decision.reason, "daily_noop")
        self.assertAlmostEqual(
            decision.equity_now_jpy, compute_equity_now(snap, 499.0 * _RATE, _NOW), places=6
        )
        mock_insert.assert_called_once_with(decision)

    def test_splits_unavailable_skips_judgment_and_insert(self):
        port = _port(_bars(True), None, splits_error=True)
        decision, mock_insert, error = _run("daily", port, _snapshot())

        self.assertIsInstance(error, RuntimeError)
        self.assertIsNone(decision)
        mock_insert.assert_not_called()

    def test_pending_split_step_skips_judgment_and_insert(self):
        # 値段は半分になったが、分割の記録がまだ無い
        port = _port(_bars(True), pd.Series(dtype=float))
        decision, mock_insert, error = _run("daily", port, _snapshot())

        self.assertIsInstance(error, RuntimeError)
        self.assertIsNone(decision)
        mock_insert.assert_not_called()


class TestWeeklyCheckAdjustsForSplit(unittest.TestCase):
    def test_split_after_entry_exit_equity_matches_pre_split_level(self):
        # 分割で MA200 より下に見えて転換の決済になるが、評価額は分割の前の単位と同じ水準
        snap = _snapshot(reason="weekly_noop")
        decision, mock_insert, error = _run("weekly", _port(_bars(True), _recorded_split()), snap)

        self.assertIsNone(error)
        pre_split_exit = 500.0 * _RATE * (1 - REGIME_LEVERAGE_SLIPPAGE_PCT)
        # 決済の手数料は分割の前後で同じ建玉のドル額から求め、上限の 16.5 ドル×145(#3940)
        exit_commission_jpy = 16.5 * _RATE
        self.assertAlmostEqual(
            decision.equity_now_jpy,
            compute_equity_now(snap, pre_split_exit, _NOW) - exit_commission_jpy,
            places=6,
        )
        mock_insert.assert_called_once_with(decision)

    def test_splits_unavailable_skips_judgment_and_insert(self):
        port = _port(_bars(True), None, splits_error=True)
        decision, mock_insert, error = _run("weekly", port, _snapshot(reason="weekly_noop"))

        self.assertIsInstance(error, RuntimeError)
        self.assertIsNone(decision)
        mock_insert.assert_not_called()

    def test_pending_split_step_skips_judgment_and_insert(self):
        port = _port(_bars(True), pd.Series(dtype=float))
        decision, mock_insert, error = _run("weekly", port, _snapshot(reason="weekly_noop"))

        self.assertIsInstance(error, RuntimeError)
        self.assertIsNone(decision)
        mock_insert.assert_not_called()


if __name__ == "__main__":
    unittest.main()
