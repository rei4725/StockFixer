"""ユニットテスト: 配分戦略の株数を分割の比で直す（#3346）"""

import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch

import pandas as pd

from src.trading.allocation_strategy.equity import (
    build_allocation_equity_series,
    get_allocation_equity_curve,
)
from src.trading.allocation_strategy.types import AllocationSnapshot

_SERVICE = "src.trading.allocation_strategy.service"
_EQUITY = "src.trading.allocation_strategy.equity"
_SPLIT = "src.trading.allocation_strategy.split_check"


def _snapshot(executed_at, tqqq_qty, shy_qty, cash=0.0):
    return AllocationSnapshot(
        id=1,
        executed_at=executed_at,
        action="initial",
        tqqq_price=120.0,
        shy_price=50.0,
        tqqq_qty_before=0.0,
        shy_qty_before=0.0,
        cash_before=100_000.0,
        tqqq_qty_after=tqqq_qty,
        shy_qty_after=shy_qty,
        cash_after=cash,
    )


def _settings():
    return [
        patch("config.settings.ALLOCATION_STRATEGY_TQQQ_SYMBOL", "TQQQ"),
        patch("config.settings.ALLOCATION_STRATEGY_BOND_SYMBOL", "SHY"),
        patch("config.settings.ALLOCATION_STRATEGY_TQQQ_RATIO", 0.8),
        patch("config.settings.ALLOCATION_STRATEGY_INITIAL_CAPITAL", 100_000.0),
        patch("config.settings.ALLOCATION_STRATEGY_REBALANCE_YEARS", 2),
    ]


def _flat_bars(price, end="2026-08-31", n=10):
    idx = pd.bdate_range(end=end, periods=n)
    return pd.DataFrame({"Close": [price] * n}, index=idx)


class TestRebalanceSplitAdjust(unittest.TestCase):
    def setUp(self):
        patchers = _settings() + [
            patch(f"{_SERVICE}.insert_snapshot"),
            patch(f"{_SERVICE}.get_latest_snapshot"),
            patch(f"{_SERVICE}.datetime"),
        ]
        mocks = [p.start() for p in patchers]
        self.addCleanup(lambda: [p.stop() for p in patchers])
        self.mock_insert, self.mock_latest, self.mock_datetime = mocks[-3:]
        self.mock_datetime.now.return_value = datetime(2026, 9, 1)
        self.mock_latest.return_value = _snapshot(datetime(2024, 1, 1), 800.0, 400.0)

    def _port(self, tqqq_price, splits, bars):
        port = MagicMock()
        port.get_latest_price.side_effect = {"TQQQ": tqqq_price, "SHY": 50.0}.__getitem__
        port.get_splits.side_effect = splits.__getitem__
        port.get_ohlcv.side_effect = lambda symbol, _period: bars[symbol]
        return port

    def test_total_value_keeps_pre_split_valuation(self):
        """前の行の後に比 2.0 の分割があれば、株数×2 × 分割の後の値段で評価する"""
        from src.trading.allocation_strategy.service import run_allocation_rebalance

        splits = {
            "TQQQ": pd.Series([2.0], index=pd.DatetimeIndex(["2025-06-02"])),
            "SHY": pd.Series(dtype=float),
        }
        bars = {"TQQQ": _flat_bars(60.0), "SHY": _flat_bars(50.0)}
        outcome = run_allocation_rebalance(self._port(60.0, splits, bars))

        self.assertIsNotNone(outcome)
        # 分割の前の値段 120 で 800株 と同じ評価: 800*2*60 + 400*50 = 116000
        total = outcome.tqqq_qty_after * 60.0 + outcome.shy_qty_after * 50.0 + outcome.cash_after
        self.assertAlmostEqual(total, 116_000.0, places=4)
        self.assertAlmostEqual(outcome.tqqq_qty_before, 1600.0)
        self.assertAlmostEqual(outcome.tqqq_qty_after, 116_000.0 * 0.8 / 60.0, places=4)
        self.mock_insert.assert_called_once()

    def test_split_before_previous_row_is_not_applied(self):
        """前の行より前の分割は、もう株数に入っているので掛けない"""
        from src.trading.allocation_strategy.service import run_allocation_rebalance

        splits = {
            "TQQQ": pd.Series([2.0], index=pd.DatetimeIndex(["2022-01-13"])),
            "SHY": pd.Series(dtype=float),
        }
        bars = {"TQQQ": _flat_bars(120.0), "SHY": _flat_bars(50.0)}
        outcome = run_allocation_rebalance(self._port(120.0, splits, bars))

        self.assertIsNotNone(outcome)
        self.assertAlmostEqual(outcome.tqqq_qty_before, 800.0)

    def test_pending_split_step_skips_and_warns(self):
        """記録が空で最後の足に比 0.5 の段差があれば、行を書かず WARNING を出す"""
        from src.trading.allocation_strategy.service import run_allocation_rebalance

        stepped = _flat_bars(120.0)
        stepped.iloc[-1, 0] = 60.0
        splits = {"TQQQ": pd.Series(dtype=float), "SHY": pd.Series(dtype=float)}
        bars = {"TQQQ": stepped, "SHY": _flat_bars(50.0)}

        with self.assertLogs(_SPLIT, level="WARNING"):
            outcome = run_allocation_rebalance(self._port(60.0, splits, bars))

        self.assertIsNone(outcome)
        self.mock_insert.assert_not_called()

    def test_unknown_split_record_skips_and_warns(self):
        """分割の記録が取れなければ、行を書かず WARNING を出す"""
        from src.trading.allocation_strategy.service import run_allocation_rebalance

        splits = {"TQQQ": None, "SHY": pd.Series(dtype=float)}
        bars = {"TQQQ": _flat_bars(120.0), "SHY": _flat_bars(50.0)}

        with self.assertLogs(_SPLIT, level="WARNING"):
            outcome = run_allocation_rebalance(self._port(120.0, splits, bars))

        self.assertIsNone(outcome)
        self.mock_insert.assert_not_called()

    def test_unreadable_bars_skip_and_warn(self):
        """記録の比が取れても段差を見る足が読めなければ、行を書かず None を返す（#3577）"""
        from src.trading.allocation_strategy.service import run_allocation_rebalance

        splits = {"TQQQ": pd.Series(dtype=float), "SHY": pd.Series(dtype=float)}
        for name, tqqq_bars in (("none", None), ("empty", pd.DataFrame())):
            with self.subTest(bars=name):
                self.mock_insert.reset_mock()
                bars = {"TQQQ": tqqq_bars, "SHY": _flat_bars(50.0)}

                with self.assertLogs(_SPLIT, level="WARNING"):
                    outcome = run_allocation_rebalance(self._port(60.0, splits, bars))

                self.assertIsNone(outcome)
                self.mock_insert.assert_not_called()

    def test_bars_error_skips_and_warns(self):
        from src.trading.allocation_strategy.service import run_allocation_rebalance

        port = self._port(
            60.0,
            {"TQQQ": pd.Series(dtype=float), "SHY": pd.Series(dtype=float)},
            {"SHY": _flat_bars(50.0)},
        )
        port.get_ohlcv.side_effect = RuntimeError("boom")

        with self.assertLogs(_SPLIT, level="WARNING"):
            outcome = run_allocation_rebalance(port)

        self.assertIsNone(outcome)
        self.mock_insert.assert_not_called()

    def test_initial_does_not_read_splits(self):
        from src.trading.allocation_strategy.service import run_allocation_rebalance

        self.mock_latest.return_value = None
        port = MagicMock()
        port.get_latest_price.side_effect = {"TQQQ": 100.0, "SHY": 50.0}.__getitem__

        outcome = run_allocation_rebalance(port)

        self.assertIsNotNone(outcome)
        port.get_splits.assert_not_called()


class TestEquitySeriesSplitAdjust(unittest.TestCase):
    def test_no_jump_across_split_day(self):
        """比 2.0 の分割の日の前後で、評価額が比の分だけ跳ばない"""
        idx = pd.bdate_range(start="2026-01-05", periods=10)
        snaps = [_snapshot(idx[0], 100.0, 0.0)]
        # yfinance は記録の入った分割で過去の足も調整する（分割の前の 80 は 40 で来る）
        tqqq = pd.Series(40.0, index=idx)
        shy = pd.Series(50.0, index=idx)
        splits = pd.Series([2.0], index=pd.DatetimeIndex([idx[5]]))

        equity = build_allocation_equity_series(
            snaps, tqqq, shy, idx, tqqq_splits=splits, shy_splits=pd.Series(dtype=float)
        )

        self.assertAlmostEqual(equity.iloc[4], equity.iloc[5])
        for v in equity:
            self.assertAlmostEqual(v, 8_000.0)

    def test_rebalance_after_split_uses_its_own_qty(self):
        idx = pd.bdate_range(start="2026-01-05", periods=10)
        snaps = [_snapshot(idx[0], 100.0, 0.0), _snapshot(idx[7], 300.0, 0.0)]
        tqqq = pd.Series(40.0, index=idx)
        splits = pd.Series([2.0], index=pd.DatetimeIndex([idx[5]]))

        equity = build_allocation_equity_series(
            snaps, tqqq, pd.Series(50.0, index=idx), idx, tqqq_splits=splits
        )

        self.assertAlmostEqual(equity.iloc[6], 8_000.0)
        self.assertAlmostEqual(equity.iloc[7], 12_000.0)


class TestEquityCurveSplitChecks(unittest.TestCase):
    def setUp(self):
        self.idx = pd.bdate_range(start="2026-01-05", periods=6)
        list_patcher = patch(f"{_EQUITY}.list_snapshots")
        dt_patcher = patch(f"{_EQUITY}.datetime")
        self.addCleanup(list_patcher.stop)
        self.addCleanup(dt_patcher.stop)
        list_patcher.start().return_value = [_snapshot(self.idx[0], 100.0, 50.0)]
        dt_patcher.start().now.return_value = datetime(2026, 1, 12)

    def _port(self, tqqq_close, splits):
        port = MagicMock()
        frames = {
            "tqqq": pd.DataFrame({"Close": tqqq_close}, index=self.idx),
            "bond": pd.DataFrame({"Close": [50.0] * len(self.idx)}, index=self.idx),
        }
        port.get_stock_data.side_effect = lambda symbol, *_a: frames[
            "bond" if symbol == self.bond else "tqqq"
        ]
        port.get_splits.side_effect = lambda symbol: splits
        return port

    @property
    def bond(self):
        from config.settings import ALLOCATION_STRATEGY_BOND_SYMBOL

        return ALLOCATION_STRATEGY_BOND_SYMBOL

    def test_pending_step_leaves_line_empty(self):
        port = self._port([80.0] * 5 + [40.0], pd.Series(dtype=float))

        with self.assertLogs(_EQUITY, level="WARNING"):
            result = get_allocation_equity_curve(port, days=10)

        self.assertTrue(result.empty)

    def test_unknown_split_record_leaves_line_empty(self):
        port = self._port([80.0] * 6, None)

        with self.assertLogs(_EQUITY, level="WARNING"):
            result = get_allocation_equity_curve(port, days=10)

        self.assertTrue(result.empty)

    def test_recorded_split_is_applied(self):
        splits = pd.Series([2.0], index=pd.DatetimeIndex([self.idx[3]]))
        port = self._port([40.0] * 6, splits)

        result = get_allocation_equity_curve(port, days=10)

        # TQQQ 100株×2×40 + 債券 50株×50（同じ記録を債券にも返すので 50株×2）
        self.assertAlmostEqual(result.iloc[-1], 100.0 * 2 * 40.0 + 50.0 * 2 * 50.0)


if __name__ == "__main__":
    unittest.main()
