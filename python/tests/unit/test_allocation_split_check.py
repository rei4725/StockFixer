"""ユニットテスト: 配分戦略の分割の読み（split_check）を直に呼ぶ（#3383）"""

import unittest
from unittest.mock import MagicMock

import pandas as pd

from src.trading.allocation_strategy.split_check import (
    fetch_us_splits,
    holding_split_factor,
    unrecorded_steps,
)
from src.trading.brokers.paper.split_adjust import _PENDING_SPLIT_PERIOD

_SPLIT = "src.trading.allocation_strategy.split_check"
_STEP_DAY = "2026-08-31"


def _flat_bars(price, end=_STEP_DAY, n=10):
    idx = pd.bdate_range(end=end, periods=n)
    return pd.DataFrame({"Close": [price] * n}, index=idx)


def _stepped_bars():
    """最後の足（2026-08-31）で終値が 120 から 60 に落ちる（比 0.5 の段差）"""
    bars = _flat_bars(120.0)
    bars.iloc[-1, 0] = 60.0
    return bars


def _splits(day, ratio):
    return pd.Series([ratio], index=pd.DatetimeIndex([day]))


def _empty_splits():
    return pd.Series(dtype=float)


class TestFetchUsSplits(unittest.TestCase):
    def test_returns_record(self):
        record = _splits("2025-06-02", 2.0)
        port = MagicMock()
        port.get_splits.return_value = record

        self.assertIs(fetch_us_splits(port, "TQQQ"), record)
        port.get_splits.assert_called_once_with("TQQQ")

    def test_exception_returns_none_and_warns(self):
        port = MagicMock()
        port.get_splits.side_effect = RuntimeError("boom")

        with self.assertLogs(_SPLIT, level="WARNING") as logs:
            result = fetch_us_splits(port, "TQQQ")

        self.assertIsNone(result)
        self.assertTrue(any("TQQQ" in line for line in logs.output))


class TestUnrecordedSteps(unittest.TestCase):
    def test_bars_none_returns_empty(self):
        self.assertEqual(unrecorded_steps(None, _empty_splits(), "2025-01-01"), [])

    def test_bars_empty_returns_empty(self):
        self.assertEqual(unrecorded_steps(pd.DataFrame(), _empty_splits(), "2025-01-01"), [])

    def test_bars_without_close_returns_empty(self):
        bars = _stepped_bars().rename(columns={"Close": "Open"})
        self.assertEqual(unrecorded_steps(bars, _empty_splits(), "2025-01-01"), [])

    def test_step_after_since_without_record_is_returned(self):
        steps = unrecorded_steps(_stepped_bars(), _empty_splits(), "2025-01-01")
        self.assertEqual(steps, [(_STEP_DAY, 0.5)])

    def test_splits_not_series_counts_nothing_as_recorded(self):
        steps = unrecorded_steps(_stepped_bars(), None, "2025-01-01")
        self.assertEqual(steps, [(_STEP_DAY, 0.5)])

    def test_recorded_step_day_is_dropped(self):
        steps = unrecorded_steps(_stepped_bars(), _splits(_STEP_DAY, 2.0), "2025-01-01")
        self.assertEqual(steps, [])

    def test_non_positive_ratio_is_not_recorded(self):
        for ratio in (0.0, -2.0):
            with self.subTest(ratio=ratio):
                steps = unrecorded_steps(_stepped_bars(), _splits(_STEP_DAY, ratio), "2025-01-01")
                self.assertEqual(steps, [(_STEP_DAY, 0.5)])

    def test_step_on_since_day_is_dropped(self):
        self.assertEqual(unrecorded_steps(_stepped_bars(), _empty_splits(), _STEP_DAY), [])

    def test_step_before_since_day_is_dropped(self):
        self.assertEqual(unrecorded_steps(_stepped_bars(), _empty_splits(), "2026-09-01"), [])

    def test_step_day_after_since_day_is_kept(self):
        steps = unrecorded_steps(_stepped_bars(), _empty_splits(), "2026-08-28")
        self.assertEqual(steps, [(_STEP_DAY, 0.5)])


class TestHoldingSplitFactor(unittest.TestCase):
    def _port(self, splits, bars=None, ohlcv_error=None):
        port = MagicMock()
        port.get_splits.return_value = splits
        if ohlcv_error is not None:
            port.get_ohlcv.side_effect = ohlcv_error
        else:
            port.get_ohlcv.return_value = bars
        return port

    def test_record_none_returns_none_and_warns(self):
        port = self._port(None, _flat_bars(120.0))

        with self.assertLogs(_SPLIT, level="WARNING"):
            self.assertIsNone(holding_split_factor(port, "TQQQ", "2025-01-01"))

        port.get_ohlcv.assert_not_called()

    def test_record_fetch_error_returns_none(self):
        port = self._port(None, _flat_bars(120.0))
        port.get_splits.side_effect = RuntimeError("boom")

        with self.assertLogs(_SPLIT, level="WARNING"):
            self.assertIsNone(holding_split_factor(port, "TQQQ", "2025-01-01"))

    def test_pending_step_returns_none_and_warns(self):
        port = self._port(_empty_splits(), _stepped_bars())

        with self.assertLogs(_SPLIT, level="WARNING") as logs:
            self.assertIsNone(holding_split_factor(port, "TQQQ", "2025-01-01"))

        self.assertTrue(any(_STEP_DAY in line for line in logs.output))
        port.get_ohlcv.assert_called_once_with("TQQQ", _PENDING_SPLIT_PERIOD)

    def test_ohlcv_error_returns_none_and_warns(self):
        """足が取れなければ段差なしと分け、記録の比があっても None を返す（#3577）"""
        port = self._port(_splits("2025-06-02", 2.0), ohlcv_error=RuntimeError("boom"))

        with self.assertLogs(_SPLIT, level="WARNING") as logs:
            factor = holding_split_factor(port, "TQQQ", "2025-01-01")

        self.assertIsNone(factor)
        self.assertTrue(any("足の取得失敗" in line for line in logs.output))

    def test_ohlcv_error_with_no_split_returns_none(self):
        port = self._port(_empty_splits(), ohlcv_error=RuntimeError("boom"))

        with self.assertLogs(_SPLIT, level="WARNING"):
            self.assertIsNone(holding_split_factor(port, "TQQQ", "2025-01-01"))

    def test_unreadable_bars_return_none_and_warn(self):
        """足が None・空・DataFrame でない・終値の列が無いときも None を返す（#3577）"""
        unreadable = {
            "none": None,
            "empty": pd.DataFrame(),
            "not_frame": [120.0, 60.0],
            "no_close": _flat_bars(120.0).rename(columns={"Close": "Open"}),
        }
        for name, bars in unreadable.items():
            for splits in (_empty_splits(), _splits("2025-06-02", 2.0)):
                with self.subTest(bars=name, splits=len(splits)):
                    port = self._port(splits, bars)

                    with self.assertLogs(_SPLIT, level="WARNING") as logs:
                        factor = holding_split_factor(port, "TQQQ", "2025-01-01")

                    self.assertIsNone(factor)
                    self.assertTrue(any("足が読めない" in line for line in logs.output))

    def test_factor_one_returns_without_warning(self):
        port = self._port(_empty_splits(), _flat_bars(120.0))

        with self.assertNoLogs(_SPLIT, level="WARNING"):
            self.assertEqual(holding_split_factor(port, "TQQQ", "2025-01-01"), 1.0)

    def test_split_before_since_is_factor_one(self):
        port = self._port(_splits("2024-06-03", 2.0), _flat_bars(120.0))

        with self.assertNoLogs(_SPLIT, level="WARNING"):
            self.assertEqual(holding_split_factor(port, "TQQQ", "2025-01-01"), 1.0)

    def test_factor_two_returns_and_warns(self):
        port = self._port(_splits("2025-06-02", 2.0), _flat_bars(60.0))

        with self.assertLogs(_SPLIT, level="WARNING") as logs:
            factor = holding_split_factor(port, "TQQQ", "2025-01-01")

        self.assertEqual(factor, 2.0)
        self.assertTrue(any("比 2" in line for line in logs.output))

    def test_recorded_step_is_not_pending(self):
        """記録に載った日の段差は記録待ちに数えず、記録の比を返す"""
        port = self._port(_splits(_STEP_DAY, 2.0), _stepped_bars())

        with self.assertLogs(_SPLIT, level="WARNING"):
            self.assertEqual(holding_split_factor(port, "TQQQ", "2025-01-01"), 2.0)


if __name__ == "__main__":
    unittest.main()
