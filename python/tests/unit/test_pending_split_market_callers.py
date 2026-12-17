"""記録待ちの分割の窓を、市場の分かる呼び手が市場の営業日で数えること（#3523）

#3511 で domain/split_steps に足した market を、バックテストの読み込み（factory）・ルールの
バックテスト・採点の付け直し・配分戦略の分割の確かめ・紙の保有の分割の直し・紙の評価額の道から
渡す。2027-04-28 の段差は、05-06 の最新の足から平日で数えると 6 日で窓（5営業日）の外だが、
東証の営業日では 04-30 と 05-06 の 2 日で窓の内になる。米国の道は、2026-12-28 の段差を
2027-01-05 の最新の足から数え、平日では 6 日、米国の営業日（元日を除く）では 5 日になる。
"""

from __future__ import annotations

import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.backtest.rule_backtester import RuleBacktestDataError, run_rule_backtest
from src.backtest.rules.base import TradingRule

_JP_STEP = "2027-04-28"
_JP_LATEST = "2027-05-06"
_JP_HOLIDAYS = pd.DatetimeIndex(["2027-04-29", "2027-05-03", "2027-05-04", "2027-05-05"])
_US_STEP = "2026-12-28"
_US_LATEST = "2027-01-05"
_US_HOLIDAYS = pd.DatetimeIndex(["2026-12-25", "2027-01-01"])


def _days(end: str, periods: int, holidays: pd.DatetimeIndex) -> pd.DatetimeIndex:
    days = pd.bdate_range(end=end, periods=periods + len(holidays))
    return days[~days.isin(holidays)]


def _ohlcv(end: str, step: str, holidays: pd.DatetimeIndex, periods: int = 60) -> pd.DataFrame:
    """穏やかに動き、step の足から値段が半分になる足（休場の日の足は無い）"""
    days = _days(end, periods, holidays)
    close = 1000.0 + 5.0 * np.sin(np.arange(len(days)))
    close[days >= pd.Timestamp(step)] *= 0.5
    return pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.full(len(days), 1_000_000.0),
        },
        index=days,
    )


def _jp_bars(periods: int = 60) -> pd.DataFrame:
    return _ohlcv(_JP_LATEST, _JP_STEP, _JP_HOLIDAYS, periods)


def _port(df: pd.DataFrame) -> MagicMock:
    port = MagicMock()
    port.download.side_effect = lambda ticker, start=None, end=None: df.copy()
    port.add_technical_indicators.side_effect = lambda d: d
    return port


class _BuyEarlyRule(TradingRule):
    """5本目で買い、そのまま持つルール。"""

    name = "buy_early"
    description = "5本目で買う"

    def generate_signal(self, df: pd.DataFrame) -> pd.Series:
        signal = pd.Series(0, index=df.index)
        signal.iloc[5] = 1
        return signal


class TestCalendarPremise(unittest.TestCase):
    def test_weekday_count_is_outside_window(self):
        """平日で数えると、どちらの段差も窓の外になる（market を渡さない道の今の動き）"""
        from src.domain.split_steps import pending_split_steps

        self.assertEqual(pending_split_steps(_jp_bars(), pd.Timestamp(_JP_LATEST)), [])
        us = _ohlcv(_US_LATEST, _US_STEP, _US_HOLIDAYS)
        self.assertEqual(pending_split_steps(us, pd.Timestamp(_US_LATEST)), [])


class TestRuleBacktestMarket(unittest.TestCase):
    def test_jp_step_over_golden_week_is_pending(self):
        with patch(
            "src.backtest.rule_backtester.get_backtest_data_port", return_value=_port(_jp_bars())
        ):
            with self.assertRaises(RuleBacktestDataError):
                run_rule_backtest(
                    "jp",
                    "7203",
                    [_BuyEarlyRule()],
                    "2027-02-01",
                    "2027-05-07",
                    raise_on_fetch_failure=True,
                )


class TestLoadSymbolDataMarket(unittest.TestCase):
    def test_jp_step_over_golden_week_is_skipped(self):
        from src.backtest.factory import _load_symbol_data

        port = _port(_jp_bars(periods=300))
        with patch("src.backtest.factory.get_backtest_data_port", return_value=port):
            data = _load_symbol_data("jp", ["AAA"], start="2026-06-01", end="2027-05-07")
        self.assertNotIn("AAA", data)


class TestRescoreMarket(unittest.TestCase):
    def test_jp_step_over_golden_week_is_not_rescored(self):
        from src.prediction import accuracy_rescore

        days = _days(_JP_LATEST, 10, _JP_HOLIDAYS)
        closes = [100.0 if day < pd.Timestamp(_JP_STEP) else 50.0 for day in days]
        bars = {"7203": pd.DataFrame({"Close": closes}, index=days)}
        rows = pd.DataFrame(
            [
                {
                    "symbol": "7203",
                    "model_name": "production",
                    "predicted_at": "20270427_224500",
                    "predicted_price": 101.0,
                    "predicted_ratio": 0.01,
                    "actual_price": 100.0,
                    "base_day": datetime(2027, 4, 27),
                }
            ]
        )
        counts = {"足なし": 0, "基準の足が合わない": 0, "記録待ちの分割の段差": 0}
        with patch.object(accuracy_rescore, "_load_close_bars", return_value=bars):
            fixed = accuracy_rescore._rescore_market("jp", rows, 1, counts, [])
        self.assertEqual(fixed, [])
        self.assertEqual(counts["記録待ちの分割の段差"], 1)


class TestAllocationSplitCheckMarket(unittest.TestCase):
    def test_us_step_over_new_year_is_pending(self):
        from src.trading.allocation_strategy.split_check import unrecorded_steps

        bars = _ohlcv(_US_LATEST, _US_STEP, _US_HOLIDAYS)
        steps = unrecorded_steps(bars, pd.Series(dtype=float), "2026-12-01")
        self.assertEqual([day for day, _ in steps], [_US_STEP])


class TestPaperSplitAdjustMarket(unittest.TestCase):
    def test_jp_step_over_golden_week_is_pending(self):
        from src.trading.brokers.paper.split_adjust import pending_split_after

        bars = _jp_bars()
        bars.index = bars.index.tz_localize("Asia/Tokyo")
        market_data = MagicMock()
        market_data.get_ohlcv.return_value = bars
        market_data.get_splits.return_value = pd.Series(dtype=float)
        steps = pending_split_after(market_data, "7203", "2027-04-01 01:00:00")
        self.assertEqual([day for day, _ in steps], [_JP_STEP])


class TestPaperEquityMarket(unittest.TestCase):
    def test_jp_step_over_golden_week_is_pending(self):
        from src.trading.paper_equity import _pending_split_held

        orders = pd.DataFrame(
            [("jp", "7203", 1, 1000, 1000.0, pd.Timestamp("2027-04-20"))],
            columns=["market", "symbol", "side", "qty", "fill_price", "filled_at"],
        )
        prices = _jp_bars()["Close"]
        held = _pending_split_held(
            orders,
            {("jp", "7203"): prices},
            (),
            pd.Timestamp("2027-04-30"),
            pd.Timestamp("2027-05-07"),
        )
        self.assertEqual(held, ["7203"])


if __name__ == "__main__":
    unittest.main()
