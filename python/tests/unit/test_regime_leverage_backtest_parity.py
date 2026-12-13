"""紙のレジームレバレッジの指標と、バックテストの損切りの指標が同じ値を出すかを照らす（#3038）。

紙の判定（src.trading.regime_leverage_strategy.indicators）とバックテスト
（src.backtest.index_strategies_stop）は、ATR14 と200日線を別々に計算している。片方だけを
直すと、バックテストの損切りの線が紙の線から黙ってずれるので、同じ表を渡して値を照らす。

14日より短い表と欠けのある表は、2つの実装の扱いが違うので照らさない。
"""

import unittest

import numpy as np
import pandas as pd

from src.backtest.index_strategies_stop import wilder_atr as backtest_wilder_atr
from src.trading.regime_leverage_strategy.indicators import build_weekly_frame
from src.trading.regime_leverage_strategy.indicators import wilder_atr as paper_wilder_atr


def _daily_ohlc(periods: int) -> pd.DataFrame:
    """窓開け（前の終値との差が高安の幅より大きい日）を含む、欠けの無い合成の日足。"""
    rng = np.random.default_rng(3038)
    idx = pd.bdate_range("2025-01-01", periods=periods)
    close = 100.0 + np.cumsum(rng.normal(0.1, 1.0, periods))
    # 7日ごとに上下へ窓を開ける（前の終値から高安の幅より遠くで寄る）
    gaps = np.zeros(periods)
    gaps[5::7] = 6.0
    gaps[9::14] = -6.0
    close = close + np.cumsum(gaps)
    spread = rng.uniform(0.5, 1.5, periods)
    high = close + spread
    low = close - spread
    open_ = close + rng.uniform(-0.5, 0.5, periods)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close}, index=idx)


def _has_gap_day(df: pd.DataFrame) -> bool:
    prev_close = df["Close"].shift(1)
    gap = np.maximum((df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs())
    return bool((gap > df["High"] - df["Low"]).any())


class TestWilderAtrParity(unittest.TestCase):
    def test_paper_and_backtest_atr_match_with_gap_days(self):
        df = _daily_ohlc(40)
        self.assertTrue(_has_gap_day(df))

        paper = paper_wilder_atr(df)
        backtest = backtest_wilder_atr(df)

        pd.testing.assert_series_equal(paper, backtest, check_names=False)
        self.assertTrue(paper.iloc[:13].isna().all())
        self.assertFalse(paper.iloc[13:].isna().any())

    def test_paper_and_backtest_atr_match_at_exact_period(self):
        df = _daily_ohlc(14)

        pd.testing.assert_series_equal(
            paper_wilder_atr(df), backtest_wilder_atr(df), check_names=False
        )


class TestWeeklyFrameParity(unittest.TestCase):
    def test_ma200_and_atr14_match_backtest(self):
        df = _daily_ohlc(260)
        self.assertTrue(_has_gap_day(df))

        frame = build_weekly_frame(df)
        backtest_ma = df["Close"].rolling(200, min_periods=200).mean()
        backtest_atr = backtest_wilder_atr(df)

        pd.testing.assert_series_equal(frame["MA200"], backtest_ma, check_names=False)
        pd.testing.assert_series_equal(frame["ATR14"], backtest_atr, check_names=False)
        self.assertFalse(frame["MA200"].iloc[199:].isna().any())


class TestOneWayCostParity(unittest.TestCase):
    """バックテストの片道の費用が、紙の手数料の率とスリッページの既定を写しているかを照らす（#3206）。"""

    def test_backtest_commission_matches_paper_commission(self):
        from src.backtest import index_strategies_report as report
        from src.trading.regime_leverage_strategy import service

        self.assertEqual(report.PAPER_COMMISSION_PCT, service._COMMISSION_PCT_USD)

    def test_backtest_slippage_matches_paper_slippage(self):
        import config.settings as settings
        from src.backtest import index_strategies_report as report

        self.assertEqual(report.PAPER_SLIPPAGE_PCT, settings.REGIME_LEVERAGE_SLIPPAGE_PCT)

    def test_weekly_stage_cost_matches_default_cost(self):
        from src.backtest import index_strategies_report as report
        from src.orchestration.jobs import index_strategies_stage as stage

        self.assertEqual(stage._default_params().one_way_cost, report.DEFAULT_ONE_WAY_COST)
        self.assertEqual(report.IndexStrategyParams().one_way_cost, report.DEFAULT_ONE_WAY_COST)


if __name__ == "__main__":
    unittest.main()
