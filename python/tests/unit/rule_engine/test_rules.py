"""ユニットテスト: rule_engine/rules/technical.py

AndRule・OrRule の場合は tests/unit/test_backtest_composite_rules.py が確かめる（#3475）。
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.rule_engine.rules.technical import (
    ALL_RULES,
    BollingerBandRule,
    EMAMomentumRule,
    MACDRSIRule,
    RSIContrarianRule,
    VolatilityBreakoutRule,
    VolumeBreakoutRule,
)


def _make_base(n: int = 40) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    close = np.linspace(1000.0, 1100.0, n)
    return pd.DataFrame(
        {"Close": close, "Volume": np.full(n, 500_000.0)},
        index=idx,
    )


# ---------------------------------------------------------------------------
# VolumeBreakoutRule
# ---------------------------------------------------------------------------


class TestVolumeBreakoutRule(unittest.TestCase):
    def test_signal_in_valid_range(self):
        sig = VolumeBreakoutRule().generate_signal(_make_base(50))
        self.assertTrue(sig.isin([-1, 0, 1]).all())

    def test_buy_on_volume_spike_and_new_high(self):
        df = _make_base(30)
        df.loc[df.index[-1], "Volume"] = 5_000_000.0
        df.loc[df.index[-1], "Close"] = 9999.0
        sig = VolumeBreakoutRule(volume_ratio=2.0, breakout_window=10).generate_signal(df)
        self.assertEqual(sig.iloc[-1], 1)

    def test_sell_on_new_low(self):
        df = _make_base(20)
        df.loc[df.index[-1], "Close"] = 1.0
        sig = VolumeBreakoutRule(sell_window=5).generate_signal(df)
        self.assertEqual(sig.iloc[-1], -1)

    def test_flat_market_no_buy(self):
        n = 30
        idx = pd.date_range("2024-01-01", periods=n, freq="B")
        df = pd.DataFrame({"Close": np.full(n, 1000.0), "Volume": np.full(n, 500_000.0)}, index=idx)
        sig = VolumeBreakoutRule().generate_signal(df)
        self.assertTrue((sig <= 0).all())


# ---------------------------------------------------------------------------
# EMAMomentumRule
# ---------------------------------------------------------------------------


class TestEMAMomentumRule(unittest.TestCase):
    def test_buy_when_fast_above_slow_and_close_above_fast_rising(self):
        n = 40
        idx = pd.date_range("2024-01-01", periods=n, freq="B")
        df = pd.DataFrame(
            {
                "Close": np.linspace(1000.0, 1200.0, n),
                "ema_fast": np.linspace(1010.0, 1190.0, n),
                "ema_slow": np.linspace(1000.0, 1150.0, n),
            },
            index=idx,
        )
        sig = EMAMomentumRule().generate_signal(df)
        self.assertIn(1, sig.values)

    def test_sell_when_fast_below_slow(self):
        n = 40
        idx = pd.date_range("2024-01-01", periods=n, freq="B")
        df = pd.DataFrame(
            {
                "Close": np.linspace(1200.0, 1000.0, n),
                "ema_fast": np.linspace(1100.0, 950.0, n),
                "ema_slow": np.linspace(1200.0, 1100.0, n),
            },
            index=idx,
        )
        sig = EMAMomentumRule().generate_signal(df)
        self.assertIn(-1, sig.values)

    def test_fallback_ema_without_columns(self):
        sig = EMAMomentumRule(fast_window=5, slow_window=10).generate_signal(_make_base(50))
        self.assertTrue(sig.isin([-1, 0, 1]).all())


# ---------------------------------------------------------------------------
# RSIContrarianRule
# ---------------------------------------------------------------------------


class TestRSIContrarianRule(unittest.TestCase):
    def test_no_rsi_column_returns_zero(self):
        sig = RSIContrarianRule().generate_signal(_make_base())
        self.assertTrue((sig == 0).all())

    def test_buy_oversold(self):
        n, idx = 5, pd.date_range("2024-01-01", periods=5, freq="B")
        df = pd.DataFrame({"Close": [1000.0] * n, "rsi": [20.0] * n}, index=idx)
        self.assertTrue((RSIContrarianRule(oversold=30.0).generate_signal(df) == 1).all())

    def test_sell_overbought(self):
        n, idx = 5, pd.date_range("2024-01-01", periods=5, freq="B")
        df = pd.DataFrame({"Close": [1000.0] * n, "rsi": [80.0] * n}, index=idx)
        self.assertTrue((RSIContrarianRule(overbought=70.0).generate_signal(df) == -1).all())

    def test_neutral_mid_range(self):
        n, idx = 5, pd.date_range("2024-01-01", periods=5, freq="B")
        df = pd.DataFrame({"Close": [1000.0] * n, "rsi": [50.0] * n}, index=idx)
        self.assertTrue((RSIContrarianRule().generate_signal(df) == 0).all())


# ---------------------------------------------------------------------------
# BollingerBandRule
# ---------------------------------------------------------------------------


class TestBollingerBandRule(unittest.TestCase):
    def test_missing_columns_returns_zero(self):
        sig = BollingerBandRule().generate_signal(_make_base())
        self.assertTrue((sig == 0).all())

    def test_buy_below_lower_band(self):
        n, idx = 5, pd.date_range("2024-01-01", periods=5, freq="B")
        df = pd.DataFrame(
            {"Close": [900.0] * n, "bb_lower": [950.0] * n, "bb_upper": [1100.0] * n},
            index=idx,
        )
        self.assertTrue((BollingerBandRule().generate_signal(df) == 1).all())

    def test_sell_above_middle_default(self):
        n, idx = 5, pd.date_range("2024-01-01", periods=5, freq="B")
        df = pd.DataFrame(
            {
                "Close": [1050.0] * n,
                "bb_lower": [900.0] * n,
                "bb_upper": [1100.0] * n,
                "bb_middle": [1000.0] * n,
            },
            index=idx,
        )
        self.assertTrue((BollingerBandRule(sell_at_upper=False).generate_signal(df) == -1).all())

    def test_sell_at_upper_flag(self):
        n, idx = 5, pd.date_range("2024-01-01", periods=5, freq="B")
        df = pd.DataFrame(
            {"Close": [1150.0] * n, "bb_lower": [900.0] * n, "bb_upper": [1100.0] * n},
            index=idx,
        )
        self.assertTrue((BollingerBandRule(sell_at_upper=True).generate_signal(df) == -1).all())

    def test_bb_middle_computed_from_bands(self):
        n, idx = 5, pd.date_range("2024-01-01", periods=5, freq="B")
        df = pd.DataFrame(
            {"Close": [1050.0] * n, "bb_lower": [900.0] * n, "bb_upper": [1100.0] * n},
            index=idx,
        )
        # bb_middle computed = 1000, close 1050 > 1000 → sell
        self.assertTrue((BollingerBandRule(sell_at_upper=False).generate_signal(df) == -1).all())


# ---------------------------------------------------------------------------
# MACDRSIRule
# ---------------------------------------------------------------------------


class TestMACDRSIRule(unittest.TestCase):
    def test_missing_columns_returns_zero(self):
        sig = MACDRSIRule().generate_signal(_make_base())
        self.assertTrue((sig == 0).all())

    def test_buy_on_golden_cross(self):
        n = 5
        idx = pd.date_range("2024-01-01", periods=n, freq="B")
        df = pd.DataFrame(
            {
                "Close": [1000.0] * n,
                "macd": [-1.0, -0.5, 1.0, 0.5, 0.5],
                "macd_signal": [0.0] * n,
                "rsi": [50.0] * n,
            },
            index=idx,
        )
        sig = MACDRSIRule(rsi_filter=60.0).generate_signal(df)
        self.assertEqual(sig.iloc[2], 1)

    def test_sell_on_dead_cross(self):
        n = 5
        idx = pd.date_range("2024-01-01", periods=n, freq="B")
        df = pd.DataFrame(
            {
                "Close": [1000.0] * n,
                "macd": [1.0, 0.5, -1.0, -0.5, -0.5],
                "macd_signal": [0.0] * n,
            },
            index=idx,
        )
        self.assertEqual(MACDRSIRule().generate_signal(df).iloc[2], -1)

    def test_no_buy_when_rsi_too_high(self):
        n = 5
        idx = pd.date_range("2024-01-01", periods=n, freq="B")
        df = pd.DataFrame(
            {
                "Close": [1000.0] * n,
                "macd": [-1.0, -0.5, 1.0, 0.5, 0.5],
                "macd_signal": [0.0] * n,
                "rsi": [70.0] * n,
            },
            index=idx,
        )
        self.assertNotEqual(MACDRSIRule(rsi_filter=60.0).generate_signal(df).iloc[2], 1)

    def test_fallback_rsi_50_when_column_missing(self):
        n = 5
        idx = pd.date_range("2024-01-01", periods=n, freq="B")
        df = pd.DataFrame(
            {
                "Close": [1000.0] * n,
                "macd": [-1.0, -0.5, 1.0, 0.5, 0.5],
                "macd_signal": [0.0] * n,
            },
            index=idx,
        )
        self.assertEqual(MACDRSIRule(rsi_filter=60.0).generate_signal(df).iloc[2], 1)


# ---------------------------------------------------------------------------
# VolatilityBreakoutRule
# ---------------------------------------------------------------------------


class TestVolatilityBreakoutRule(unittest.TestCase):
    def test_missing_atr_returns_zero(self):
        sig = VolatilityBreakoutRule().generate_signal(_make_base())
        self.assertTrue((sig == 0).all())

    def test_buy_on_upward_breakout(self):
        n = 5
        idx = pd.date_range("2024-01-01", periods=n, freq="B")
        df = pd.DataFrame(
            {"Close": [1000.0, 1010.0, 1020.0, 1030.0, 1100.0], "atr": [20.0] * n},
            index=idx,
        )
        self.assertEqual(VolatilityBreakoutRule(buy_k=1.0).generate_signal(df).iloc[-1], 1)

    def test_sell_on_downward_breakout(self):
        n = 5
        idx = pd.date_range("2024-01-01", periods=n, freq="B")
        df = pd.DataFrame(
            {"Close": [1000.0, 990.0, 980.0, 970.0, 900.0], "atr": [20.0] * n},
            index=idx,
        )
        self.assertEqual(VolatilityBreakoutRule(sell_k=1.5).generate_signal(df).iloc[-1], -1)

    def test_neutral_in_range(self):
        n = 5
        idx = pd.date_range("2024-01-01", periods=n, freq="B")
        df = pd.DataFrame(
            {"Close": [1000.0, 1001.0, 1000.0, 1001.0, 1001.0], "atr": [20.0] * n},
            index=idx,
        )
        sig = VolatilityBreakoutRule(buy_k=1.0, sell_k=1.5).generate_signal(df)
        self.assertTrue((sig == 0).all())


# ---------------------------------------------------------------------------
# ALL_RULES
# ---------------------------------------------------------------------------


class TestAllRules(unittest.TestCase):
    def test_count(self):
        self.assertEqual(len(ALL_RULES), 6)

    def test_each_has_name_and_description(self):
        for r in ALL_RULES:
            self.assertTrue(hasattr(r, "name"))
            self.assertTrue(hasattr(r, "description"))


if __name__ == "__main__":
    unittest.main()
