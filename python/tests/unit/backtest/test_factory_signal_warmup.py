"""戦略ファクトリーがルールの自前の指標にも助走を効かせることのテスト（#3493）。

ルールが generate_signal の中で自分で計算する指標（窓が 12/26 でない EMA・
出来高ブレイクアウトの rolling）は、評価の窓に切った後の表にかけると窓の頭から
計算し直すため、助走が効かない。evaluate_hypothesis は助走を含む表でシグナルを
作ってから、表とシグナルを評価の始まり以後に切って simulate_trading にかける。
"""

from __future__ import annotations

import unittest
import unittest.mock

import numpy as np
import pandas as pd

from src.backtest import factory
from src.backtest.backtester import Backtester
from src.backtest.types import FactoryHypothesis
from src.domain.technical_rules import EMAMomentumRule, VolumeBreakoutRule

_EVAL_START = pd.Timestamp("2024-07-01")


def _ohlcv(n: int = 400, seed: int = 3) -> pd.DataFrame:
    """助走（2024-01〜06）と評価（2024-07〜）を含む合成 OHLCV。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, n)))
    volume = rng.integers(1000, 50000, n).astype(float)
    # 出来高の急増を散らし、出来高ブレイクアウトの買いが出る日を作る
    volume[rng.choice(n, size=n // 6, replace=False)] *= 5
    return pd.DataFrame(
        {
            "Open": close * (1 + rng.normal(0, 0.003, n)),
            "High": close * (1 + abs(rng.normal(0, 0.006, n))),
            "Low": close * (1 - abs(rng.normal(0, 0.006, n))),
            "Close": close,
            "Volume": volume,
        },
        index=dates,
    )


class _SimulateSpy:
    """Backtester.simulate_trading を包み、渡された表・シグナルと約定の表を集める。"""

    def __init__(self) -> None:
        self.calls: list[tuple[pd.DataFrame, pd.Series, pd.DataFrame]] = []
        self._orig = Backtester.simulate_trading

    def __call__(self, backtester, df, signal, *args, **kwargs):
        result_df, metrics = self._orig(backtester, df, signal, *args, **kwargs)
        self.calls.append((df, signal, result_df))
        return result_df, metrics

    def patch(self):
        return unittest.mock.patch.object(
            Backtester, "simulate_trading", autospec=True, side_effect=self
        )


def _evaluate(spec: dict, df: pd.DataFrame, windows=None) -> _SimulateSpy:
    spy = _SimulateSpy()
    hypothesis = FactoryHypothesis(rule_spec=spec, market="us")
    with spy.patch():
        factory.evaluate_hypothesis(
            hypothesis,
            {"AAA": df},
            windows or [],
            eval_start=_EVAL_START,
            dynamic_slippage=False,
        )
    return spy


class TestFactorySignalWarmup(unittest.TestCase):
    def _assert_signal_uses_warmup(self, spec: dict, rule) -> None:
        df = _ohlcv()
        expected = rule.generate_signal(df).loc[df.index >= _EVAL_START]
        trimmed_only = rule.generate_signal(df.loc[df.index >= _EVAL_START])
        # 題材の確かめ: 切った後の表で作ると、評価の窓の頭で値が違う
        self.assertFalse(trimmed_only.equals(expected))

        spy = _evaluate(spec, df)

        self.assertGreaterEqual(len(spy.calls), 1)
        _, signal, _ = spy.calls[0]
        pd.testing.assert_series_equal(signal, expected, check_names=False)
        # 評価の始まりの日の値は助走を含めて計算した値と同じ
        self.assertEqual(signal.loc[_EVAL_START], expected.loc[_EVAL_START])

    def test_ema_momentum_non_default_window_signal_uses_warmup(self):
        spec = {
            "type": "atomic",
            "rule": "ema_momentum",
            "params": {"fast_window": 20, "slow_window": 50},
        }
        self._assert_signal_uses_warmup(spec, EMAMomentumRule(fast_window=20, slow_window=50))

    def test_volume_breakout_signal_uses_warmup(self):
        params = {"volume_ratio": 2.0, "breakout_window": 40}
        spec = {"type": "atomic", "rule": "volume_breakout", "params": params}
        self._assert_signal_uses_warmup(spec, VolumeBreakoutRule(**params))

    def test_trades_start_on_or_after_eval_start(self):
        """助走の行は simulate_trading に渡さず、取引の数え始めは評価の始まり以後。"""
        df = _ohlcv()
        spec = {
            "type": "atomic",
            "rule": "ema_momentum",
            "params": {"fast_window": 8, "slow_window": 21},
        }
        windows = factory._window_bounds("2024-07-01", "2025-07-01", 4)

        spy = _evaluate(spec, df, windows)

        self.assertGreaterEqual(len(spy.calls), 2)
        traded = False
        for passed_df, signal, result_df in spy.calls:
            self.assertGreaterEqual(passed_df.index.min(), _EVAL_START)
            self.assertTrue(signal.index.equals(passed_df.index))
            if not result_df.empty:
                traded = True
                self.assertGreaterEqual(pd.Timestamp(result_df["date"].min()), _EVAL_START)
        self.assertTrue(traded)

    def test_without_eval_start_uses_whole_frame(self):
        """eval_start を渡さない呼び出し（サンドボックス）は、渡された表をそのまま使う。"""
        df = _ohlcv()
        spy = _SimulateSpy()
        hypothesis = FactoryHypothesis(
            rule_spec={"type": "atomic", "rule": "ema_momentum"}, market="us"
        )
        with spy.patch():
            factory.evaluate_hypothesis(hypothesis, {"AAA": df}, [], dynamic_slippage=False)

        passed_df, _, _ = spy.calls[0]
        self.assertTrue(passed_df.index.equals(df.index))


if __name__ == "__main__":
    unittest.main()
