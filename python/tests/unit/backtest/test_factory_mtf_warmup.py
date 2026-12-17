"""戦略ファクトリーの表の週足・月足の列の暖め（#3531）のテスト。"""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.backtest import claude_rule_generator
from src.backtest.factory import _WARMUP_CALENDAR_DAYS, _load_symbol_data
from src.market_data.technical import add_technical_indicators

_START = "2023-01-02"
_END = "2024-12-31"
_MTF_PREFIXES = ("weekly_", "monthly_")


def _long_history() -> pd.DataFrame:
    """2014 年から続く合成の日足（評価の始まりより十分前から足がある銘柄）。"""
    rng = np.random.default_rng(3531)
    dates = pd.bdate_range("2014-01-01", _END)
    n = len(dates)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    return pd.DataFrame(
        {
            "Open": close * (1 + rng.normal(0, 0.003, n)),
            "High": close * (1 + abs(rng.normal(0, 0.006, n))),
            "Low": close * (1 - abs(rng.normal(0, 0.006, n))),
            "Close": close,
            "Volume": rng.integers(100_000, 1_000_000, n).astype(float),
        },
        index=dates,
    )


class _SlicingPort:
    """取得の始まりと終わりで長い履歴を切って返し、指標は本物で作る偽のポート。"""

    def __init__(self, history: pd.DataFrame) -> None:
        self.history = history
        self.download_calls: list[tuple] = []

    def download(self, ticker, *, start=None, end=None):
        self.download_calls.append((ticker, start, end))
        h = self.history
        return h[(h.index >= pd.Timestamp(start)) & (h.index < pd.Timestamp(end))].copy()

    def add_technical_indicators(self, df, warmup=None):
        return add_technical_indicators(df, warmup=warmup)


def _indicators_from(history: pd.DataFrame, fetch_start: pd.Timestamp) -> pd.DataFrame:
    """fetch_start から取った足だけで指標を作った表（暖めの足は渡さない）。"""
    bars = history[(history.index >= fetch_start) & (history.index < pd.Timestamp(_END))]
    return add_technical_indicators(bars).dropna(subset=["Close"])


class TestFactoryMultiTimeframeWarmup(unittest.TestCase):
    def setUp(self) -> None:
        self.history = _long_history()
        self.port = _SlicingPort(self.history)
        with patch("src.backtest.factory.get_backtest_data_port", return_value=self.port):
            self.data = _load_symbol_data("jp", ["AAA"], start=_START, end=_END)
        self.assertIn("AAA", self.data)
        self.eval_start = pd.Timestamp(_START)

    def _mtf_columns(self, df: pd.DataFrame) -> list[str]:
        return [c for c in df.columns if c.startswith(_MTF_PREFIXES)]

    def test_mtf_columns_in_eval_period_do_not_depend_on_fetch_start(self):
        """週足・月足の列の評価期間の行が、取得の始まりを 120 日前から 5 年前へずらしても同じ。"""
        five_years_before = self.eval_start - pd.Timedelta(days=5 * 365)
        reference = _indicators_from(self.history, five_years_before)
        got = self.data["AAA"]
        cols = self._mtf_columns(got)
        self.assertEqual(len(cols), 10)
        in_eval = got.index >= self.eval_start
        pd.testing.assert_frame_equal(
            got.loc[in_eval, cols], reference.loc[reference.index >= self.eval_start, cols]
        )

    def test_daily_columns_unchanged_from_120_day_fetch(self):
        """日足の列と行は、評価の始まりの 120 日前から取って作った表と同じ。"""
        before = _indicators_from(
            self.history, self.eval_start - pd.Timedelta(days=_WARMUP_CALENDAR_DAYS)
        )
        got = self.data["AAA"]
        daily_cols = [c for c in before.columns if not c.startswith(_MTF_PREFIXES)]
        self.assertIn("ema_fast", daily_cols)
        self.assertIn("macd", daily_cols)
        self.assertIn("rsi", daily_cols)
        pd.testing.assert_frame_equal(got[daily_cols], before[daily_cols])

    def test_one_download_per_symbol(self):
        """暖めの足のために取得の回数を増やさない。"""
        self.assertEqual(len(self.port.download_calls), 1)


class TestRuleGeneratorPromptColumnNames(unittest.TestCase):
    def test_prompt_lists_actual_mtf_column_names(self):
        """生成ルールへの指示の週足・月足の列の名前が、指標の関数の出す列と一致する。"""
        produced = {
            c
            for c in add_technical_indicators(_long_history().tail(400)).columns
            if c.startswith(_MTF_PREFIXES)
        }
        prompt = claude_rule_generator._SYSTEM_PROMPT
        self.assertEqual(set(getattr(claude_rule_generator, "_MTF_FEATURE_COLUMNS", ())), produced)
        for col in produced:
            self.assertIn(col, prompt)
        self.assertNotIn("w_/m_", prompt)


if __name__ == "__main__":
    unittest.main()
