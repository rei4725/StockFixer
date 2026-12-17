"""週のルールの評価とルールの候補の評価が、記録待ちの分割の段差のある足を評価しないこと（#3345）"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.backtest.rule_backtester import RuleBacktestDataError, run_rule_backtest
from src.backtest.rules.base import TradingRule

_PORT = "src.backtest.rule_backtester.get_backtest_data_port"


def _bars(last_ratio: float | None = None, tail: int = 2, periods: int = 60) -> pd.DataFrame:
    """穏やかに動く足。last_ratio を渡すと、最後の tail 本の値段をその比で掛ける。"""
    dates = pd.bdate_range(end="2024-12-27", periods=periods)
    close = 1000.0 + 5.0 * np.sin(np.arange(periods))
    if last_ratio is not None:
        close[-tail:] = close[-tail:] * last_ratio
    return pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.full(periods, 1_000_000.0),
        },
        index=dates,
    )


class _BuyEarlyRule(TradingRule):
    """5本目で買い、そのまま持つルール。"""

    name = "buy_early"
    description = "5本目で買う"

    def generate_signal(self, df: pd.DataFrame) -> pd.Series:
        signal = pd.Series(0, index=df.index)
        signal.iloc[5] = 1
        return signal


def _port(df: pd.DataFrame) -> MagicMock:
    port = MagicMock()
    port.download.side_effect = lambda ticker, start=None, end=None: df.copy()
    port.add_technical_indicators.side_effect = lambda d: d
    return port


class TestRunRuleBacktestPendingSplit(unittest.TestCase):
    def _run(self, df: pd.DataFrame, raise_on_fetch_failure: bool = True) -> list:
        with patch(_PORT, return_value=_port(df)):
            return run_rule_backtest(
                "jp",
                "7203",
                [_BuyEarlyRule()],
                "2024-09-01",
                "2024-12-28",
                raise_on_fetch_failure=raise_on_fetch_failure,
            )

    def test_split_step_raises(self):
        with self.assertLogs("src.backtest.rule_backtester", level="WARNING") as logs:
            with self.assertRaises(RuleBacktestDataError):
                self._run(_bars(0.5))
        # 段差の日（最後から2本目）と比を出す
        self.assertTrue(
            any("記録待ちの分割" in line and "2024-12-26 比 0.5" in line for line in logs.output),
            logs.output,
        )

    def test_reverse_split_step_raises(self):
        with self.assertRaises(RuleBacktestDataError):
            self._run(_bars(5.0))

    def test_split_step_returns_empty_without_raise(self):
        self.assertEqual(self._run(_bars(0.5), raise_on_fetch_failure=False), [])

    def test_no_step_is_evaluated(self):
        results = self._run(_bars())
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["rule"], "buy_early")
        self.assertGreater(results[0]["num_trades"], 0)

    def test_large_move_far_from_split_ratio_is_evaluated(self):
        results = self._run(_bars(0.6, tail=1))
        self.assertEqual(len(results), 1)
        self.assertGreater(results[0]["num_trades"], 0)


class TestEvaluateAllSymbolsPendingSplit(unittest.TestCase):
    def setUp(self):
        f = tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w", encoding="utf-8")
        json.dump({"jp": ["7203", "6758"]}, f)
        f.close()
        self.watchlist_path = f.name
        self.addCleanup(os.unlink, f.name)

    def _evaluate(self, ratio: float) -> tuple[dict, MagicMock, MagicMock, MagicMock]:
        from src.backtest.rule_selector import evaluate_all_symbols

        def _download(ticker, start=None, end=None):
            return _bars(ratio) if ticker.startswith("7203") else _bars()

        port = MagicMock()
        port.download.side_effect = _download
        port.add_technical_indicators.side_effect = lambda d: d
        with (
            patch("src.backtest.rule_selector._WATCHLIST_PATH", self.watchlist_path),
            patch("src.backtest.rule_selector.ALL_RULES", [_BuyEarlyRule()]),
            patch("src.backtest.rule_selector.load_held_symbols", return_value=set()),
            patch(_PORT, return_value=port),
            patch("src.backtest.rule_selector.upsert_rule_best") as upsert,
            patch("src.backtest.rule_selector.delete_rule_best") as delete,
            patch("src.backtest.rule_selector.mark_rule_best_sell_only") as mark,
        ):
            result = evaluate_all_symbols("jp", "2024-09-01", "2024-12-28")
        return result, upsert, delete, mark

    def _assert_kept(self, ratio: float) -> None:
        result, upsert, delete, mark = self._evaluate(ratio)
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["evaluated"], 1)
        touched = [c.kwargs.get("symbol") for m in (upsert, delete, mark) for c in m.call_args_list]
        self.assertNotIn("7203", touched)
        self.assertIn("6758", touched)

    def test_split_step_keeps_previous_row_and_counts_error(self):
        self._assert_kept(0.5)

    def test_reverse_split_step_keeps_previous_row_and_counts_error(self):
        self._assert_kept(5.0)


class TestLoadSymbolDataPendingSplit(unittest.TestCase):
    def _load(self, ratio: float | None, tail: int = 2) -> dict:
        from src.backtest.factory import _load_symbol_data

        df = _bars(ratio, tail=tail, periods=300)
        port = MagicMock()
        port.download.side_effect = lambda ticker, start=None, end=None: df.copy()
        port.add_technical_indicators.side_effect = lambda d, warmup=None: d
        with patch("src.backtest.factory.get_backtest_data_port", return_value=port):
            return _load_symbol_data("jp", ["AAA"], start="2024-01-01", end="2024-12-28")

    def test_split_step_symbol_is_skipped(self):
        with self.assertLogs("src.backtest.factory", level="WARNING") as logs:
            self.assertNotIn("AAA", self._load(0.5))
        self.assertTrue(any("記録待ちの分割" in line for line in logs.output))

    def test_reverse_split_step_symbol_is_skipped(self):
        self.assertNotIn("AAA", self._load(5.0))

    def test_no_step_symbol_is_kept(self):
        self.assertIn("AAA", self._load(None))

    def test_large_move_far_from_split_ratio_is_kept(self):
        self.assertIn("AAA", self._load(0.6, tail=1))
