"""
ユニットテスト: 相関ゲートの結果の銘柄数と一覧は、ENC を数えた銘柄にそろえる（#2975）

DuckDB は MagicMock で差し替える。
"""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.trading.correlation_risk import evaluate_correlation_gate
from src.trading.types import CorrelationGateResult


def _frame(short_bars: int) -> pd.DataFrame:
    """A と B は 21 本の日足（高い相関）、C は直近 short_bars 本だけの表。"""
    np.random.seed(7)
    dates = pd.bdate_range("2026-09-21", periods=21)
    base = 100.0 + np.cumsum(np.random.randn(21))
    closes = {
        "A": base,
        "B": base + np.random.randn(21) * 0.05,
        "C": 50.0 + np.cumsum(np.random.randn(21)),
    }
    rows = []
    for sym, values in closes.items():
        start = 21 - short_bars
        if sym != "C":
            start = 0
        for ts, close in zip(dates[start:], values[start:]):
            rows.append({"symbol": sym, "ts": ts, "close": float(close)})
    return pd.DataFrame(rows)


def _gate(frame: pd.DataFrame, symbols: list[str]) -> CorrelationGateResult:
    conn_cm = MagicMock()
    conn_cm.__enter__.return_value = MagicMock()
    with (
        patch("src.trading.correlation_risk._db_connection", return_value=conn_cm),
        patch("src.trading.correlation_risk.pd.read_sql", return_value=frame),
    ):
        return evaluate_correlation_gate(symbols, "jp", window=20, enc_threshold=2.0)


class TestCorrelationGateCountedSymbols(unittest.TestCase):
    def test_dropped_symbol_is_not_counted_in_result(self):
        """C の日足が窓の半分より短ければ、n_symbols と symbols は A と B だけになる"""
        frame = _frame(short_bars=4)
        expected = (
            frame[frame["symbol"] != "C"]
            .pivot(index="ts", columns="symbol", values="close")
            .pct_change()
            .dropna()
        )
        expected_corr = abs(expected["A"].corr(expected["B"]))

        result = _gate(frame, ["A", "B", "C"])

        self.assertEqual(result.n_symbols, 2)
        self.assertEqual(result.symbols, ["A", "B"])
        self.assertAlmostEqual(result.enc, 2.0 / (1.0 + expected_corr), places=10)
        self.assertFalse(result.is_allowed)

    def test_reason_counts_and_names_dropped_symbol(self):
        """理由の文の銘柄数は ENC を数えた数で、外した銘柄の名前を書く"""
        result = _gate(_frame(short_bars=4), ["A", "B", "C"])

        self.assertIsNotNone(result.reason)
        self.assertIn("銘柄数=2", result.reason or "")
        self.assertNotIn("銘柄数=3", result.reason or "")
        self.assertIn("C", result.reason or "")

    def test_no_dropped_symbol_keeps_given_list(self):
        """外す銘柄が無い朝は、渡した一覧と数のまま返し、理由の文に外しを書かない"""
        frame = _frame(short_bars=21)

        result = _gate(frame, ["C", "A", "B"])

        self.assertEqual(result.n_symbols, 3)
        self.assertEqual(result.symbols, ["C", "A", "B"])
        if result.reason is not None:
            self.assertIn("銘柄数=3", result.reason)
            self.assertNotIn("外した", result.reason)


if __name__ == "__main__":
    unittest.main()
