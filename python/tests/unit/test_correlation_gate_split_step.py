"""
ユニットテスト: 相関のゲートが分割の比の段差の日のリターンを使わない（#3288）

記録待ちの分割で終値が約半分になった1本があると、その銘柄の分散がその1本でほぼ決まり、
ほかの銘柄との相関が 0 に近づいて ENC が上がり、相関の高い候補もゲートを通っていた。
"""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.trading.correlation_risk import (
    _load_recent_returns,
    evaluate_correlation_gate,
    filter_correlated_candidates,
)

STEP_AT = 15


def _frame(a_step: float = 1.0, short_c: int = 0, c_step: float = 1.0) -> pd.DataFrame:
    """A と B は同じ動きの 21 本の日足。A は STEP_AT 本目から a_step 倍になる。

    short_c が正なら、C は A と同じ動きの直近 short_c 本だけを持ち、最後から3本目から c_step 倍になる。
    """
    rng = np.random.default_rng(3288)
    dates = pd.bdate_range(end="2026-12-11", periods=21)
    moves = rng.normal(0.0, 0.01, 21)
    base = np.cumprod(1.0 + moves)
    a = 1000.0 * base
    a[STEP_AT:] *= a_step
    b = 500.0 * np.cumprod(1.0 + moves + rng.normal(0.0, 0.001, 21))
    rows = [{"symbol": "A", "ts": ts, "close": float(v)} for ts, v in zip(dates, a)]
    rows += [{"symbol": "B", "ts": ts, "close": float(v)} for ts, v in zip(dates, b)]
    if short_c:
        c = 200.0 * base
        c[-3:] *= c_step
        rows += [
            {"symbol": "C", "ts": ts, "close": float(v)}
            for ts, v in zip(dates[-short_c:], c[-short_c:])
        ]
    return pd.DataFrame(rows)


def _patched(frame: pd.DataFrame):
    conn_cm = MagicMock()
    conn_cm.__enter__.return_value = MagicMock()
    return (
        patch("src.trading.correlation_risk._db_connection", return_value=conn_cm),
        patch("src.trading.correlation_risk.pd.read_sql", return_value=frame),
    )


def _load(frame: pd.DataFrame, symbols: list, window: int = 20) -> pd.DataFrame:
    db, sql = _patched(frame)
    with db, sql:
        return _load_recent_returns(symbols, "jp", window)


class TestLoadRecentReturnsSplitStep(unittest.TestCase):
    def test_split_step_day_return_is_left_out_and_warned(self):
        with self.assertLogs("src.trading.correlation_risk", level="WARNING") as logs:
            returns = _load(_frame(a_step=0.5), ["A", "B"])

        step_day = pd.bdate_range(end="2026-12-11", periods=21)[STEP_AT]
        self.assertNotIn(step_day, returns.index)
        self.assertEqual(len(returns), 19)
        self.assertGreater(returns["A"].corr(returns["B"]), 0.9)
        self.assertLess(returns["A"].abs().max(), 0.1)
        message = "\n".join(logs.output)
        self.assertIn("A", message)
        self.assertIn(step_day.strftime("%Y-%m-%d"), message)
        self.assertIn("0.5", message)

    def test_no_step_keeps_all_returns(self):
        returns = _load(_frame(), ["A", "B"])
        self.assertEqual(len(returns), 20)

    def test_large_move_far_from_split_ratio_keeps_return(self):
        returns = _load(_frame(a_step=0.42), ["A", "B"])
        step_day = pd.bdate_range(end="2026-12-11", periods=21)[STEP_AT]
        self.assertEqual(len(returns), 20)
        self.assertIn(step_day, returns.index)
        self.assertLess(returns.loc[step_day, "A"], -0.5)

    def test_short_symbol_with_step_follows_existing_rule(self):
        # 段差の無い C は 11 本（リターン 10 本 = 必要な数）で残る
        kept = _load(_frame(short_c=11), ["A", "B", "C"])
        self.assertEqual(list(kept.columns), ["A", "B", "C"])
        self.assertEqual(len(kept), 10)

        # 段差の日を外すと共通のリターンが 9 本に減り、今の欠けの決まりで C が外れる
        returns = _load(_frame(short_c=11, c_step=0.5), ["A", "B", "C"])
        self.assertEqual(list(returns.columns), ["A", "B"])
        self.assertEqual(len(returns), 20)


class TestGateWithSplitStep(unittest.TestCase):
    def _gate(self, frame: pd.DataFrame):
        db, sql = _patched(frame)
        with db, sql:
            return evaluate_correlation_gate(["A", "B"], "jp", window=20, enc_threshold=1.5)

    def test_enc_blocks_with_split_step_like_without(self):
        without = self._gate(_frame())
        with_step = self._gate(_frame(a_step=0.5))

        self.assertFalse(without.is_allowed)
        self.assertFalse(with_step.is_allowed)
        self.assertGreater(with_step.avg_correlation, 0.9)
        self.assertLess(with_step.enc, 1.5)

    def test_filter_blocks_candidate_with_split_step(self):
        db, sql = _patched(_frame(a_step=0.5))
        with db, sql:
            allowed, blocked = filter_correlated_candidates(["A"], ["B"], "jp", window=20)

        self.assertEqual(allowed, [])
        self.assertEqual(blocked, ["A"])


if __name__ == "__main__":
    unittest.main()
