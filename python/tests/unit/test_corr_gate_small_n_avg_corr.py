"""
ユニットテスト: 数えた銘柄が2か3の日は、相関ゲートを平均相関の線で見る（#3815・#2592・#1949）

ENC = N / (1 + 平均相関 × (N - 1)) は N=2 で平均相関が 0 より大きければ必ず 2.0 を下回る。
2か3銘柄の日は平均相関が SMALL_N_MAX_AVG_CORRELATION 以下なら通し、4銘柄以上は ENC 2.0 のまま。
"""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.trading import correlation_risk
from src.trading.correlation_risk import evaluate_correlation_gate
from src.trading.types import CorrelationGateResult


def _returns_with_corr(n: int, rho: float, rows: int = 20) -> pd.DataFrame:
    """どの2銘柄の標本相関もちょうど rho になる n 銘柄のリターンの表。"""
    rng = np.random.default_rng(3815)
    raw = rng.standard_normal((rows, n + 1))
    raw -= raw.mean(axis=0)
    ortho, _ = np.linalg.qr(raw)
    factor = ortho[:, 0]
    cols = {f"S{i}": np.sqrt(rho) * factor + np.sqrt(1.0 - rho) * ortho[:, i + 1] for i in range(n)}
    return pd.DataFrame(cols) * 0.01


def _gate(n: int, rho: float) -> CorrelationGateResult:
    frame = _returns_with_corr(n, rho)
    with patch("src.trading.correlation_risk._load_recent_returns", return_value=frame):
        return evaluate_correlation_gate(list(frame.columns), "jp", window=20, enc_threshold=2.0)


class TestSmallNAvgCorrLine(unittest.TestCase):
    def test_line_value(self):
        self.assertEqual(getattr(correlation_risk, "SMALL_N_MAX_AVG_CORRELATION", None), 0.5)

    def test_two_symbols_low_corr_allowed(self):
        """保有2銘柄・平均相関 0.1 と 0.3 の日は止めない（#2592・#1949）"""
        for rho in (0.1, 0.3):
            with self.subTest(rho=rho):
                result = _gate(2, rho)
                self.assertAlmostEqual(result.avg_correlation, rho, places=8)
                self.assertTrue(result.is_allowed)
                self.assertIsNone(result.reason)

    def test_two_symbols_high_corr_blocked(self):
        """保有2銘柄・平均相関 0.9 の日は今までどおり止める"""
        result = _gate(2, 0.9)
        self.assertAlmostEqual(result.avg_correlation, 0.9, places=8)
        self.assertFalse(result.is_allowed)
        self.assertIn("銘柄数=2", result.reason or "")
        self.assertIn("平均相関=0.90", result.reason or "")

    def test_three_symbols_uses_avg_corr_line(self):
        """3銘柄は平均相関 0.3 で通り（ENC 1.875 でも）、0.6 で止まる"""
        allowed = _gate(3, 0.3)
        self.assertLess(allowed.enc, 2.0)
        self.assertTrue(allowed.is_allowed)
        blocked = _gate(3, 0.6)
        self.assertFalse(blocked.is_allowed)
        self.assertIn("銘柄数=3", blocked.reason or "")

    def test_five_symbols_high_corr_blocked(self):
        """保有5銘柄・平均相関 0.8 の集中した日は今と同じく止める（#1949）"""
        result = _gate(5, 0.8)
        self.assertAlmostEqual(result.enc, 5.0 / (1.0 + 0.8 * 4), places=8)
        self.assertFalse(result.is_allowed)
        self.assertIn("ENC=", result.reason or "")

    def test_four_symbols_keeps_enc_line(self):
        """4銘柄以上は ENC 2.0 の線のまま: 平均相関 0.4 は線 0.5 以下でも ENC 1.82 で止まる"""
        blocked = _gate(4, 0.4)
        self.assertLess(blocked.enc, 2.0)
        self.assertFalse(blocked.is_allowed)
        allowed = _gate(4, 0.3)
        self.assertGreaterEqual(allowed.enc, 2.0)
        self.assertTrue(allowed.is_allowed)


if __name__ == "__main__":
    unittest.main()
