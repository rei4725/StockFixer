"""
ユニットテスト: 8:50 の相関ゲートが、同じ回に全株を売る保有を外し、候補を1件ごとに測り直す

#2396: SL/TP・売りシグナルで手放す保有を数えて新規買いを止めない。
#3599: 保有1銘柄以下の朝も、同じ回に買う候補どうしの相関を見て、線を割る候補だけ飛ばす。
"""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.trading.brokers.base import OrderSide

from .test_order_corr_gate_pending import _make_broker, _row, _run, _sent

_DAYS = np.arange(16)
_A = np.where(_DAYS % 2 == 0, 0.01, -0.01)
_B = np.where(_DAYS % 4 < 2, 0.01, -0.01)
_C = np.where(_DAYS % 8 < 4, 0.01, -0.01)
_D = np.where(_DAYS < 8, 0.01, -0.01)  # A・B・C・D は互いに相関 0


def _moves(symbols, market, window):
    """7200・7201 は A、9001 は B、8000 は C、9002 は D の値動き"""
    pick = {"9001": _B, "8000": _C, "9002": _D}
    return pd.DataFrame({s: pick.get(s, _A) for s in symbols})


class TestExcludeExiting(unittest.TestCase):
    def test_drops_exiting_symbols(self):
        from src.trading.execution.corr_exits import exclude_exiting

        self.assertEqual(exclude_exiting({"9000", "9001", "P1"}, {"9000"}), ["9001", "P1"])


class TestGateIgnoresExits(unittest.TestCase):
    def test_sold_holdings_do_not_block_new_buy(self):
        """9000 を SL、9001 を売りシグナルで全株売る朝は、2銘柄を数えずに 8000 を買う（#2396）"""
        positions = [
            {"symbol": "9000", "qty": 100, "avg_price": 1000.0, "current_price": 900.0},
            {"symbol": "9001", "qty": 100, "avg_price": 1000.0, "current_price": 1000.0},
            {"symbol": "9002", "qty": 100, "avg_price": 1000.0, "current_price": 1000.0},
        ]
        broker = _make_broker(positions)
        predictions = pd.DataFrame([_row("9001", -0.03), _row("9002", 0.0), _row("8000", 0.03)])

        def moves(symbols, market, window):
            # 9000・9001・9002 は同じ値動き（3銘柄で ENC=1.0）。8000 は相関 0
            return pd.DataFrame({s: _C if s == "8000" else _A for s in symbols})

        with patch("src.trading.execution.runner.CORRELATION_ENC_THRESHOLD", 2.0):
            stats = _run(
                broker,
                predictions,
                patch("src.trading.correlation_risk._load_recent_returns", side_effect=moves),
            )
        sent = _sent(broker)
        self.assertIn(("9000", OrderSide.SELL), sent)
        self.assertIn(("9001", OrderSide.SELL), sent)
        self.assertIn(("8000", OrderSide.BUY), sent)
        self.assertFalse(stats["correlation_blocked"])
        self.assertEqual(stats["correlation_symbols"], ["9002"])


class TestCandidatesMeasuredEachBuy(unittest.TestCase):
    def test_correlated_second_candidate_is_skipped(self):
        """保有2銘柄（9001・9002）の朝、7200 を買った後、7200 と同じ値動きの 7201 は飛ばし、8000 は買う（#3599）

        3銘柄以下は平均相関 0.5 以下で通る（#3815）。9001・9002・7200 は相関 0 で通る。7201 を
        足すと4銘柄の ENC=4/(1+1/6*3)=2.67 で線 3.0 を割る。8000 は相関 0 で ENC=4.0 で通る。
        """
        positions = [
            {"symbol": "9001", "qty": 100, "avg_price": 1000.0, "current_price": 1000.0},
            {"symbol": "9002", "qty": 100, "avg_price": 1000.0, "current_price": 1000.0},
        ]
        broker = _make_broker(positions)
        predictions = pd.DataFrame(
            [
                _row("7200", 0.05),
                _row("7201", 0.04),
                _row("8000", 0.03),
                _row("9001", 0.0),
                _row("9002", 0.0),
            ]
        )
        with patch("src.trading.execution.runner.CORRELATION_ENC_THRESHOLD", 3.0):
            stats = _run(
                broker,
                predictions,
                patch("src.trading.correlation_risk._load_recent_returns", side_effect=_moves),
            )
        sent = _sent(broker)
        self.assertIn(("7200", OrderSide.BUY), sent)
        self.assertNotIn(("7201", OrderSide.BUY), sent)
        self.assertIn(("8000", OrderSide.BUY), sent)
        self.assertEqual(stats["skip_reasons"].get("correlation_gate"), 1)


if __name__ == "__main__":
    unittest.main()
