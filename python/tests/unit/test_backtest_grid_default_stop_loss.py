"""損切りを最適化しないときの候補が本番の既定の損切りの線になることのテスト（#2332）。"""

import unittest
from unittest.mock import patch

import pandas as pd

from config.settings import DEFAULT_STOP_LOSS_PCT


def _wf_df():
    return pd.DataFrame(
        [
            {
                "total_return": 0.01,
                "sharpe_ratio": 1.0,
                "max_drawdown": -0.02,
                "num_trades": 2,
                "win_rate": 0.5,
                "avg_win": 0.02,
                "avg_loss": 0.01,
                "trade_returns": [0.02, -0.01],
            }
        ]
    )


def _run(optimize_risk: bool, default_stop_loss=None):
    from src.backtest.optimizer import run_optimization

    with patch("src.backtest.optimizer.grid.run_backtest_walk_forward") as mock_wf:
        mock_wf.side_effect = lambda **kwargs: (None, None, _wf_df())
        if default_stop_loss is None:
            result = run_optimization(
                market="jp",
                symbol="7203",
                threshold_min=0.01,
                threshold_max=0.01,
                threshold_step=0.01,
                optimize_risk=optimize_risk,
            )
        else:
            with patch("src.backtest.optimizer.grid.DEFAULT_STOP_LOSS_PCT", default_stop_loss):
                result = run_optimization(
                    market="jp",
                    symbol="7203",
                    threshold_min=0.01,
                    threshold_max=0.01,
                    threshold_step=0.01,
                    optimize_risk=optimize_risk,
                )
    passed = [call.kwargs["stop_loss_pct"] for call in mock_wf.call_args_list]
    return result, passed


class TestGridDefaultStopLoss(unittest.TestCase):
    def test_without_optimize_risk_uses_production_stop_loss(self):
        """optimize_risk=False では本番と同じ DEFAULT_STOP_LOSS_PCT で回し、結果にも書く"""
        self.assertGreater(DEFAULT_STOP_LOSS_PCT, 0)
        result, passed = _run(optimize_risk=False)
        self.assertEqual(passed, [DEFAULT_STOP_LOSS_PCT])
        self.assertEqual(list(result["stop_loss_pct"]), [DEFAULT_STOP_LOSS_PCT])

    def test_zero_default_keeps_none(self):
        """DEFAULT_STOP_LOSS_PCT が 0（本番も損切りを当てない）なら今のとおり None で回す"""
        result, passed = _run(optimize_risk=False, default_stop_loss=0.0)
        self.assertEqual(passed, [None])
        self.assertTrue(result["stop_loss_pct"].isna().all())

    def test_optimize_risk_candidates_unchanged(self):
        """optimize_risk=True の損切りの候補は変わらない"""
        _, passed = _run(optimize_risk=True)
        expected = [None, 0.02, 0.03, 0.05, 0.07, 0.10]
        self.assertEqual(sorted(set(passed), key=lambda v: -1 if v is None else v), expected)


if __name__ == "__main__":
    unittest.main()
