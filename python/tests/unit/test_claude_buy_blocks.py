"""Claude の道で新規の buy を止める日の判定を直接確かめる（#2347）。

_params_unreadable（#1227）と _stale_prediction_reason（#1490）の分かれ目を押さえる。
時刻は freshness._local_now を差し替えて固定する。
"""

import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd

from src.trading.claude_buy_blocks import _params_unreadable, _stale_prediction_reason
from src.trading.execution.params import _PARAMS_UNREADABLE_COL

# 8:50 JST（コンテナの時計は UTC）
_NOW_UTC = datetime(2026, 10, 29, 23, 50, tzinfo=timezone.utc)
_TODAY_JST = "20261030"
_TODAY_RUN = "20261029_224343"  # 7:43 JST の今日の回
_YESTERDAY_RUN = "20261028_224343"  # 前の日の回
_BLOCK_SUFFIX = "ため新規の buy を止める（保有の sell は可）"
_LOCAL_NOW = "src.trading.execution.freshness._local_now"


class TestParamsUnreadable(unittest.TestCase):
    def test_no_column_is_false(self):
        df = pd.DataFrame({"symbol": ["7200", "9000"]})
        self.assertIs(_params_unreadable(df), False)

    def test_some_rows_true_is_true(self):
        df = pd.DataFrame(
            {"symbol": ["7200", "9000", "6758"], _PARAMS_UNREADABLE_COL: [False, True, False]}
        )
        self.assertIs(_params_unreadable(df), True)

    def test_all_rows_false_is_false(self):
        df = pd.DataFrame({"symbol": ["7200", "9000"], _PARAMS_UNREADABLE_COL: [False, False]})
        self.assertIs(_params_unreadable(df), False)


class TestStalePredictionReason(unittest.TestCase):
    def _reason(self, predictions, saved_day):
        stats: dict = {}
        with patch(_LOCAL_NOW, return_value=_NOW_UTC):
            reason = _stale_prediction_reason(predictions, saved_day, stats)
        return reason, stats

    def test_saved_day_none_skips_check(self):
        for df in (
            pd.DataFrame({"predicted_at": [_YESTERDAY_RUN]}),
            pd.DataFrame({"symbol": ["7200"]}),
        ):
            with self.subTest(columns=list(df.columns)):
                reason, stats = self._reason(df, None)
                self.assertIsNone(reason)
                self.assertNotIn("stale_prediction_reason", stats)

    def test_today_run_and_marker_returns_none(self):
        reason, stats = self._reason(pd.DataFrame({"predicted_at": [_TODAY_RUN]}), _TODAY_JST)
        self.assertIsNone(reason)
        self.assertNotIn("stale_prediction_reason", stats)

    def test_previous_day_run_blocks_with_reason_and_stats(self):
        reason, stats = self._reason(
            pd.DataFrame({"predicted_at": [_YESTERDAY_RUN, _YESTERDAY_RUN]}), _TODAY_JST
        )
        assert reason is not None
        self.assertTrue(reason.endswith(_BLOCK_SUFFIX))
        self.assertIn(_YESTERDAY_RUN, reason)
        self.assertIn(_TODAY_JST, reason)
        self.assertEqual(reason, f"{stats['stale_prediction_reason']}{_BLOCK_SUFFIX}")

    def test_missing_predicted_at_column_blocks_without_error(self):
        reason, stats = self._reason(pd.DataFrame({"symbol": ["7200"]}), _TODAY_JST)
        assert reason is not None
        self.assertTrue(reason.endswith(_BLOCK_SUFFIX))
        self.assertIn("行=0 件", reason)
        self.assertEqual(reason, f"{stats['stale_prediction_reason']}{_BLOCK_SUFFIX}")


if __name__ == "__main__":
    unittest.main()
