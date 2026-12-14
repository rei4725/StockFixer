"""バックテスト UI の Walk-Forward のタブが期間の指定を黙って捨てないこと（#3258）。

WF は銘柄の全期間を分割して流し、期間の絞りを受け取らない。開始日か終了日が入っていれば
_run_walk_forward を呼ばずに警告を出す。
"""

import datetime
from unittest.mock import patch

import pandas as pd
from tests.unit.test_backtest_ui_slippage import _RUN_WF, _UiMixin

_START = "開始日"
_END = "終了日"


class TestWalkForwardTabRejectsPeriod(_UiMixin):
    def _run_wf(self, overrides):
        with patch(
            "src.backtest.pipeline.run_backtest_walk_forward",
            return_value=(None, None, pd.DataFrame()),
        ) as mock_wf:
            module = self._run_ui({**overrides, _RUN_WF: True})
        return module, mock_wf

    def test_start_date_blocks_walk_forward(self):
        _, mock_wf = self._run_wf({_START: datetime.date(2024, 1, 1)})
        mock_wf.assert_not_called()

    def test_end_date_blocks_walk_forward(self):
        _, mock_wf = self._run_wf({_END: datetime.date(2024, 12, 31)})
        mock_wf.assert_not_called()

    def test_no_period_runs_walk_forward_as_before(self):
        _, mock_wf = self._run_wf({})
        mock_wf.assert_called_once()

    def test_period_error_helper(self):
        module = self._run_ui()
        self.assertIsNotNone(module.walk_forward_period_warning(datetime.date(2024, 1, 1), None))
        self.assertIsNotNone(module.walk_forward_period_warning(None, datetime.date(2024, 1, 1)))
        self.assertIsNone(module.walk_forward_period_warning(None, None))
