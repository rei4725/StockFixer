"""japan_time.predicted_at_run_date を直に確かめ、2つの _run_date がそれと同じものかを見るテスト（#3594）"""

from datetime import date

import pytest

from src.reporting import query_service
from src.trading import pre_close_alert_service
from src.utils.japan_time import predicted_at_run_date


class TestPredictedAtRunDate:
    @pytest.mark.parametrize(
        "predicted_at", ["20261021_073000", "2026-10-21T07:30:00", "2026-10-21"]
    )
    def test_reads_date(self, predicted_at):
        assert predicted_at_run_date(predicted_at) == date(2026, 10, 21)

    @pytest.mark.parametrize("predicted_at", ["abc", ""])
    def test_returns_none_when_unreadable(self, predicted_at):
        assert predicted_at_run_date(predicted_at) is None


class TestRunDateIsShared:
    def test_pre_close_run_date_is_japan_time_function(self):
        assert pre_close_alert_service._run_date is predicted_at_run_date

    def test_query_service_run_date_is_japan_time_function(self):
        assert query_service._run_date is predicted_at_run_date
