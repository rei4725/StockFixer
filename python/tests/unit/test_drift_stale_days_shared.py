"""予想の止まった銘柄を外す日数が、3つの判定で同じ定数であることの確かめ（#3640）。"""

from src.orchestration.jobs import drift_check, weekly_drift_alert
from src.reporting import dashboard, drift_thresholds


def test_drift_stale_days_value_is_ten():
    assert drift_thresholds.DRIFT_STALE_DAYS == 10


def test_three_modules_use_shared_stale_days():
    shared = drift_thresholds.DRIFT_STALE_DAYS
    assert drift_check.DRIFT_STALE_DAYS is shared
    assert weekly_drift_alert.DRIFT_STALE_DAYS is shared
    assert dashboard.DRIFT_STALE_DAYS is shared


def test_old_copies_are_gone():
    assert not hasattr(drift_check, "_STALE_DAYS")
    assert not hasattr(weekly_drift_alert, "_STALE_DAYS")
    assert not hasattr(dashboard, "_DRIFT_STALE_DAYS")
