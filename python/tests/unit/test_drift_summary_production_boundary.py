"""日次のドリフト検査が production の版の境より後の採点だけで数えることのテスト（#2536）。"""

import glob
import os
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd
from tests.unit.models_dir_isolation import isolate_models_dir  # noqa: F401

import src.utils.data_path_utils as path_utils
import src.utils.db as db_module
from src.orchestration.jobs.drift_check import run_daily_drift_check
from src.prediction.db import load_drift_summary, save_prediction_accuracy

# 境は 2026-04-13 12:00:00 UTC。前の3件は旧モデル（外れ・誤差0.05）、後の2件は今のモデル（当たり・誤差0）
_BOUNDARY = datetime(2026, 4, 13, 12, 0, 0, tzinfo=timezone.utc)


def _row(predicted_at: str, match: bool, predicted_ratio: float) -> dict:
    return {
        "market": "jp",
        "symbol": "6861",
        "model_name": "production",
        "predicted_at": predicted_at,
        "horizon": 1,
        "predicted_price": 100.0,
        "actual_price": 101.0,
        "predicted_ratio": predicted_ratio,
        "actual_ratio": 0.01,
        "direction_match": match,
    }


class TestLoadDriftSummaryProductionBoundary(unittest.TestCase):
    def setUp(self):
        db_module.close_connection()
        self.tmp_dir = tempfile.mkdtemp()
        self.tmp_db = os.path.join(self.tmp_dir, "test.duckdb")
        self._orig_get_db_path = path_utils.get_db_path
        path_utils.get_db_path = lambda: self.tmp_db
        db_module.get_db_path = lambda: self.tmp_db
        db_module._tables_initialized = False
        save_prediction_accuracy(
            [
                _row("20260411_120000", False, 0.06),
                _row("20260412_120000", False, 0.06),
                # 境と同じ時刻の行は境の前（入れ替えの前の予想）として外す
                _row("20260413_120000", False, 0.06),
                _row("20260414_120000", True, 0.01),
                _row("20260415_120000", True, 0.01),
            ]
        )

    def tearDown(self):
        db_module.close_connection()
        path_utils.get_db_path = self._orig_get_db_path
        db_module.get_db_path = self._orig_get_db_path
        for path in glob.glob(self.tmp_db + "*"):
            if os.path.exists(path):
                os.remove(path)
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_since_counts_rows_after_boundary_only(self):
        df = load_drift_summary(horizon=1, recent_n=20, since=_BOUNDARY)
        self.assertEqual(len(df), 1)
        self.assertEqual(int(df.iloc[0]["n_samples"]), 2)
        self.assertAlmostEqual(float(df.iloc[0]["direction_accuracy"]), 1.0)
        self.assertAlmostEqual(float(df.iloc[0]["mean_abs_error"]), 0.0)
        self.assertEqual(df.iloc[0]["last_predicted_at"], "20260415_120000")

    def test_since_none_keeps_mixed_window(self):
        df = load_drift_summary(horizon=1, recent_n=20, since=None)
        self.assertEqual(int(df.iloc[0]["n_samples"]), 5)
        self.assertAlmostEqual(float(df.iloc[0]["direction_accuracy"]), 0.4)
        self.assertAlmostEqual(float(df.iloc[0]["mean_abs_error"]), 0.03)

    def test_since_none_equals_default(self):
        with_none = load_drift_summary(horizon=1, recent_n=3, since=None)
        default = load_drift_summary(horizon=1, recent_n=3)
        pd.testing.assert_frame_equal(with_none, default)
        self.assertEqual(int(default.iloc[0]["n_samples"]), 3)

    def test_recent_n_applies_after_boundary(self):
        df = load_drift_summary(horizon=1, recent_n=1, since=_BOUNDARY)
        self.assertEqual(int(df.iloc[0]["n_samples"]), 1)
        self.assertEqual(df.iloc[0]["last_predicted_at"], "20260415_120000")


@patch("src.orchestration.jobs.drift_check.record_drift_warn_streak")
@patch("src.prediction.db.load_drift_summary", return_value=pd.DataFrame())
def test_drift_check_passes_production_boundary(mock_load, _streak):
    with patch(
        "src.prediction.challenger_window.current_production_changed_at",
        return_value=_BOUNDARY,
    ), patch("src.utils.db.system_config.get_config_value", side_effect=lambda _k, d: d):
        run_daily_drift_check()

    mock_load.assert_called_once_with(
        horizon=1, recent_n=20, model_name="production", raise_on_error=True, since=_BOUNDARY
    )


@patch("src.orchestration.jobs.drift_check.record_drift_warn_streak")
@patch("src.prediction.db.load_drift_summary", return_value=pd.DataFrame())
def test_drift_check_without_boundary_keeps_call(mock_load, _streak):
    with patch(
        "src.prediction.challenger_window.current_production_changed_at",
        return_value=None,
    ), patch("src.utils.db.system_config.get_config_value", side_effect=lambda _k, d: d):
        run_daily_drift_check()

    mock_load.assert_called_once_with(
        horizon=1, recent_n=20, model_name="production", raise_on_error=True
    )
