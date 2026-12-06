"""週次の外れ原因分析が production の版の境より後の外れだけを読むことのテスト（#2733）。

採点の行は版にかかわらず model_name="production" なので、入れ替え前のモデルの外れを
今のモデルの SHAP で読まないよう、load_top_prediction_misses に境を since で渡す。
"""

import glob
import os
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd

import src.utils.data_path_utils as path_utils
import src.utils.db as db_module
from src.infrastructure.persistence.analytics_query import PostgresAnalyticsQuery
from src.orchestration.jobs.weekly import run_weekly_report
from src.prediction.db import load_top_prediction_misses, save_prediction_accuracy

_BOUNDARY_PATH = "src.prediction.challenger_window.current_production_changed_at"


def _at(days_ago: int) -> datetime:
    """since_days=30 の窓に収まる、今日から days_ago 日前の 12:00:00 UTC を返す。"""
    day = datetime.now(timezone.utc) - timedelta(days=days_ago)
    return day.replace(hour=12, minute=0, second=0, microsecond=0)


def _row(symbol: str, predicted_at: datetime, predicted_ratio: float) -> dict:
    return {
        "market": "jp",
        "symbol": symbol,
        "model_name": "production",
        "predicted_at": predicted_at.strftime("%Y%m%d_%H%M%S"),
        "horizon": 1,
        "predicted_ratio": predicted_ratio,
        "actual_ratio": 0.0,
    }


class TestLoadTopPredictionMissesSince(unittest.TestCase):
    def setUp(self):
        db_module.close_connection()
        self.tmp_dir = tempfile.mkdtemp()
        self.tmp_db = os.path.join(self.tmp_dir, "test.duckdb")
        self._orig_get_db_path = path_utils.get_db_path
        path_utils.get_db_path = lambda: self.tmp_db
        db_module.get_db_path = lambda: self.tmp_db
        db_module._tables_initialized = False
        # 境は5日前の 12:00:00 UTC。旧モデルの外れ（境の前と境と同じ時刻）は大きく、
        # 今のモデルの外れ（境の後）は小さい。同じ銘柄に前と後を混ぜる
        self.boundary = _at(5)
        save_prediction_accuracy(
            [
                _row("7203", _at(10), 0.09),
                _row("7203", _at(8), 0.08),
                # 境と同じ時刻の行は境の前（入れ替えの前の予想）として外す
                _row("7203", self.boundary, 0.07),
                _row("7203", _at(3), 0.02),
                _row("6861", _at(2), 0.03),
                _row("7203", _at(1), 0.01),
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

    def test_since_returns_top_misses_after_boundary_only(self):
        df = load_top_prediction_misses(horizon=1, top_n=2, since_days=30, since=self.boundary)
        self.assertEqual(
            list(df["predicted_at"]),
            [_at(2).strftime("%Y%m%d_%H%M%S"), _at(3).strftime("%Y%m%d_%H%M%S")],
        )
        self.assertEqual(list(df["symbol"]), ["6861", "7203"])
        self.assertAlmostEqual(float(df.iloc[0]["abs_error"]), 0.03)

    def test_since_returns_all_rows_after_boundary(self):
        df = load_top_prediction_misses(horizon=1, top_n=10, since_days=30, since=self.boundary)
        self.assertEqual(len(df), 3)

    def test_since_naive_utc_is_same_as_aware(self):
        naive = self.boundary.replace(tzinfo=None)
        df = load_top_prediction_misses(horizon=1, top_n=10, since_days=30, since=naive)
        self.assertEqual(len(df), 3)

    def test_since_none_keeps_mixed_rows(self):
        df = load_top_prediction_misses(horizon=1, top_n=2, since_days=30, since=None)
        self.assertEqual(
            list(df["predicted_at"]),
            [_at(10).strftime("%Y%m%d_%H%M%S"), _at(8).strftime("%Y%m%d_%H%M%S")],
        )

    def test_since_none_equals_default(self):
        with_none = load_top_prediction_misses(horizon=1, top_n=10, since_days=30, since=None)
        default = load_top_prediction_misses(horizon=1, top_n=10, since_days=30)
        pd.testing.assert_frame_equal(with_none, default)
        self.assertEqual(len(default), 6)


def _run_weekly_report(changed_at) -> MagicMock:
    mock_misses = MagicMock(return_value=pd.DataFrame())
    with patch("src.prediction.db.load_drift_summary", return_value=pd.DataFrame()), patch(
        _BOUNDARY_PATH, return_value=changed_at
    ), patch("src.prediction.db.load_weekly_accuracy_summary", return_value=pd.DataFrame()), patch(
        "src.prediction.db.save_weekly_accuracy_snapshot"
    ), patch(
        "src.utils.japan_time.now_jst", return_value=datetime(2026, 12, 3, 9, 0, 0)
    ), patch.object(
        PostgresAnalyticsQuery, "paper_real_diff_summary", return_value={"tracked_count": 0}
    ), patch.object(
        PostgresAnalyticsQuery, "weekly_accuracy_snapshots", return_value=pd.DataFrame()
    ), patch(
        "src.reporting.discord.discord_utils.send_weekly_report"
    ), patch(
        "src.reporting.discord.discord_utils.send_webhook_text"
    ), patch(
        "src.reporting.llm_review.generate_weekly_review", return_value=None
    ), patch(
        "src.infrastructure.llm.factory.get_text_review_port"
    ), patch(
        "src.prediction.db.load_top_prediction_misses", mock_misses
    ), patch(
        "src.prediction.miss_analysis.run_miss_analysis_batch", return_value=[]
    ), patch(
        "src.reporting.discord.discord_utils.send_miss_analysis_summary"
    ), patch(
        "src.orchestration.jobs.weekly.run_weekly_paper_results"
    ):
        run_weekly_report()
    return mock_misses


def test_weekly_miss_analysis_passes_boundary_as_since():
    """週次の外れ原因分析は、production の版の境より後の外れを読む。"""
    changed_at = datetime(2026, 11, 23, 13, 35, 13, tzinfo=timezone.utc)
    mock_misses = _run_weekly_report(changed_at)

    mock_misses.assert_called_once_with(
        horizon=1, top_n=10, since_days=30, model_name="production", since=changed_at
    )


def test_weekly_miss_analysis_without_boundary_keeps_call():
    """境が分からなければ、今までと同じ呼び方で外れを読む。"""
    mock_misses = _run_weekly_report(None)

    mock_misses.assert_called_once()
    args, kwargs = mock_misses.call_args
    assert args == ()
    assert kwargs.pop("since", None) is None
    assert kwargs == {"horizon": 1, "top_n": 10, "since_days": 30, "model_name": "production"}
