"""miss_analysis モジュールのユニットテスト"""

import glob
import os
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

import pandas as pd

import src.utils.data_path_utils as path_utils
import src.utils.db as db_module
from src.prediction.db import load_top_prediction_misses, save_prediction_accuracy
from src.prediction.miss_analysis import (
    MissCauseFeature,
    _extract_dates,
    _warn_repeated_features,
    analyze_miss_causes,
    run_miss_analysis_batch,
)


def _recent_predicted_at(days_ago: int = 1) -> str:
    """since_days=30 フィルターに確実に収まる最近の predicted_at 文字列を返す。"""
    return (datetime.now() - timedelta(days=days_ago)).strftime("%Y%m%d_120000")


class _TmpDbTestCase(unittest.TestCase):
    def setUp(self):
        db_module.close_connection()
        self.tmp_dir = tempfile.mkdtemp()
        self.tmp_db = os.path.join(self.tmp_dir, "test.duckdb")
        self._orig_get_db_path = path_utils.get_db_path
        path_utils.get_db_path = lambda: self.tmp_db
        db_module.get_db_path = lambda: self.tmp_db
        db_module._tables_initialized = False

    def tearDown(self):
        db_module.close_connection()
        path_utils.get_db_path = self._orig_get_db_path
        db_module.get_db_path = self._orig_get_db_path
        for path in glob.glob(self.tmp_db + "*"):
            if os.path.exists(path):
                os.remove(path)
        if os.path.exists(self.tmp_dir):
            shutil.rmtree(self.tmp_dir, ignore_errors=True)


class TestExtractDates(unittest.TestCase):
    def test_jp_regular_run_returns_base_bar_date(self):
        # ふだんの JST 07:30 の回（UTC 前の日 22:30）は 2026-10-19
        self.assertEqual(_extract_dates(["20261019_223000"], "jp"), {"2026-10-19"})

    def test_jp_backfill_run_returns_previous_day(self):
        # JST 10:30（場中）の補完の回は、UTC の日付 10-20 でなく基準の足の 10-19
        self.assertEqual(_extract_dates(["20261020_013000"], "jp"), {"2026-10-19"})

    def test_us_after_utc_midnight_returns_ny_date(self):
        # UTC 10/20 01:30 は NY 10/19 21:30（引けの後）なので 2026-10-19
        self.assertEqual(_extract_dates(["20261020_013000"], "us"), {"2026-10-19"})

    def test_standard_format(self):
        # JST 21:00・18:00（引けの後）なので、その日の足
        result = _extract_dates(["20260403_120000", "20260404_090000"], "jp")
        self.assertEqual(result, {"2026-04-03", "2026-04-04"})

    def test_empty_list(self):
        self.assertEqual(_extract_dates([], "jp"), set())

    def test_invalid_format_skipped(self):
        result = _extract_dates(["invalid", "20260403_120000"], "jp")
        self.assertEqual(result, {"2026-04-03"})

    def test_duplicate_dates_deduplicated(self):
        # JST 4/3 18:00 と 4/4 00:00（引けの前）は、どちらも 4/3 の足
        result = _extract_dates(["20260403_090000", "20260403_150000"], "jp")
        self.assertEqual(result, {"2026-04-03"})

    def test_unknown_market_returns_utc_date(self):
        self.assertEqual(_extract_dates(["20261020_013000"], "xx"), {"2026-10-20"})


class TestLoadTopPredictionMisses(_TmpDbTestCase):
    def _insert_accuracy(self, rows):
        save_prediction_accuracy(rows)

    def test_returns_empty_when_no_data(self):
        df = load_top_prediction_misses(horizon=1, top_n=5, since_days=30)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertTrue(df.empty)

    def test_returns_top_n_by_abs_error(self):
        recent = _recent_predicted_at()
        rows = [
            {
                "market": "us",
                "symbol": "AAPL",
                "model_name": "production",
                "predicted_at": recent,
                "horizon": 1,
                "predicted_ratio": 0.05,
                "actual_ratio": -0.03,
            },
            {
                "market": "us",
                "symbol": "GOOG",
                "model_name": "production",
                "predicted_at": recent,
                "horizon": 1,
                "predicted_ratio": 0.01,
                "actual_ratio": -0.00,
            },
        ]
        self._insert_accuracy(rows)
        df = load_top_prediction_misses(horizon=1, top_n=5, since_days=30)
        self.assertFalse(df.empty)
        self.assertIn("abs_error", df.columns)
        # AAPL の外れ幅 0.08 > GOOG の外れ幅 0.01
        self.assertEqual(df.iloc[0]["symbol"], "AAPL")
        self.assertAlmostEqual(df.iloc[0]["abs_error"], 0.08)

    def test_excludes_null_actual_ratio(self):
        rows = [
            {
                "market": "us",
                "symbol": "TSLA",
                "model_name": "production",
                "predicted_at": "20260501_120000",
                "horizon": 1,
                "predicted_ratio": 0.05,
                "actual_ratio": None,
            },
        ]
        self._insert_accuracy(rows)
        df = load_top_prediction_misses(horizon=1, top_n=5, since_days=30)
        self.assertTrue(df.empty)

    def test_top_n_limit(self):
        recent = _recent_predicted_at()
        rows = [
            {
                "market": "us",
                "symbol": f"SYM{i}",
                "model_name": "production",
                "predicted_at": recent,
                "horizon": 1,
                "predicted_ratio": 0.01 * i,
                "actual_ratio": -0.01 * i,
            }
            for i in range(1, 6)
        ]
        self._insert_accuracy(rows)
        df = load_top_prediction_misses(horizon=1, top_n=3, since_days=30)
        self.assertEqual(len(df), 3)

    def test_filters_by_model_name(self):
        """production と challenger が混ざった表で、指定した model_name の外れだけ返す（#877）"""
        recent = _recent_predicted_at()
        rows = [
            {
                "market": "jp",
                "symbol": "7203",
                "model_name": model_name,
                "predicted_at": recent,
                "horizon": 1,
                "predicted_ratio": ratio,
                "actual_ratio": 0.0,
            }
            for model_name, ratio in (("production", 0.01), ("challenger", 0.2))
        ]
        self._insert_accuracy(rows)
        df = load_top_prediction_misses(horizon=1, top_n=5, since_days=30, model_name="production")
        self.assertEqual(list(df["model_name"]), ["production"])
        df_default = load_top_prediction_misses(horizon=1, top_n=5, since_days=30)
        self.assertEqual(list(df_default["model_name"]), ["production"])
        df_ch = load_top_prediction_misses(
            horizon=1, top_n=5, since_days=30, model_name="challenger"
        )
        self.assertEqual(list(df_ch["model_name"]), ["challenger"])


class TestAnalyzeMissCauses(unittest.TestCase):
    def _make_miss_df(self, market="us", symbol="AAPL"):
        return pd.DataFrame(
            [
                {
                    "market": market,
                    "symbol": symbol,
                    "model_name": "production",
                    # NY 4/1 18:00（引けの後）なので基準の足は 2026-04-01
                    "predicted_at": "20260401_220000",
                    "horizon": 1,
                    "predicted_ratio": 0.05,
                    "actual_ratio": -0.03,
                    "abs_error": 0.08,
                }
            ]
        )

    def _make_shap_df(self):
        return pd.DataFrame(
            [
                {"feature": "rsi_14", "shap_mean": 0.5, "shap_rank": 1, "trained_at": "20260301"},
                {
                    "feature": "volume_ma20",
                    "shap_mean": 0.3,
                    "shap_rank": 2,
                    "trained_at": "20260301",
                },
            ]
        )

    def _make_features_df(self, extreme=True):
        # 正常日は mean≈50, std≈2 になるよう安定した値を用意し、
        # 外れ日の値 (1.0) が確実に |z| > 1.5 になるようにする
        normal_dates = [f"2026-03-{d:02d}" for d in range(1, 21)]
        normal_rsi = [50.0 + (i % 5 - 2) * 0.5 for i in range(20)]  # 48.0〜51.0
        normal_vol = [1000.0 + (i % 5 - 2) * 10 for i in range(20)]  # 980〜1020
        miss_rsi = 1.0 if extreme else 50.0  # z ≈ -24 (extreme) or 0 (normal)
        miss_vol = 9000.0 if extreme else 1000.0
        base = pd.DataFrame(
            {
                "date": normal_dates + ["2026-04-01"],
                "rsi_14": normal_rsi + [miss_rsi],
                "volume_ma20": normal_vol + [miss_vol],
            }
        )
        return base

    def test_returns_empty_for_empty_miss_df(self):
        result = analyze_miss_causes("us", "AAPL", pd.DataFrame())
        self.assertEqual(result, [])

    def test_returns_empty_when_shap_missing(self):
        miss_df = self._make_miss_df()
        with patch("src.prediction.miss_analysis.load_shap_latest") as mock_shap, patch(
            "src.prediction.miss_analysis.load_stock_features"
        ) as mock_feat:
            mock_shap.return_value = pd.DataFrame()
            mock_feat.return_value = self._make_features_df()
            result = analyze_miss_causes("us", "AAPL", miss_df)
        self.assertEqual(result, [])

    def test_returns_empty_when_features_missing(self):
        miss_df = self._make_miss_df()
        with patch("src.prediction.miss_analysis.load_shap_latest") as mock_shap, patch(
            "src.prediction.miss_analysis.load_stock_features"
        ) as mock_feat:
            mock_shap.return_value = self._make_shap_df()
            mock_feat.return_value = None
            result = analyze_miss_causes("us", "AAPL", miss_df)
        self.assertEqual(result, [])

    def test_detects_extreme_feature_on_miss_day(self):
        miss_df = self._make_miss_df()
        with patch("src.prediction.miss_analysis.load_shap_latest") as mock_shap, patch(
            "src.prediction.miss_analysis.load_stock_features"
        ) as mock_feat:
            mock_shap.return_value = self._make_shap_df()
            mock_feat.return_value = self._make_features_df(extreme=True)
            result = analyze_miss_causes("us", "AAPL", miss_df)
        features_found = [r.feature for r in result]
        self.assertIn("rsi_14", features_found)

    def test_no_causes_when_no_extreme_values(self):
        miss_df = self._make_miss_df()
        with patch("src.prediction.miss_analysis.load_shap_latest") as mock_shap, patch(
            "src.prediction.miss_analysis.load_stock_features"
        ) as mock_feat:
            mock_shap.return_value = self._make_shap_df()
            mock_feat.return_value = self._make_features_df(extreme=False)
            result = analyze_miss_causes("us", "AAPL", miss_df)
        self.assertEqual(result, [])

    def test_result_sorted_by_shap_rank(self):
        miss_df = self._make_miss_df()
        with patch("src.prediction.miss_analysis.load_shap_latest") as mock_shap, patch(
            "src.prediction.miss_analysis.load_stock_features"
        ) as mock_feat:
            mock_shap.return_value = self._make_shap_df()
            mock_feat.return_value = self._make_features_df(extreme=True)
            result = analyze_miss_causes("us", "AAPL", miss_df)
        if len(result) > 1:
            for i in range(len(result) - 1):
                self.assertLessEqual(result[i].shap_rank, result[i + 1].shap_rank)

    def _make_base_bar_features_df(self):
        # 基準の足の日 2026-10-19 だけ異常、答えの日 2026-10-20 は平常
        normal_dates = [f"2026-09-{d:02d}" for d in range(1, 21)]
        normal_rsi = [50.0 + (i % 5 - 2) * 0.5 for i in range(20)]
        normal_vol = [1000.0 + (i % 5 - 2) * 10 for i in range(20)]
        return pd.DataFrame(
            {
                "date": normal_dates + ["2026-10-19", "2026-10-20"],
                "rsi_14": normal_rsi + [1.0, 50.0],
                "volume_ma20": normal_vol + [9000.0, 1000.0],
            }
        )

    def _analyze_at(self, market, predicted_at):
        miss_df = self._make_miss_df(market=market)
        miss_df["predicted_at"] = predicted_at
        with patch("src.prediction.miss_analysis.load_shap_latest") as mock_shap, patch(
            "src.prediction.miss_analysis.load_stock_features"
        ) as mock_feat:
            mock_shap.return_value = self._make_shap_df()
            mock_feat.return_value = self._make_base_bar_features_df()
            return analyze_miss_causes(market, "AAPL", miss_df)

    def test_jp_backfill_run_reads_base_bar_row(self):
        # JST 10:30（場中）の補完の回は、前の日 2026-10-19 の行を引く
        result = self._analyze_at("jp", "20261020_013000")
        self.assertEqual([r.feature for r in result], ["rsi_14", "volume_ma20"])

    def test_us_after_utc_midnight_reads_base_bar_row(self):
        # NY 10/19 の夜の回は、2026-10-19 の行を引く
        result = self._analyze_at("us", "20261020_013000")
        self.assertEqual([r.feature for r in result], ["rsi_14", "volume_ma20"])

    def _make_weekend_features_df(self):
        # 金曜 2026-12-11 だけ異常、木曜 12-10 は平常。週末 12-12・12-13 の行は無い（#3447）
        normal_dates = [f"2026-11-{d:02d}" for d in range(1, 21)]
        normal_rsi = [50.0 + (i % 5 - 2) * 0.5 for i in range(20)]
        normal_vol = [1000.0 + (i % 5 - 2) * 10 for i in range(20)]
        return pd.DataFrame(
            {
                "date": normal_dates + ["2026-12-10", "2026-12-11"],
                "rsi_14": normal_rsi + [50.0, 1.0],
                "volume_ma20": normal_vol + [1000.0, 9000.0],
            }
        )

    def _analyze_with(self, market, predicted_ats, features_df):
        miss_df = pd.concat([self._make_miss_df(market=market)] * len(predicted_ats))
        miss_df["predicted_at"] = predicted_ats
        with patch("src.prediction.miss_analysis.load_shap_latest") as mock_shap, patch(
            "src.prediction.miss_analysis.load_stock_features"
        ) as mock_feat:
            mock_shap.return_value = self._make_shap_df()
            mock_feat.return_value = features_df
            return analyze_miss_causes(market, "AAPL", miss_df)

    def test_jp_monday_morning_run_reads_previous_friday_row(self):
        # JST 12-14 月曜 07:45 の回は基準の日が 12-13 日曜。前の金曜 12-11 の行を引く（#3447）
        result = self._analyze_with("jp", ["20261213_224544"], self._make_weekend_features_df())
        self.assertEqual([r.feature for r in result], ["rsi_14", "volume_ma20"])
        self.assertEqual([r.miss_count for r in result], [1, 1])

    def test_us_sunday_evening_run_reads_previous_friday_row(self):
        # NY 12-13 日曜 17:45 の回は基準の日が 12-13 日曜。前の金曜 12-11 の行を引く（#3447）
        result = self._analyze_with("us", ["20261213_224544"], self._make_weekend_features_df())
        self.assertEqual([r.feature for r in result], ["rsi_14", "volume_ma20"])
        self.assertEqual([r.miss_count for r in result], [1, 1])

    def test_weekday_run_reads_same_row_as_before(self):
        # 平日の回（JST 12-11 金曜 07:30、基準の日 12-10 木曜）は 12-10 の行を引き、金曜の異常は拾わない
        result = self._analyze_with("jp", ["20261210_223000"], self._make_weekend_features_df())
        self.assertEqual(result, [])

    def test_two_misses_on_same_row_count_once(self):
        # 金曜の夜の補完の回と月曜の朝の回は、どちらも 12-11 の行に当たる。行は1つとして数える
        result = self._analyze_with(
            "jp", ["20261211_120000", "20261213_224544"], self._make_weekend_features_df()
        )
        self.assertEqual([r.miss_count for r in result], [1, 1])

    def test_miss_before_first_row_dropped_and_logged(self):
        # 基準の日以前に行が無い外れだけ落とし、落ちた数をログに出す
        with self.assertLogs("src.prediction.miss_analysis", level="INFO") as cm:
            result = self._analyze_with(
                "jp", ["20201010_120000", "20261213_224544"], self._make_weekend_features_df()
            )
        self.assertEqual([r.feature for r in result], ["rsi_14", "volume_ma20"])
        self.assertTrue(any("1件" in line for line in cm.output))

    def test_warn_repeated_features_logs_warning(self):
        causes = {
            ("us", "AAPL"): [MissCauseFeature("rsi_14", 1, 0.5, 3)],
            ("us", "GOOG"): [MissCauseFeature("rsi_14", 2, 0.4, 2)],
            ("jp", "7203"): [MissCauseFeature("rsi_14", 1, 0.6, 1)],
        }
        with self.assertLogs("src.prediction.miss_analysis", level="WARNING") as cm:
            _warn_repeated_features(causes, threshold=3)
        self.assertTrue(any("rsi_14" in line for line in cm.output))


class TestRunMissAnalysisBatch(unittest.TestCase):
    def test_empty_miss_df_returns_empty(self):
        result = run_miss_analysis_batch(pd.DataFrame())
        self.assertEqual(result, {})

    def test_groups_by_market_symbol(self):
        miss_df = pd.DataFrame(
            [
                {
                    "market": "us",
                    "symbol": "AAPL",
                    "model_name": "production",
                    "predicted_at": "20260401_120000",
                    "horizon": 1,
                    "predicted_ratio": 0.05,
                    "actual_ratio": -0.03,
                    "abs_error": 0.08,
                },
                {
                    "market": "us",
                    "symbol": "GOOG",
                    "model_name": "production",
                    "predicted_at": "20260401_120000",
                    "horizon": 1,
                    "predicted_ratio": 0.04,
                    "actual_ratio": -0.02,
                    "abs_error": 0.06,
                },
            ]
        )
        with patch("src.prediction.miss_analysis.analyze_miss_causes") as mock_analyze:
            mock_analyze.return_value = [MissCauseFeature("rsi_14", 1, 0.5, 2)]
            result = run_miss_analysis_batch(miss_df)
        self.assertEqual(mock_analyze.call_count, 2)
        self.assertIn(("us", "AAPL"), result)
        self.assertIn(("us", "GOOG"), result)


if __name__ == "__main__":
    unittest.main()
