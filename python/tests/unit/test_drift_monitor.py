"""ユニットテスト: prediction/drift_monitor (R-274)"""

from __future__ import annotations

import unittest
from datetime import date, datetime, timedelta
from typing import Optional
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd

from src.prediction.drift_monitor import (
    DriftMonitorResult,
    _load_weekly_hit_rates_direct,
    _load_weekly_hit_rates_from_snapshots,
    check_weekly_hit_rate_drift,
)
from src.utils.db._connection import _db_connection


class TestLoadWeeklyHitRatesFromSnapshots(unittest.TestCase):
    @patch("src.prediction.drift_monitor.load_weekly_accuracy_snapshots")
    def test_returns_empty_when_no_snapshots(self, mock_load):
        mock_load.return_value = pd.DataFrame()
        result = _load_weekly_hit_rates_from_snapshots(n_weeks=4)
        self.assertTrue(result.empty)

    @patch("src.prediction.drift_monitor.load_weekly_accuracy_snapshots")
    def test_aggregates_by_week(self, mock_load):
        mock_load.return_value = pd.DataFrame(
            {
                "week_start": ["2026-05-04", "2026-05-04", "2026-04-27", "2026-04-27"],
                "market": ["jp", "us", "jp", "us"],
                "symbol": ["7203", "AAPL", "7203", "AAPL"],
                "direction_accuracy": [0.6, 0.8, 0.7, 0.5],
                "mean_abs_error": [0.01, 0.02, 0.015, 0.025],
                "n_samples": [10, 10, 10, 10],
            }
        )
        result = _load_weekly_hit_rates_from_snapshots(n_weeks=4)
        self.assertEqual(len(result), 2)
        self.assertIn("week_start", result.columns)
        self.assertIn("hit_rate", result.columns)
        # 2026-05-04 週の平均: (0.6 + 0.8) / 2 = 0.7
        week_05_04 = result[result["week_start"] == "2026-05-04"].iloc[0]
        self.assertAlmostEqual(week_05_04["hit_rate"], 0.7)

    @patch("src.prediction.drift_monitor.load_weekly_accuracy_snapshots")
    def test_sorted_descending(self, mock_load):
        mock_load.return_value = pd.DataFrame(
            {
                "week_start": ["2026-04-27", "2026-05-04"],
                "market": ["jp", "jp"],
                "symbol": ["7203", "7203"],
                "direction_accuracy": [0.6, 0.7],
                "mean_abs_error": [0.01, 0.01],
                "n_samples": [10, 10],
            }
        )
        result = _load_weekly_hit_rates_from_snapshots(n_weeks=4)
        self.assertEqual(result.iloc[0]["week_start"], "2026-05-04")


class TestCheckWeeklyHitRateDrift(unittest.TestCase):
    def _make_weekly_df(self, weeks_data: list[tuple[str, float]]) -> pd.DataFrame:
        return pd.DataFrame(
            {"week_start": [w for w, _ in weeks_data], "hit_rate": [h for _, h in weeks_data]}
        )

    @patch("src.prediction.drift_monitor._load_weekly_hit_rates")
    def test_returns_not_drifted_when_data_insufficient(self, mock_load):
        mock_load.return_value = pd.DataFrame()
        result = check_weekly_hit_rate_drift(weeks=4, threshold=0.05)
        self.assertIsInstance(result, DriftMonitorResult)
        self.assertFalse(result.is_drifted)
        self.assertIsNone(result.current_hit_rate)

    @patch("src.prediction.drift_monitor._load_weekly_hit_rates")
    def test_detects_drift_when_below_threshold(self, mock_load):
        # 当週 0.50, 過去4週平均 0.65 → 低下率 ≈ 23% > 5% → ドリフト
        mock_load.return_value = self._make_weekly_df(
            [
                ("2026-05-11", 0.50),
                ("2026-05-04", 0.65),
                ("2026-04-27", 0.63),
                ("2026-04-20", 0.67),
                ("2026-04-13", 0.65),
            ]
        )
        result = check_weekly_hit_rate_drift(weeks=4, threshold=0.05)
        self.assertTrue(result.is_drifted)
        self.assertAlmostEqual(result.current_hit_rate, 0.50)
        self.assertAlmostEqual(result.avg_hit_rate, 0.65)
        self.assertGreater(result.drop_ratio, 0.05)

    @patch("src.prediction.drift_monitor._load_weekly_hit_rates")
    def test_no_drift_when_within_threshold(self, mock_load):
        # 当週 0.63, 過去4週平均 0.65 → 低下率 ≈ 3% < 5% → ドリフトなし
        mock_load.return_value = self._make_weekly_df(
            [
                ("2026-05-11", 0.63),
                ("2026-05-04", 0.65),
                ("2026-04-27", 0.64),
                ("2026-04-20", 0.66),
                ("2026-04-13", 0.65),
            ]
        )
        result = check_weekly_hit_rate_drift(weeks=4, threshold=0.05)
        self.assertFalse(result.is_drifted)

    @patch("src.prediction.drift_monitor._load_weekly_hit_rates")
    def test_drop_ratio_calculation(self, mock_load):
        # avg=0.80, current=0.72 → drop = (0.80-0.72)/0.80 = 0.10
        mock_load.return_value = self._make_weekly_df(
            [
                ("2026-05-11", 0.72),
                ("2026-05-04", 0.80),
                ("2026-04-27", 0.80),
            ]
        )
        result = check_weekly_hit_rate_drift(weeks=2, threshold=0.05)
        self.assertAlmostEqual(result.drop_ratio, 0.10, places=3)
        self.assertTrue(result.is_drifted)

    @patch("src.prediction.drift_monitor._load_weekly_hit_rates")
    def test_result_fields_populated(self, mock_load):
        mock_load.return_value = self._make_weekly_df(
            [
                ("2026-05-11", 0.60),
                ("2026-05-04", 0.70),
                ("2026-04-27", 0.70),
            ]
        )
        result = check_weekly_hit_rate_drift(weeks=2, threshold=0.05)
        self.assertEqual(result.current_week, "2026-05-11")
        self.assertEqual(result.alert_weeks, 2)
        self.assertAlmostEqual(result.alert_threshold, 0.05)
        self.assertIsNotNone(result.checked_at)

    @patch("src.prediction.drift_monitor._load_weekly_hit_rates")
    def test_single_week_data_returns_no_drift(self, mock_load):
        mock_load.return_value = self._make_weekly_df([("2026-05-11", 0.50)])
        result = check_weekly_hit_rate_drift(weeks=4, threshold=0.05)
        self.assertFalse(result.is_drifted)
        self.assertIsNone(result.current_hit_rate)

    @patch("src.prediction.drift_monitor._load_weekly_hit_rates")
    def test_improvement_not_flagged(self, mock_load):
        # 当週が平均より高い場合 (改善) はドリフトなし
        mock_load.return_value = self._make_weekly_df(
            [
                ("2026-05-11", 0.80),
                ("2026-05-04", 0.60),
                ("2026-04-27", 0.60),
            ]
        )
        result = check_weekly_hit_rate_drift(weeks=2, threshold=0.05)
        self.assertFalse(result.is_drifted)
        self.assertLessEqual(result.drop_ratio, 0.0)


class TestLoadWeeklyHitRatesDirect(unittest.TestCase):
    """_load_weekly_hit_rates_direct のテスト。

    Postgres移行前は ``_db_connection`` を丸ごとモックし DuckDB 特有の
    ``.execute().fetchdf()`` チェーンを差し替えていたが、実装が
    ``pd.read_sql`` へ移行したことでこのモック構造は実際の呼び出し経路と
    一致しなくなった。実Postgres接続（``_isolate_db`` フィクスチャ経由、
    テスト終了時にロールバック）へ ``prediction_accuracy`` 行を直接
    INSERT して検証するよう書き換えた。
    """

    def _insert_accuracy_row(self, con, checked_at: str, direction_match: bool) -> None:
        con.execute(
            """
            INSERT INTO prediction_accuracy
                (market, symbol, model_name, predicted_at, horizon, direction_match, checked_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            ["jp", "7203", "production", checked_at[:10], 1, direction_match, checked_at],
        )

    def test_returns_dataframe_on_success(self):
        with _db_connection() as con:
            self._insert_accuracy_row(con, "2026-05-04 00:00:00", True)
            self._insert_accuracy_row(con, "2026-04-27 00:00:00", False)

        result = _load_weekly_hit_rates_direct(n_weeks=4, horizon=1)
        self.assertFalse(result.empty)
        self.assertIn("week_start", result.columns)
        self.assertIn("hit_rate", result.columns)

    def test_returns_empty_on_empty_query(self):
        result = _load_weekly_hit_rates_direct(n_weeks=4, horizon=999)
        self.assertTrue(result.empty)

    @patch("src.prediction.drift_monitor.pd.read_sql", side_effect=RuntimeError("DB error"))
    def test_raises_on_read_exception(self, _mock_read_sql):
        """読み込みの失敗はデータ不足（空の表）に倒さず投げる（#2427）"""
        with self.assertRaises(RuntimeError):
            _load_weekly_hit_rates_direct(n_weeks=4, horizon=1)


class TestDriftReadFailure(unittest.TestCase):
    """読めない回をデータ不足と分け、月報の検査失敗に届けること（#2427）。"""

    # スナップショットと直接集計はどちらも同じ pandas の read_sql で読むため、1つの差し替えで両方に効く

    @patch("src.prediction.drift_monitor.pd.read_sql", side_effect=RuntimeError("db down"))
    def test_both_reads_fail_raises(self, _mock_read_sql):
        with self.assertRaises(RuntimeError):
            check_weekly_hit_rate_drift(weeks=4, threshold=0.05)

    @patch(
        "src.prediction.drift_monitor._load_weekly_hit_rates_direct",
        side_effect=RuntimeError("direct down"),
    )
    @patch(
        "src.prediction.drift_monitor.load_weekly_accuracy_snapshots", return_value=pd.DataFrame()
    )
    def test_snapshots_empty_direct_fails_raises(self, _mock_snap, _mock_direct):
        """スナップショットが0件で直接集計が落ちた回も、データ不足にしない"""
        with self.assertRaises(RuntimeError):
            check_weekly_hit_rate_drift(weeks=4, threshold=0.05)

    @patch("src.prediction.drift_monitor.pd.read_sql", return_value=pd.DataFrame())
    def test_zero_rows_returns_insufficient(self, _mock_read_sql):
        result = check_weekly_hit_rate_drift(weeks=4, threshold=0.05)
        self.assertFalse(result.is_drifted)
        self.assertIsNone(result.current_week)


class TestWeeklyHitRateWeekWindow(unittest.TestCase):
    """週の記録と直接集計が、その週に予想した採点の行だけで的中率を出すこと（#1023）。

    5週 × 2銘柄 × 5日の採点の行を置く。前の4週は A=3/5・B=2/5（平均 0.50）、
    当週だけ A=2/5・B=2/5（平均 0.40）。銘柄ごとの直近30件の窓では当週が
    (0.56 + 0.40) / 2 = 0.48 に薄まり、下がりが4%で線の5%に届かない。
    """

    @staticmethod
    def _this_monday() -> date:
        today = date.today()
        return today - timedelta(days=today.weekday())

    def _insert_rows(self, rescored_now: bool) -> None:
        current = self._this_monday()
        with _db_connection() as con:
            for w in range(5):
                monday = current - timedelta(weeks=w)
                hits = {"A": 2, "B": 2} if w == 0 else {"A": 3, "B": 2}
                for symbol, n_hit in hits.items():
                    for d in range(5):
                        day = monday + timedelta(days=d)
                        # 毎日の採点し直しで、古い予想の checked_at も今に書き換わる
                        checked_at = datetime.now() if rescored_now else day + timedelta(days=1)
                        # 予想の向きは上げ・下げを交互にし（週の上げ率 0.6）、片寄りの週として
                        # 判定から外れないようにする（#3389）。当たり外れの並びは変えない
                        # 日ごとにも A と B で向きを分け、日の上げ率を 0.5 にする（#3539）
                        flip = 1 if symbol == "B" else 0
                        pred = 0.01 if (d + flip) % 2 == 0 else -0.01
                        con.execute(
                            """
                            INSERT INTO prediction_accuracy
                                (market, symbol, model_name, predicted_at, horizon,
                                 predicted_ratio, actual_ratio, direction_match, checked_at)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                            """,
                            [
                                "jp",
                                symbol,
                                "production",
                                day.strftime("%Y%m%d") + "_230000",
                                1,
                                pred,
                                pred if d < n_hit else -pred,
                                d < n_hit,
                                checked_at,
                            ],
                        )

    def test_drift_detected_from_weekly_snapshots(self):
        from src.prediction.db import load_weekly_accuracy_summary, save_weekly_accuracy_snapshot

        self._insert_rows(rescored_now=False)
        current = self._this_monday()
        for w in range(5):
            week_start = (current - timedelta(weeks=w)).isoformat()
            save_weekly_accuracy_snapshot(
                week_start, load_weekly_accuracy_summary(week_start, horizon=1)
            )

        result = check_weekly_hit_rate_drift(weeks=4, threshold=0.05)
        self.assertEqual(result.current_week, current.isoformat())
        self.assertAlmostEqual(result.current_hit_rate, 0.40)
        self.assertAlmostEqual(result.avg_hit_rate, 0.50)
        self.assertTrue(result.is_drifted)

    def test_direct_fallback_groups_by_predicted_week(self):
        self._insert_rows(rescored_now=True)

        weekly = _load_weekly_hit_rates_direct(n_weeks=5, horizon=1)
        self.assertEqual(len(weekly), 5)
        self.assertEqual(weekly.iloc[0]["week_start"], self._this_monday().isoformat())
        self.assertAlmostEqual(float(weekly.iloc[0]["hit_rate"]), 0.40)
        self.assertAlmostEqual(float(weekly.iloc[1]["hit_rate"]), 0.50)

        result = check_weekly_hit_rate_drift(weeks=4, threshold=0.05)
        self.assertTrue(result.is_drifted)


class TestWeeklySnapshotLastJstWeek(unittest.TestCase):
    """週次レポート（木曜 02:00 JST）が、直前に終わった JST の週の5回分で記録を作ること（#1229）。

    日次の予想は平日 07:30 JST で、predicted_at は前の日の 22:30 UTC になる。
    2026-05-11（月）〜15（金）JST の朝の5回を A=3/5・B=2/5 で置き、前の週の金曜の回と、
    今週の月・火の回（採点済み）と水の回（未採点）も置く。
    """

    LAST_MONDAY = date(2026, 5, 11)
    # 2026-05-21（木）02:00 JST = 2026-05-20（水）17:00 UTC
    RUN_AT = datetime(2026, 5, 21, 2, 0, tzinfo=ZoneInfo("Asia/Tokyo"))

    @staticmethod
    def _insert(con, symbol: str, jst_day: date, hit: Optional[bool]) -> None:
        predicted_at = (jst_day - timedelta(days=1)).strftime("%Y%m%d") + "_223000"
        con.execute(
            """
            INSERT INTO prediction_accuracy
                (market, symbol, model_name, predicted_at, horizon,
                 predicted_ratio, actual_ratio, direction_match, checked_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            [
                "jp",
                symbol,
                "production",
                predicted_at,
                1,
                0.01,
                None if hit is None else (0.01 if hit else -0.01),
                hit,
                datetime.now(),
            ],
        )

    def _insert_rows(self) -> None:
        with _db_connection() as con:
            for symbol, n_hit in {"A": 3, "B": 2}.items():
                for d in range(5):
                    self._insert(con, symbol, self.LAST_MONDAY + timedelta(days=d), d < n_hit)
                # 前の週の金曜の回・今週の月火の回は外れ、水の回は未採点
                self._insert(con, symbol, self.LAST_MONDAY - timedelta(days=3), False)
                self._insert(con, symbol, self.LAST_MONDAY + timedelta(days=7), False)
                self._insert(con, symbol, self.LAST_MONDAY + timedelta(days=8), False)
                self._insert(con, symbol, self.LAST_MONDAY + timedelta(days=9), None)

    def _run_report(self) -> None:
        from src.orchestration.jobs.weekly import run_weekly_report

        with patch("src.utils.japan_time.now_jst", return_value=self.RUN_AT), patch(
            "src.orchestration.jobs.weekly.run_weekly_paper_results"
        ), patch("src.reporting.discord.discord_utils.send_webhook_text"), patch(
            "src.reporting.discord.discord_utils.send_miss_analysis_summary"
        ), patch(
            "src.prediction.miss_analysis.run_miss_analysis_batch", return_value=[]
        ), patch(
            "src.reporting.discord.discord_utils.send_weekly_report"
        ), patch(
            "src.reporting.llm_review.generate_weekly_review", return_value=None
        ), patch(
            "src.infrastructure.llm.factory.get_text_review_port"
        ):
            run_weekly_report()

    def _assert_last_week_snapshot(self) -> None:
        from src.prediction.db import load_weekly_accuracy_snapshots

        snap = load_weekly_accuracy_snapshots(n_weeks=1)
        self.assertEqual(str(snap["week_start"].iloc[0]), self.LAST_MONDAY.isoformat())
        self.assertEqual(set(snap["n_samples"]), {5})
        by_symbol = dict(zip(snap["symbol"], snap["direction_accuracy"].astype(float)))
        self.assertAlmostEqual(by_symbol["A"], 0.60)
        self.assertAlmostEqual(by_symbol["B"], 0.40)

    def test_snapshot_uses_last_jst_week_five_runs(self):
        self._insert_rows()
        self._run_report()
        self._assert_last_week_snapshot()

    def test_saving_same_week_twice_keeps_values(self):
        self._insert_rows()
        self._run_report()
        self._run_report()
        self._assert_last_week_snapshot()


class TestDirectFallbackJstWeek(unittest.TestCase):
    """直接集計の道も、週の記録と同じ JST の日付で週に切ること（#1239）。

    2026-05-11（月）〜15（金）JST の朝の5回（predicted_at は前の日の 22:30 UTC）を
    A=3/5・B=2/5 で置く。JST 月曜の回は UTC では日曜で、UTC の日付で切ると前の週に入る。
    """

    MONDAY = date(2026, 5, 11)

    def test_five_morning_runs_in_same_jst_week(self):
        with _db_connection() as con:
            for symbol, n_hit in {"A": 3, "B": 2}.items():
                for d in range(5):
                    TestWeeklySnapshotLastJstWeek._insert(
                        con, symbol, self.MONDAY + timedelta(days=d), d < n_hit
                    )

        weekly = _load_weekly_hit_rates_direct(n_weeks=5, horizon=1)
        self.assertEqual(list(weekly["week_start"]), [self.MONDAY.isoformat()])
        self.assertAlmostEqual(float(weekly.iloc[0]["hit_rate"]), 0.50)


class TestDirectFallbackProductionOnly(unittest.TestCase):
    """直接集計の道も、週の記録と同じく production の採点だけで集計すること（#1253）。

    同じ週に production の5回（A=3/5・B=2/5、的中率 0.50）と、challenger の影の予想の
    5回（全部当たり）を置く。challenger が混ざると的中率は 0.75 になる。
    """

    MONDAY = date(2026, 5, 11)

    def test_hit_rate_from_production_rows_only(self):
        with _db_connection() as con:
            for symbol, n_hit in {"A": 3, "B": 2}.items():
                for d in range(5):
                    jst_day = self.MONDAY + timedelta(days=d)
                    TestWeeklySnapshotLastJstWeek._insert(con, symbol, jst_day, d < n_hit)
                    con.execute(
                        """
                        INSERT INTO prediction_accuracy
                            (market, symbol, model_name, predicted_at, horizon,
                             predicted_ratio, actual_ratio, direction_match, checked_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        [
                            "jp",
                            symbol,
                            "challenger",
                            (jst_day - timedelta(days=1)).strftime("%Y%m%d") + "_223000",
                            1,
                            0.01,
                            0.01,
                            True,
                            datetime.now(),
                        ],
                    )

        weekly = _load_weekly_hit_rates_direct(n_weeks=5, horizon=1)
        self.assertEqual(list(weekly["week_start"]), [self.MONDAY.isoformat()])
        self.assertAlmostEqual(float(weekly.iloc[0]["hit_rate"]), 0.50)


class TestCheckWeeklyHitRateDriftEdgeCases(unittest.TestCase):
    @patch("src.prediction.drift_monitor._load_weekly_hit_rates")
    def test_zero_avg_hit_rate_returns_zero_drop_ratio(self, mock_load):
        """avg_hit_rate が 0 の場合 drop_ratio は 0 でドリフトなし"""
        mock_load.return_value = pd.DataFrame(
            {
                "week_start": ["2026-05-11", "2026-05-04"],
                "hit_rate": [0.0, 0.0],
            }
        )
        result = check_weekly_hit_rate_drift(weeks=1, threshold=0.05)
        self.assertAlmostEqual(result.drop_ratio, 0.0)
        self.assertFalse(result.is_drifted)


if __name__ == "__main__":
    unittest.main()
