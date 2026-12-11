"""ユニットテスト: src.trading.regime_leverage_strategy.repository"""

import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch


class TestGetLatestSnapshot(unittest.TestCase):
    def _mock_db(self, row):
        mock_con = MagicMock()
        mock_con.execute.return_value.fetchone.return_value = row
        return mock_con

    def test_returns_none_when_no_rows(self):
        from src.trading.regime_leverage_strategy.repository import get_latest_snapshot

        mock_con = self._mock_db(None)
        with patch("src.trading.regime_leverage_strategy.repository._db_connection") as mock_ctx:
            mock_ctx.return_value.__enter__ = MagicMock(return_value=mock_con)
            mock_ctx.return_value.__exit__ = MagicMock(return_value=False)
            result = get_latest_snapshot()
        self.assertIsNone(result)

    def test_parses_row_into_snapshot(self):
        from src.trading.regime_leverage_strategy.repository import get_latest_snapshot

        executed_at = datetime(2026, 9, 1)
        entry_date = datetime(2026, 9, 1)
        row = (
            3,
            executed_at,
            "entry",
            "regime_entry",
            560.0,
            148.5,
            3500.0,
            entry_date,
            83160.0,
            500.0,
            1000000.0,
            78960.0,
            1005000.0,
            None,
        )
        mock_con = self._mock_db(row)
        with patch("src.trading.regime_leverage_strategy.repository._db_connection") as mock_ctx:
            mock_ctx.return_value.__enter__ = MagicMock(return_value=mock_con)
            mock_ctx.return_value.__exit__ = MagicMock(return_value=False)
            result = get_latest_snapshot()

        # Verify all 14 fields
        self.assertEqual(result.id, 3)
        self.assertEqual(result.executed_at, executed_at)
        self.assertEqual(result.action, "entry")
        self.assertEqual(result.reason, "regime_entry")
        self.assertEqual(result.spy_price_usd, 560.0)
        self.assertEqual(result.usdjpy_rate, 148.5)
        self.assertEqual(result.shares, 3500.0)
        self.assertEqual(result.entry_date, entry_date)
        self.assertEqual(result.entry_price_jpy, 83160.0)
        self.assertEqual(result.entry_commission_jpy, 500.0)
        self.assertEqual(result.equity_at_entry_jpy, 1000000.0)
        self.assertEqual(result.stop_price_jpy, 78960.0)
        self.assertEqual(result.equity_now_jpy, 1005000.0)
        self.assertIsNone(result.maintenance_ratio)


class TestGetLastDailyCheckAt(unittest.TestCase):
    def _run(self, row):
        from src.trading.regime_leverage_strategy.repository import get_last_daily_check_at

        mock_con = MagicMock()
        mock_con.execute.return_value.fetchone.return_value = row
        with patch("src.trading.regime_leverage_strategy.repository._db_connection") as mock_ctx:
            mock_ctx.return_value.__enter__ = MagicMock(return_value=mock_con)
            mock_ctx.return_value.__exit__ = MagicMock(return_value=False)
            result = get_last_daily_check_at()
        return result, mock_con.execute.call_args[0][0]

    def test_returns_none_when_no_rows(self):
        result, _ = self._run(None)
        self.assertIsNone(result)

    def test_returns_executed_at_of_latest_daily_or_entry_row(self):
        executed_at = datetime(2026, 7, 17, 7, 30)
        result, sql = self._run((executed_at,))
        self.assertEqual(result, executed_at)
        self.assertIn("'daily_noop', 'regime_entry'", sql)
        self.assertIn("ORDER BY id DESC", sql)


class TestLoadRegimeLeverageLog(unittest.TestCase):
    def _run(self, rows, since=None):
        from src.trading.regime_leverage_strategy.repository import load_regime_leverage_log

        mock_con = MagicMock()
        mock_con.execute.return_value.fetchall.return_value = rows
        with patch("src.trading.regime_leverage_strategy.repository._db_connection") as mock_ctx:
            mock_ctx.return_value.__enter__ = MagicMock(return_value=mock_con)
            mock_ctx.return_value.__exit__ = MagicMock(return_value=False)
            result = load_regime_leverage_log(since=since)
        mock_con.execute.assert_called_once()
        call = mock_con.execute.call_args
        return result, call[0][0], call[0][1]

    def test_without_since_reads_all_rows_ordered_by_id(self):
        _, sql, params = self._run([])
        self.assertNotIn("WHERE", sql)
        self.assertEqual(params, [])
        self.assertIn("FROM regime_leverage_log", sql)
        self.assertTrue(sql.rstrip().endswith("ORDER BY id"))

    def test_with_since_filters_by_executed_at(self):
        since = datetime(2026, 10, 1, 0, 0)
        _, sql, params = self._run([], since=since)
        self.assertIn("WHERE executed_at >= %s", sql)
        self.assertEqual(params, [since])
        self.assertLess(sql.index("WHERE"), sql.index("ORDER BY id"))
        self.assertTrue(sql.rstrip().endswith("ORDER BY id"))

    def test_returns_empty_list_when_no_rows(self):
        result, _, _ = self._run([])
        self.assertEqual(result, [])

    def test_maps_14_columns_in_row_order(self):
        from src.trading.regime_leverage_strategy.types import RegimeLeverageSnapshot

        # 列ごとに違う値を入れ、列の取り違えで赤になるようにする
        row_a = (
            11,
            datetime(2026, 10, 1, 7, 30),
            "entry",
            "regime_entry",
            561.25,
            149.75,
            3501.5,
            datetime(2026, 9, 2),
            83170.0,
            510.0,
            1000100.0,
            78970.0,
            1005100.0,
            0.42,
        )
        row_b = (
            7,
            datetime(2026, 10, 2, 7, 30),
            "exit",
            "stop_loss",
            555.5,
            150.25,
            3499.0,
            datetime(2026, 9, 3),
            83180.0,
            520.0,
            1000200.0,
            78980.0,
            995200.0,
            0.37,
        )
        fields = [
            "id",
            "executed_at",
            "action",
            "reason",
            "spy_price_usd",
            "usdjpy_rate",
            "shares",
            "entry_date",
            "entry_price_jpy",
            "entry_commission_jpy",
            "equity_at_entry_jpy",
            "stop_price_jpy",
            "equity_now_jpy",
            "maintenance_ratio",
        ]
        for row in (row_a, row_b):
            self.assertEqual(len(row), 14)
            self.assertEqual(len(set(map(repr, row))), 14)

        result, _, _ = self._run([row_a, row_b])

        self.assertEqual(len(result), 2)
        for snapshot, row in zip(result, (row_a, row_b)):
            self.assertIsInstance(snapshot, RegimeLeverageSnapshot)
            for i, name in enumerate(fields):
                self.assertEqual(getattr(snapshot, name), row[i], name)
        # 返す順は行の順のまま（id の大小で並べ替えない）
        self.assertEqual([s.id for s in result], [11, 7])


class TestInsertSnapshot(unittest.TestCase):
    def test_executes_insert_with_expected_params(self):
        from src.trading.regime_leverage_strategy.repository import insert_snapshot
        from src.trading.regime_leverage_strategy.types import RegimeLeverageDecision

        entry_date = datetime(2026, 9, 1)
        decision = RegimeLeverageDecision(
            action="entry",
            reason="regime_entry",
            spy_price_usd=560.0,
            usdjpy_rate=148.5,
            shares=3500.0,
            entry_date=entry_date,
            entry_price_jpy=83160.0,
            entry_commission_jpy=500.0,
            equity_at_entry_jpy=1000000.0,
            stop_price_jpy=78960.0,
            equity_now_jpy=1005000.0,
            maintenance_ratio=None,
        )
        mock_con = MagicMock()
        with patch("src.trading.regime_leverage_strategy.repository._db_connection") as mock_ctx:
            mock_ctx.return_value.__enter__ = MagicMock(return_value=mock_con)
            mock_ctx.return_value.__exit__ = MagicMock(return_value=False)
            insert_snapshot(decision)

        mock_con.execute.assert_called_once()
        sql_call = mock_con.execute.call_args
        self.assertIn("INSERT INTO regime_leverage_log", sql_call[0][0])
        # Verify all 12 parameters match decision fields in exact order
        expected_params = [
            decision.action,
            decision.reason,
            decision.spy_price_usd,
            decision.usdjpy_rate,
            decision.shares,
            decision.entry_date,
            decision.entry_price_jpy,
            decision.entry_commission_jpy,
            decision.equity_at_entry_jpy,
            decision.stop_price_jpy,
            decision.equity_now_jpy,
            decision.maintenance_ratio,
        ]
        self.assertEqual(sql_call[0][1], expected_params)
        self.assertNotIn("executed_at", sql_call[0][0])

    def test_writes_bar_close_time_as_naive_utc_when_decision_has_executed_at(self):
        """決済の行が足の引けの時刻を持てば、executed_at の列にタイムゾーンの無い UTC で書く(#3017)"""
        from zoneinfo import ZoneInfo

        from src.trading.regime_leverage_strategy.repository import insert_snapshot
        from src.trading.regime_leverage_strategy.types import RegimeLeverageDecision

        bar_close = datetime(2026, 7, 14, 16, 0, tzinfo=ZoneInfo("America/New_York"))
        decision = RegimeLeverageDecision(
            action="exit",
            reason="initial_stop",
            spy_price_usd=440.0,
            usdjpy_rate=140.0,
            shares=0.0,
            entry_date=None,
            entry_price_jpy=None,
            entry_commission_jpy=None,
            equity_at_entry_jpy=None,
            stop_price_jpy=None,
            equity_now_jpy=700000.0,
            maintenance_ratio=0.4,
            executed_at=bar_close,
        )
        mock_con = MagicMock()
        with patch("src.trading.regime_leverage_strategy.repository._db_connection") as mock_ctx:
            mock_ctx.return_value.__enter__ = MagicMock(return_value=mock_con)
            mock_ctx.return_value.__exit__ = MagicMock(return_value=False)
            insert_snapshot(decision)

        sql, params = mock_con.execute.call_args[0]
        self.assertIn("executed_at", sql)
        self.assertEqual(sql.count("%s"), 13)
        self.assertEqual(params[-1], datetime(2026, 7, 14, 20, 0))


if __name__ == "__main__":
    unittest.main()
