"""紙の口座の入金の表が読めない回を、入金が無い口座と分けるテスト（#2416）"""

import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from datetime import date
from unittest.mock import MagicMock, patch

import pandas as pd

from src.trading import paper_cash_events, paper_equity
from src.trading.paper_cash_events import PaperCashEventsUnavailableError, load_cash_events
from src.trading.paper_equity import write_paper_weekly_results

_COLUMNS = ["market", "symbol", "side", "qty", "fill_price", "filled_at"]
_ORDERS = pd.DataFrame(
    [("jp", "7203", 1, 1000, 100.0, pd.Timestamp("2026-10-07"))], columns=_COLUMNS
)
# 木曜の回。対象の週は W44、その前の3週は W43・W42・W41
_AS_OF = date(2026, 11, 5)


class _UndefinedTable(Exception):
    """psycopg の UndefinedTable と同じ SQLSTATE を持つ例外"""

    sqlstate = "42P01"


def _price_loader(market, symbol):
    idx = pd.bdate_range("2026-09-21", "2026-11-06")
    return pd.Series([100.0 + i for i in range(len(idx))], index=idx)


def _fetcher(ticker, start, end):
    returns = {"1306.T": 0.02, "^GSPC": -0.01}
    return {"ticker": ticker, "total_return": returns[ticker], "start": start, "end": end}


@contextmanager
def _connection():
    yield MagicMock()


class TestLoadCashEvents(unittest.TestCase):
    """load_cash_events の読み込みの例外と空の分け方"""

    def test_read_error_raises_when_asked(self):
        with patch.object(paper_cash_events, "_db_connection", side_effect=OSError("down")):
            with self.assertRaises(PaperCashEventsUnavailableError):
                load_cash_events(raise_on_error=True)

    def test_read_error_inside_query_raises_when_asked(self):
        with (
            patch.object(paper_cash_events, "_db_connection", _connection),
            patch.object(paper_cash_events.pd, "read_sql", side_effect=RuntimeError("timeout")),
        ):
            with self.assertRaises(PaperCashEventsUnavailableError):
                load_cash_events(raise_on_error=True)

    def test_read_error_is_empty_by_default(self):
        with patch.object(paper_cash_events, "_db_connection", side_effect=OSError("down")):
            self.assertEqual(load_cash_events(), [])

    def test_missing_table_is_empty_even_when_asked(self):
        """表が無いのは入金が無い口座と同じに扱う"""
        wrapped = RuntimeError("Execution failed on sql")
        wrapped.__cause__ = _UndefinedTable("relation does not exist")
        with (
            patch.object(paper_cash_events, "_db_connection", _connection),
            patch.object(paper_cash_events.pd, "read_sql", side_effect=wrapped),
        ):
            self.assertEqual(load_cash_events(raise_on_error=True), [])

    def test_no_rows_is_empty_when_asked(self):
        empty = pd.DataFrame(columns=["occurred_at", "amount"])
        with (
            patch.object(paper_cash_events, "_db_connection", _connection),
            patch.object(paper_cash_events.pd, "read_sql", return_value=empty),
        ):
            self.assertEqual(load_cash_events(raise_on_error=True), [])

    def test_rows_are_returned_when_asked(self):
        rows = pd.DataFrame(
            {"occurred_at": [pd.Timestamp("2026-11-16 03:00", tz="UTC")], "amount": [9e6]}
        )
        with (
            patch.object(paper_cash_events, "_db_connection", _connection),
            patch.object(paper_cash_events.pd, "read_sql", return_value=rows),
        ):
            self.assertEqual(
                load_cash_events(raise_on_error=True), [(pd.Timestamp("2026-11-16"), 9e6)]
            )


class _WeeklyBase(unittest.TestCase):
    def setUp(self):
        for name, kwargs in {
            "_load_filled_orders": {"return_value": _ORDERS},
            "_default_price_loader": {"side_effect": _price_loader},
            "_default_split_loader": {"return_value": None},
        }.items():
            patcher = patch.object(paper_equity, name, **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    def _write_raw(self, week, text):
        with open(os.path.join(self.tmp, f"{week}.json"), "w", encoding="utf-8") as f:
            f.write(text)

    def _read_raw(self, week):
        with open(os.path.join(self.tmp, f"{week}.json"), encoding="utf-8") as f:
            return f.read()


class TestWeeklyReadFailure(_WeeklyBase):
    """入金の表が読めない回は、今の週も前の週も書かない"""

    def test_nothing_is_written_and_files_are_kept(self):
        current = json.dumps({"week": "2026-W44", "marker": "current"})
        previous = json.dumps(
            {"week": "2026-W43", "markets": {"jp": {"excess_return": None}}, "marker": "old"}
        )
        self._write_raw("2026-W44", current)
        self._write_raw("2026-W43", previous)
        with (
            patch.object(
                paper_equity,
                "load_cash_events",
                side_effect=PaperCashEventsUnavailableError("down"),
            ),
            self.assertLogs(paper_equity.logger, level="ERROR"),
        ):
            path = write_paper_weekly_results(_AS_OF, _fetcher, self.tmp)

        self.assertIsNone(path)
        self.assertEqual(sorted(os.listdir(self.tmp)), ["2026-W43.json", "2026-W44.json"])
        self.assertEqual(self._read_raw("2026-W44"), current)
        self.assertEqual(self._read_raw("2026-W43"), previous)

    def test_weekly_path_reads_with_raise_on_error(self):
        with patch.object(paper_equity, "load_cash_events", return_value=[]) as load:
            write_paper_weekly_results(_AS_OF, _fetcher, self.tmp)
        load.assert_called_once_with(raise_on_error=True)


class TestWeeklyNoDeposits(_WeeklyBase):
    """入金の行が無い口座（表が無い・行が0件）は今どおり入金なしで計算する"""

    def _run_with_read_sql(self, **read_sql):
        with (
            patch.object(paper_cash_events, "_db_connection", _connection),
            patch.object(paper_cash_events.pd, "read_sql", **read_sql),
        ):
            return write_paper_weekly_results(_AS_OF, _fetcher, self.tmp)

    def _assert_no_deposit_week(self, path):
        self.assertIsNotNone(path)
        with open(path, encoding="utf-8") as f:
            result = json.load(f)
        self.assertEqual(result["week"], "2026-W44")
        self.assertEqual(result["initial_balance"], 1_000_000.0)

    def test_zero_rows(self):
        path = self._run_with_read_sql(return_value=pd.DataFrame(columns=["occurred_at", "amount"]))
        self._assert_no_deposit_week(path)

    def test_missing_table(self):
        wrapped = RuntimeError("Execution failed on sql")
        wrapped.__cause__ = _UndefinedTable("relation does not exist")
        path = self._run_with_read_sql(side_effect=wrapped)
        self._assert_no_deposit_week(path)


class TestEquityCurveReadFailure(unittest.TestCase):
    """月次の損益曲線は、入金の表が読めない回に元手100万円で出さない"""

    def test_equity_curve_raises(self):
        with (
            patch.object(paper_equity, "_load_filled_orders", return_value=_ORDERS),
            patch.object(
                paper_equity,
                "load_cash_events",
                side_effect=PaperCashEventsUnavailableError("down"),
            ),
        ):
            with self.assertRaises(PaperCashEventsUnavailableError):
                paper_equity.get_paper_equity_curve(days=30)


if __name__ == "__main__":
    unittest.main()
