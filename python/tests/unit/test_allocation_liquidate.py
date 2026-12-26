"""ユニットテスト: 配分戦略の紙の持ち高を1回だけ手放して現金にする（#3880）"""

import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch

import pandas as pd
from tests.unit.split_step_bars import no_split_step_bars

from src.trading.allocation_strategy.types import AllocationSnapshot

_SERVICE = "src.trading.allocation_strategy.service"
_LIQUIDATE = "src.trading.allocation_strategy.liquidate"


def _snapshot(id_, executed_at, action, tqqq_qty, shy_qty, cash):
    return AllocationSnapshot(
        id=id_,
        executed_at=executed_at,
        action=action,
        tqqq_price=100.0,
        shy_price=50.0,
        tqqq_qty_before=0.0,
        shy_qty_before=0.0,
        cash_before=100_000.0,
        tqqq_qty_after=tqqq_qty,
        shy_qty_after=shy_qty,
        cash_after=cash,
    )


def _port(tqqq_price=120.0, shy_price=50.0):
    port = MagicMock()
    port.get_latest_price.side_effect = {"TQQQ": tqqq_price, "SHY": shy_price}.__getitem__
    port.get_splits.return_value = pd.Series(dtype=float)
    port.get_ohlcv.return_value = no_split_step_bars()
    return port


class _Store:
    """allocation_rebalance_log の代わり（足した行を順に持つ）"""

    def __init__(self, rows):
        self.rows = list(rows)

    def latest(self):
        return self.rows[-1] if self.rows else None

    def insert(self, **values):
        self.rows.append(AllocationSnapshot(id=len(self.rows) + 1, executed_at=self.now, **values))


class TestLiquidateAllocation(unittest.TestCase):
    def setUp(self):
        patchers = [
            patch("config.settings.ALLOCATION_STRATEGY_TQQQ_SYMBOL", "TQQQ"),
            patch("config.settings.ALLOCATION_STRATEGY_BOND_SYMBOL", "SHY"),
            patch("config.settings.ALLOCATION_STRATEGY_TQQQ_RATIO", 0.8),
            patch("config.settings.ALLOCATION_STRATEGY_INITIAL_CAPITAL", 100_000.0),
            patch("config.settings.ALLOCATION_STRATEGY_REBALANCE_YEARS", 2),
        ]
        for p in patchers:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in patchers])
        self.store = _Store([_snapshot(1, datetime(2026, 9, 1), "initial", 800.0, 400.0, 0.0)])
        mocks = [
            patch(f"{_SERVICE}.get_latest_snapshot", side_effect=self.store.latest),
            patch(f"{_LIQUIDATE}.insert_snapshot", side_effect=self.store.insert),
            patch(f"{_SERVICE}.insert_snapshot"),
            patch(f"{_SERVICE}.datetime"),
        ]
        started = [p.start() for p in mocks]
        self.addCleanup(lambda: [p.stop() for p in mocks])
        self.service_insert, self.mock_datetime = started[2], started[3]

    def _run(self, now, port):
        from src.trading.allocation_strategy.service import run_allocation_rebalance

        self.store.now = now
        self.mock_datetime.now.return_value = now
        return run_allocation_rebalance(port)

    def test_liquidates_to_cash_at_valuation(self):
        outcome = self._run(datetime(2026, 12, 28, 6, 0), _port())

        self.assertEqual(outcome.action, "liquidate")
        last = self.store.rows[-1]
        self.assertEqual(len(self.store.rows), 2)
        self.assertEqual(last.action, "liquidate")
        self.assertEqual(last.tqqq_qty_after, 0.0)
        self.assertEqual(last.shy_qty_after, 0.0)
        # 800 × 120 + 400 × 50 + 0
        self.assertAlmostEqual(last.cash_after, 116_000.0)
        self.assertAlmostEqual(last.tqqq_qty_before, 800.0)
        self.assertAlmostEqual(last.shy_qty_before, 400.0)
        self.service_insert.assert_not_called()

    def test_second_run_adds_no_row_and_never_rebuilds(self):
        self._run(datetime(2026, 12, 28, 6, 0), _port())
        port = _port()

        for now in (datetime(2026, 12, 29, 6, 0), datetime(2029, 1, 1, 6, 0)):
            with self.subTest(now=now):
                self.assertIsNone(self._run(now, port))

        self.assertEqual(len(self.store.rows), 2)
        port.get_latest_price.assert_not_called()
        self.service_insert.assert_not_called()

    def test_price_or_split_failure_defers_to_next_run(self):
        cases = {
            "nan": _port(tqqq_price=float("nan")),
            "zero": _port(shy_price=0.0),
        }
        broken_split = _port()
        broken_split.get_splits.side_effect = RuntimeError("down")
        cases["split"] = broken_split
        for name, port in cases.items():
            with self.subTest(case=name):
                self.assertIsNone(self._run(datetime(2026, 12, 28, 6, 0), port))
                self.assertEqual(len(self.store.rows), 1)

        # 次の回で値段と記録が取れれば手放す
        outcome = self._run(datetime(2026, 12, 29, 6, 0), _port())
        self.assertEqual(outcome.action, "liquidate")
        self.assertEqual(len(self.store.rows), 2)

    def test_no_record_builds_nothing_after_retirement(self):
        self.store.rows.clear()
        port = _port()

        self.assertIsNone(self._run(datetime(2026, 12, 28, 6, 0), port))

        self.assertEqual(self.store.rows, [])
        port.get_latest_price.assert_not_called()
        self.service_insert.assert_not_called()


def _liquidated_equity():
    from src.trading.allocation_strategy.equity import build_allocation_equity_series

    index = pd.bdate_range("2026-12-01", "2027-01-29")
    tqqq = pd.Series([100.0 + i for i in range(len(index))], index=index)
    shy = pd.Series(50.0, index=index)
    snapshots = [
        _snapshot(1, datetime(2026, 12, 1, 6, 0), "initial", 800.0, 400.0, 0.0),
        _snapshot(2, datetime(2026, 12, 28, 6, 0), "liquidate", 0.0, 0.0, 116_000.0),
    ]
    return snapshots, build_allocation_equity_series(snapshots, tqqq, shy, index)


class TestReadersAfterLiquidation(unittest.TestCase):
    def test_weekly_row_reads_zero_exposure(self):
        from src.reporting.paper_weekly_summary import format_paper_weekly_summary
        from src.reporting.paper_weekly_trend import build_paper_weekly_trend
        from src.trading.paper_weekly_allocation import (
            allocation_week,
            build_allocation_core_series,
        )

        snapshots, equity = _liquidated_equity()
        core = build_allocation_core_series(snapshots, equity)
        week_end = pd.Timestamp("2027-01-08")
        week_start = pd.Timestamp("2027-01-04")
        row = allocation_week(core, pd.Timestamp("2026-12-31"), week_start, week_end)

        self.assertEqual(row["exposure"], 0.0)
        self.assertEqual(row["max_exposure"], 0.0)
        self.assertEqual(row["weekly_return"], 0.0)
        self.assertEqual(row["fills"], 0)
        report = {
            "week": "2027-W01",
            "start": "2027-01-04",
            "end": "2027-01-08",
            "markets": {},
            "cores": {"allocation": row},
        }
        text = format_paper_weekly_summary(report)
        self.assertIn("【allocation】", text)
        trend = build_paper_weekly_trend([report], include_cores=True)
        self.assertEqual(list(trend["market"]), ["allocation"])

    def test_monthly_section_and_chart_read_flat_cash(self):
        from src.orchestration.jobs.periodic import _build_monthly_equity_series
        from src.reporting.monthly_allocation import _FAILED, _NO_DATA, allocation_lines

        _, equity = _liquidated_equity()

        lines = allocation_lines("2027-01", lambda: equity)

        self.assertNotIn(_FAILED, lines)
        self.assertNotIn(_NO_DATA, lines)
        self.assertTrue(any("+0.00%" in line or "0.00%" in line for line in lines))
        after = equity[equity.index >= pd.Timestamp("2026-12-28")]
        paper = pd.Series(1_000_000.0, index=after.index)
        series = _build_monthly_equity_series(paper, after, None)
        self.assertTrue(any(label.startswith("Allocation Bot") for label in series))


if __name__ == "__main__":
    unittest.main()
