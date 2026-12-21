"""核の allocation の週の終わりに実際の終値が無い週を欠けにするテスト（#3787）。"""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.trading import paper_weekly_allocation as mod
from src.trading.allocation_strategy.equity import build_allocation_equity_series
from src.trading.paper_weekly_allocation import allocation_week, build_allocation_core_series


def _snap(snap_id, when, tqqq, shy, cash):
    return SimpleNamespace(
        id=snap_id, executed_at=when, tqqq_qty_after=tqqq, shy_qty_after=shy, cash_after=cash
    )


def _prices(index, drop=()):
    values = pd.Series([50.0 + i for i in range(len(index))], index=index)
    return values.drop(pd.DatetimeIndex(list(drop)))


def _row(start, end, base_day, week_start, week_end, tqqq_drop=(), shy_drop=()):
    index = pd.bdate_range(start, end)
    snapshots = [_snap(1, datetime.fromisoformat(start + "T22:00:00"), 100, 200, 1000.0)]
    equity = build_allocation_equity_series(
        snapshots, _prices(index, tqqq_drop), _prices(index, shy_drop), index
    )
    core = build_allocation_core_series(snapshots, equity)
    row = allocation_week(
        core, pd.Timestamp(base_day), pd.Timestamp(week_start), pd.Timestamp(week_end)
    )
    return row, equity


@pytest.fixture
def fake_logger(monkeypatch):
    fake = MagicMock()
    monkeypatch.setattr(mod, "logger", fake)
    return fake


@pytest.mark.parametrize("side", ["tqqq", "shy"])
def test_missing_friday_close_nulls_week(side, fake_logger):
    """週の金曜の TQQQ か短期債の終値が欠けた週は、騰落と落ち込みを null にして WARNING を出す"""
    drop = {f"{side}_drop": ["2026-10-23"]}
    row, _ = _row("2026-10-09", "2026-10-30", "2026-10-16", "2026-10-19", "2026-10-23", **drop)
    assert row is not None
    assert row["weekly_return"] is None
    assert row["max_drawdown"] is None
    assert row["annualized_return"] is None
    assert row["calmar"] is None
    fake_logger.warning.assert_called_once()


def test_us_holiday_friday_uses_thursday_close(fake_logger):
    """週の金曜が米国の休場（2026-04-03 Good Friday）で木曜の終値が最後なら、今までどおり騰落を書く"""
    holiday = ["2026-04-03"]
    row, equity = _row(
        "2026-03-20",
        "2026-04-10",
        "2026-03-27",
        "2026-03-30",
        "2026-04-03",
        tqqq_drop=holiday,
        shy_drop=holiday,
    )
    expected = float(equity.loc["2026-04-02"]) / float(equity.loc["2026-03-27"]) - 1
    assert row["weekly_return"] == pytest.approx(expected, abs=1e-6)
    assert row["max_drawdown"] is not None
    fake_logger.warning.assert_not_called()


def test_full_closes_keep_week(fake_logger):
    """週の金曜の終値がそろっていれば騰落を書き、WARNING を出さない"""
    row, _ = _row("2026-10-09", "2026-10-30", "2026-10-16", "2026-10-19", "2026-10-23")
    assert row["weekly_return"] is not None
    fake_logger.warning.assert_not_called()
