"""allocation の TQQQ の割合を変えた組の表のテスト（#3645）。"""

import pytest
from tests.unit.test_index_strategies_stage import _fake_fetch

from src.backtest.index_strategies_report import (
    ALLOCATION_RATIO_SWEEP,
    REQUIRED_REPORT_KEYS,
    IndexStrategyParams,
    build_index_strategies_report,
)

_START = "1999-03-10"
_END = "2026-12-06"
_COLUMNS = [
    "lev_ratio",
    "rebalance_days",
    "max_drawdown",
    "cagr",
    "calmar",
    "max_recovery_days",
]


def test_allocation_ratio_sweep_has_rows_for_each_ratio_and_current():
    params = IndexStrategyParams()
    report = build_index_strategies_report(_fake_fetch, _START, _END, params)

    rows = report["allocation_ratio_sweep"]
    ratios = [row["lev_ratio"] for row in rows]
    assert ratios == sorted(set(ALLOCATION_RATIO_SWEEP) | {params.lev_ratio})
    assert set(ALLOCATION_RATIO_SWEEP) == {0.2, 0.3, 0.4, 0.5, 0.6}
    for row in rows:
        assert list(row) == _COLUMNS
        assert row["rebalance_days"] == params.rebalance_days
        assert 0 <= row["max_drawdown"] <= 1


def test_current_ratio_row_matches_strategies_allocation():
    params = IndexStrategyParams()
    report = build_index_strategies_report(_fake_fetch, _START, _END, params)

    row = next(r for r in report["allocation_ratio_sweep"] if r["lev_ratio"] == 0.8)
    allocation = report["strategies"]["allocation"]
    for key in ("cagr", "max_drawdown", "max_recovery_days", "calmar"):
        assert row[key] == pytest.approx(allocation[key])


def test_lower_ratio_does_not_fall_deeper_than_current():
    report = build_index_strategies_report(_fake_fetch, _START, _END)

    by_ratio = {r["lev_ratio"]: r for r in report["allocation_ratio_sweep"]}
    assert by_ratio[0.2]["max_drawdown"] <= by_ratio[0.8]["max_drawdown"]


def test_allocation_ratio_sweep_is_required_for_freshness():
    assert "allocation_ratio_sweep" in REQUIRED_REPORT_KEYS
