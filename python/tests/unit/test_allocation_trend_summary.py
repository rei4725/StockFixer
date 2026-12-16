"""ユニットテスト: 配分戦略の流れの1行の表 build_allocation_summary と CLI の --summary（#3391）"""

import io
import sys

import pandas as pd
import pytest
import run_allocation_trend
from tests.unit.test_allocation_trend import _case, _FakeAdapter, _patch_cli

from src.reporting.allocation_trend import (
    SUMMARY_COLUMNS,
    TREND_COLUMNS,
    build_allocation_summary,
    build_allocation_trend,
)


def _trend():
    snapshots, tqqq, shy, index = _case()
    return snapshots, build_allocation_trend(snapshots, tqqq, shy, index, target_ratio=0.8)


def test_summary_values_by_hand():
    snapshots, trend = _trend()

    df = build_allocation_summary(
        trend,
        snapshots,
        rebalance_years=2,
        max_drawdown=0.25,
        annualized_return=0.5,
        calmar=2.0,
    )

    assert list(df.columns) == SUMMARY_COLUMNS
    assert len(df) == 1
    row = df.iloc[0]
    # 評価額は 1000, 1160, 950, 1070（test_allocation_trend の手の計算）
    assert row["first_date"] == "2026-01-05"
    assert row["last_date"] == "2026-01-08"
    assert row["days"] == 4
    assert row["equity_first"] == 1000.0
    assert row["equity_last"] == 1070.0
    assert row["total_return"] == pytest.approx(0.07)
    assert row["max_drawdown"] == 0.25
    assert row["annualized_return"] == 0.5
    assert row["calmar"] == 2.0
    assert row["peak_date"] == "2026-01-06"
    assert row["current_drawdown"] == pytest.approx(1 - 1070 / 1160)
    assert row["snapshots"] == 2
    assert row["last_executed_at"] == "2026-01-07T21:00:00"
    # 2026-01-07 + 365 × 2 日 = 2028-01-07
    assert row["next_due_date"] == "2028-01-07"


def test_summary_peak_date_is_last_of_ties():
    snapshots, trend = _trend()
    trend = trend.copy()
    trend["equity"] = [1000.0, 1160.0, 1160.0, 1070.0]

    df = build_allocation_summary(trend, snapshots, 1, None, None, None)

    assert df.iloc[0]["peak_date"] == "2026-01-07"
    # 2026-01-07 + 365 日 = 2027-01-07
    assert df.iloc[0]["next_due_date"] == "2027-01-07"


def test_summary_without_rows_is_empty_with_columns():
    df = build_allocation_summary(pd.DataFrame(columns=TREND_COLUMNS), [], 2, None, None, None)

    assert df.empty
    assert list(df.columns) == SUMMARY_COLUMNS
    assert df.to_csv(index=False).strip() == ",".join(SUMMARY_COLUMNS)


def test_cli_summary_csv(monkeypatch, capsys):
    snapshots, _, _, _ = _case()
    _patch_cli(monkeypatch, snapshots)
    monkeypatch.setattr(run_allocation_trend, "ALLOCATION_STRATEGY_REBALANCE_YEARS", 2)
    monkeypatch.setattr(sys, "argv", ["run_allocation_trend.py", "--summary", "--format", "csv"])

    run_allocation_trend.main()

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == ",".join(SUMMARY_COLUMNS)
    assert len(lines) == 2
    df = pd.read_csv(io.StringIO("\n".join(lines)))
    row = df.iloc[0]
    assert row["first_date"] == "2026-01-05"
    assert row["equity_last"] == 1070.0
    # 最大の落ち込みは 1 - 950 / 1160、年率は (1070 / 1000) ** (252 / 3) - 1
    assert row["max_drawdown"] == pytest.approx(1 - 950 / 1160)
    assert row["annualized_return"] == pytest.approx(1.07 ** (252 / 3) - 1)
    # 日々の騰落が 3 で MIN_CALMAR_DAYS 未満のため Calmar は空
    assert pd.isna(row["calmar"])
    assert row["snapshots"] == 2
    assert row["next_due_date"] == "2028-01-07"
    assert [c[0] for c in _FakeAdapter.calls] == ["TQQQ", "SHY"]


def test_cli_summary_without_snapshots_prints_columns_only(monkeypatch, capsys):
    _patch_cli(monkeypatch, [])
    monkeypatch.setattr(sys, "argv", ["run_allocation_trend.py", "--summary", "--format", "csv"])

    run_allocation_trend.main()

    assert capsys.readouterr().out.strip() == ",".join(SUMMARY_COLUMNS)
    assert _FakeAdapter.calls == []


def test_cli_summary_default_off(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_allocation_trend.py"])
    assert run_allocation_trend.parse_args().summary is False
