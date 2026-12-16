"""ユニットテスト: 配分戦略の記録の流れの表 src.reporting.allocation_trend と CLI（#3222）"""

import sys
from datetime import datetime

import pandas as pd
import pytest
import run_allocation_trend

from src.reporting.allocation_trend import (
    TREND_COLUMNS,
    allocation_trend_window,
    build_allocation_trend,
    format_allocation_trend_markdown,
)
from src.trading.allocation_strategy.equity import build_allocation_equity_series
from src.trading.allocation_strategy.types import AllocationSnapshot


def _snapshot(id_, executed_at, action, tqqq_qty_after, shy_qty_after, cash_after):
    return AllocationSnapshot(
        id=id_,
        executed_at=executed_at,
        action=action,
        tqqq_price=0.0,
        shy_price=0.0,
        tqqq_qty_before=0.0,
        shy_qty_before=0.0,
        cash_before=0.0,
        tqqq_qty_after=tqqq_qty_after,
        shy_qty_after=shy_qty_after,
        cash_after=cash_after,
    )


def _case():
    # 1/5 に建て（TQQQ 8株・SHY 2株・現金 0）、1/7 に建て直す（TQQQ 6株・SHY 4株・現金 10）
    snapshots = [
        _snapshot(1, datetime(2026, 1, 5, 21, 0), "initial", 8.0, 2.0, 0.0),
        _snapshot(2, datetime(2026, 1, 7, 21, 0), "rebalance", 6.0, 4.0, 10.0),
    ]
    index = pd.bdate_range(start="2026-01-05", periods=4)  # 1/5〜1/8
    tqqq = pd.Series([100.0, 120.0, 90.0, 110.0], index=index)
    shy = pd.Series([100.0, 100.0, 100.0, 100.0], index=index)
    return snapshots, tqqq, shy, index


def test_build_trend_values_by_hand():
    snapshots, tqqq, shy, index = _case()

    df = build_allocation_trend(snapshots, tqqq, shy, index, target_ratio=0.8)

    assert list(df.columns) == TREND_COLUMNS
    assert list(df["date"]) == ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]
    # 1/5: 800 + 200 = 1000、1/6: 960 + 200 = 1160、1/7: 540 + 400 + 10 = 950、1/8: 660 + 400 + 10
    assert list(df["tqqq_value"]) == [800.0, 960.0, 540.0, 660.0]
    assert list(df["shy_value"]) == [200.0, 200.0, 400.0, 400.0]
    assert list(df["cash"]) == [0.0, 0.0, 10.0, 10.0]
    assert list(df["equity"]) == [1000.0, 1160.0, 950.0, 1070.0]
    assert df["tqqq_weight"].tolist() == pytest.approx([0.8, 960 / 1160, 540 / 950, 660 / 1070])
    assert df["weight_gap"].tolist() == pytest.approx(
        [0.0, 960 / 1160 - 0.8, 540 / 950 - 0.8, 660 / 1070 - 0.8]
    )
    assert df["drawdown"].tolist() == pytest.approx([0.0, 0.0, 1 - 950 / 1160, 1 - 1070 / 1160])


def test_equity_matches_build_allocation_equity_series():
    snapshots, tqqq, shy, index = _case()

    df = build_allocation_trend(snapshots, tqqq, shy, index, target_ratio=0.8)
    expected = build_allocation_equity_series(snapshots, tqqq, shy, index)

    assert df["equity"].tolist() == expected.tolist()


def test_equity_matches_with_missing_prices():
    snapshots, tqqq, shy, index = _case()
    tqqq = tqqq.drop(index[1])
    shy = shy.drop(index[0])

    df = build_allocation_trend(snapshots, tqqq, shy, index, target_ratio=0.8)
    expected = build_allocation_equity_series(snapshots, tqqq, shy, index)

    assert df["equity"].tolist() == expected.tolist()


def test_build_trend_with_no_rows_is_empty_with_columns():
    _, tqqq, shy, index = _case()

    df = build_allocation_trend([], tqqq, shy, index, target_ratio=0.8)

    assert df.empty
    assert list(df.columns) == TREND_COLUMNS
    assert format_allocation_trend_markdown(df) == "データなし"
    assert df.to_csv(index=False).strip() == ",".join(TREND_COLUMNS)


def test_build_trend_with_empty_index_is_empty_with_columns():
    snapshots, _, _, _ = _case()

    df = build_allocation_trend(
        snapshots,
        pd.Series(dtype=float),
        pd.Series(dtype=float),
        pd.DatetimeIndex([]),
        target_ratio=0.8,
    )

    assert df.empty
    assert list(df.columns) == TREND_COLUMNS


def test_window_matches_equity_curve_rule():
    first = datetime(2026, 1, 5, 21, 0)
    start, end = allocation_trend_window(first, pd.Timestamp("2026-12-13"), days=180)
    assert end == pd.Timestamp("2026-12-13")
    assert start == pd.Timestamp("2026-12-13") - pd.Timedelta(days=180)

    start, _ = allocation_trend_window(first, pd.Timestamp("2026-01-20"), days=180)
    assert start == pd.Timestamp("2026-01-05")


class _FakeAdapter:
    calls: list = []

    def get_stock_data(self, symbol, market, start, end):
        _FakeAdapter.calls.append((symbol, market, start, end))
        index = pd.bdate_range(start="2026-01-05", periods=4)
        close = [100.0, 120.0, 90.0, 110.0] if symbol == "TQQQ" else [100.0] * 4
        return pd.DataFrame({"Close": close}, index=index)

    def get_splits(self, symbol):
        return pd.Series(dtype=float)


def _patch_cli(monkeypatch, snapshots):
    _FakeAdapter.calls = []
    monkeypatch.setattr(run_allocation_trend, "list_snapshots", lambda: snapshots)
    monkeypatch.setattr(run_allocation_trend, "YFinanceMarketDataAdapter", _FakeAdapter)
    monkeypatch.setattr(run_allocation_trend, "_today", lambda: pd.Timestamp("2026-01-08"))
    monkeypatch.setattr(run_allocation_trend, "ALLOCATION_STRATEGY_TQQQ_SYMBOL", "TQQQ")
    monkeypatch.setattr(run_allocation_trend, "ALLOCATION_STRATEGY_BOND_SYMBOL", "SHY")
    monkeypatch.setattr(run_allocation_trend, "ALLOCATION_STRATEGY_TQQQ_RATIO", 0.8)


def test_cli_csv_to_stdout(monkeypatch, tmp_path, capsys):
    snapshots, _, _, _ = _case()
    _patch_cli(monkeypatch, snapshots)
    monkeypatch.setattr(sys, "argv", ["run_allocation_trend.py", "--format", "csv"])

    run_allocation_trend.main()

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == ",".join(TREND_COLUMNS)
    assert len(lines) == 5
    assert lines[1].startswith("2026-01-05,800.0,200.0,0.0,1000.0,0.8,")
    assert [c[0] for c in _FakeAdapter.calls] == ["TQQQ", "SHY"]
    assert _FakeAdapter.calls[0][1:] == ("us", "2026-01-05", "2026-01-08")
    assert list(tmp_path.iterdir()) == []


def test_cli_days_and_markdown_output_file(monkeypatch, tmp_path, capsys):
    snapshots, _, _, _ = _case()
    _patch_cli(monkeypatch, snapshots)
    target = tmp_path / "trend.md"
    monkeypatch.setattr(
        sys, "argv", ["run_allocation_trend.py", "--days", "1", "--output", str(target)]
    )

    run_allocation_trend.main()

    assert capsys.readouterr().out == ""
    text = target.read_text(encoding="utf-8")
    assert text.startswith("| date | tqqq_value | shy_value |")
    assert "2026-01-07" in text and "2026-01-08" in text
    assert "2026-01-06" not in text
    assert _FakeAdapter.calls[0][1:] == ("us", "2026-01-07", "2026-01-08")


def test_cli_without_snapshots_prints_columns_only(monkeypatch, capsys):
    _patch_cli(monkeypatch, [])
    monkeypatch.setattr(sys, "argv", ["run_allocation_trend.py", "--format", "csv"])

    run_allocation_trend.main()

    assert capsys.readouterr().out.strip() == ",".join(TREND_COLUMNS)
    assert _FakeAdapter.calls == []


def test_cli_default_days_is_180(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_allocation_trend.py"])
    args = run_allocation_trend.parse_args()
    assert args.days == 180
    assert args.format == "markdown"
    assert args.output is None
