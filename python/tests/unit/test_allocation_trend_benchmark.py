"""ユニットテスト: 配分戦略の1行の表に並べる指数の買い持ちの値と CLI の --benchmark（#3659）"""

import io
import sys

import pandas as pd
import pytest
import run_allocation_trend
from tests.unit.test_allocation_trend import _case, _FakeAdapter, _patch_cli

from src.reporting.allocation_trend import (
    SUMMARY_COLUMNS,
    align_benchmark_closes,
    build_allocation_summary,
    build_allocation_trend,
)

BENCHMARK_COLUMNS = [
    "benchmark_symbol",
    "benchmark_total_return",
    "benchmark_max_drawdown",
    "benchmark_annualized_return",
]


class _BenchmarkAdapter(_FakeAdapter):
    """QQQ の終値を 200, 220, 176, 198 で返す（1/5〜1/8）"""

    def get_stock_data(self, symbol, market, start, end):
        if symbol != "QQQ":
            return super().get_stock_data(symbol, market, start, end)
        _FakeAdapter.calls.append((symbol, market, start, end))
        index = pd.bdate_range(start="2026-01-05", periods=4)
        return pd.DataFrame({"Close": [200.0, 220.0, 176.0, 198.0]}, index=index)


class _NoBenchmarkAdapter(_FakeAdapter):
    """QQQ の終値が取れない"""

    def get_stock_data(self, symbol, market, start, end):
        if symbol != "QQQ":
            return super().get_stock_data(symbol, market, start, end)
        _FakeAdapter.calls.append((symbol, market, start, end))
        return pd.DataFrame()


def _trend():
    snapshots, tqqq, shy, index = _case()
    return snapshots, build_allocation_trend(snapshots, tqqq, shy, index, target_ratio=0.8)


def test_columns_end_with_benchmark():
    assert SUMMARY_COLUMNS[-4:] == BENCHMARK_COLUMNS


def test_summary_with_benchmark_values():
    snapshots, trend = _trend()

    df = build_allocation_summary(
        trend,
        snapshots,
        2,
        0.25,
        0.5,
        2.0,
        benchmark_symbol="QQQ",
        benchmark_total_return=-0.01,
        benchmark_max_drawdown=0.2,
        benchmark_annualized_return=0.3,
    )

    row = df.iloc[0]
    assert row["benchmark_symbol"] == "QQQ"
    assert row["benchmark_total_return"] == -0.01
    assert row["benchmark_max_drawdown"] == 0.2
    assert row["benchmark_annualized_return"] == 0.3
    assert row["total_return"] == pytest.approx(0.07)


def test_summary_without_benchmark_leaves_four_columns_empty():
    snapshots, trend = _trend()

    df = build_allocation_summary(trend, snapshots, 2, 0.25, 0.5, 2.0)

    row = df.iloc[0]
    for column in BENCHMARK_COLUMNS:
        assert row[column] is None


def test_align_benchmark_closes_fills_missing_days():
    _, trend = _trend()
    index = pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-07"])
    closes = pd.Series([90.0, 100.0, 80.0], index=index)

    aligned = align_benchmark_closes(closes, trend)

    # 1/6 は 1/5 の終値で埋め、1/8 は 1/7 の終値で埋める。表の前の 1/2 は使わない
    assert aligned.tolist() == [100.0, 100.0, 80.0, 80.0]


def test_align_benchmark_closes_none_is_empty():
    _, trend = _trend()

    assert align_benchmark_closes(None, trend).empty


def test_cli_summary_with_benchmark(monkeypatch, capsys):
    snapshots, _, _, _ = _case()
    _patch_cli(monkeypatch, snapshots)
    monkeypatch.setattr(run_allocation_trend, "YFinanceMarketDataAdapter", _BenchmarkAdapter)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_allocation_trend.py", "--summary", "--benchmark", "QQQ", "--format", "csv"],
    )

    run_allocation_trend.main()

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == ",".join(SUMMARY_COLUMNS)
    row = pd.read_csv(io.StringIO("\n".join(lines))).iloc[0]
    assert row["benchmark_symbol"] == "QQQ"
    # 198 / 200 - 1、1 - 176 / 220、0.99 ** (252 / 3) - 1
    assert row["benchmark_total_return"] == pytest.approx(-0.01)
    assert row["benchmark_max_drawdown"] == pytest.approx(0.2)
    assert row["benchmark_annualized_return"] == pytest.approx(0.99 ** (252 / 3) - 1)
    # 配分戦略の今の列は変わらない
    assert row["equity_last"] == 1070.0
    assert row["max_drawdown"] == pytest.approx(1 - 950 / 1160)
    assert [c[0] for c in _FakeAdapter.calls] == ["TQQQ", "SHY", "QQQ"]
    assert _FakeAdapter.calls[2][1:] == ("us", "2026-01-05", "2026-01-08")


def test_cli_summary_benchmark_unavailable_still_prints(monkeypatch, capsys):
    snapshots, _, _, _ = _case()
    _patch_cli(monkeypatch, snapshots)
    monkeypatch.setattr(run_allocation_trend, "YFinanceMarketDataAdapter", _NoBenchmarkAdapter)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_allocation_trend.py", "--summary", "--benchmark", "QQQ", "--format", "csv"],
    )

    run_allocation_trend.main()

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    row = pd.read_csv(io.StringIO("\n".join(lines))).iloc[0]
    assert row["benchmark_symbol"] == "QQQ"
    assert pd.isna(row["benchmark_total_return"])
    assert pd.isna(row["benchmark_max_drawdown"])
    assert pd.isna(row["benchmark_annualized_return"])
    assert row["equity_last"] == 1070.0


def test_cli_summary_without_benchmark_reads_two_symbols(monkeypatch, capsys):
    snapshots, _, _, _ = _case()
    _patch_cli(monkeypatch, snapshots)
    monkeypatch.setattr(run_allocation_trend, "YFinanceMarketDataAdapter", _BenchmarkAdapter)
    monkeypatch.setattr(sys, "argv", ["run_allocation_trend.py", "--summary", "--format", "csv"])

    run_allocation_trend.main()

    row = pd.read_csv(io.StringIO(capsys.readouterr().out)).iloc[0]
    for column in BENCHMARK_COLUMNS:
        assert pd.isna(row[column])
    assert [c[0] for c in _FakeAdapter.calls] == ["TQQQ", "SHY"]


def test_cli_benchmark_default_off(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_allocation_trend.py", "--summary"])
    assert run_allocation_trend.parse_args().benchmark is None
