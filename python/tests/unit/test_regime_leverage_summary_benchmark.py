"""ユニットテスト: レジームレバレッジの1行の表に並べる指数の買い持ちの値と CLI の --benchmark（#3695）"""

import io
import sys

import pandas as pd
import pytest
import run_regime_leverage_trend
from tests.unit.test_regime_leverage_summary import _SUMMARY_COLUMNS, _rows

from src.reporting.regime_leverage_round_trips import build_regime_leverage_round_trips
from src.reporting.regime_leverage_trend import (
    build_regime_leverage_equity_series,
    build_regime_leverage_summary,
)

BENCHMARK_COLUMNS = [
    "benchmark_symbol",
    "benchmark_total_return",
    "benchmark_max_drawdown",
    "benchmark_annualized_return",
]


class _Loader:
    """SPY の終値を 11-02〜11-09 の営業日に 90, 100, 110, 99, 88, 105 で返す読み手"""

    def __init__(self, closes=None, error=None):
        self.calls = []
        self.closes = closes
        self.error = error

    def __call__(self, ticker, start, end):
        self.calls.append((ticker, start, end))
        if self.error is not None:
            raise self.error
        return self.closes


def _spy_closes() -> pd.Series:
    index = pd.to_datetime(
        ["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05", "2026-11-06", "2026-11-09"]
    )
    return pd.Series([90.0, 100.0, 110.0, 99.0, 88.0, 105.0], index=index)


def _summary(**kwargs) -> pd.DataFrame:
    rows = _rows()
    return build_regime_leverage_summary(
        build_regime_leverage_equity_series(rows),
        build_regime_leverage_round_trips(rows),
        max_drawdown=0.14,
        annualized_return=-0.3,
        calmar=None,
        **kwargs,
    )


def _run_cli(monkeypatch, capsys, loader, argv) -> list[str]:
    monkeypatch.setattr(
        run_regime_leverage_trend, "load_regime_leverage_log", lambda since=None: _rows()
    )
    monkeypatch.setattr(run_regime_leverage_trend, "default_benchmark_close_loader", loader)
    monkeypatch.setattr(sys, "argv", ["run_regime_leverage_trend.py", *argv])
    run_regime_leverage_trend.main()
    return capsys.readouterr().out.splitlines()


def test_columns_end_with_benchmark_after_existing_columns():
    df = _summary()

    assert list(df.columns) == _SUMMARY_COLUMNS + BENCHMARK_COLUMNS


def test_summary_with_benchmark_values():
    df = _summary(
        benchmark_symbol="SPY",
        benchmark_total_return=0.05,
        benchmark_max_drawdown=0.2,
        benchmark_annualized_return=0.3,
    )

    row = df.iloc[0]
    assert row["benchmark_symbol"] == "SPY"
    assert row["benchmark_total_return"] == 0.05
    assert row["benchmark_max_drawdown"] == 0.2
    assert row["benchmark_annualized_return"] == 0.3
    # 既存の列の値は変わらない
    assert row["total_return"] == pytest.approx(990_000.0 / 1_000_000.0 - 1)
    assert row["max_drawdown"] == pytest.approx(0.14)


def test_summary_without_benchmark_leaves_four_columns_empty():
    row = _summary().iloc[0]

    for column in BENCHMARK_COLUMNS:
        assert row[column] is None


def test_cli_summary_with_benchmark(monkeypatch, capsys):
    loader = _Loader(closes=_spy_closes())

    lines = _run_cli(
        monkeypatch, capsys, loader, ["--summary", "--benchmark", "SPY", "--format", "csv"]
    )

    assert lines[0] == ",".join(_SUMMARY_COLUMNS + BENCHMARK_COLUMNS)
    row = pd.read_csv(io.StringIO("\n".join(lines))).iloc[0]
    assert row["benchmark_symbol"] == "SPY"
    # 評価額の日 11-03〜11-09 にそろえると 100, 110, 99, 88, 88, 88, 105（休場は前の終値）
    # 105 / 100 - 1、1 - 88 / 110、1.05 ** (252 / 6) - 1
    assert row["benchmark_total_return"] == pytest.approx(0.05)
    assert row["benchmark_max_drawdown"] == pytest.approx(0.2)
    assert row["benchmark_annualized_return"] == pytest.approx(1.05 ** (252 / 6) - 1)
    # 戦略の今の列は変わらない
    assert row["max_drawdown"] == pytest.approx(1 - 945_000.0 / 1_100_000.0)
    assert row["total_return"] == pytest.approx(990_000.0 / 1_000_000.0 - 1)
    assert loader.calls == [("SPY", "2026-10-20", "2026-11-10")]


@pytest.mark.parametrize(
    "loader",
    [_Loader(closes=None), _Loader(error=RuntimeError("network down"))],
    ids=["none", "error"],
)
def test_cli_summary_benchmark_unavailable_leaves_columns_empty(monkeypatch, capsys, loader):
    lines = _run_cli(
        monkeypatch, capsys, loader, ["--summary", "--benchmark", "SPY", "--format", "csv"]
    )

    assert len(lines) == 2
    row = pd.read_csv(io.StringIO("\n".join(lines))).iloc[0]
    assert row["benchmark_symbol"] == "SPY"
    assert pd.isna(row["benchmark_total_return"])
    assert pd.isna(row["benchmark_max_drawdown"])
    assert pd.isna(row["benchmark_annualized_return"])
    assert row["max_drawdown"] == pytest.approx(1 - 945_000.0 / 1_100_000.0)


def test_cli_summary_without_benchmark_does_not_read_closes(monkeypatch, capsys):
    loader = _Loader(closes=_spy_closes())

    lines = _run_cli(monkeypatch, capsys, loader, ["--summary", "--format", "csv"])

    row = pd.read_csv(io.StringIO("\n".join(lines))).iloc[0]
    for column in BENCHMARK_COLUMNS:
        assert pd.isna(row[column])
    assert loader.calls == []


def test_cli_benchmark_default_off(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_regime_leverage_trend.py", "--summary"])
    assert run_regime_leverage_trend.parse_args().benchmark is None
