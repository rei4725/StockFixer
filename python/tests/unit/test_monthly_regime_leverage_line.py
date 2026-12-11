"""月次の損益曲線の図と CSV に、紙のレジームレバレッジ戦略の線を足す（#3077）。

- regime_leverage_log の行から、日本時間の日付ごとに最後の行の評価額を並べた系列を作る
- 5点以上なら "Regime Leverage (since <開始日>)" の線を足し、4点以下・空・None なら足さない
- 月次の段で regime_leverage_log の読みが例外を出しても、図を作り送る
"""

import os
from dataclasses import dataclass
from datetime import datetime
from typing import Optional
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.orchestration.jobs import periodic
from src.orchestration.jobs.periodic import _build_monthly_equity_series
from src.reporting.regime_leverage_trend import build_regime_leverage_equity_series
from src.reporting.types import MonthlyReportSummary


@dataclass(frozen=True)
class _Row:
    id: int
    executed_at: datetime
    action: str
    reason: str
    shares: float
    equity_now_jpy: float
    equity_at_entry_jpy: Optional[float] = None
    stop_price_jpy: Optional[float] = None
    maintenance_ratio: Optional[float] = None


def _paper(n: int = 6) -> pd.Series:
    return pd.Series(100.0, index=pd.bdate_range("2026-01-05", periods=n))


def _regime(n: int) -> pd.Series:
    return pd.Series(
        [1_000_000.0 + i for i in range(n)], index=pd.bdate_range("2026-02-02", periods=n)
    )


class TestRegimeLeverageEquitySeries:
    def test_takes_last_row_of_each_jst_day(self):
        rows = [
            # 2026-02-02 の UTC 14:00 は日本時間の 2-02 23:00
            _Row(1, datetime(2026, 2, 2, 14, 0), "hold", "daily_noop", 10.0, 1_000_000.0),
            _Row(2, datetime(2026, 2, 2, 14, 30), "entry", "regime_entry", 10.0, 1_010_000.0),
            # UTC 2-02 16:00 は日本時間の 2-03 01:00
            _Row(3, datetime(2026, 2, 2, 16, 0), "hold", "daily_noop", 10.0, 990_000.0),
        ]
        series = build_regime_leverage_equity_series(rows)
        assert list(series.index) == [pd.Timestamp("2026-02-02"), pd.Timestamp("2026-02-03")]
        assert list(series.values) == [1_010_000.0, 990_000.0]

    def test_empty_rows_give_empty_series(self):
        series = build_regime_leverage_equity_series([])
        assert series.empty


class TestBuildMonthlyEquitySeriesRegimeLine:
    def test_adds_line_with_five_points(self):
        regime = _regime(5)
        result = _build_monthly_equity_series(
            _paper(), pd.Series(dtype=float), None, regime_leverage_equity=regime
        )
        assert "Regime Leverage (since 2026-02-02)" in result
        pd.testing.assert_series_equal(result["Regime Leverage (since 2026-02-02)"], regime)

    @pytest.mark.parametrize("regime", [_regime(4), pd.Series(dtype=float), None])
    def test_does_not_add_line_when_short_empty_or_none(self, regime):
        result = _build_monthly_equity_series(
            _paper(), pd.Series(dtype=float), None, regime_leverage_equity=regime
        )
        assert not any(label.startswith("Regime Leverage") for label in result)
        assert len(result) == 1

    def test_other_lines_unchanged(self):
        allocation = pd.Series(50.0, index=pd.bdate_range("2026-03-02", periods=5))
        bench = pd.Series(5000.0, index=pd.bdate_range("2026-01-05", periods=6))
        before = _build_monthly_equity_series(_paper(), allocation, bench)
        after = _build_monthly_equity_series(
            _paper(), allocation, bench, regime_leverage_equity=_regime(5)
        )
        for label, values in before.items():
            pd.testing.assert_series_equal(after[label], values)
        assert set(after) - set(before) == {"Regime Leverage (since 2026-02-02)"}


def _summary() -> MonthlyReportSummary:
    return MonthlyReportSummary(
        generated_at="2026-12-01T03:00:00",
        target_month="2026-11",
        net_return=None,
        max_drawdown=None,
        sharpe_ratio=None,
        hit_rate=None,
        avg_slippage=None,
        wf_snapshot_file=None,
        symbol_count=None,
    )


@pytest.fixture
def job_mocks(tmp_path):
    bench_adapter = MagicMock()
    bench_adapter.download.return_value = None
    equity = pd.Series(
        [1_000_000.0 + i for i in range(6)], index=pd.date_range("2026-06-01", periods=6)
    )
    with patch("src.reporting.monthly.run_monthly_report", return_value=_summary()), patch(
        "src.reporting.monthly.save_monthly_report_to_file",
        return_value="results/monthly/2026-11_report.md",
    ), patch(
        "src.prediction.challenger_window.current_production_changed_at", return_value=None
    ), patch(
        "src.reporting.discord.discord_utils.send_monthly_report_notification"
    ), patch(
        "src.trading.paper_equity.get_paper_equity_curve", return_value=equity
    ), patch(
        "src.market_data.backtest_adapter.BacktestMarketDataAdapter", return_value=bench_adapter
    ), patch(
        "src.infrastructure.yfinance_market_data_adapter.YFinanceMarketDataAdapter"
    ), patch(
        "src.trading.allocation_strategy.equity.get_allocation_equity_curve",
        return_value=pd.Series(dtype=float),
    ), patch(
        "src.trading.paper_cash_events.load_cash_events", return_value=[]
    ), patch(
        "src.utils.data_path_utils.get_results_dir", return_value=str(tmp_path)
    ), patch(
        "src.reporting.equity_chart.build_equity_chart"
    ) as build_chart, patch(
        "src.reporting.discord.discord_utils.send_webhook_file"
    ) as send_file, patch(
        "src.trading.regime_leverage_strategy.repository.load_regime_leverage_log"
    ) as load_log:
        yield {
            "build_chart": build_chart,
            "send_file": send_file,
            "load_log": load_log,
            "chart_path": os.path.join(str(tmp_path), "monthly", "2026-11_equity.png"),
        }


class TestMonthlyJobRegimeLine:
    def test_read_error_drops_line_and_sends_chart(self, job_mocks):
        job_mocks["load_log"].side_effect = RuntimeError("db down")
        periodic.run_monthly_report_job()

        job_mocks["load_log"].assert_called_once()
        job_mocks["build_chart"].assert_called_once()
        series = job_mocks["build_chart"].call_args.args[0]
        assert not any(label.startswith("Regime Leverage") for label in series)
        assert any(label.startswith("Paper Trading") for label in series)
        job_mocks["send_file"].assert_called_once()
        assert job_mocks["send_file"].call_args.args[0] == job_mocks["chart_path"]

    def test_rows_become_line_in_chart(self, job_mocks):
        job_mocks["load_log"].return_value = [
            _Row(i + 1, datetime(2026, 6, 1 + i, 1, 0), "hold", "daily_noop", 10.0, 1e6 + i)
            for i in range(5)
        ]
        periodic.run_monthly_report_job()

        series = job_mocks["build_chart"].call_args.args[0]
        assert "Regime Leverage (since 2026-06-01)" in series
        job_mocks["send_file"].assert_called_once()
