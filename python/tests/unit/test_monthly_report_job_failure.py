"""月次レポートのジョブ run_monthly_report_job の失敗の分け方を固める（#2632）。

- 月報の生成・保存の失敗は、同じ例外を外へ投げる（run_job が error と記録する）
- 通知の失敗は投げずに損益曲線の段へ進む
- 損益曲線の段（NON_CRITICAL）の失敗は投げない
- S&P500 の取得の失敗は、その線を外して描画と送信を続ける
"""

import os
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.orchestration.jobs import periodic
from src.reporting.types import MonthlyReportSummary

_REPORT_PATH = "results/monthly/2026-11_report.md"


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


def _equity(points: int) -> pd.Series:
    index = pd.date_range("2026-06-01", periods=points, freq="D")
    return pd.Series([1_000_000.0 + i for i in range(points)], index=index)


@pytest.fixture
def report_mocks():
    """生成・保存・境・通知を差し替える。"""
    with patch(
        "src.reporting.monthly.run_monthly_report", return_value=_summary()
    ) as run_report, patch(
        "src.reporting.monthly.save_monthly_report_to_file", return_value=_REPORT_PATH
    ) as save_report, patch(
        "src.prediction.challenger_window.current_production_changed_at", return_value=None
    ), patch(
        "src.reporting.discord.discord_utils.send_monthly_report_notification"
    ) as notify:
        yield {"run": run_report, "save": save_report, "notify": notify}


class TestGenerationFailureRaises:
    def test_run_monthly_report_error_propagates_and_skips_notification(self, report_mocks):
        error = RuntimeError("generation failed")
        report_mocks["run"].side_effect = error
        with patch("src.trading.paper_equity.get_paper_equity_curve") as equity_curve:
            with pytest.raises(RuntimeError) as excinfo:
                periodic.run_monthly_report_job()
        assert excinfo.value is error
        report_mocks["save"].assert_not_called()
        report_mocks["notify"].assert_not_called()
        equity_curve.assert_not_called()

    def test_save_error_propagates_and_skips_notification(self, report_mocks):
        report_mocks["save"].side_effect = OSError("disk full")
        with pytest.raises(OSError, match="disk full"):
            periodic.run_monthly_report_job()
        report_mocks["notify"].assert_not_called()


class TestNotificationFailureDoesNotRaise:
    def test_notification_error_continues_to_equity_chart(self, report_mocks):
        report_mocks["notify"].side_effect = RuntimeError("discord down")
        with patch(
            "src.trading.paper_equity.get_paper_equity_curve", return_value=_equity(2)
        ) as equity_curve:
            periodic.run_monthly_report_job()
        report_mocks["notify"].assert_called_once()
        assert report_mocks["notify"].call_args.kwargs["report_path"] == _REPORT_PATH
        equity_curve.assert_called_once_with(days=180)


class TestEquityChartFailureDoesNotRaise:
    def test_equity_curve_error_is_swallowed(self, report_mocks):
        with patch(
            "src.trading.paper_equity.get_paper_equity_curve",
            side_effect=RuntimeError("db down"),
        ) as equity_curve:
            periodic.run_monthly_report_job()
        equity_curve.assert_called_once()
        report_mocks["notify"].assert_called_once()


@pytest.fixture
def chart_mocks(tmp_path):
    """損益曲線の段の外とのつながりを差し替える。"""
    bench_adapter = MagicMock()
    with patch("src.trading.paper_equity.get_paper_equity_curve", return_value=_equity(6)), patch(
        "src.market_data.backtest_adapter.BacktestMarketDataAdapter",
        return_value=bench_adapter,
    ), patch("src.infrastructure.yfinance_market_data_adapter.YFinanceMarketDataAdapter"), patch(
        "src.trading.allocation_strategy.equity.get_allocation_equity_curve",
        return_value=pd.Series(dtype=float),
    ) as allocation, patch(
        "src.trading.paper_cash_events.load_cash_events", return_value=[]
    ), patch(
        "src.utils.data_path_utils.get_results_dir", return_value=str(tmp_path)
    ), patch(
        "src.reporting.equity_chart.build_equity_chart"
    ) as build_chart, patch(
        "src.reporting.discord.discord_utils.send_webhook_file"
    ) as send_file, patch(
        "src.trading.regime_leverage_strategy.repository.load_regime_leverage_log",
        return_value=[],
    ):
        yield {
            "bench_adapter": bench_adapter,
            "allocation": allocation,
            "build_chart": build_chart,
            "send_file": send_file,
            "chart_path": os.path.join(str(tmp_path), "monthly", "2026-11_equity.png"),
        }


class TestBenchmarkFailureStillDraws:
    def test_benchmark_error_drops_line_and_sends_chart(self, report_mocks, chart_mocks):
        chart_mocks["bench_adapter"].download.side_effect = RuntimeError("yfinance down")
        periodic.run_monthly_report_job()

        chart_mocks["bench_adapter"].download.assert_called_once()
        chart_mocks["build_chart"].assert_called_once()
        series, chart_path = chart_mocks["build_chart"].call_args.args
        assert chart_path == chart_mocks["chart_path"]
        assert not any(label.startswith("S&P 500") for label in series)
        assert any(label.startswith("Paper Trading") for label in series)
        chart_mocks["send_file"].assert_called_once()
        assert chart_mocks["send_file"].call_args.args[0] == chart_mocks["chart_path"]

    def test_allocation_error_drops_line_and_sends_chart(self, report_mocks, chart_mocks):
        chart_mocks["bench_adapter"].download.return_value = None
        chart_mocks["allocation"].side_effect = RuntimeError("allocation down")
        periodic.run_monthly_report_job()

        chart_mocks["build_chart"].assert_called_once()
        series = chart_mocks["build_chart"].call_args.args[0]
        assert not any(label.startswith("Allocation Bot") for label in series)
        chart_mocks["send_file"].assert_called_once()

    def test_build_chart_error_is_swallowed_and_skips_send(self, report_mocks, chart_mocks):
        chart_mocks["bench_adapter"].download.return_value = None
        chart_mocks["build_chart"].side_effect = RuntimeError("matplotlib error")
        periodic.run_monthly_report_job()

        chart_mocks["build_chart"].assert_called_once()
        chart_mocks["send_file"].assert_not_called()

    def test_send_webhook_file_error_is_swallowed(self, report_mocks, chart_mocks):
        chart_mocks["bench_adapter"].download.return_value = None
        chart_mocks["send_file"].side_effect = RuntimeError("webhook down")
        periodic.run_monthly_report_job()

        chart_mocks["send_file"].assert_called_once()
