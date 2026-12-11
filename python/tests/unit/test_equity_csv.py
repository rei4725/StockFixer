"""損益曲線の系列を CSV に書く write_equity_csv と、月次ジョブでの扱いのテスト（#2647）。"""

import os
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.orchestration.jobs import periodic
from src.reporting.equity_chart import write_equity_csv
from src.reporting.types import MonthlyReportSummary


def _read(path: str) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0, parse_dates=True)


class TestWriteEquityCsv:
    def test_two_series_with_different_start_dates(self, tmp_path):
        paper = pd.Series(
            [200.0, 210.0, 220.0], index=pd.date_range("2026-06-01", periods=3, freq="D")
        )
        bench = pd.Series([50.0, 55.0], index=pd.date_range("2026-06-02", periods=2, freq="D"))
        out = str(tmp_path / "eq.csv")

        assert write_equity_csv({"Paper": paper, "S&P 500": bench}, out) == out

        df = _read(out)
        assert list(df.columns) == [
            "Paper normalized",
            "Paper value",
            "S&P 500 normalized",
            "S&P 500 value",
        ]
        assert len(df) == 3
        assert df["Paper normalized"].dropna().iloc[0] == pytest.approx(100.0)
        assert df["S&P 500 normalized"].dropna().iloc[0] == pytest.approx(100.0)
        assert df["Paper normalized"].iloc[-1] == pytest.approx(110.0)
        assert df["S&P 500 normalized"].iloc[-1] == pytest.approx(110.0)
        assert df["Paper value"].tolist() == [200.0, 210.0, 220.0]
        assert df["S&P 500 value"].dropna().tolist() == [50.0, 55.0]
        # 遅く始まる系列は、開始前の日を空にする
        assert pd.isna(df["S&P 500 value"].iloc[0])

    def test_drops_empty_and_zero_base_series_like_chart(self, tmp_path):
        paper = pd.Series([100.0, 101.0], index=pd.date_range("2026-06-01", periods=2, freq="D"))
        zero = pd.Series([0.0, 5.0], index=pd.date_range("2026-06-01", periods=2, freq="D"))
        out = str(tmp_path / "eq.csv")

        write_equity_csv(
            {
                "Paper": paper,
                "Allocation Bot": pd.Series(dtype=float),
                "Zero": zero,
                "Missing": None,
            },
            out,
        )

        df = _read(out)
        assert list(df.columns) == ["Paper normalized", "Paper value"]

    def test_raises_and_writes_nothing_when_all_series_dropped(self, tmp_path):
        out = str(tmp_path / "eq.csv")
        with pytest.raises(ValueError):
            write_equity_csv({"Paper": pd.Series(dtype=float)}, out)
        with pytest.raises(ValueError):
            write_equity_csv({}, out)
        assert not os.path.exists(out)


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
    equity = pd.Series(
        [1_000_000.0 + i for i in range(6)], index=pd.date_range("2026-06-01", periods=6)
    )
    bench_adapter = MagicMock()
    bench_adapter.download.return_value = None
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
        "src.trading.regime_leverage_strategy.repository.load_regime_leverage_log",
        return_value=[],
    ):
        yield {
            "build_chart": build_chart,
            "send_file": send_file,
            "monthly_dir": os.path.join(str(tmp_path), "monthly"),
        }


class TestMonthlyJobWritesEquityCsv:
    def test_writes_csv_next_to_png_with_same_series(self, job_mocks):
        periodic.run_monthly_report_job()

        csv_path = os.path.join(job_mocks["monthly_dir"], "2026-11_equity.csv")
        assert os.path.exists(csv_path)
        series = job_mocks["build_chart"].call_args.args[0]
        df = _read(csv_path)
        assert list(df.columns) == [
            f"{label} {kind}" for label in series for kind in ("normalized", "value")
        ]
        job_mocks["send_file"].assert_called_once()

    def test_csv_error_still_sends_chart(self, job_mocks):
        with patch(
            "src.reporting.equity_chart.write_equity_csv", side_effect=OSError("disk full")
        ) as write_csv:
            periodic.run_monthly_report_job()

        write_csv.assert_called_once()
        job_mocks["send_file"].assert_called_once()
        assert job_mocks["send_file"].call_args.args[0] == os.path.join(
            job_mocks["monthly_dir"], "2026-11_equity.png"
        )
