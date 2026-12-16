"""ユニットテスト: 月報の「市場別の的中率と基準」の節（#1816）"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.prediction.baseline_metrics import baseline_metrics
from src.reporting.monthly import save_monthly_report_to_file
from src.reporting.monthly_market_baseline import market_baseline_lines
from src.reporting.monthly_report_trend import parse_monthly_market_rows
from src.reporting.types import MonthlyReportSummary
from src.utils.japan_time import isoformat_utc

_HEADER = "| 市場 | 件数 | 的中率 | 多数派の基準 | 差 | rank_corr | 予想の上げ率 |"


def _utc_stamp(days_ago: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).strftime("%Y%m%d_%H%M%S")


def _window() -> pd.DataFrame:
    """jp は4件中3件が当たり（上がる3・下がる1）、us は4件中1件が当たり（上がる3・下がる1）。

    窓の外の行と challenger の行は数えない。
    """
    recent = _utc_stamp(2)
    rows = [
        # jp: 予想 + + + -、実際 + + - -
        ("jp", "production", recent, 0.01, 0.02),
        ("jp", "production", recent, 0.02, 0.01),
        ("jp", "production", recent, 0.03, -0.01),
        ("jp", "production", recent, -0.01, -0.02),
        # us: 予想 - - + +、実際 + + + -
        ("us", "production", recent, -0.01, 0.02),
        ("us", "production", recent, -0.02, 0.01),
        ("us", "production", recent, 0.01, 0.03),
        ("us", "production", recent, 0.02, -0.01),
        # 数えない行
        ("us", "challenger", recent, 0.05, 0.05),
        ("jp", "production", _utc_stamp(60), 0.05, 0.05),
    ]
    return pd.DataFrame(
        rows,
        columns=["market", "model_name", "predicted_at", "predicted_ratio", "actual_ratio"],
    )


class TestMarketBaselineLines:
    def test_rows_per_market(self):
        lines = market_baseline_lines(_window(), baseline_metrics)
        assert lines[0] == "## 市場別の的中率と基準（直近30日）"
        assert _HEADER in lines
        # jp: 的中 3/4、上がった割合 2/4 → 多数派 50%、差 +25pt、rank_corr 0.20、予想の上げ 3/4
        assert "| jp | 4 | 75.00% | 50.00% | +25.00pt | 0.20 | 75.00% |" in lines
        # us: 的中 1/4、上がった割合 3/4 → 多数派 75%、差 -50pt、rank_corr -0.20、予想の上げ 2/4
        assert "| us | 4 | 25.00% | 75.00% | -50.00pt | -0.20 | 50.00% |" in lines
        assert lines.index("| jp | 4 | 75.00% | 50.00% | +25.00pt | 0.20 | 75.00% |") < lines.index(
            "| us | 4 | 25.00% | 75.00% | -50.00pt | -0.20 | 50.00% |"
        )

    def test_existing_columns_unchanged(self):
        """既存の列は前と同じ並びと値のままで、予想の上げ率は最後に足す。"""
        lines = market_baseline_lines(_window(), baseline_metrics)
        header = next(line for line in lines if line.startswith("| 市場 |"))
        cells = [c.strip() for c in header.strip("|").split("|")]
        assert cells[:6] == ["市場", "件数", "的中率", "多数派の基準", "差", "rank_corr"]
        assert cells[6:] == ["予想の上げ率"]
        jp = next(line for line in lines if line.startswith("| jp |"))
        assert jp.startswith("| jp | 4 | 75.00% | 50.00% | +25.00pt | 0.20 |")

    def test_all_up_window_shows_100(self):
        """予想が全部上げの窓では上げ率が 100.00% で、的中率は実際の上げ率と同じになる。"""
        recent = _utc_stamp(1)
        df = pd.DataFrame(
            {
                "market": ["jp"] * 4,
                "model_name": ["production"] * 4,
                "predicted_at": [recent] * 4,
                "predicted_ratio": [0.01, 0.02, 0.03, 0.04],
                "actual_ratio": [0.02, 0.01, -0.01, -0.02],
            }
        )
        lines = market_baseline_lines(df, baseline_metrics)
        row = next(line for line in lines if line.startswith("| jp |"))
        assert row.startswith("| jp | 4 | 50.00% | 50.00% | +0.00pt |")
        assert row.endswith("| 100.00% |")

    def test_half_up_window_shows_50(self):
        lines = market_baseline_lines(_window(), baseline_metrics)
        us = next(line for line in lines if line.startswith("| us |"))
        assert us.endswith("| 50.00% |")

    def test_missing_predicted_up_rate_shown_as_na(self):
        def no_up_rate(rows: pd.DataFrame) -> dict:
            metrics = baseline_metrics(rows)
            metrics.pop("predicted_up_rate")
            return metrics

        lines = market_baseline_lines(_window(), no_up_rate)
        assert "| jp | 4 | 75.00% | 50.00% | +25.00pt | 0.20 | N/A |" in lines

    def test_note_on_predicted_up_rate(self):
        lines = market_baseline_lines(_window(), baseline_metrics)
        assert any("予想の上げ率が 100% に近い市場は" in line for line in lines)

    def test_no_rows(self):
        lines = market_baseline_lines(pd.DataFrame(), baseline_metrics)
        assert lines[0] == "## 市場別の的中率と基準（直近30日）"
        assert "採点データなし" in lines
        assert _HEADER not in lines

    def test_no_market_column(self):
        df = _window().drop(columns=["market"])
        lines = market_baseline_lines(df, baseline_metrics)
        assert "採点データなし" in lines

    def test_no_baseline_fn(self):
        lines = market_baseline_lines(_window(), None)
        assert "基準の物差しが渡されていないため出さない" in lines
        assert _HEADER not in lines

    def test_rank_corr_none_shown_as_na(self):
        recent = _utc_stamp(1)
        df = pd.DataFrame(
            {
                "market": ["jp"],
                "model_name": ["production"],
                "predicted_at": [recent],
                "predicted_ratio": [0.01],
                "actual_ratio": [0.02],
            }
        )
        lines = market_baseline_lines(df, baseline_metrics)
        assert "| jp | 1 | 100.00% | 100.00% | +0.00pt | N/A | 100.00% |" in lines


_CHALLENGER_HEADING = "## challenger の市場別の的中率と基準（直近30日）"
_CH_JP = "| jp | 2 | 50.00% | 50.00% | +0.00pt | 1.00 | 100.00% |"
_CH_US = "| us | 1 | 100.00% | 100.00% | +0.00pt | N/A | 100.00% |"


def _window_with_challenger() -> pd.DataFrame:
    """_window に challenger の行を足す（#2617）。

    窓の中の challenger は jp 2件（的中 1/2、実際の上げ 1/2）と us 1件（_window の行）。
    窓の外の challenger の行は数えない。
    """
    recent = _utc_stamp(2)
    extra = pd.DataFrame(
        [
            ("jp", "challenger", recent, 0.01, -0.01),
            ("jp", "challenger", recent, 0.02, 0.02),
            ("jp", "challenger", _utc_stamp(60), -0.05, 0.05),
        ],
        columns=["market", "model_name", "predicted_at", "predicted_ratio", "actual_ratio"],
    )
    return pd.concat([_window(), extra], ignore_index=True)


def _production_only() -> pd.DataFrame:
    df = _window_with_challenger()
    return df[df["model_name"] == "production"].reset_index(drop=True)


class TestChallengerSection:
    def test_challenger_section_after_production(self):
        lines = market_baseline_lines(_window_with_challenger(), baseline_metrics)
        assert _CHALLENGER_HEADING in lines
        start = lines.index(_CHALLENGER_HEADING)
        # production の節は前のまま先頭に出る
        assert lines[:start] == market_baseline_lines(_production_only(), baseline_metrics)
        challenger = lines[start:]
        assert _HEADER in challenger
        assert challenger.index(_CH_JP) < challenger.index(_CH_US)
        rows = [
            line for line in challenger if line.startswith("| jp |") or line.startswith("| us |")
        ]
        assert rows == [_CH_JP, _CH_US]

    def test_no_challenger_rows_no_section(self):
        df = _production_only()
        lines = market_baseline_lines(df, baseline_metrics)
        assert _CHALLENGER_HEADING not in lines
        assert not any("challenger" in line for line in lines)
        assert lines[-2] == "予想の上げ率が 100% に近い市場は、的中率が実際の上げ率と同じになる。"

    def test_out_of_window_challenger_not_counted(self):
        df = _production_only()
        old = pd.DataFrame(
            [("jp", "challenger", _utc_stamp(60), 0.05, 0.05)],
            columns=df.columns,
        )
        lines = market_baseline_lines(pd.concat([df, old], ignore_index=True), baseline_metrics)
        assert _CHALLENGER_HEADING not in lines
        # 窓の中と外が混ざるときも、窓の中の2件だけを数える
        lines = market_baseline_lines(_window_with_challenger(), baseline_metrics)
        assert _CH_JP in lines

    def test_trend_parser_reads_production_only(self, tmp_path):
        analytics = InMemoryAnalyticsQuery(accuracy=_window_with_challenger())
        summary = MonthlyReportSummary(
            generated_at="2026-11-01T00:00:00",
            target_month="2026-10",
            net_return=None,
            max_drawdown=None,
            sharpe_ratio=None,
            hit_rate=None,
            avg_slippage=None,
            wf_snapshot_file=None,
            symbol_count=None,
        )
        with patch("src.reporting.monthly.get_results_dir", return_value=str(tmp_path)):
            path = save_monthly_report_to_file(
                summary, analytics=analytics, baseline_fn=baseline_metrics
            )
        text = open(path, encoding="utf-8").read()
        assert _CHALLENGER_HEADING in text
        rows = parse_monthly_market_rows(text, "2026-10")
        assert rows is not None
        baseline = [row for row in rows if row["section"] == "baseline"]
        assert [(row["market"], row["count"], row["hit_rate"]) for row in baseline] == [
            ("jp", "4", "75.00%"),
            ("us", "4", "25.00%"),
        ]


def _window_across_boundary() -> tuple[pd.DataFrame, datetime]:
    """窓の中に、今の challenger の版の境の前と後の challenger の行がある表と境（#3433）。

    境の後は jp 2件（_CH_JP と同じ値）。境の前は jp 1件と us 1件で、数えると jp が3件になり
    us の行も出る。
    """
    boundary = datetime.now(timezone.utc) - timedelta(days=3)
    after = _utc_stamp(1)
    before = _utc_stamp(5)
    extra = pd.DataFrame(
        [
            ("jp", "challenger", after, 0.01, -0.01),
            ("jp", "challenger", after, 0.02, 0.02),
            ("jp", "challenger", before, -0.05, 0.05),
            ("us", "challenger", before, -0.01, 0.02),
        ],
        columns=["market", "model_name", "predicted_at", "predicted_ratio", "actual_ratio"],
    )
    return pd.concat([_production_only(), extra], ignore_index=True), boundary


class TestChallengerBoundary:
    def test_only_rows_after_boundary_counted(self):
        df, boundary = _window_across_boundary()
        lines = market_baseline_lines(df, baseline_metrics, challenger_since=boundary)
        start = lines.index(_CHALLENGER_HEADING)
        challenger = lines[start:]
        rows = [
            line for line in challenger if line.startswith("| jp |") or line.startswith("| us |")
        ]
        assert rows == [_CH_JP]
        stamp = isoformat_utc(boundary)
        assert f"今の challenger の版（{stamp} に学んだ版）の行だけで数えた値。" in " ".join(
            challenger
        )

    def test_production_section_unchanged_with_boundary(self):
        df, boundary = _window_across_boundary()
        lines = market_baseline_lines(df, baseline_metrics, challenger_since=boundary)
        start = lines.index(_CHALLENGER_HEADING)
        assert lines[:start] == market_baseline_lines(_production_only(), baseline_metrics)

    def test_none_boundary_counts_as_before(self):
        """境が None なら今までと同じ行を数え、説明の行だけが違う。"""
        df = _window_with_challenger()
        old = market_baseline_lines(df, baseline_metrics)
        new = market_baseline_lines(df, baseline_metrics, challenger_since=None)
        assert [line for line in new if line.startswith("|")] == [
            line for line in old if line.startswith("|")
        ]
        assert _CH_JP in new and _CH_US in new
        assert any("版の境が分からないため" in line for line in new)

    def test_no_rows_after_boundary_no_section(self):
        df, _ = _window_across_boundary()
        later = datetime.now(timezone.utc)
        lines = market_baseline_lines(df, baseline_metrics, challenger_since=later)
        assert _CHALLENGER_HEADING not in lines

    def test_save_passes_boundary(self, tmp_path):
        df, boundary = _window_across_boundary()
        analytics = InMemoryAnalyticsQuery(accuracy=df)
        summary = MonthlyReportSummary(
            generated_at="2026-11-01T00:00:00",
            target_month="2026-10",
            net_return=None,
            max_drawdown=None,
            sharpe_ratio=None,
            hit_rate=None,
            avg_slippage=None,
            wf_snapshot_file=None,
            symbol_count=None,
        )
        with patch("src.reporting.monthly.get_results_dir", return_value=str(tmp_path)):
            path = save_monthly_report_to_file(
                summary,
                analytics=analytics,
                baseline_fn=baseline_metrics,
                challenger_since=boundary,
            )
        text = open(path, encoding="utf-8").read()
        section = text[text.index(_CHALLENGER_HEADING) :]
        assert _CH_JP in section
        assert "| us |" not in section.split("\n\n## ")[0]
        assert isoformat_utc(boundary) in section

    def test_job_reads_challenger_boundary_and_passes_it(self):
        """合成ルートが今の challenger の版の境を読んで月報に渡す。"""
        from src.orchestration.jobs import periodic

        boundary = datetime(2026, 12, 14, 23, 1, 0, tzinfo=timezone.utc)
        summary = MonthlyReportSummary(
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
        with patch("src.reporting.monthly.run_monthly_report", return_value=summary), patch(
            "src.reporting.monthly.save_monthly_report_to_file",
            return_value="results/monthly/2026-11_report.md",
        ) as mock_save, patch(
            "src.prediction.challenger_window.current_challenger_trained_at",
            return_value=boundary,
        ), patch(
            "src.prediction.challenger_window.current_production_changed_at", return_value=None
        ), patch(
            "src.reporting.discord.discord_utils.send_monthly_report_notification"
        ), patch(
            "src.trading.paper_equity.get_paper_equity_curve",
            return_value=MagicMock(dropna=lambda: []),
        ):
            periodic.run_monthly_report_job()

        assert mock_save.call_args.kwargs["challenger_since"] == boundary


class TestMonthlyReportHasSection:
    def test_section_written_between_kpi_and_weekly(self, tmp_path):
        analytics = InMemoryAnalyticsQuery(accuracy=_window())
        summary = MonthlyReportSummary(
            generated_at="2026-11-01T00:00:00",
            target_month="2026-10",
            net_return=None,
            max_drawdown=None,
            sharpe_ratio=None,
            hit_rate=None,
            avg_slippage=None,
            wf_snapshot_file=None,
            symbol_count=None,
        )
        with patch("src.reporting.monthly.get_results_dir", return_value=str(tmp_path)):
            path = save_monthly_report_to_file(
                summary, analytics=analytics, baseline_fn=baseline_metrics
            )
        text = open(path, encoding="utf-8").read()
        assert "| us | 4 | 25.00% | 75.00% | -50.00pt | -0.20 | 50.00% |" in text
        assert text.index("## KPI サマリー") < text.index("## 市場別の的中率と基準")
        assert text.index("## 市場別の的中率と基準") < text.index("## 週次 Hit Rate トレンド")
