"""ユニットテスト: ドリフトの過去の平均に入った週の数と最も古い週（#3031）"""

from __future__ import annotations

from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.prediction.drift_monitor import _market_drifts, check_weekly_hit_rate_drift
from src.prediction.types import DriftMonitorResult, MarketDriftResult
from src.reporting.monthly import save_monthly_report_to_file
from src.reporting.monthly_report_trend import parse_monthly_report
from src.reporting.types import MonthlyReportSummary


def _weekly(rows: list[tuple[str, float]], market: str | None = None) -> pd.DataFrame:
    df = pd.DataFrame({"week_start": [w for w, _ in rows], "hit_rate": [h for _, h in rows]})
    if market is not None:
        df.insert(0, "market", market)
    return df


def _check(rows: list[tuple[str, float]], weeks: int) -> DriftMonitorResult:
    with patch(
        "src.prediction.drift_monitor._load_weekly_hit_rates", return_value=_weekly(rows)
    ), patch(
        "src.prediction.drift_monitor._load_weekly_hit_rates_by_market",
        return_value=pd.DataFrame(),
    ):
        return check_weekly_hit_rate_drift(weeks=weeks, threshold=0.05)


def test_short_table_counts_weeks_in_average():
    # 3行で weeks=4 なら、平均に入るのは当週を除いた2週だけ
    result = _check([("2026-11-16", 0.30), ("2026-11-09", 0.60), ("2026-10-26", 0.50)], weeks=4)
    assert result.avg_weeks_used == 2
    assert result.avg_oldest_week == "2026-10-26"
    # 判定の値は今までどおり
    assert abs(result.avg_hit_rate - 0.55) < 1e-9
    assert abs(result.drop_ratio - (0.55 - 0.30) / 0.55) < 1e-9
    assert result.is_drifted
    assert result.alert_weeks == 4


def test_full_table_counts_alert_weeks():
    rows = [
        ("2026-11-16", 0.50),
        ("2026-11-09", 0.65),
        ("2026-11-02", 0.63),
        ("2026-10-26", 0.67),
        ("2026-10-19", 0.65),
    ]
    result = _check(rows, weeks=4)
    assert result.avg_weeks_used == 4
    assert result.avg_oldest_week == "2026-10-19"
    assert abs(result.avg_hit_rate - 0.65) < 1e-9


def test_insufficient_data_leaves_none():
    result = _check([("2026-11-16", 0.50)], weeks=4)
    assert result.avg_weeks_used is None
    assert result.avg_oldest_week is None


def test_market_path_counts_weeks_in_average():
    by_market = pd.concat(
        [
            _weekly(
                [("2026-11-16", 0.30), ("2026-11-09", 0.60), ("2026-10-26", 0.50)], market="jp"
            ),
            _weekly(
                [
                    ("2026-11-16", 0.60),
                    ("2026-11-09", 0.60),
                    ("2026-11-02", 0.60),
                    ("2026-10-26", 0.60),
                    ("2026-10-19", 0.60),
                ],
                market="us",
            ),
        ],
        ignore_index=True,
    )
    results = {m.market: m for m in _market_drifts(by_market, weeks=4, threshold=0.05)}
    assert results["jp"].avg_weeks_used == 2
    assert results["jp"].avg_oldest_week == "2026-10-26"
    assert abs(results["jp"].avg_hit_rate - 0.55) < 1e-9
    assert results["jp"].is_drifted
    assert results["us"].avg_weeks_used == 4
    assert results["us"].avg_oldest_week == "2026-10-19"


def test_positional_construction_keeps_working():
    result = DriftMonitorResult("2026-11-20T00:00:00", "2026-11-16", 0.3, 0.6, 0.5, True, 4, 0.05)
    assert result.avg_weeks_used is None
    assert result.avg_oldest_week is None
    market = MarketDriftResult("jp", "2026-11-16", 0.3, 0.6, 0.5, True)
    assert market.avg_weeks_used is None
    assert market.avg_oldest_week is None


def _summary() -> MonthlyReportSummary:
    return MonthlyReportSummary(
        generated_at="2026-12-01T00:00:00",
        target_month="2026-11",
        net_return=None,
        max_drawdown=None,
        sharpe_ratio=None,
        hit_rate=None,
        avg_slippage=None,
        wf_snapshot_file=None,
        symbol_count=None,
    )


def _write_report(tmp_path, drift: DriftMonitorResult) -> str:
    with patch("src.reporting.monthly.get_results_dir", return_value=str(tmp_path)):
        path = save_monthly_report_to_file(
            _summary(), drift_checker=lambda: drift, analytics=InMemoryAnalyticsQuery()
        )
    with open(path, encoding="utf-8") as f:
        return f.read()


def _drift(**kwargs) -> DriftMonitorResult:
    return DriftMonitorResult(
        "2026-12-01T00:00:00", "2026-11-16", 0.2607, 0.5275, 0.5058, True, 4, 0.05, **kwargs
    )


def test_monthly_report_shows_weeks_in_average(tmp_path):
    drift = _drift(
        avg_weeks_used=3,
        avg_oldest_week="2026-10-26",
        by_market=[
            MarketDriftResult(
                "jp",
                "2026-11-16",
                0.2,
                0.5,
                0.6,
                True,
                avg_weeks_used=2,
                avg_oldest_week="2026-11-02",
            ),
            MarketDriftResult("us"),
        ],
    )
    text = _write_report(tmp_path, drift)
    assert "| 過去 4 週平均 Hit Rate | 52.75% |" in text
    assert "| 平均に入った週 | 3週（2026-10-26 から） |" in text
    # 新しい列は既存の行の読み手を崩さないよう末尾に置く
    assert (
        "| 市場 | 当週 | 当週 Hit Rate | 過去 4 週平均 | 低下率 | ドリフト検知 | 平均に入った週 |"
        in text
    )
    assert (
        "| jp | 2026-11-16 | 20.00% | 50.00% | 60.00% | **YES ⚠️** | 2週（2026-11-02 から） |"
        in text
    )
    assert "| us | N/A | N/A | N/A | N/A | データ不足 | N/A |" in text


def test_monthly_report_weeks_unknown_show_na(tmp_path):
    text = _write_report(tmp_path, _drift())
    assert "| 平均に入った週 | N/A |" in text


def test_trend_readback_unchanged(tmp_path):
    with_weeks = _write_report(tmp_path, _drift(avg_weeks_used=3, avg_oldest_week="2026-10-26"))
    without_weeks = _write_report(tmp_path, _drift())
    row = parse_monthly_report(with_weeks, "2026-11")
    assert row is not None
    assert row == parse_monthly_report(without_weeks, "2026-11")
    assert row["past_avg_hit_rate"] == "52.75%"
    assert row["week_hit_rate"] == "26.07%"
    assert row["drift_detected"] == "YES"
