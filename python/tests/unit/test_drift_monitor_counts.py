"""ユニットテスト: 週次 Hit Rate の当週の銘柄数とサンプル数（#2506）"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.prediction.drift_monitor import check_weekly_hit_rate_drift
from src.prediction.types import DriftMonitorResult
from src.reporting.monthly import save_monthly_report_to_file
from src.reporting.types import MonthlyReportSummary
from src.utils.db._connection import _db_connection


def _snap_row(week: str, symbol: str, acc: float, n: int) -> dict:
    return {
        "week_start": week,
        "market": "jp",
        "symbol": symbol,
        "direction_accuracy": acc,
        "mean_abs_error": 0.01,
        "n_samples": n,
    }


@patch("src.prediction.drift_monitor.load_weekly_accuracy_snapshots")
def test_snapshot_path_fills_current_counts(mock_load):
    # 当週は2銘柄で 3件と5件、前の週は3銘柄
    mock_load.return_value = pd.DataFrame(
        [
            _snap_row("2026-11-16", "A", 0.2, 3),
            _snap_row("2026-11-16", "B", 0.4, 5),
            _snap_row("2026-11-09", "A", 0.6, 5),
            _snap_row("2026-11-09", "B", 0.6, 5),
            _snap_row("2026-11-09", "C", 0.6, 5),
        ]
    )
    result = check_weekly_hit_rate_drift(weeks=4, threshold=0.05)

    assert result.current_week == "2026-11-16"
    assert result.current_symbols == 2
    assert result.current_samples == 8
    # hit_rate は件数で重み付けした値 (0.2*3 + 0.4*5) / 8（#3623）
    assert abs(result.current_hit_rate - 0.325) < 1e-9
    assert abs(result.avg_hit_rate - 0.6) < 1e-9
    assert result.is_drifted


def _insert(con, symbol: str, jst_day: date, hit: bool) -> None:
    predicted_at = (jst_day - timedelta(days=1)).strftime("%Y%m%d") + "_223000"
    # 予想の向きは曜日で上げ・下げを交互にし、片寄りの週として判定から外れないようにする
    # （#3389）。当たり外れは変えない
    pred = 0.01 if jst_day.weekday() % 2 == 0 else -0.01
    con.execute(
        """
        INSERT INTO prediction_accuracy
            (market, symbol, model_name, predicted_at, horizon,
             predicted_ratio, actual_ratio, direction_match, checked_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        [
            "jp",
            symbol,
            "production",
            predicted_at,
            1,
            pred,
            pred if hit else -pred,
            hit,
            datetime.now(),
        ],
    )
    # 逆の向きの予想を1件足し、日ごとの上げ率を線の内にする（#3539）。direction_match が
    # 欠けた行は的中率と件数の集計に入らないので、当たり外れの数は変えない
    con.execute(
        """
        INSERT INTO prediction_accuracy
            (market, symbol, model_name, predicted_at, horizon,
             predicted_ratio, actual_ratio, direction_match, checked_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        ["jp", symbol + "_X", "production", predicted_at, 1, -pred, pred, None, datetime.now()],
    )


@patch("src.prediction.drift_monitor.load_weekly_accuracy_snapshots", return_value=pd.DataFrame())
def test_direct_path_fills_current_samples(_mock_snap):
    current = date(2026, 11, 16)
    prev = current - timedelta(weeks=1)
    with _db_connection() as con:
        # 当週は A の3回（1当たり）、前の週は A・B の5回ずつ（6当たり）
        for d in range(3):
            _insert(con, "A", current + timedelta(days=d), d < 1)
        for symbol in ("A", "B"):
            for d in range(5):
                _insert(con, symbol, prev + timedelta(days=d), d < 3)

    result = check_weekly_hit_rate_drift(weeks=4, threshold=0.05)

    assert result.current_week == current.isoformat()
    assert result.current_samples == 3
    assert result.current_symbols is None
    # hit_rate は今までどおり hits / n
    assert abs(result.current_hit_rate - 1 / 3) < 1e-9
    assert abs(result.avg_hit_rate - 0.6) < 1e-9
    assert result.is_drifted


def test_positional_construction_keeps_working():
    result = DriftMonitorResult("2026-11-20T00:00:00", "2026-11-16", 0.3, 0.6, 0.5, True, 4, 0.05)
    assert result.current_symbols is None
    assert result.current_samples is None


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
    return open(path, encoding="utf-8").read()


def test_monthly_report_shows_current_counts(tmp_path):
    drift = DriftMonitorResult(
        checked_at="2026-12-01T00:00:00",
        current_week="2026-11-16",
        current_hit_rate=0.2607,
        avg_hit_rate=0.5275,
        drop_ratio=0.5058,
        is_drifted=True,
        alert_weeks=4,
        alert_threshold=0.05,
        current_symbols=12,
        current_samples=34,
    )
    text = _write_report(tmp_path, drift)
    assert "| 当週 銘柄数 | 12 |" in text
    assert "| 当週 サンプル数 | 34 |" in text
    assert "| 当週 Hit Rate | 26.07% |" in text


def test_monthly_report_counts_unknown_show_na(tmp_path):
    drift = DriftMonitorResult(
        "2026-12-01T00:00:00", "2026-11-16", 0.2607, 0.5275, 0.5058, True, 4, 0.05
    )
    text = _write_report(tmp_path, drift)
    assert "| 当週 銘柄数 | N/A |" in text
    assert "| 当週 サンプル数 | N/A |" in text
