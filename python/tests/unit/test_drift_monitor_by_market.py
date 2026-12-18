"""ユニットテスト: 週次 Hit Rate のドリフト検知の市場ごとの行（#2673）"""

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

_WEEKS = ["2026-11-16", "2026-11-09", "2026-11-02", "2026-10-26", "2026-10-19"]


def _snap_rows(with_market: bool = True, us_weeks: int = 5) -> pd.DataFrame:
    """jp 2銘柄・us 4銘柄（jp は行の3分の1）。前の4週はどれも 0.50。

    当週だけ jp が 0.45（相対 10% の下がり）、us は 0.50 のまま。混ぜた値は
    (2 * 0.45 + 4 * 0.50) / 6 = 0.4833 で、下がりは 3.3% と線の 5% に届かない。
    """
    rows = []
    for i, week in enumerate(_WEEKS):
        jp_acc = 0.45 if i == 0 else 0.50
        for symbol in ("7203", "6758"):
            rows.append(
                {
                    "week_start": week,
                    "market": "jp",
                    "symbol": symbol,
                    "direction_accuracy": jp_acc,
                    "n_samples": 5,
                }
            )
        if i < us_weeks:
            for symbol in ("AAPL", "MSFT", "NVDA", "AMZN"):
                rows.append(
                    {
                        "week_start": week,
                        "market": "us",
                        "symbol": symbol,
                        "direction_accuracy": 0.50,
                        "n_samples": 5,
                    }
                )
    frame = pd.DataFrame(rows)
    if not with_market:
        frame = frame.drop(columns=["market"])
    return frame


def _by_market(result: DriftMonitorResult) -> dict:
    return {m.market: m for m in result.by_market}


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


@patch("src.prediction.drift_monitor.load_weekly_accuracy_snapshots")
def test_jp_only_drop_is_flagged_by_market(mock_load, tmp_path):
    mock_load.return_value = _snap_rows()
    result = check_weekly_hit_rate_drift(weeks=4, threshold=0.05)

    # 全体は今までどおり混ぜた値で、検知なし
    assert abs(result.current_hit_rate - (2 * 0.45 + 4 * 0.50) / 6) < 1e-9
    assert abs(result.avg_hit_rate - 0.50) < 1e-9
    assert not result.is_drifted

    markets = _by_market(result)
    assert markets["jp"].current_week == "2026-11-16"
    assert abs(markets["jp"].current_hit_rate - 0.45) < 1e-9
    assert abs(markets["jp"].avg_hit_rate - 0.50) < 1e-9
    assert abs(markets["jp"].drop_ratio - 0.10) < 1e-9
    assert markets["jp"].is_drifted
    assert abs(markets["us"].drop_ratio) < 1e-9
    assert not markets["us"].is_drifted

    text = _write_report(tmp_path, result)
    assert "| ドリフト検知 | なし |" in text
    assert "| jp | 2026-11-16 | 45.00% | 50.00% | 10.00% | **YES ⚠️** |" in text
    assert "| us | 2026-11-16 | 50.00% | 50.00% | 0.00% | なし |" in text


@patch("src.prediction.drift_monitor.load_weekly_accuracy_snapshots")
def test_no_market_column_gives_na_rows(mock_load, tmp_path):
    mock_load.return_value = _snap_rows(with_market=False)
    result = check_weekly_hit_rate_drift(weeks=4, threshold=0.05)

    assert abs(result.current_hit_rate - (2 * 0.45 + 4 * 0.50) / 6) < 1e-9
    assert not result.is_drifted
    markets = _by_market(result)
    for market in ("jp", "us"):
        assert markets[market].current_week is None
        assert markets[market].drop_ratio is None
        assert not markets[market].is_drifted

    text = _write_report(tmp_path, result)
    assert "| jp | N/A | N/A | N/A | N/A | データ不足 |" in text
    assert "| us | N/A | N/A | N/A | N/A | データ不足 |" in text


@patch("src.prediction.drift_monitor.load_weekly_accuracy_snapshots")
def test_market_with_one_week_is_insufficient(mock_load):
    mock_load.return_value = _snap_rows(us_weeks=1)
    result = check_weekly_hit_rate_drift(weeks=4, threshold=0.05)

    # 全体は混ぜた値のまま: 当週 (0.9 + 2.0) / 6、前の週は jp だけの 0.50
    assert abs(result.current_hit_rate - (2 * 0.45 + 4 * 0.50) / 6) < 1e-9
    assert abs(result.avg_hit_rate - 0.50) < 1e-9
    markets = _by_market(result)
    assert markets["jp"].is_drifted
    assert markets["us"].current_week is None
    assert markets["us"].avg_hit_rate is None
    assert not markets["us"].is_drifted


def test_old_construction_has_empty_by_market(tmp_path):
    drift = DriftMonitorResult(
        "2026-12-01T00:00:00", "2026-11-16", 0.2607, 0.5275, 0.5058, True, 4, 0.05
    )
    assert drift.by_market == []
    text = _write_report(tmp_path, drift)
    assert "| ドリフト検知 | **YES ⚠️** |" in text
    assert "| jp |" not in text


def _insert(con, market: str, symbol: str, jst_day: date, hit: bool) -> None:
    predicted_at = (jst_day - timedelta(days=1)).strftime("%Y%m%d") + "_223000"
    # 予想の向きは曜日で上げ・下げを交互にし（週の上げ率 0.6）、片寄りの週として
    # 判定から外れないようにする（#3389）。当たり外れは変えない
    pred = 0.01 if jst_day.weekday() % 2 == 0 else -0.01
    con.execute(
        """
        INSERT INTO prediction_accuracy
            (market, symbol, model_name, predicted_at, horizon,
             predicted_ratio, actual_ratio, direction_match, checked_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        [
            market,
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
    # 逆の向きの予想を1件足し、日ごとの上げ率を 0.5 にする（#3539）。direction_match が
    # 欠けた行は的中率の集計に入らないので、当たり外れの数は変えない
    con.execute(
        """
        INSERT INTO prediction_accuracy
            (market, symbol, model_name, predicted_at, horizon,
             predicted_ratio, actual_ratio, direction_match, checked_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        [market, symbol + "_X", "production", predicted_at, 1, -pred, pred, None, datetime.now()],
    )


@patch("src.prediction.drift_monitor.load_weekly_accuracy_snapshots", return_value=pd.DataFrame())
def test_direct_path_gives_market_rows(_mock_snap):
    current = date(2026, 11, 16)
    prev = current - timedelta(weeks=1)
    with _db_connection() as con:
        # 前の週: jp 5回で3当たり、us 10回で5当たり
        for d in range(5):
            _insert(con, "jp", "7203", prev + timedelta(days=d), d < 3)
            _insert(con, "us", "AAPL", prev + timedelta(days=d), d < 3)
            _insert(con, "us", "MSFT", prev + timedelta(days=d), d < 2)
        # 当週: jp 5回で2当たり、us 10回で5当たり
        for d in range(5):
            _insert(con, "jp", "7203", current + timedelta(days=d), d < 2)
            _insert(con, "us", "AAPL", current + timedelta(days=d), d < 3)
            _insert(con, "us", "MSFT", current + timedelta(days=d), d < 2)

    result = check_weekly_hit_rate_drift(weeks=4, threshold=0.05)

    # 全体は今までどおり hits / n: 当週 7/15、前の週 8/15
    assert abs(result.current_hit_rate - 7 / 15) < 1e-9
    assert abs(result.avg_hit_rate - 8 / 15) < 1e-9
    markets = _by_market(result)
    assert markets["jp"].current_week == current.isoformat()
    assert abs(markets["jp"].current_hit_rate - 0.4) < 1e-9
    assert abs(markets["jp"].avg_hit_rate - 0.6) < 1e-9
    assert markets["jp"].is_drifted
    assert abs(markets["us"].current_hit_rate - 0.5) < 1e-9
    assert abs(markets["us"].avg_hit_rate - 0.5) < 1e-9
    assert not markets["us"].is_drifted
