"""ユニットテスト: 予想の向きが片寄った週を含むドリフト検知を判定しない（#3389）

予想がほぼ全部「上がる」の週は、向きの的中率がその週に上がった銘柄の割合とほぼ同じになり、
相場が下げただけで的中率が下がる。当週か平均に入った週のどれかで予想の上げ率が
UP_RATE_LOW〜UP_RATE_HIGH の外なら、is_drifted を立てずに判定しない印を分ける。
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.prediction.drift_monitor import check_weekly_hit_rate_drift
from src.prediction.types import DriftMonitorResult, MarketDriftResult
from src.reporting.monthly import save_monthly_report_to_file
from src.reporting.types import MonthlyReportSummary
from src.utils.db._connection import _db_connection

CURRENT_MONDAY = date(2026, 11, 16)


def _insert(con, market: str, symbol: str, jst_day: date, pred: float, actual: float) -> None:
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
            (jst_day - timedelta(days=1)).strftime("%Y%m%d") + "_223000",
            1,
            pred,
            actual,
            (pred >= 0) == (actual >= 0),
            datetime.now(),
        ],
    )


def _insert_one_sided_current_week(market: str = "jp") -> None:
    """前の4週は上げ・下げの予想が半々で的中率 0.6、当週は 99/100 が「上がる」で的中率 0.31。"""
    with _db_connection() as con:
        for w in range(1, 5):
            day = CURRENT_MONDAY - timedelta(weeks=w)
            for i in range(10):
                pred = 0.01 if i % 2 == 0 else -0.01
                actual = pred if i < 6 else -pred
                _insert(con, market, f"S{i}", day, pred, actual)
        for i in range(100):
            pred = 0.01 if i < 99 else -0.01
            actual = 0.01 if i < 30 else -0.01
            _insert(con, market, f"S{i}", CURRENT_MONDAY, pred, actual)


def test_one_sided_current_week_is_not_judged():
    _insert_one_sided_current_week()

    result = check_weekly_hit_rate_drift(weeks=4, threshold=0.05)

    assert result.current_week == CURRENT_MONDAY.isoformat()
    assert abs(result.current_hit_rate - 0.31) < 1e-9
    assert abs(result.avg_hit_rate - 0.60) < 1e-9
    # 生の的中率は5%以上下がっているが、片寄った週を含むので判定しない
    assert result.drop_ratio >= 0.05
    assert result.is_drifted is False
    assert result.skip_reason == "予想の向きの片寄り"
    assert result.skewed_weeks == [CURRENT_MONDAY.isoformat()]
    assert abs(result.current_predicted_up_rate - 0.99) < 1e-9
    assert abs(result.current_actual_up_rate - 0.30) < 1e-9


def test_market_result_uses_same_judgement():
    _insert_one_sided_current_week("jp")

    result = check_weekly_hit_rate_drift(weeks=4, threshold=0.05)

    jp = next(m for m in result.by_market if m.market == "jp")
    assert jp.drop_ratio >= 0.05
    assert jp.is_drifted is False
    assert jp.skip_reason == "予想の向きの片寄り"
    assert abs(jp.current_predicted_up_rate - 0.99) < 1e-9
    assert abs(jp.current_actual_up_rate - 0.30) < 1e-9


def _weekly(rows: list[tuple[str, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        rows, columns=["week_start", "hit_rate", "predicted_up_rate", "actual_up_rate"]
    )


def test_skewed_past_week_also_skips_and_markets_split():
    """平均に入った週の片寄りでも判定せず、市場ごとに別々に判定する。"""
    jp = _weekly(
        [
            ("2026-11-16", 0.50, 0.5, 0.5),
            ("2026-11-09", 0.65, 0.95, 0.65),
            ("2026-11-02", 0.65, 0.5, 0.5),
        ]
    )
    us = _weekly(
        [
            ("2026-11-16", 0.50, 0.5, 0.5),
            ("2026-11-09", 0.65, 0.5, 0.5),
            ("2026-11-02", 0.65, 0.5, 0.5),
        ]
    )
    by_market = pd.concat([jp.assign(market="jp"), us.assign(market="us")], ignore_index=True)
    with patch("src.prediction.drift_monitor._load_weekly_hit_rates", return_value=us), patch(
        "src.prediction.drift_monitor._load_weekly_hit_rates_by_market", return_value=by_market
    ):
        result = check_weekly_hit_rate_drift(weeks=2, threshold=0.05)

    assert result.is_drifted is True
    assert result.skip_reason is None
    markets = {m.market: m for m in result.by_market}
    assert markets["jp"].is_drifted is False
    assert markets["jp"].skip_reason == "予想の向きの片寄り"
    assert markets["jp"].skewed_weeks == ["2026-11-09"]
    assert markets["us"].is_drifted is True
    assert markets["us"].skip_reason is None


def test_inside_band_keeps_current_judgement():
    """予想の上げ率が 0.1〜0.9 の内の週だけなら、今と同じ is_drifted・drop_ratio になる。"""
    rows = [
        ("2026-05-11", 0.50, 0.1, 0.4),
        ("2026-05-04", 0.65, 0.9, 0.6),
        ("2026-04-27", 0.63, 0.5, 0.5),
        ("2026-04-20", 0.67, 0.5, 0.5),
        ("2026-04-13", 0.65, 0.5, 0.5),
    ]
    with patch(
        "src.prediction.drift_monitor._load_weekly_hit_rates", return_value=_weekly(rows)
    ), patch(
        "src.prediction.drift_monitor._load_weekly_hit_rates_by_market",
        return_value=pd.DataFrame(),
    ):
        result = check_weekly_hit_rate_drift(weeks=4, threshold=0.05)

    assert result.is_drifted is True
    assert abs(result.drop_ratio - (0.65 - 0.50) / 0.65) < 1e-9
    assert result.skip_reason is None
    assert result.skewed_weeks == []
    assert abs(result.current_predicted_up_rate - 0.1) < 1e-9
    assert abs(result.current_actual_up_rate - 0.4) < 1e-9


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


def test_monthly_report_shows_skip_reason_and_up_rates(tmp_path):
    drift = DriftMonitorResult(
        "2026-12-01T00:00:00",
        "2026-11-16",
        0.2607,
        0.5275,
        0.5058,
        False,
        4,
        0.05,
        current_predicted_up_rate=0.995,
        current_actual_up_rate=0.27,
        skip_reason="予想の向きの片寄り",
        skewed_weeks=["2026-11-16"],
        by_market=[
            MarketDriftResult(
                "jp",
                "2026-11-16",
                0.2,
                0.5,
                0.6,
                False,
                current_predicted_up_rate=0.99,
                current_actual_up_rate=0.2,
                skip_reason="予想の向きの片寄り",
                skewed_weeks=["2026-11-16"],
            ),
            MarketDriftResult("us"),
        ],
    )
    with patch("src.reporting.monthly.get_results_dir", return_value=str(tmp_path)):
        path = save_monthly_report_to_file(
            _summary(), drift_checker=lambda: drift, analytics=InMemoryAnalyticsQuery()
        )
    with open(path, encoding="utf-8") as f:
        text = f.read()

    assert "| ドリフト検知 | 判定しない |" in text
    assert "| 当週 予想の上げ率 | 99.50% |" in text
    assert "| 当週 実際の上げ率 | 27.00% |" in text
    assert "| 判定しない理由 | 予想の向きの片寄り（片寄った週: 2026-11-16） |" in text
    assert "| 予想の上げ率 | 実際の上げ率 | 判定しない理由 |" in text
    assert (
        "| jp | 2026-11-16 | 20.00% | 50.00% | 60.00% | 判定しない | N/A "
        "| 99.00% | 20.00% | 予想の向きの片寄り（片寄った週: 2026-11-16） |" in text
    )
    # 判定した市場とデータ不足の市場は、上げ率が無ければ N/A、理由は空
    assert "| us | N/A | N/A | N/A | N/A | データ不足 | N/A | N/A | N/A |  |" in text
