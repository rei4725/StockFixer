"""月報のドリフトの数えが、日次の検査と同じ DRIFT_STALE_DAYS（10日）で古い銘柄を外すテスト（#3870）。"""

from datetime import datetime, timedelta, timezone

import pandas as pd

from src.reporting.kpi import (
    NO_CURRENT_SYMBOLS,
    _compute_drift_breakdown,
    _compute_drift_count,
    _compute_drift_not_evaluated,
)
from src.reporting.monthly_drift import DRIFT_SECTION, drift_section_lines
from src.reporting.monthly_report_trend import parse_monthly_report


def _predicted_at(days_ago: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).strftime("%Y%m%d_%H%M%S")


def _row(market: str, symbol: str, mae: float, days_ago: int) -> dict:
    return {
        "market": market,
        "symbol": symbol,
        "mean_abs_error": mae,
        "direction_accuracy": 0.55,
        "n_samples": 30,
        "last_predicted_at": _predicted_at(days_ago),
    }


def _df_with_stale(stale_days_ago: int) -> pd.DataFrame:
    """今の jp 8銘柄と、stale_days_ago 日前に予想の止まった線を超える jp 1銘柄・us 2銘柄。"""
    rows = (
        [_row("jp", f"J{i}", 0.058, days_ago=1) for i in range(8)]
        + [_row("jp", "JOLD", 0.15, days_ago=stale_days_ago)]
        + [_row("us", f"UOLD{i}", 0.15, days_ago=stale_days_ago) for i in range(2)]
    )
    return pd.DataFrame(rows)


def test_symbols_stopped_11_to_29_days_ago_are_not_counted():
    """最後の予想が11〜29日前の銘柄は、超過銘柄数・判定した銘柄数・市場ごとの内訳に入らない。"""
    for days_ago in (11, 20, 29):
        df = _df_with_stale(days_ago)
        assert _compute_drift_count(df) == 0
        breakdown = _compute_drift_breakdown(df)
        assert breakdown is not None
        assert breakdown.n_evaluated == 8
        by_market = {m.market: (m.evaluated, m.triggered) for m in breakdown.by_market}
        assert by_market == {"jp": (8, 0)}


def test_symbols_within_10_days_are_counted_as_before():
    """最後の予想が10日以内の銘柄は、今までどおり判定と内訳に入る。"""
    df = _df_with_stale(9)
    assert _compute_drift_count(df) == 3
    breakdown = _compute_drift_breakdown(df)
    assert breakdown is not None
    assert breakdown.n_evaluated == 11
    by_market = {m.market: (m.evaluated, m.triggered) for m in breakdown.by_market}
    assert by_market == {"jp": (9, 1), "us": (2, 2)}


def test_only_stale_symbols_gives_no_current_symbols():
    """10日より古い銘柄だけの表は、判定0銘柄の理由が no_current_symbols になる。"""
    df = pd.DataFrame([_row("jp", f"J{i}", 0.058, days_ago=15) for i in range(4)])
    reason = _compute_drift_not_evaluated(df)
    assert reason is not None
    assert reason.reason == NO_CURRENT_SYMBOLS
    assert _compute_drift_breakdown(df) is None


def test_section_title_says_count_of_recent_scores():
    """節の題は日数ではなく銘柄ごとの直近の件数で数えていると書き、推移が超過銘柄数を読める。"""
    assert DRIFT_SECTION.startswith("## ドリフト状況")
    assert "直近30件" in DRIFT_SECTION
    assert "直近30日" not in DRIFT_SECTION
    df = _df_with_stale(9)
    lines = drift_section_lines(_compute_drift_count(df), _compute_drift_breakdown(df))
    assert lines[0] == DRIFT_SECTION
    text = "\n".join(["# StockFixer 月次レポート 2026-12", "", *lines])
    row = parse_monthly_report(text, "2026-12")
    assert row is not None
    assert row["drift_symbol_count"] == "3"
