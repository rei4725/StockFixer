"""月報のドリフト状況の節の、判定した銘柄数・実効の線・市場ごとの内訳のテスト（#2688）。"""

import pandas as pd
import pytest

from src.reporting.kpi import MonthlyKPI, _compute_drift_breakdown, _compute_drift_count
from src.reporting.monthly_drift import drift_section_lines
from src.reporting.monthly_report_trend import parse_monthly_report

_TITLE = "# StockFixer 月次レポート 2026-11"


def _row(market: str, symbol: str, mae: float, n_samples: int = 30, hit: float = 0.55) -> dict:
    return {
        "market": market,
        "symbol": symbol,
        "mean_abs_error": mae,
        "direction_accuracy": hit,
        "n_samples": n_samples,
    }


def _mixed_df() -> pd.DataFrame:
    rows = (
        [_row("jp", f"J{i}", 0.058) for i in range(5)]
        + [_row("jp", "JBAD", 0.15)]
        + [_row("jp", "JFEW", 0.20, n_samples=5)]
        + [_row("us", f"U{i}", 0.058) for i in range(4)]
        + [_row("us", "UBAD1", 0.15), _row("us", "UBAD2", 0.058, hit=0.10)]
        + [_row("us", "UFEW", 0.30, n_samples=3)]
    )
    return pd.DataFrame(rows)


def test_breakdown_counts_markets_and_lines():
    """2市場と下限に届かない銘柄を混ぜた表で、判定した数・超えた数・線・市場ごとの内訳が出る。"""
    df = _mixed_df()

    breakdown = _compute_drift_breakdown(df)

    assert breakdown is not None
    assert breakdown.n_evaluated == 12
    assert breakdown.mae_threshold == pytest.approx(0.058 * 1.5)
    assert breakdown.hit_rate_threshold == pytest.approx(0.35)
    by_market = {m.market: (m.evaluated, m.triggered) for m in breakdown.by_market}
    assert by_market == {"jp": (6, 1), "us": (6, 2)}
    assert sum(m.triggered for m in breakdown.by_market) == _compute_drift_count(df) == 3


def test_section_lines_with_breakdown():
    """内訳があれば、閾値超過銘柄数の行より前に、判定した数・線・市場の表を書く。"""
    df = _mixed_df()
    lines = drift_section_lines(_compute_drift_count(df), _compute_drift_breakdown(df))

    assert lines[0] == "## ドリフト状況（銘柄ごとの直近30件の採点）"
    assert "判定した銘柄数: 12（サンプル数の下限 10 件以上）" in lines
    assert "実効の線: MAE 0.0870 以上、または Hit Rate 35.00% 以下" in lines
    assert "| jp | 6 | 1 | 16.67% |" in lines
    assert "| us | 6 | 2 | 33.33% |" in lines
    assert lines.index("| us | 6 | 2 | 33.33% |") < lines.index("閾値超過銘柄数: 3")
    assert lines[-2:] == ["閾値超過銘柄数: 3", ""]


def test_section_lines_without_breakdown_keeps_one_line():
    """内訳が None なら、今までどおり閾値超過銘柄数の1行だけを書く。"""
    assert drift_section_lines(3, None) == [
        "## ドリフト状況（銘柄ごとの直近30件の採点）",
        "",
        "閾値超過銘柄数: 3",
        "",
    ]


def test_monthly_kpi_breakdown_defaults_to_none():
    kpi = MonthlyKPI(hit_rate=0.5, avg_slippage=None, drift_count=3)
    assert kpi.drift_breakdown is None


def test_empty_or_marketless_table():
    """空の表は内訳なし、market の列が無い表は市場の表を書かない。"""
    assert _compute_drift_breakdown(pd.DataFrame()) is None
    df = _mixed_df().drop(columns=["market"])
    breakdown = _compute_drift_breakdown(df)
    assert breakdown is not None and breakdown.by_market == []
    lines = drift_section_lines(3, breakdown)
    assert not any(line.startswith("| 市場") for line in lines)
    assert lines[-2:] == ["閾値超過銘柄数: 3", ""]


def test_parse_monthly_report_still_reads_drift_count():
    """新しい節の形でも、parse_monthly_report は今までどおり drift_symbol_count を拾う。"""
    df = _mixed_df()
    section = drift_section_lines(_compute_drift_count(df), _compute_drift_breakdown(df))
    text = "\n".join([_TITLE, "", *section])

    row = parse_monthly_report(text, "2026-11")

    assert row is not None
    assert row["drift_symbol_count"] == "3"
    old = "\n".join([_TITLE, "", *drift_section_lines(3, None)])
    old_row = parse_monthly_report(old, "2026-11")
    assert old_row is not None
    assert row == old_row
