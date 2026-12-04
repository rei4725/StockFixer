"""月次レポートの「Walk-Forward の市場ごとの内訳」の節のテスト（#2263）"""

from __future__ import annotations

from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.kpi import MonthlyKPI
from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
from src.reporting.monthly_report_trend import parse_monthly_report
from src.reporting.monthly_wf_market import wf_market_lines
from src.reporting.types import WfMarketKPI

_SECTION = "## Walk-Forward の市場ごとの内訳"
_HEADER = "| 市場 | 銘柄数 | Net Return | Max Drawdown | Sharpe Ratio |"
_DIFF_SUMMARY = {
    "tracked_count": 0,
    "comparable_count": 0,
    "avg_abs_price_diff": 0.0,
    "avg_abs_diff_ratio": 0.0,
    "avg_paper_slippage": 0.0,
    "avg_real_slippage": 0.0,
}


def _ok(market: str, symbol: str, ret: float, mdd: float, sharpe: float) -> dict:
    return {
        "market": market,
        "symbol": symbol,
        "total_return": ret,
        "max_drawdown": mdd,
        "sharpe_ratio": sharpe,
    }


def _wf_rows() -> list[dict]:
    """jp 2銘柄・us 3銘柄。us の AAPL は保存だけが落ちた失敗の行も持つ。"""
    return [
        _ok("jp", "7203", 0.02, -0.10, 0.5),
        _ok("jp", "6758", 0.04, -0.20, 1.5),
        _ok("us", "AAPL", 0.10, -0.05, 2.0),
        _ok("us", "MSFT", -0.04, -0.15, -1.0),
        _ok("us", "NVDA", 0.06, -0.10, 1.0),
        {"market": "us", "symbol": "AAPL", "error": "Binder Error: ..."},
        {"market": "us", "symbol": "VYLR", "error": "stock_featuresにデータがありません"},
    ]


def _report(df: pd.DataFrame, tmp_path) -> str:
    with (
        patch(
            "src.reporting.monthly._load_latest_wf_summary",
            return_value=(df, "wf_summary_20261125_230728.csv"),
        ),
        patch(
            "src.reporting.monthly.get_monthly_kpis",
            return_value=MonthlyKPI(
                hit_rate=0.55,
                avg_slippage=0.001,
                drift_count=0,
                diff_summary=_DIFF_SUMMARY,
            ),
        ),
        patch("src.reporting.monthly.get_results_dir", return_value=str(tmp_path)),
    ):
        analytics = InMemoryAnalyticsQuery()
        summary = run_monthly_report(target_month="2026-11", analytics=analytics)
        path = save_monthly_report_to_file(summary, analytics=analytics)
    return open(path, encoding="utf-8").read()


def test_section_has_row_per_market_with_market_means(tmp_path):
    text = _report(pd.DataFrame(_wf_rows()), tmp_path)
    lines = text.splitlines()

    assert _SECTION in lines
    assert _HEADER in lines
    # jp: 平均 return 0.03、MDD -0.15、Sharpe 1.0、2銘柄
    assert "| jp | 2 | 3.00% | -15.00% | 1.00 |" in lines
    # us: 平均 return 0.04、MDD -0.10、Sharpe 0.667、3銘柄（失敗の行は数えない）
    assert "| us | 3 | 4.00% | -10.00% | 0.67 |" in lines
    assert lines.index("| jp | 2 | 3.00% | -15.00% | 1.00 |") < lines.index(
        "| us | 3 | 4.00% | -10.00% | 0.67 |"
    )
    # 節は KPI サマリーの表の後、予想の精度の市場ごとの節の前
    assert text.index("## KPI サマリー") < text.index(_SECTION)
    assert text.index(_SECTION) < text.index("## 市場別の的中率と基準")


def test_kpi_table_rows_unchanged(tmp_path):
    text = _report(pd.DataFrame(_wf_rows()), tmp_path)
    lines = text.splitlines()

    # 全体の平均: return 0.036、MDD -0.12、Sharpe 0.8、銘柄数 5
    assert "| Net Return | 3.60% |" in lines
    assert "| Max Drawdown | -12.00% |" in lines
    assert "| Sharpe Ratio | 0.80 |" in lines
    assert "| Hit Rate | 55.00% |" in lines
    assert "| Avg Slippage | 0.10% |" in lines
    assert "| 集計銘柄数 | 5 |" in lines
    assert "| WF スナップショット | wf_summary_20261125_230728.csv |" in lines


def test_trend_parser_ignores_new_section(tmp_path):
    text = _report(pd.DataFrame(_wf_rows()), tmp_path)
    assert _SECTION in text

    row = parse_monthly_report(text, "2026-11")
    without = "\n".join(
        line
        for line in text.splitlines()
        if not (line.startswith("| jp |") or line.startswith("| us |") or line == _HEADER)
    )
    expected = parse_monthly_report(without, "2026-11")

    assert row is not None
    assert row == expected
    assert row["net_return"] == "3.60%"
    assert row["max_drawdown"] == "-12.00%"
    assert row["sharpe_ratio"] == "0.80"
    assert row["symbol_count"] == "5"


def test_no_market_column(tmp_path):
    df = pd.DataFrame(_wf_rows()).drop(columns=["market"])
    text = _report(df, tmp_path)
    lines = text.splitlines()

    assert _SECTION in lines
    assert "市場の列なし" in lines
    assert _HEADER not in lines


def test_wf_market_lines_empty_rows_writes_no_data():
    lines = wf_market_lines([])

    assert lines == [_SECTION, "", "WF データなし", ""]
    assert _HEADER not in lines
    assert "市場の列なし" not in lines


def _report_without_wf(wf_return: tuple, tmp_path) -> str:
    with (
        patch("src.reporting.monthly._load_latest_wf_summary", return_value=wf_return),
        patch(
            "src.reporting.monthly.get_monthly_kpis",
            return_value=MonthlyKPI(
                hit_rate=0.55,
                avg_slippage=0.001,
                drift_count=0,
                diff_summary=_DIFF_SUMMARY,
            ),
        ),
        patch("src.reporting.monthly.get_results_dir", return_value=str(tmp_path)),
    ):
        analytics = InMemoryAnalyticsQuery()
        summary = run_monthly_report(target_month="2026-11", analytics=analytics)
        path = save_monthly_report_to_file(summary, analytics=analytics)
    return open(path, encoding="utf-8").read()


def test_report_without_wf_summary_writes_no_data(tmp_path):
    text = _report_without_wf((None, None), tmp_path)
    lines = text.splitlines()

    assert _SECTION in lines
    assert "WF データなし" in lines
    assert _HEADER not in lines
    assert lines.index("WF データなし") == lines.index(_SECTION) + 2


def test_report_with_empty_wf_summary_writes_no_data(tmp_path):
    text = _report_without_wf((pd.DataFrame(), "wf_summary_20261125_230728.csv"), tmp_path)
    lines = text.splitlines()

    assert _SECTION in lines
    assert "WF データなし" in lines
    assert _HEADER not in lines


def test_wf_market_lines_all_none_row_writes_na():
    lines = wf_market_lines(
        [
            WfMarketKPI(
                market="us",
                symbol_count=None,
                net_return=None,
                max_drawdown=None,
                sharpe_ratio=None,
            )
        ]
    )

    assert _HEADER in lines
    assert "| us | N/A | N/A | N/A | N/A |" in lines


def test_wf_market_lines_zero_symbol_count_writes_na():
    lines = wf_market_lines(
        [
            WfMarketKPI(
                market="jp",
                symbol_count=0,
                net_return=0.01,
                max_drawdown=-0.05,
                sharpe_ratio=1.0,
            )
        ]
    )

    assert "| jp | N/A | 1.00% | -5.00% | 1.00 |" in lines


def test_market_with_only_failed_rows_writes_na(tmp_path):
    rows = [
        _ok("jp", "7203", 0.02, -0.10, 0.5),
        _ok("jp", "6758", 0.04, -0.20, 1.5),
        {"market": "us", "symbol": "AAPL", "error": "Binder Error: ..."},
        {"market": "us", "symbol": "VYLR", "error": "stock_featuresにデータがありません"},
    ]
    text = _report(pd.DataFrame(rows), tmp_path)
    lines = text.splitlines()

    assert _HEADER in lines
    assert "| jp | 2 | 3.00% | -15.00% | 1.00 |" in lines
    assert "| us | N/A | N/A | N/A | N/A |" in lines
