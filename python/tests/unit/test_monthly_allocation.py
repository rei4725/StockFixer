"""月報の「紙の配分戦略」の節（#3658）のテスト。"""

from __future__ import annotations

from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.kpi import MonthlyKPI
from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
from src.reporting.monthly_allocation import allocation_lines
from src.reporting.monthly_report_trend import parse_monthly_market_rows, parse_monthly_report

_SECTION = "## 紙の配分戦略"
_NO_DATA = "紙の配分戦略のデータなし"
_FAILED = "紙の配分戦略の取得失敗"
_REGIME_SECTION = "## 紙のレジームレバレッジ戦略"
_INDEX_SECTION = "## 指数の流れの戦略のバックテスト"
_LABEL = "月の成績（最高値と最高値からの落ち込みは、読めた期間の全部で月末まで測る）:"
_HEADER = (
    "| 月初の日 | 月初の評価額 | 月末の日 | 月末の評価額 | 月の騰落 "
    "| 最高値の日 | 最高値からの落ち込み |"
)
_SEPARATOR = "|---|---|---|---|---|---|---|"
_DIFF_SUMMARY = {
    "tracked_count": 0,
    "comparable_count": 0,
    "avg_price_diff": None,
    "avg_price_diff_ratio": None,
    "paper_slippage": None,
    "real_slippage": None,
}


def _equity() -> pd.Series:
    """月をまたぐ評価額。最高値は前の月（10-15）にあり、12 月の行は月末の後なので外れる。"""
    return pd.Series(
        [1_000_000.0, 1_250_000.0, 1_200_000.0, 1_100_000.0, 1_150_000.0, 1_125_000.0, 2_000_000.0],
        index=pd.to_datetime(
            [
                "2026-10-01",
                "2026-10-15",
                "2026-10-30",
                "2026-11-02",
                "2026-11-16",
                "2026-11-30",
                "2026-12-01",
            ]
        ),
    )


def test_lines_month_row_across_months():
    # 月の騰落 = 1,125,000 / 1,100,000 - 1 = 0.022727… → 2.27%
    # 最高値は 10-15 の 1,250,000（12-01 の 2,000,000 は月末の後で外れる）
    # 落ち込み = 1 - 1,125,000 / 1,250,000 = 0.10 → 10.00%
    assert allocation_lines("2026-11", _equity) == [
        _SECTION,
        "",
        _LABEL,
        "",
        _HEADER,
        _SEPARATOR,
        "| 2026-11-02 | 1,100,000 | 2026-11-30 | 1,125,000 | 2.27% | 2026-10-15 | 10.00% |",
        "",
    ]


def test_lines_peak_inside_month():
    # 10 月だけ: 騰落 = 1,200,000 / 1,000,000 - 1 = 20.00%、最高値 10-15、落ち込み 1 - 1.2/1.25 = 4.00%
    assert allocation_lines("2026-10", _equity)[6] == (
        "| 2026-10-01 | 1,000,000 | 2026-10-30 | 1,200,000 | 20.00% | 2026-10-15 | 4.00% |"
    )


def test_lines_no_data_when_no_equity_in_month():
    assert allocation_lines("2026-09", _equity) == [_SECTION, "", _NO_DATA, ""]
    assert allocation_lines("2026-11", lambda: pd.Series(dtype=float)) == [
        _SECTION,
        "",
        _NO_DATA,
        "",
    ]


def test_lines_no_data_without_loader():
    assert allocation_lines("2026-11", None) == [_SECTION, "", _NO_DATA, ""]


def test_lines_failed_when_loader_raises():
    def broken() -> pd.Series:
        raise RuntimeError("price down")

    with patch("src.reporting.monthly_allocation.logger") as logger:
        lines = allocation_lines("2026-11", broken)

    assert lines == [_SECTION, "", _FAILED, ""]
    logger.error.assert_called_once()


def _report(tmp_path, **kwargs) -> str:
    with (
        patch("src.reporting.monthly._load_latest_wf_summary", return_value=(pd.DataFrame(), None)),
        patch(
            "src.reporting.monthly.get_monthly_kpis",
            return_value=MonthlyKPI(
                hit_rate=0.55,
                avg_slippage=0.001,
                drift_count=3,
                diff_summary=_DIFF_SUMMARY,
            ),
        ),
        patch("src.reporting.monthly.get_results_dir", return_value=str(tmp_path)),
    ):
        analytics = InMemoryAnalyticsQuery()
        summary = run_monthly_report(target_month="2026-11", analytics=analytics)
        path = save_monthly_report_to_file(summary, analytics=analytics, **kwargs)
    return open(path, encoding="utf-8").read()


def test_report_places_section_between_regime_and_index(tmp_path):
    text = _report(tmp_path, allocation_equity_loader=_equity)
    lines = text.splitlines()

    assert text.index(_REGIME_SECTION) < text.index(_SECTION) < text.index(_INDEX_SECTION)
    start = lines.index(_SECTION)
    end = lines.index(_INDEX_SECTION)
    assert (
        "| 2026-11-02 | 1,100,000 | 2026-11-30 | 1,125,000 | 2.27% | 2026-10-15 | 10.00% |"
        in lines[start:end]
    )


def test_report_without_loader_adds_only_no_data_section(tmp_path):
    lines = _report(tmp_path).splitlines()

    start = lines.index(_SECTION)
    end = lines.index(_INDEX_SECTION)
    assert lines[start:end] == [_SECTION, "", _NO_DATA, ""]
    # 新しい節の前は、紙のレジームレバレッジ戦略の節（読み手なしの形）のまま
    assert lines[start - 4 : start] == [
        _REGIME_SECTION,
        "",
        "紙のレジームレバレッジ戦略のデータなし",
        "",
    ]


def test_report_trend_ignores_new_section(tmp_path):
    text = _report(tmp_path, allocation_equity_loader=_equity)
    without = _report(tmp_path / "empty")

    assert "1,125,000" in text
    row = parse_monthly_report(text, "2026-11")
    assert row is not None
    assert row == parse_monthly_report(without, "2026-11")
    assert parse_monthly_market_rows(text, "2026-11") == parse_monthly_market_rows(
        without, "2026-11"
    )


def _with_close_days(equity: pd.Series, close_days: list[str]) -> pd.Series:
    """build_allocation_equity_series と同じく、実際の終値のあった日を attrs に置く（#3791）。"""
    equity.attrs["close_days"] = pd.DatetimeIndex(pd.to_datetime(close_days))
    return equity


def _filled_month_end() -> pd.Series:
    """2026-12-31（木、米国の営業日）の終値がまだ無く、前の日の値で埋めた評価額。"""
    equity = pd.Series(
        [1_000_000.0, 1_100_000.0, 1_050_000.0, 1_050_000.0, 1_050_000.0],
        index=pd.to_datetime(
            ["2026-11-30", "2026-12-01", "2026-12-30", "2026-12-31", "2027-01-01"]
        ),
    )
    return _with_close_days(equity, ["2026-11-30", "2026-12-01", "2026-12-30"])


def test_close_days_key_matches_equity_builder():
    from src.reporting.monthly_allocation import _CLOSE_DAYS_ATTR
    from src.trading.allocation_strategy.equity import CLOSE_DAYS_ATTR

    assert _CLOSE_DAYS_ATTR == CLOSE_DAYS_ATTR


def test_lines_blank_month_end_when_last_business_day_has_no_close():
    with patch("src.reporting.monthly_allocation.logger") as logger:
        lines = allocation_lines("2026-12", _filled_month_end)

    # 埋めた 12-31 の 1,050,000 を月末の評価額として騰落と落ち込みに使わない
    assert lines[:6] == [_SECTION, "", _LABEL, "", _HEADER, _SEPARATOR]
    assert lines[6] == "| 2026-12-01 | 1,100,000 | 2026-12-31 | N/A | N/A | 2026-12-01 | N/A |"
    assert lines[7] == (
        "※ 月の最後の営業日 2026-12-31 に TQQQ か短期債の実際の終値が無いため、"
        "月末の評価額・月の騰落・最高値からの落ち込みを欠け（N/A）にした"
    )
    assert lines[8] == ""
    assert len(lines) == 9
    logger.warning.assert_called_once()


def test_lines_unchanged_when_month_end_has_close():
    close_days = [
        "2026-10-01",
        "2026-10-15",
        "2026-10-30",
        "2026-11-02",
        "2026-11-16",
        "2026-11-30",
    ]
    with patch("src.reporting.monthly_allocation.logger") as logger:
        # 11-30（月）は11月の最後の米国の営業日で、終値がある
        assert allocation_lines("2026-11", lambda: _with_close_days(_equity(), close_days)) == (
            allocation_lines("2026-11", _equity)
        )
        # 10-31 は土曜。最後の営業日 10-30 に終値があれば欠けにしない
        assert allocation_lines("2026-10", lambda: _with_close_days(_equity(), close_days)) == (
            allocation_lines("2026-10", _equity)
        )
    logger.warning.assert_not_called()


def test_lines_missing_when_no_close_day_until_month_end():
    def loader() -> pd.Series:
        return _with_close_days(pd.Series([1_000_000.0], index=pd.to_datetime(["2026-11-30"])), [])

    with patch("src.reporting.monthly_allocation.logger") as logger:
        lines = allocation_lines("2026-11", loader)

    assert lines[6] == "| 2026-11-30 | 1,000,000 | 2026-11-30 | N/A | N/A | 2026-11-30 | N/A |"
    logger.warning.assert_called_once()
