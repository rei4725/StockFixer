"""月次レポートの「紙のレジームレバレッジ戦略」の節のテスト（#3140）"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import Optional
from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.kpi import MonthlyKPI
from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
from src.reporting.monthly_regime_leverage import regime_leverage_lines
from src.reporting.monthly_report_trend import parse_monthly_market_rows, parse_monthly_report

_SECTION = "## 紙のレジームレバレッジ戦略"
_ROUNDTRIP_SECTION = "## 紙の往復（道別）"
_NO_DATA = "紙のレジームレバレッジ戦略のデータなし"
_FAILED = "紙のレジームレバレッジ戦略の取得失敗"
_MONTH_HEADER = (
    "| 月初の日 | 月初の評価額 | 月末の日 | 月末の評価額 | 月の騰落 "
    "| 最高値の日 | 最高値からの落ち込み |"
)
_MONTH_SEPARATOR = "|---|---|---|---|---|---|---|"
_TRIP_HEADER = (
    "| entry_date | exit_date | exit_reason | equity_at_entry_jpy | equity_after_exit_jpy "
    "| return_rate | holding_days |"
)
_TRIP_SEPARATOR = "| --- | --- | --- | --- | --- | --- | --- |"
_DIFF_SUMMARY = {
    "tracked_count": 0,
    "comparable_count": 0,
    "avg_abs_price_diff": 0.0,
    "avg_abs_diff_ratio": 0.0,
    "avg_paper_slippage": 0.0,
    "avg_real_slippage": 0.0,
}


@dataclass(frozen=True)
class _Row:
    id: int
    executed_at: datetime
    action: str
    reason: str
    shares: float
    equity_now_jpy: float
    equity_at_entry_jpy: Optional[float]
    stop_price_jpy: Optional[float] = None
    maintenance_ratio: Optional[float] = None


def _row(
    rid: int, day: str, action: str, reason: str, equity: float, at_entry: Optional[float]
) -> _Row:
    # 01:00 UTC は日本時間の同じ日の 10:00
    return _Row(
        id=rid,
        executed_at=datetime.fromisoformat(f"{day} 01:00"),
        action=action,
        reason=reason,
        shares=0.0 if at_entry is None else 10.0,
        equity_now_jpy=equity,
        equity_at_entry_jpy=at_entry,
    )


def _rows() -> list[_Row]:
    return [
        # 10 月に建てて 10 月に決済した往復（11 月の表には出ない）
        _row(1, "2026-10-01", "entry", "regime_entry", 900_000.0, 900_000.0),
        _row(2, "2026-10-10", "exit", "regime_exit", 1_000_000.0, None),
        # 10 月に建てて 11 月に決済した往復
        _row(3, "2026-10-20", "entry", "regime_entry", 1_000_000.0, 1_000_000.0),
        _row(4, "2026-10-30", "hold", "daily_noop", 1_050_000.0, 1_000_000.0),
        _row(5, "2026-11-04", "exit", "regime_exit", 1_100_000.0, None),
        # 11 月に建てて 11 月に決済した往復
        _row(6, "2026-11-10", "entry", "regime_entry", 1_100_000.0, 1_100_000.0),
        _row(7, "2026-11-16", "hold", "daily_noop", 1_250_000.0, 1_100_000.0),
        _row(8, "2026-11-24", "exit", "stop_loss", 1_155_000.0, None),
        # 11 月に建てて月末に未決済の往復（12 月の決済の行は月末より後なので見ない）
        _row(9, "2026-11-27", "entry", "regime_entry", 1_155_000.0, 1_155_000.0),
        _row(10, "2026-12-01", "exit", "regime_exit", 1_300_000.0, None),
    ]


def test_lines_month_row_and_trips():
    lines = regime_leverage_lines("2026-11", _rows)

    assert lines == [
        _SECTION,
        "",
        "月の成績（最高値からの落ち込みは月末までの全期間で測る。日次の回の評価額はその日の安値で測った値）:",
        "",
        _MONTH_HEADER,
        _MONTH_SEPARATOR,
        # 月初の欄と騰落の起点は前の月の最後の 10-30 の 1,050,000（#3796）
        "| 2026-10-30 | 1,050,000 | 2026-11-27 | 1,155,000 | 10.00% | 2026-11-16 | 7.60% |",
        "",
        "対象の月に建てたか決済した往復:",
        "",
        _TRIP_HEADER,
        _TRIP_SEPARATOR,
        "| 2026-10-20 | 2026-11-04 | regime_exit | 1000000.0000 | 1100000.0000 | 0.1000 | 15 |",
        "| 2026-11-10 | 2026-11-24 | stop_loss | 1100000.0000 | 1155000.0000 | 0.0500 | 14 |",
        "| 2026-11-27 |  |  | 1155000.0000 |  |  |  |",
        "",
    ]


def test_lines_no_trips_in_month():
    rows = [
        _row(1, "2026-10-01", "entry", "regime_entry", 900_000.0, 900_000.0),
        _row(2, "2026-10-10", "exit", "regime_exit", 1_000_000.0, None),
        _row(3, "2026-11-05", "hold", "weekly_noop", 1_000_000.0, None),
    ]

    lines = regime_leverage_lines("2026-11", lambda: rows)

    # 最高値は 10 月から並ぶ 1,000,000 で、最高値の日はそのうち最後の日
    assert lines[6] == (
        "| 2026-10-10 | 1,000,000 | 2026-11-05 | 1,000,000 | 0.00% | 2026-11-05 | 0.00% |"
    )
    assert lines[-4:] == [
        "対象の月に建てたか決済した往復:",
        "",
        "対象の月に建てたか決済した往復なし",
        "",
    ]


_MIN_RATIO_LABEL = "月の最小の維持率（記録された値。日次の回はその日の安値で測った値）:"


def _rows_with_ratios(ratios: dict[int, float]) -> list[_Row]:
    return [replace(r, maintenance_ratio=ratios.get(r.id)) for r in _rows()]


def test_lines_month_min_maintenance_ratio():
    # 10 月の行（より小さい値）と 12 月の行は対象の月の外なので見ない
    rows = _rows_with_ratios({4: 1.10, 5: 1.80, 7: 1.523, 8: 1.60, 10: 1.05})

    lines = regime_leverage_lines("2026-11", lambda: rows)

    # 月初の欄と騰落の起点は前の月の最後の 10-30 の 1,050,000（#3796）
    assert lines[6] == (
        "| 2026-10-30 | 1,050,000 | 2026-11-27 | 1,155,000 | 10.00% | 2026-11-16 | 7.60% |"
    )
    assert lines[7:11] == [
        "",
        f"{_MIN_RATIO_LABEL} 152.30%（2026-11-16）",
        "",
        "対象の月に建てたか決済した往復:",
    ]


def test_lines_month_min_maintenance_ratio_tie_takes_first_day():
    rows = _rows_with_ratios({5: 1.60, 7: 1.40, 8: 1.40})

    lines = regime_leverage_lines("2026-11", lambda: rows)

    assert f"{_MIN_RATIO_LABEL} 140.00%（2026-11-16）" in lines


def test_lines_month_min_maintenance_ratio_uses_jst_date():
    # 2026-10-31 20:00 UTC は日本時間の 2026-11-01 05:00 なので 11 月の行
    rows = [
        _row(1, "2026-10-20", "entry", "regime_entry", 1_000_000.0, 1_000_000.0),
        replace(
            _row(2, "2026-10-31", "hold", "daily_noop", 1_000_000.0, 1_000_000.0),
            executed_at=datetime.fromisoformat("2026-10-31 20:00"),
            maintenance_ratio=1.25,
        ),
        replace(
            _row(3, "2026-10-30", "hold", "daily_noop", 1_000_000.0, 1_000_000.0),
            maintenance_ratio=1.10,
        ),
    ]

    lines = regime_leverage_lines("2026-11", lambda: rows)

    assert f"{_MIN_RATIO_LABEL} 125.00%（2026-11-01）" in lines


def test_lines_no_min_ratio_line_without_values_in_month():
    # 値は対象の月の外（10 月）にしか無い
    rows = _rows_with_ratios({4: 1.10})

    lines = regime_leverage_lines("2026-11", lambda: rows)

    assert not any(line.startswith(_MIN_RATIO_LABEL) for line in lines)
    assert lines == regime_leverage_lines("2026-11", _rows)


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip("|").split("|")]


def _rate(cell: str) -> float:
    return float(cell.rstrip("%")) / 100.0


def _chain_rows() -> list[_Row]:
    # 9 月の最後の値 1,000,000 → 10 月の最初の行で 1,100,000 に上がる（月の境の値動き）
    return [
        _row(1, "2026-09-30", "entry", "regime_entry", 1_000_000.0, 1_000_000.0),
        _row(2, "2026-10-01", "hold", "daily_noop", 1_100_000.0, 1_000_000.0),
        _row(3, "2026-10-30", "hold", "daily_noop", 1_200_000.0, 1_000_000.0),
        _row(4, "2026-11-02", "hold", "daily_noop", 1_320_000.0, 1_000_000.0),
        _row(5, "2026-11-27", "hold", "daily_noop", 1_260_000.0, 1_000_000.0),
    ]


def test_month_changes_chain_to_period_change():
    """#3796: 10 月と 11 月の騰落をつなぐと、9 月の最後の値から 11 月の最後の値までの騰落になる。"""
    october = _cells(regime_leverage_lines("2026-10", _chain_rows)[6])
    november = _cells(regime_leverage_lines("2026-11", _chain_rows)[6])

    # 月初の欄は分母にした前の月の最後の日と値
    assert october[:5] == ["2026-09-30", "1,000,000", "2026-10-30", "1,200,000", "20.00%"]
    assert november[:5] == ["2026-10-30", "1,200,000", "2026-11-27", "1,260,000", "5.00%"]
    chained = (1.0 + _rate(october[4])) * (1.0 + _rate(november[4])) - 1.0
    assert abs(chained - (1_260_000.0 / 1_000_000.0 - 1.0)) < 1e-9


def test_first_month_without_previous_uses_first_in_month():
    # 前の月に評価額が無い 9 月は、月の中の最初の値を分母にする今までの形
    assert regime_leverage_lines("2026-09", _chain_rows)[6] == (
        "| 2026-09-30 | 1,000,000 | 2026-09-30 | 1,000,000 | 0.00% | 2026-09-30 | 0.00% |"
    )


def test_lines_no_data_when_no_rows_in_month():
    assert regime_leverage_lines("2026-09", _rows) == [_SECTION, "", _NO_DATA, ""]
    assert regime_leverage_lines("2026-11", lambda: []) == [_SECTION, "", _NO_DATA, ""]


def test_lines_no_data_without_loader():
    assert regime_leverage_lines("2026-11", None) == [_SECTION, "", _NO_DATA, ""]


def test_lines_failed_when_loader_raises():
    def broken() -> list[_Row]:
        raise RuntimeError("db down")

    with patch("src.reporting.monthly_regime_leverage.logger") as logger:
        lines = regime_leverage_lines("2026-11", broken)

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


def _section_end(lines: list[str], start: int) -> int:
    """start の節の次の「## 」の見出しの位置（無ければ末尾）。"""
    return next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
        len(lines),
    )


def test_report_appends_section_after_paper_roundtrips(tmp_path):
    text = _report(tmp_path, regime_leverage_rows_loader=_rows)
    lines = text.splitlines()

    assert text.index(_ROUNDTRIP_SECTION) < text.index(_SECTION)
    start = lines.index(_SECTION)
    assert "| 2026-10-30 | 1,050,000 | 2026-11-27 | 1,155,000 | 10.00% | 2026-11-16 | 7.60% |" in (
        lines[start:]
    )


def test_report_without_loader_adds_only_no_data_section(tmp_path):
    text = _report(tmp_path)
    lines = text.splitlines()

    start = lines.index(_SECTION)
    end = _section_end(lines, start)
    assert [line for line in lines[start:end] if line.strip()] == [_SECTION, _NO_DATA]
    # 新しい節を除いた本文は、紙の往復の節で終わる今までの形のまま
    assert lines[start - 4 : start] == [_ROUNDTRIP_SECTION, "", "紙の往復データなし", ""]


def test_report_saved_when_loader_raises(tmp_path):
    def broken() -> list[_Row]:
        raise RuntimeError("db down")

    lines = _report(tmp_path, regime_leverage_rows_loader=broken).splitlines()

    start = lines.index(_SECTION)
    end = _section_end(lines, start)
    assert [line for line in lines[start:end] if line.strip()] == [_SECTION, _FAILED]


def test_report_trend_ignores_new_section(tmp_path):
    text = _report(tmp_path, regime_leverage_rows_loader=_rows)
    without = _report(tmp_path / "empty")

    assert "| 2026-11-27 |  |  | 1155000.0000 |  |  |  |" in text
    row = parse_monthly_report(text, "2026-11")
    assert row is not None
    assert row == parse_monthly_report(without, "2026-11")
    assert parse_monthly_market_rows(text, "2026-11") == parse_monthly_market_rows(
        without, "2026-11"
    )
