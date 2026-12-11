"""月次レポートの「ホライズン決済」の節のテスト（#2982）"""

from __future__ import annotations

import json
from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.kpi import MonthlyKPI
from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
from src.reporting.monthly_horizon_exit import horizon_exit_lines
from src.reporting.monthly_report_trend import parse_monthly_market_rows, parse_monthly_report

_SECTION = "## ホライズン決済"
_SHADOW_SECTION = "## 影の比べの週"
_HEADER = (
    "| 記録の回数 | 記録の日数 | 対象の延べ数 | exited | no_position | zero_qty | pending "
    "| failed | failed が1以上の日数 |"
)
_SEPARATOR = "|---|---|---|---|---|---|---|---|---|"
_NO_DATA = "ホライズン決済の記録データなし"
_DIFF_SUMMARY = {
    "tracked_count": 0,
    "comparable_count": 0,
    "avg_abs_price_diff": 0.0,
    "avg_abs_diff_ratio": 0.0,
    "avg_paper_slippage": 0.0,
    "avg_real_slippage": 0.0,
}


def _write(record_dir, stem: str, long=None, short=None, **counts) -> None:
    record_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "run_at_jst": f"{stem[:10]}T08:50:00+09:00",
        "targets": {"long": long, "short": short},
        "counts": counts,
    }
    (record_dir / f"{stem}.json").write_text(json.dumps(record), encoding="utf-8")


def _setup(record_dir) -> None:
    # 前の月と次の月の記録は数えない
    _write(record_dir, "2026-10-31_085000_000000", ["A"], ["B"], exited=9, failed=9)
    _write(record_dir, "2026-12-01_085000_000000", ["A"], [], exited=9, pending=9, failed=9)
    # 11-04 は2回（8:50 と 9:00）。8:50 は failed 1
    _write(
        record_dir,
        "2026-11-04_085000_000000",
        ["A", "B"],
        ["C"],
        exited=2,
        no_position=0,
        zero_qty=0,
        pending=1,
        failed=1,
    )
    _write(
        record_dir,
        "2026-11-04_090000_000000",
        ["A"],
        [],
        exited=0,
        no_position=1,
        zero_qty=0,
        pending=0,
        failed=0,
    )
    # 11-05 は failed 2、zero_qty 1
    _write(
        record_dir,
        "2026-11-05_085000_000000",
        ["D"],
        ["E", "F"],
        exited=0,
        no_position=0,
        zero_qty=1,
        pending=0,
        failed=2,
    )
    # 11-06 は欠け（null・鍵の無い値・リストでない対象）。どの数にも数えない
    _write(
        record_dir,
        "2026-11-06_085000_000000",
        None,
        ["G"],
        exited=None,
        zero_qty="x",
        failed=None,
    )


def test_lines_count_within_month(tmp_path):
    record_dir = tmp_path / "horizon_exit"
    _setup(record_dir)

    lines = horizon_exit_lines(str(record_dir), "2026-11")

    # 回数 4、日数 3、対象 3+1+3+1=8、exited 2、no_position 1、zero_qty 1、pending 1、
    # failed 3、failed の日 2
    assert lines == [
        _SECTION,
        "",
        _HEADER,
        _SEPARATOR,
        "| 4 | 3 | 8 | 2 | 1 | 1 | 1 | 3 | 2 |",
        "",
    ]


def test_lines_all_null_counts_as_zero(tmp_path):
    record_dir = tmp_path / "horizon_exit"
    _write(record_dir, "2026-11-10_085000_000000", None, None, exited=None, failed=None)

    lines = horizon_exit_lines(str(record_dir), "2026-11")

    assert lines[4] == "| 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |"


def test_lines_no_position_only_month_sums_to_targets(tmp_path):
    # #3048: 期限の過ぎた BUY の行が残るが保有が無い9銘柄。no_position の列が 9 で、
    # 対象の延べ数と5列（exited・no_position・zero_qty・pending・failed）の和が合う
    record_dir = tmp_path / "horizon_exit"
    symbols = ["285A", "4272", "5711", "7186", "7453", "7735", "8354", "8766", "9104"]
    _write(
        record_dir,
        "2026-12-07_085000_000000",
        symbols,
        [],
        exited=0,
        no_position=9,
        zero_qty=0,
        pending=0,
        failed=0,
    )

    lines = horizon_exit_lines(str(record_dir), "2026-12")

    assert lines[2] == _HEADER
    cells = [int(cell) for cell in lines[4].strip("|").split("|")]
    assert cells == [1, 1, 9, 0, 9, 0, 0, 0, 0]
    assert cells[2] == sum(cells[3:8])


def test_lines_no_data_when_no_records(tmp_path):
    lines = horizon_exit_lines(str(tmp_path / "horizon_exit"), "2026-11")

    assert lines == [_SECTION, "", _NO_DATA, ""]


def test_lines_no_data_when_month_has_no_records(tmp_path):
    record_dir = tmp_path / "horizon_exit"
    _setup(record_dir)

    assert horizon_exit_lines(str(record_dir), "2026-09") == [_SECTION, "", _NO_DATA, ""]


def _report(tmp_path) -> str:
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
        path = save_monthly_report_to_file(summary, analytics=analytics)
    return open(path, encoding="utf-8").read()


def test_report_appends_section_after_shadow_weeks(tmp_path):
    _setup(tmp_path / "horizon_exit")

    text = _report(tmp_path)
    lines = text.splitlines()

    assert text.index(_SHADOW_SECTION) < text.index(_SECTION)
    start = lines.index(_SECTION)
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
        len(lines),
    )
    section = [line for line in lines[start:end] if line.strip()]
    assert section[-1] == "| 4 | 3 | 8 | 2 | 1 | 1 | 1 | 3 | 2 |"


def test_report_trend_ignores_new_section(tmp_path):
    _setup(tmp_path / "horizon_exit")

    text = _report(tmp_path)
    without = _report(tmp_path / "empty")

    row = parse_monthly_report(text, "2026-11")
    assert row is not None
    assert row == parse_monthly_report(without, "2026-11")
    assert parse_monthly_market_rows(text, "2026-11") == parse_monthly_market_rows(
        without, "2026-11"
    )
