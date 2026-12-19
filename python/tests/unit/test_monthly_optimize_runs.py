"""月次レポートの「週の最適化の回」の節のテスト（#3633）"""

from __future__ import annotations

import json
from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.kpi import MonthlyKPI
from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
from src.reporting.monthly_optimize_runs import optimize_run_lines
from src.reporting.monthly_report_trend import parse_monthly_market_rows, parse_monthly_report

_SECTION = "## 週の最適化の回"
_UNIFIED_SECTION = "## 統合モデルの学習"
_HEADER = (
    "| date_jst | started | finished | unfinished | success | failed"
    " | cgroup_peak_ratio_max | remaining_jp | remaining_us |"
)
_SEPARATOR = "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
_MIB = 1024 * 1024
_DIFF_SUMMARY = {
    "tracked_count": 0,
    "comparable_count": 0,
    "avg_abs_price_diff": 0.0,
    "avg_abs_diff_ratio": 0.0,
    "avg_paper_slippage": 0.0,
    "avg_real_slippage": 0.0,
}


def _name(started_at: str) -> str:
    return started_at.replace("-", "").replace(":", "")


def _write(record_dir, started_at: str, **fields) -> None:
    record_dir.mkdir(parents=True, exist_ok=True)
    data = {"started_at": started_at, "finished_at": None, **fields}
    (record_dir / f"{_name(started_at)}.json").write_text(json.dumps(data), encoding="utf-8")


def _memory(current_mib: int, max_mib: int) -> dict:
    return {
        "rss_bytes": current_mib * _MIB,
        "cgroup_current_bytes": current_mib * _MIB,
        "cgroup_max_bytes": max_mib * _MIB,
        "samples": 3,
        "last_sampled_at": "2026-12-08T02:00:00Z",
    }


def _backlog(jp: int, us: int) -> dict:
    return {
        "jp": {"remaining": jp, "oldest_optimized": None},
        "us": {"remaining": us, "oldest_optimized": None},
    }


def _setup(record_dir) -> None:
    # JST では 11-30 23:00（前の月）なので拾わない
    _write(
        record_dir,
        "2026-11-30T14:00:00Z",
        finished_at="2026-11-30T14:30:00Z",
        totals={"success": 99, "skipped": 0, "failed": 9},
    )
    # UTC では 11-30、JST では 12-01 01:00 なので 12 月に入る
    _write(
        record_dir,
        "2026-11-30T16:00:00Z",
        finished_at="2026-11-30T17:00:00Z",
        totals={"success": 5, "skipped": 0, "failed": 0},
        memory_peak=_memory(256, 1024),
    )
    # 12-08: 終わった回と途中で消えた回が混ざる
    _write(
        record_dir,
        "2026-12-08T01:00:00Z",
        finished_at="2026-12-08T02:00:00Z",
        totals={"success": 20, "skipped": 0, "failed": 1},
        memory_peak=_memory(512, 1024),
        backlog=_backlog(100, 50),
    )
    _write(
        record_dir,
        "2026-12-08T03:00:00Z",
        memory_peak=_memory(900, 1024),
        backlog=_backlog(90, 40),
    )
    # 12-15: memory_peak の無い途中で消えた回
    _write(record_dir, "2026-12-15T02:00:00Z")
    # JST では 2027-01-01 なので拾わない
    _write(record_dir, "2026-12-31T15:30:00Z")


def test_lines_per_jst_day_with_month_total(tmp_path):
    record_dir = tmp_path / "optimize_runs"
    _setup(record_dir)

    lines = optimize_run_lines(str(record_dir), "2026-12")

    assert lines == [
        _SECTION,
        "",
        _HEADER,
        _SEPARATOR,
        "| 2026-12-01 | 1 | 1 | 0 | 5 | 0 | 0.25 | null | null |",
        "| 2026-12-08 | 2 | 1 | 1 | 20 | 1 | 0.8789 | 90 | 40 |",
        "| 2026-12-15 | 1 | 0 | 1 | null | null | null | null | null |",
        "",
        "月の合計: 始まった回 4、終わった回 2、途中で消えた回 2",
        "",
    ]


def test_utc_previous_month_end_counts_as_jst_first_day(tmp_path):
    record_dir = tmp_path / "optimize_runs"
    _setup(record_dir)

    november = optimize_run_lines(str(record_dir), "2026-11")

    # UTC 11-30 16:00 の回は 11 月に入らず、JST 11-30 23:00 の回だけが入る
    assert november[4] == "| 2026-11-30 | 1 | 1 | 0 | 99 | 9 | null | null | null |"
    assert len([line for line in november if line.startswith("| 2026-")]) == 1


def test_ratio_is_null_without_memory_peak(tmp_path):
    record_dir = tmp_path / "optimize_runs"
    _write(record_dir, "2026-12-15T02:00:00Z")

    lines = optimize_run_lines(str(record_dir), "2026-12")

    assert lines[4] == "| 2026-12-15 | 1 | 0 | 1 | null | null | null | null | null |"


def test_lines_no_data_when_no_records(tmp_path):
    lines = optimize_run_lines(str(tmp_path / "optimize_runs"), "2026-12")

    assert lines == [_SECTION, "", "データなし", ""]


def test_lines_no_data_when_month_has_no_records(tmp_path):
    record_dir = tmp_path / "optimize_runs"
    _setup(record_dir)

    assert optimize_run_lines(str(record_dir), "2026-10") == [_SECTION, "", "データなし", ""]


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
        summary = run_monthly_report(target_month="2026-12", analytics=analytics)
        path = save_monthly_report_to_file(summary, analytics=analytics)
    return open(path, encoding="utf-8").read()


def test_report_appends_section_after_unified_training(tmp_path):
    _setup(tmp_path / "optimize_runs")

    text = _report(tmp_path)
    lines = text.splitlines()

    assert text.index(_UNIFIED_SECTION) < text.index(_SECTION)
    start = lines.index(_SECTION)
    section = [line for line in lines[start:] if line.strip()]
    assert section[0] == _SECTION
    assert section[-1] == "月の合計: 始まった回 4、終わった回 2、途中で消えた回 2"


def test_report_keeps_other_sections(tmp_path):
    _setup(tmp_path / "optimize_runs")

    text = _report(tmp_path)
    without = _report(tmp_path / "empty")

    # 新しい節より前の行は、記録の無い月報と同じ（生成日時の行を除く）
    def _before(report: str) -> list[str]:
        body = report.split(_SECTION)[0].splitlines()
        return [line for line in body if not line.startswith("生成日時:")]

    assert _before(text) == _before(without)
    assert parse_monthly_report(text, "2026-12") == parse_monthly_report(without, "2026-12")
    assert parse_monthly_market_rows(text, "2026-12") == parse_monthly_market_rows(
        without, "2026-12"
    )
