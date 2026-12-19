"""月次レポートの「採点で飛ばした行」の節のテスト（#3632）"""

from __future__ import annotations

import json
from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.kpi import MonthlyKPI
from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
from src.reporting.monthly_accuracy_skips import accuracy_skip_lines
from src.reporting.monthly_report_trend import parse_monthly_market_rows, parse_monthly_report

_SECTION = "## 採点で飛ばした行"
_UNIFIED_SECTION = "## 統合モデルの学習"
_TOTAL_HEADER = "| model_name | days | loaded | scored | saved |"
_TOTAL_SEPARATOR = "| --- | --- | --- | --- | --- |"
_REASON_HEADER = "| model_name | reason | skipped | days_nonzero |"
_REASON_SEPARATOR = "| --- | --- | --- | --- |"
_DIFF_SUMMARY = {
    "tracked_count": 0,
    "comparable_count": 0,
    "avg_abs_price_diff": 0.0,
    "avg_abs_diff_ratio": 0.0,
    "avg_paper_slippage": 0.0,
    "avg_real_slippage": 0.0,
}


def _write(record_dir, name: str, data: dict) -> None:
    record_dir.mkdir(parents=True, exist_ok=True)
    (record_dir / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")


def _record(loaded: int, scored: int, saved: int, skipped: dict[str, int]) -> dict:
    return {
        "horizon": 5,
        "loaded": loaded,
        "scored": scored,
        "saved": saved,
        "skipped": skipped,
    }


def _setup(record_dir) -> None:
    # 前の月と次の月の記録は拾わない
    _write(
        record_dir,
        "2026-11-30_production",
        _record(1000, 900, 900, {"no_future": 100, "no_price": 5}),
    )
    _write(
        record_dir,
        "2027-01-01_production",
        _record(1000, 900, 900, {"no_future": 100, "no_price": 5}),
    )
    _write(
        record_dir,
        "2026-12-17_production",
        _record(790, 778, 778, {"no_future": 12, "no_price": 0}),
    )
    _write(
        record_dir,
        "2026-12-18_production",
        _record(793, 780, 780, {"no_future": 13, "no_price": 0}),
    )
    _write(
        record_dir,
        "2026-12-18_challenger",
        _record(100, 98, 98, {"no_future": 0, "no_price": 0}),
    )
    _write(
        record_dir,
        "2026-12-17_challenger",
        _record(100, 92, 92, {"no_future": 8, "no_price": 0}),
    )


def test_lines_sum_records_within_month(tmp_path):
    record_dir = tmp_path / "accuracy_skips"
    _setup(record_dir)

    lines = accuracy_skip_lines(str(record_dir), "2026-12")

    assert lines == [
        _SECTION,
        "",
        _TOTAL_HEADER,
        _TOTAL_SEPARATOR,
        "| challenger | 2 | 200 | 190 | 190 |",
        "| production | 2 | 1583 | 1558 | 1558 |",
        "",
        _REASON_HEADER,
        _REASON_SEPARATOR,
        "| challenger | no_future | 8 | 1 |",
        "| production | no_future | 25 | 2 |",
        "",
    ]


def test_lines_omit_reasons_with_zero_total(tmp_path):
    record_dir = tmp_path / "accuracy_skips"
    _setup(record_dir)

    lines = accuracy_skip_lines(str(record_dir), "2026-12")

    assert not any("no_price" in line for line in lines)


def test_lines_no_reason_rows_when_all_zero(tmp_path):
    record_dir = tmp_path / "accuracy_skips"
    _write(record_dir, "2026-12-18_production", _record(10, 10, 10, {"no_future": 0}))

    lines = accuracy_skip_lines(str(record_dir), "2026-12")

    assert lines == [
        _SECTION,
        "",
        _TOTAL_HEADER,
        _TOTAL_SEPARATOR,
        "| production | 1 | 10 | 10 | 10 |",
        "",
        "延べ1以上の理由なし",
        "",
    ]


def test_lines_no_data_when_no_records(tmp_path):
    lines = accuracy_skip_lines(str(tmp_path / "accuracy_skips"), "2026-12")

    assert lines == [_SECTION, "", "データなし", ""]


def test_lines_no_data_when_month_has_no_records(tmp_path):
    record_dir = tmp_path / "accuracy_skips"
    _setup(record_dir)

    assert accuracy_skip_lines(str(record_dir), "2026-10") == [_SECTION, "", "データなし", ""]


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
    _setup(tmp_path / "accuracy_skips")

    text = _report(tmp_path)
    lines = text.splitlines()

    assert text.index(_UNIFIED_SECTION) < text.index(_SECTION)
    start = lines.index(_SECTION)
    # 次の節の見出しの手前までを取る（後ろに節が足されても当たらない）
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    section = [line for line in lines[start:end] if line.strip()]
    assert section[0] == _SECTION
    assert section[-1] == "| production | no_future | 25 | 2 |"


def test_report_keeps_other_sections(tmp_path):
    _setup(tmp_path / "accuracy_skips")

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
