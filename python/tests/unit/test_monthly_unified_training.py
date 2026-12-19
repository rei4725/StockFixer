"""月次レポートの「統合モデルの学習」の節のテスト（#3609）"""

from __future__ import annotations

import json
from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.kpi import MonthlyKPI
from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
from src.reporting.monthly_report_trend import parse_monthly_market_rows, parse_monthly_report
from src.reporting.monthly_unified_training import unified_training_lines

_SECTION = "## 統合モデルの学習"
_OPS_SECTION = "## 運用アラート"
_HEADER = (
    "| date | model_name | best_iteration | trees | val_rows | val_direction_accuracy"
    " | val_rank_corr | up_rate_gap |"
)
_SEPARATOR = "| --- | --- | --- | --- | --- | --- | --- | --- |"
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


def _full(best_iteration: int) -> dict:
    return {
        "best_iteration": best_iteration,
        "trees": 500,
        "val_rows": 1200,
        "val_predicted_up_rate": 0.4,
        "val_actual_up_rate": 0.5,
        "val_direction_accuracy": 0.4977,
        "val_rank_corr": 0.0019,
    }


def _setup(record_dir) -> None:
    # 前の月と次の月の記録は拾わない
    _write(record_dir, "2026-11-30_UnifiedStockLightGBM_challenger", _full(7))
    _write(record_dir, "2027-01-01_UnifiedStockLightGBM_challenger", _full(8))
    _write(record_dir, "2026-12-15_UnifiedStockLightGBM_challenger", _full(0))
    # 12-08 の candidate は検証の数字の鍵が無い古い記録。欠けは null
    _write(
        record_dir,
        "2026-12-08_UnifiedStockLightGBM_candidate",
        {"best_iteration": 42, "trees": 43, "val_predicted_up_rate": 0.6},
    )


def test_lines_pick_records_within_month(tmp_path):
    record_dir = tmp_path / "unified_training"
    _setup(record_dir)

    lines = unified_training_lines(str(record_dir), "2026-12")

    assert lines == [
        _SECTION,
        "",
        _HEADER,
        _SEPARATOR,
        "| 2026-12-08 | UnifiedStockLightGBM_candidate | 42 | 43 | null | null | null | null |",
        "| 2026-12-15 | UnifiedStockLightGBM_challenger | 0 | 500 | 1200 | 0.4977 | 0.0019"
        " | -0.1 |",
        "",
    ]


def test_lines_no_data_when_no_records(tmp_path):
    lines = unified_training_lines(str(tmp_path / "unified_training"), "2026-12")

    assert lines == [_SECTION, "", "データなし", ""]


def test_lines_no_data_when_month_has_no_records(tmp_path):
    record_dir = tmp_path / "unified_training"
    _setup(record_dir)

    assert unified_training_lines(str(record_dir), "2026-10") == [_SECTION, "", "データなし", ""]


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


def test_report_appends_section_after_ops_alerts(tmp_path):
    _setup(tmp_path / "unified_training")

    text = _report(tmp_path)
    lines = text.splitlines()

    assert text.index(_OPS_SECTION) < text.index(_SECTION)
    start = lines.index(_SECTION)
    # 次の節の見出しの手前までを取る（後ろに節が足されても当たらない）
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    section = [line for line in lines[start:end] if line.strip()]
    assert section[0] == _SECTION
    assert section[-1].startswith("| 2026-12-15 | UnifiedStockLightGBM_challenger | 0 |")


def test_report_keeps_other_sections(tmp_path):
    _setup(tmp_path / "unified_training")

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
