"""月次レポートの「夜間の仮の入れ替え」の節のテスト（#3573）"""

from __future__ import annotations

import json
import logging
from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.kpi import MonthlyKPI
from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
from src.reporting.monthly_backtest_promotion import backtest_promotion_lines
from src.reporting.monthly_report_trend import parse_monthly_market_rows, parse_monthly_report

_SECTION = "## 夜間の仮の入れ替え"
_DATA_FETCH_SECTION = "## 日次の取得"
_OPS_SECTION = "## 運用アラート"
_NO_DATA = "データなし"
_HEADER = "| outcome | 夜の数 |"
_SEPARATOR = "|---|---|"
_DIFF_SUMMARY = {
    "tracked_count": 0,
    "comparable_count": 0,
    "avg_abs_price_diff": 0.0,
    "avg_abs_diff_ratio": 0.0,
    "avg_paper_slippage": 0.0,
    "avg_real_slippage": 0.0,
}


def _write(record_dir, name: str, outcome, swapped=False, swap_undone=None) -> None:
    record_dir.mkdir(parents=True, exist_ok=True)
    record = {"outcome": outcome, "swapped": swapped, "swap_undone": swap_undone}
    (record_dir / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")


def _setup(record_dir) -> None:
    # 前の月と次の月の記録は数えない
    _write(record_dir, "20261130_220000", "won", swapped=True, swap_undone=False)
    _write(record_dir, "20270101_220000", "won", swapped=True, swap_undone=True)
    _write(record_dir, "20261201_220000", "skipped")
    _write(record_dir, "20261202_220000", "lost")
    _write(record_dir, "20261203_220000", "lost")
    # 同じ秒の _2 も1晩として数える
    _write(record_dir, "20261203_220000_2", "not_comparable")
    _write(record_dir, "20261210_220000", "won", swapped=True, swap_undone=True)
    _write(record_dir, "20261211_220000", "won", swapped=True, swap_undone=False)
    _write(record_dir, "20261212_220000", "failed")
    # 名前の形の違うファイルは読まない
    (record_dir / "state.json").write_text(
        json.dumps({"outcome": "won", "swapped": True}), encoding="utf-8"
    )


def test_lines_count_outcomes_within_month(tmp_path):
    record_dir = tmp_path / "backtest_promotion"
    _setup(record_dir)

    lines = backtest_promotion_lines(str(record_dir), "2026-12")

    assert lines == [
        _SECTION,
        "",
        _HEADER,
        _SEPARATOR,
        "| won | 2 |",
        "| lost | 2 |",
        "| not_comparable | 1 |",
        "| failed | 1 |",
        "| skipped | 1 |",
        "| 計 | 7 |",
        "",
        "入れ替えた夜（swapped）: 2、入れ替えを取り消した夜（swap_undone）: 1",
        "",
    ]


def test_lines_unknown_and_missing_outcome(tmp_path):
    record_dir = tmp_path / "backtest_promotion"
    _write(record_dir, "20261201_220000", "other_value")
    _write(record_dir, "20261202_220000", None)

    lines = backtest_promotion_lines(str(record_dir), "2026-12")

    assert "| other_value | 1 |" in lines
    assert "| null | 1 |" in lines
    assert "| won | 0 |" in lines
    assert "| 計 | 2 |" in lines


def test_lines_no_data_when_no_dir(tmp_path):
    lines = backtest_promotion_lines(str(tmp_path / "backtest_promotion"), "2026-12")

    assert lines == [_SECTION, "", _NO_DATA, ""]


def test_lines_no_data_when_month_has_no_records(tmp_path):
    record_dir = tmp_path / "backtest_promotion"
    _setup(record_dir)

    assert backtest_promotion_lines(str(record_dir), "2026-10") == [_SECTION, "", _NO_DATA, ""]


def test_lines_skip_broken_json_with_warning(tmp_path, caplog):
    record_dir = tmp_path / "backtest_promotion"
    _write(record_dir, "20261202_220000", "lost")
    (record_dir / "20261203_220000.json").write_text("{broken", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        lines = backtest_promotion_lines(str(record_dir), "2026-12")

    assert "| lost | 1 |" in lines
    assert "| 計 | 1 |" in lines
    assert any("20261203_220000.json" in r.getMessage() for r in caplog.records)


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


def test_report_places_section_between_data_fetch_and_ops_alerts(tmp_path):
    _setup(tmp_path / "backtest_promotion")

    text = _report(tmp_path)

    assert text.index(_DATA_FETCH_SECTION) < text.index(_SECTION) < text.index(_OPS_SECTION)
    assert "| won | 2 |" in text


def _without_section(text: str) -> list[str]:
    lines = text.splitlines()
    start = lines.index(_SECTION)
    end = lines.index(_OPS_SECTION)
    return lines[:start] + lines[end:]


def test_report_other_lines_and_trend_unchanged(tmp_path):
    with_dir = tmp_path / "with"
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    _setup(with_dir / "backtest_promotion")

    text = _report(with_dir)
    without = _report(empty_dir)

    assert "| won | 2 |" not in without
    # 生成日時の行（3行目）だけは回ごとに変わるので比べない
    assert _without_section(text)[:2] == _without_section(without)[:2]
    assert _without_section(text)[3:] == _without_section(without)[3:]
    row = parse_monthly_report(text, "2026-12")
    assert row is not None
    assert row == parse_monthly_report(without, "2026-12")
    assert parse_monthly_market_rows(text, "2026-12") == parse_monthly_market_rows(
        without, "2026-12"
    )
