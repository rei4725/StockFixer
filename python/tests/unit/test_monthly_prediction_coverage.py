"""月次レポートの「予想の回」の節のテスト（#3589）"""

from __future__ import annotations

import json
from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.kpi import MonthlyKPI
from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
from src.reporting.monthly_prediction_coverage import (
    PREDICTION_COVERAGE_SECTION,
    prediction_coverage_lines,
)
from src.reporting.monthly_report_trend import parse_monthly_market_rows, parse_monthly_report

_PROMOTION_SECTION = "## 夜間の仮の入れ替え"
_OPS_SECTION = "## 運用アラート"
_NO_DATA = ["## 予想の回", "", "データなし", ""]
_SECTION_HEADER = (
    "| 節 | 記録の日数 | n_predicted | n_total | n_stale | n_error | n_other | coverage の最小 |"
)
_SYMBOL_HEADER = "| 節 | 市場 | 銘柄 | 日数 | n_stale | n_error | n_other |"
_DIFF_SUMMARY = {
    "tracked_count": 0,
    "comparable_count": 0,
    "avg_abs_price_diff": 0.0,
    "avg_abs_diff_ratio": 0.0,
    "avg_paper_slippage": 0.0,
    "avg_real_slippage": 0.0,
}


def _section(predicted=10, total=10, stale=0, error=0, other=0, **lists) -> dict:
    return {
        "n_predicted": predicted,
        "n_total": total,
        "n_stale": stale,
        "n_error": error,
        "n_other": other,
        **lists,
    }


def _write(record_dir, date: str, **sections) -> None:
    record_dir.mkdir(parents=True, exist_ok=True)
    (record_dir / f"{date}.json").write_text(json.dumps(sections), encoding="utf-8")


def _row(lines: list[str], name: str) -> str:
    return next(line for line in lines if line.startswith(f"| {name} | ") and "|---" not in line)


def _stale(*symbols: str) -> list[dict]:
    return [{"market": "us", "symbol": s} for s in symbols]


def test_section_name():
    assert PREDICTION_COVERAGE_SECTION == "## 予想の回"


def test_sums_only_days_in_target_month(tmp_path):
    record_dir = tmp_path / "prediction_coverage"
    _write(record_dir, "2026-11-30", production=_section(1, 100, stale=99))
    _write(
        record_dir,
        "2026-12-01",
        production=_section(780, 784, stale=4),
        challenger=_section(780, 784, stale=3, error=1),
    )
    _write(
        record_dir,
        "2026-12-02",
        production=_section(770, 784, stale=4, error=2, other=8),
        challenger=_section(784, 784),
    )
    _write(record_dir, "2027-01-04", production=_section(1, 100, stale=99))

    lines = prediction_coverage_lines(str(record_dir), "2026-12")

    assert lines[:4] == [
        PREDICTION_COVERAGE_SECTION,
        "",
        _SECTION_HEADER,
        "|---|---|---|---|---|---|---|---|",
    ]
    assert _row(lines, "production") == (
        "| production | 2 | 1550 | 1568 | 8 | 2 | 8 | 98.21%（2026-12-02） |"
    )
    assert _row(lines, "challenger") == (
        "| challenger | 2 | 1564 | 1568 | 3 | 1 | 0 | 99.49%（2026-12-01） |"
    )


def test_missing_field_and_section_kept_apart_from_zero(tmp_path):
    record_dir = tmp_path / "prediction_coverage"
    partial = _section(5, 10, stale=5)
    del partial["n_other"]
    _write(record_dir, "2026-12-01", production=_section(10, 10), challenger=_section(9, 10))
    _write(record_dir, "2026-12-02", production=partial)

    lines = prediction_coverage_lines(str(record_dir), "2026-12")

    assert _row(lines, "production") == (
        "| production | 2 | 15 | 20 | 5 | 0 | 0（欠け 1） | 50.00%（2026-12-02） |"
    )
    # challenger は 12-02 の記録に無いので、その日は欠けとして数える
    assert _row(lines, "challenger") == (
        "| challenger | 2 | 9（欠け 1） | 10（欠け 1） | 0（欠け 1） | 0（欠け 1）"
        " | 0（欠け 1） | 90.00%（2026-12-01） |"
    )


def test_all_days_missing_shown_as_null(tmp_path):
    record_dir = tmp_path / "prediction_coverage"
    _write(record_dir, "2026-12-01", production=_section(10, 0))

    lines = prediction_coverage_lines(str(record_dir), "2026-12")

    # n_total が 0 の日は coverage を出さない
    assert _row(lines, "production") == "| production | 1 | 10 | 0 | 0 | 0 | 0 | null |"
    assert _row(lines, "challenger") == (
        "| challenger | 1 | null | null | null | null | null | null |"
    )


def test_symbol_days_counted_within_month(tmp_path):
    record_dir = tmp_path / "prediction_coverage"
    _write(record_dir, "2026-11-30", production=_section(stale_symbols=_stale("AES", "KVUE")))
    _write(
        record_dir,
        "2026-12-01",
        production=_section(stale_symbols=_stale("AES", "KVUE")),
        challenger=_section(stale_symbols=_stale("AES")),
    )
    _write(
        record_dir,
        "2026-12-02",
        production=_section(stale_symbols=_stale("AES"), error_symbols=_stale("TECH")),
        challenger=_section(stale_symbols=_stale("AES")),
    )
    _write(record_dir, "2027-01-04", production=_section(stale_symbols=_stale("KVUE")))

    lines = prediction_coverage_lines(str(record_dir), "2026-12")

    start = lines.index(_SYMBOL_HEADER)
    assert lines[start + 1] == "|---|---|---|---|---|---|---|"
    assert lines[start + 2 : start + 6] == [
        "| production | us | AES | 2 | 2 | 0 | 0 |",
        "| challenger | us | AES | 2 | 2 | 0 | 0 |",
        "| production | us | KVUE | 1 | 1 | 0 | 0 |",
        "| production | us | TECH | 1 | 0 | 1 | 0 |",
    ]
    assert lines[start + 6] == ""
    assert len(lines) == start + 7


def test_no_symbols_line_when_lists_empty(tmp_path):
    record_dir = tmp_path / "prediction_coverage"
    _write(record_dir, "2026-12-01", production=_section(stale_symbols=[]))

    lines = prediction_coverage_lines(str(record_dir), "2026-12")

    assert _SYMBOL_HEADER not in lines
    assert lines[-2:] == ["一覧に載った銘柄なし", ""]


def test_no_data_when_dir_missing_or_month_empty(tmp_path):
    assert prediction_coverage_lines(str(tmp_path / "missing"), "2026-12") == _NO_DATA
    record_dir = tmp_path / "prediction_coverage"
    record_dir.mkdir()
    assert prediction_coverage_lines(str(record_dir), "2026-12") == _NO_DATA
    _write(record_dir, "2026-11-30", production=_section())
    assert prediction_coverage_lines(str(record_dir), "2026-12") == _NO_DATA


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


def _without_section(text: str) -> list[str]:
    lines = text.splitlines()
    start = lines.index(PREDICTION_COVERAGE_SECTION)
    end = lines.index(_OPS_SECTION)
    return lines[:start] + lines[end:]


def _write_sample(record_dir) -> None:
    _write(
        record_dir,
        "2026-12-18",
        production=_section(780, 784, stale=4, stale_symbols=_stale("AES")),
    )


def test_report_places_section_between_promotion_and_ops_alerts(tmp_path):
    _write_sample(tmp_path / "prediction_coverage")

    text = _report(tmp_path)

    assert (
        text.index(_PROMOTION_SECTION)
        < text.index(PREDICTION_COVERAGE_SECTION)
        < text.index(_OPS_SECTION)
    )
    assert "| production | us | AES | 1 | 1 | 0 | 0 |" in text


def test_report_other_lines_and_trend_unchanged(tmp_path):
    with_dir = tmp_path / "with"
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    _write_sample(with_dir / "prediction_coverage")

    text = _report(with_dir)
    without = _report(empty_dir)

    assert "| production | us | AES | 1 | 1 | 0 | 0 |" not in without
    # 生成日時の行（3行目）だけは回ごとに変わるので比べない
    assert _without_section(text)[:2] == _without_section(without)[:2]
    assert _without_section(text)[3:] == _without_section(without)[3:]
    row = parse_monthly_report(text, "2026-12")
    assert row is not None
    assert row == parse_monthly_report(without, "2026-12")
    assert parse_monthly_market_rows(text, "2026-12") == parse_monthly_market_rows(
        without, "2026-12"
    )
