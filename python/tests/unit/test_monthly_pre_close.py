"""月次レポートの「引け前の評価」の節のテスト（#3437）"""

from __future__ import annotations

import json
from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.kpi import MonthlyKPI
from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
from src.reporting.monthly_pre_close import pre_close_lines
from src.reporting.monthly_report_trend import parse_monthly_market_rows, parse_monthly_report

_SECTION = "## 引け前の評価"
_HORIZON_SECTION = "## ホライズン決済"
_DIRECTION_SECTION = "## 予想の向き"
_HEADER = (
    "| 評価した日数 | 評価しなかった日数 | take_profit | stop_loss | hold | no_prediction "
    "| stop_loss の銘柄 |"
)
_SEPARATOR = "|---|---|---|---|---|---|---|"
_NO_DATA = "引け前の評価の記録データなし"
_DIFF_SUMMARY = {
    "tracked_count": 0,
    "comparable_count": 0,
    "avg_abs_price_diff": 0.0,
    "avg_abs_diff_ratio": 0.0,
    "avg_paper_slippage": 0.0,
    "avg_real_slippage": 0.0,
}


def _write(record_dir, date: str, positions) -> None:
    """positions は (銘柄, 型) の並び。None なら評価しなかった日（null）を書く。"""
    record_dir.mkdir(parents=True, exist_ok=True)
    if positions is None:
        record = {
            "date": date,
            "predicted_at": None,
            "skip_reason": "no_predictions",
            "n_positions": None,
            "counts": None,
            "positions": None,
        }
    else:
        types = ["take_profit", "stop_loss", "hold", "no_prediction"]
        record = {
            "date": date,
            "predicted_at": f"{date}T06:00:00+00:00",
            "skip_reason": None,
            "n_positions": len(positions),
            "counts": {t: sum(1 for _, a in positions if a == t) for t in types},
            "positions": [{"symbol": s, "alert_type": a} for s, a in positions],
        }
    (record_dir / f"{date}.json").write_text(json.dumps(record), encoding="utf-8")


def _setup(record_dir) -> None:
    # 前の月と次の月の記録は数えない
    _write(record_dir, "2026-10-31", [("9999", "stop_loss"), ("8888", "take_profit")])
    _write(record_dir, "2026-12-01", [("7777", "stop_loss")])
    # 11 月: 評価した日 3（うち保有0件の日 1）、評価しなかった日 1
    _write(
        record_dir,
        "2026-11-04",
        [("6753", "stop_loss"), ("7203", "hold"), ("9984", "no_prediction")],
    )
    _write(
        record_dir,
        "2026-11-05",
        [("6753", "stop_loss"), ("8306", "stop_loss"), ("7203", "take_profit")],
    )
    _write(record_dir, "2026-11-06", [])
    _write(record_dir, "2026-11-07", None)


def test_lines_count_within_month(tmp_path):
    record_dir = tmp_path / "pre_close_alerts"
    _setup(record_dir)

    lines = pre_close_lines(str(record_dir), "2026-11")

    # 評価した日 3、しなかった日 1、take_profit 1、stop_loss 3、hold 1、no_prediction 1、
    # stop_loss の銘柄は 6753 を重ねずに 6753 8306
    assert lines == [
        _SECTION,
        "",
        _HEADER,
        _SEPARATOR,
        "| 3 | 1 | 1 | 3 | 1 | 1 | 6753 8306 |",
        "",
    ]


def test_lines_only_skipped_days(tmp_path):
    record_dir = tmp_path / "pre_close_alerts"
    _write(record_dir, "2026-11-10", None)
    _write(record_dir, "2026-11-11", None)

    lines = pre_close_lines(str(record_dir), "2026-11")

    assert lines[4] == "| 0 | 2 | 0 | 0 | 0 | 0 | なし |"


def test_lines_no_data_when_no_records(tmp_path):
    lines = pre_close_lines(str(tmp_path / "pre_close_alerts"), "2026-11")

    assert lines == [_SECTION, "", _NO_DATA, ""]


def test_lines_no_data_when_month_has_no_records(tmp_path):
    record_dir = tmp_path / "pre_close_alerts"
    _setup(record_dir)

    assert pre_close_lines(str(record_dir), "2026-09") == [_SECTION, "", _NO_DATA, ""]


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


def test_report_places_section_after_horizon_exit(tmp_path):
    _setup(tmp_path / "pre_close_alerts")

    text = _report(tmp_path)
    lines = text.splitlines()

    assert text.index(_HORIZON_SECTION) < text.index(_SECTION) < text.index(_DIRECTION_SECTION)
    start = lines.index(_SECTION)
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
        len(lines),
    )
    section = [line for line in lines[start:end] if line.strip()]
    assert section[-1] == "| 3 | 1 | 1 | 3 | 1 | 1 | 6753 8306 |"


def test_report_trend_ignores_new_section(tmp_path):
    _setup(tmp_path / "pre_close_alerts")

    text = _report(tmp_path)
    without = _report(tmp_path / "empty")

    assert _SECTION in text
    row = parse_monthly_report(text, "2026-11")
    assert row is not None
    assert row == parse_monthly_report(without, "2026-11")
    assert parse_monthly_market_rows(text, "2026-11") == parse_monthly_market_rows(
        without, "2026-11"
    )
