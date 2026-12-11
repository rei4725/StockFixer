"""月次レポートの「予想の向き」の節のテスト（#3063）"""

from __future__ import annotations

import json
from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.kpi import MonthlyKPI
from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
from src.reporting.monthly_direction import direction_lines
from src.reporting.monthly_report_trend import parse_monthly_market_rows, parse_monthly_report

_SECTION = "## 予想の向き"
_HORIZON_SECTION = "## ホライズン決済"
_ROUNDTRIP_SECTION = "## 紙の往復（道別）"
_HEADER = "| モデル | 市場 | 記録の日数 | 上げの割合の平均 | 最小 | 最大 | 偏った日数 |"
_SEPARATOR = "|---|---|---|---|---|---|---|"
_NO_DATA = "予想の向きの記録データなし"
_DIFF_SUMMARY = {
    "tracked_count": 0,
    "comparable_count": 0,
    "avg_abs_price_diff": 0.0,
    "avg_abs_diff_ratio": 0.0,
    "avg_paper_slippage": 0.0,
    "avg_real_slippage": 0.0,
}


def _counts(jp: tuple[int, int] | None, us: tuple[int, int] | None) -> dict:
    counts: dict = {}
    if jp is not None:
        counts["jp"] = {"up": jp[0], "down": jp[1] - jp[0], "total": jp[1]}
    if us is not None:
        counts["us"] = {"up": us[0], "down": us[1] - us[0], "total": us[1]}
    return counts


def _write(record_dir, date: str, record: dict) -> None:
    record_dir.mkdir(parents=True, exist_ok=True)
    (record_dir / f"{date}.json").write_text(json.dumps(record), encoding="utf-8")


def _production(record_dir) -> None:
    # 月の外の日は数えない
    _write(
        record_dir,
        "2026-10-31",
        {"violation_ids": ["A-4"], "direction_counts": _counts((0, 10), (0, 10))},
    )
    _write(
        record_dir,
        "2026-12-01",
        {"violation_ids": ["A-4"], "direction_counts": _counts((10, 10), (10, 10))},
    )
    # 11-02 は A-4、11-03 は B-1 だけ、11-04 は違反なし（us の記録なし）
    _write(
        record_dir,
        "2026-11-02",
        {"violation_ids": ["A-4", "B-1"], "direction_counts": _counts((0, 100), (25, 100))},
    )
    _write(
        record_dir,
        "2026-11-03",
        {"violation_ids": ["B-1"], "direction_counts": _counts((50, 100), (75, 100))},
    )
    _write(
        record_dir,
        "2026-11-04",
        {"violation_ids": [], "direction_counts": _counts((40, 100), None)},
    )


def _challenger(record_dir) -> None:
    _write(
        record_dir,
        "2026-10-30",
        {"biased_markets": ["jp", "us"], "direction_counts": _counts((0, 10), (0, 10))},
    )
    # jp は 11-02 と 11-03 で偏り、us は 11-03 だけ
    _write(
        record_dir,
        "2026-11-02",
        {"biased_markets": ["jp"], "direction_counts": _counts((2, 100), (50, 100))},
    )
    _write(
        record_dir,
        "2026-11-03",
        {"biased_markets": ["jp", "us"], "direction_counts": _counts((1, 100), (1, 100))},
    )
    _write(
        record_dir,
        "2026-11-04",
        {"biased_markets": [], "direction_counts": _counts((30, 100), (60, 100))},
    )


def test_lines_both_models(tmp_path):
    _production(tmp_path / "prediction_invariants")
    _challenger(tmp_path / "challenger_direction")

    lines = direction_lines(
        str(tmp_path / "prediction_invariants"),
        str(tmp_path / "challenger_direction"),
        "2026-11",
    )

    # production jp: 0・50・40 → 平均 30%、us: 25・75 → 平均 50%
    # challenger jp: 2・1・30 → 平均 11%、us: 50・1・60 → 平均 37%
    assert lines == [
        _SECTION,
        "",
        _HEADER,
        _SEPARATOR,
        "| production | jp | 3 | 30.00% | 0.00% | 50.00% | - |",
        "| production | us | 2 | 50.00% | 25.00% | 75.00% | - |",
        "| challenger | jp | 3 | 11.00% | 1.00% | 30.00% | 2 |",
        "| challenger | us | 3 | 37.00% | 1.00% | 60.00% | 1 |",
        "",
        "production の偏った日数（A-4、市場の区別なし）: 1 / 3 日",
        "",
    ]


def test_lines_only_challenger(tmp_path):
    _challenger(tmp_path / "challenger_direction")

    lines = direction_lines(
        str(tmp_path / "prediction_invariants"),
        str(tmp_path / "challenger_direction"),
        "2026-11",
    )

    assert lines == [
        _SECTION,
        "",
        _HEADER,
        _SEPARATOR,
        "| challenger | jp | 3 | 11.00% | 1.00% | 30.00% | 2 |",
        "| challenger | us | 3 | 37.00% | 1.00% | 60.00% | 1 |",
        "",
    ]


def test_lines_only_production(tmp_path):
    _production(tmp_path / "prediction_invariants")

    lines = direction_lines(
        str(tmp_path / "prediction_invariants"),
        str(tmp_path / "challenger_direction"),
        "2026-11",
    )

    assert lines == [
        _SECTION,
        "",
        _HEADER,
        _SEPARATOR,
        "| production | jp | 3 | 30.00% | 0.00% | 50.00% | - |",
        "| production | us | 2 | 50.00% | 25.00% | 75.00% | - |",
        "",
        "production の偏った日数（A-4、市場の区別なし）: 1 / 3 日",
        "",
    ]


def test_lines_no_data_when_no_records(tmp_path):
    lines = direction_lines(
        str(tmp_path / "prediction_invariants"),
        str(tmp_path / "challenger_direction"),
        "2026-11",
    )

    assert lines == [_SECTION, "", _NO_DATA, ""]


def test_lines_no_data_when_month_has_no_records(tmp_path):
    _production(tmp_path / "prediction_invariants")
    _challenger(tmp_path / "challenger_direction")

    lines = direction_lines(
        str(tmp_path / "prediction_invariants"),
        str(tmp_path / "challenger_direction"),
        "2026-09",
    )

    assert lines == [_SECTION, "", _NO_DATA, ""]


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


def test_report_places_section_between_horizon_and_roundtrips(tmp_path):
    _production(tmp_path / "prediction_invariants")
    _challenger(tmp_path / "challenger_direction")

    text = _report(tmp_path)
    lines = text.splitlines()

    assert text.index(_HORIZON_SECTION) < text.index(_SECTION) < text.index(_ROUNDTRIP_SECTION)
    start = lines.index(_SECTION)
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("## "))
    assert lines[end] == _ROUNDTRIP_SECTION
    section = [line for line in lines[start:end] if line.strip()]
    assert section[-2] == "| challenger | us | 3 | 37.00% | 1.00% | 60.00% | 1 |"
    assert section[-1] == "production の偏った日数（A-4、市場の区別なし）: 1 / 3 日"


def test_report_trend_ignores_new_section(tmp_path):
    _production(tmp_path / "prediction_invariants")
    _challenger(tmp_path / "challenger_direction")

    text = _report(tmp_path)
    without = _report(tmp_path / "empty")

    row = parse_monthly_report(text, "2026-11")
    assert row is not None
    assert row == parse_monthly_report(without, "2026-11")
    assert parse_monthly_market_rows(text, "2026-11") == parse_monthly_market_rows(
        without, "2026-11"
    )
