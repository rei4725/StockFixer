"""月次レポートの「影の比べの週」の節のテスト（#2773）"""

from __future__ import annotations

import json
from datetime import date
from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.kpi import MonthlyKPI
from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
from src.reporting.monthly_report_trend import parse_monthly_market_rows, parse_monthly_report
from src.reporting.monthly_shadow_weeks import _week_monday, shadow_weeks_lines

_SECTION = "## 影の比べの週"
_ORDER_GATE_SECTION = "## 発注の門"
_HEADER = (
    "| 週 | production 的中率 | challenger 的中率 | 差 | production 順位相関 "
    "| challenger 順位相関 | challenger 勝ち | 飛ばした理由 | 昇格 |"
)
_NO_DATA = "影の比べの週データなし"
_DIFF_SUMMARY = {
    "tracked_count": 0,
    "comparable_count": 0,
    "avg_abs_price_diff": 0.0,
    "avg_abs_diff_ratio": 0.0,
    "avg_paper_slippage": 0.0,
    "avg_real_slippage": 0.0,
}


def _write_week(shadow_dir, week: str, **fields) -> None:
    shadow_dir.mkdir(parents=True, exist_ok=True)
    record = {"week": week, **fields}
    (shadow_dir / f"{week}.json").write_text(json.dumps(record), encoding="utf-8")


def _weeks(shadow_dir) -> None:
    """W44 は月曜が 10-26 で 11-01 に終わる。W49 は月曜が 11-30 で 12-06 に終わる。"""
    _write_week(
        shadow_dir,
        "2026-W44",
        production_hit_rate=0.6,
        challenger_hit_rate=0.7,
        challenger_wins=True,
        promoted=True,
    )
    _write_week(
        shadow_dir,
        "2026-W45",
        production_hit_rate=0.52,
        challenger_hit_rate=0.50,
        production_daily_rank_corr=0.1234,
        challenger_daily_rank_corr=0.05,
        challenger_wins=False,
        gate_skipped_reason="challenger_constant",
        promoted=False,
    )
    _write_week(
        shadow_dir,
        "2026-W48",
        production_hit_rate=0.55,
        challenger_hit_rate=None,
        challenger_wins=False,
        gate_skipped_reason="no_shadow_data",
        promoted=False,
    )
    _write_week(
        shadow_dir,
        "2026-W49",
        production_hit_rate=0.5,
        challenger_hit_rate=0.6,
        production_daily_rank_corr=-0.02,
        challenger_daily_rank_corr=0.08,
        challenger_wins=True,
        promoted=True,
    )
    _write_week(
        shadow_dir,
        "2026-W50",
        production_hit_rate=0.5,
        challenger_hit_rate=0.4,
        challenger_wins=False,
        gate_skipped_reason="challenger_lost",
        promoted=False,
    )


def _table_rows(lines: list[str]) -> list[str]:
    return [line for line in lines if line.startswith("| 2026-W")]


def test_only_weeks_whose_monday_is_in_target_month(tmp_path):
    shadow_dir = tmp_path / "shadow"
    _weeks(shadow_dir)

    rows = _table_rows(shadow_weeks_lines(str(shadow_dir), "2026-11"))

    weeks = [row.split("|")[1].strip() for row in rows]
    # W44 は 11-01 に終わるが月曜が 10月、W49 は 12月に終わるが月曜が 11-30
    assert weeks == ["2026-W45", "2026-W48", "2026-W49"]


def test_rows_match_json_and_missing_is_na(tmp_path):
    shadow_dir = tmp_path / "shadow"
    _weeks(shadow_dir)

    lines = shadow_weeks_lines(str(shadow_dir), "2026-11")

    assert lines[0] == _SECTION
    assert _HEADER in lines
    assert _table_rows(lines) == [
        "| 2026-W45 | 52.00% | 50.00% | -2.00pt | 0.123 | 0.050 | false "
        "| challenger_constant | false |",
        # challenger の的中率と順位相関が無い週は N/A
        "| 2026-W48 | 55.00% | N/A | N/A | N/A | N/A | false | no_shadow_data | false |",
        "| 2026-W49 | 50.00% | 60.00% | +10.00pt | -0.020 | 0.080 | true | N/A | true |",
    ]


def test_count_line_after_table(tmp_path):
    shadow_dir = tmp_path / "shadow"
    _weeks(shadow_dir)

    lines = shadow_weeks_lines(str(shadow_dir), "2026-11")

    assert lines[-3:] == ["", "月の週数: 3、challenger が勝った週: 1、昇格した週: 1", ""]


def test_missing_flags_are_na_and_not_counted(tmp_path):
    shadow_dir = tmp_path / "shadow"
    _write_week(shadow_dir, "2026-W46", production_hit_rate=0.5)

    lines = shadow_weeks_lines(str(shadow_dir), "2026-11")

    assert _table_rows(lines) == [
        "| 2026-W46 | 50.00% | N/A | N/A | N/A | N/A | N/A | N/A | N/A |",
    ]
    # challenger_wins の欠けた週は比べていない週に数える（#3500）
    assert "月の週数: 1（比べていない週: 1）、challenger が勝った週: 0、昇格した週: 0" in lines


def test_unmeasured_weeks_are_counted_apart_from_month_weeks(tmp_path):
    """window_days 0・shadow_failed 真・challenger_wins 欠けの週を、月の週数と別に数える（#3500）。"""
    shadow_dir = tmp_path / "shadow"
    _write_week(shadow_dir, "2026-W45", challenger_wins=False, window_days=5, promoted=False)
    _write_week(
        shadow_dir,
        "2026-W46",
        challenger_wins=False,
        window_days=0,
        gate_skipped_reason="no_shadow_data",
        promoted=False,
    )
    _write_week(shadow_dir, "2026-W47", challenger_wins=False, shadow_failed=True, promoted=False)
    _write_week(shadow_dir, "2026-W48", production_hit_rate=0.5)
    _write_week(shadow_dir, "2026-W49", challenger_wins=True, window_days=5, promoted=True)

    lines = shadow_weeks_lines(str(shadow_dir), "2026-11")

    assert lines[-3:] == [
        "",
        "月の週数: 5（比べていない週: 3）、challenger が勝った週: 1、昇格した週: 1",
        "",
    ]
    # 表の行は変えない
    assert _week_names(lines) == ["2026-W45", "2026-W46", "2026-W47", "2026-W48", "2026-W49"]


def test_short_window_win_is_not_counted_as_win(tmp_path):
    """窓が短く判定を据え置いた週の勝ちは、勝った週に数えず比べていない週に数える（#3540）。"""
    shadow_dir = tmp_path / "shadow"
    _write_week(shadow_dir, "2026-W50", challenger_wins=True, window_days=5, promoted=True)
    _write_week(
        shadow_dir,
        "2026-W51",
        challenger_wins=True,
        window_days=2,
        gate_skipped_reason="window_too_short: window_days_jp=2 < min_window_days=3 window_days=2",
        promoted=False,
    )

    lines = shadow_weeks_lines(str(shadow_dir), "2026-12")

    assert lines[-3:] == [
        "",
        "月の週数: 2（比べていない週: 1）、challenger が勝った週: 1、昇格した週: 1",
        "",
    ]
    # 表の行は変えない
    assert _week_names(lines) == ["2026-W50", "2026-W51"]


def test_no_shadow_dir_shows_no_data(tmp_path):
    lines = shadow_weeks_lines(str(tmp_path / "shadow"), "2026-11")

    assert lines == [_SECTION, "", _NO_DATA, ""]


def test_no_week_in_target_month_shows_no_data(tmp_path):
    shadow_dir = tmp_path / "shadow"
    _weeks(shadow_dir)

    assert shadow_weeks_lines(str(shadow_dir), "2026-09") == [_SECTION, "", _NO_DATA, ""]


def _week_names(lines: list[str]) -> list[str]:
    """表の行（見出しと区切りを除く）の週の欄を返す。"""
    return [
        line.split("|")[1].strip()
        for line in lines
        if line.startswith("| ") and line != _HEADER and not line.startswith("|---")
    ]


def test_week_monday_returns_none_for_unreadable_names():
    assert _week_monday("notes") is None
    # 2025 年は52週で、W53 は無い
    assert _week_monday("2025-W53") is None
    assert _week_monday("2026-W45") == date(2026, 11, 2)


def test_unreadable_week_names_are_skipped(tmp_path):
    shadow_dir = tmp_path / "shadow"
    _write_week(shadow_dir, "2026-W45", production_hit_rate=0.5)
    _write_week(shadow_dir, "2025-W53", production_hit_rate=0.6)
    # week の無い JSON は、read_json_reports がファイル名の notes を週に入れる
    (shadow_dir / "notes.json").write_text(
        json.dumps({"production_hit_rate": 0.7}), encoding="utf-8"
    )

    lines = shadow_weeks_lines(str(shadow_dir), "2026-11")

    assert _week_names(lines) == ["2026-W45"]
    assert "月の週数: 1（比べていない週: 1）、challenger が勝った週: 0、昇格した週: 0" in lines


def test_weeks_across_year_end_go_to_monday_month(tmp_path):
    shadow_dir = tmp_path / "shadow"
    # 2026-W53 は月曜が 2026-12-28、2027-W01 は月曜が 2027-01-04
    _write_week(shadow_dir, "2026-W53", production_hit_rate=0.5)
    _write_week(shadow_dir, "2027-W01", production_hit_rate=0.6)

    assert _week_names(shadow_weeks_lines(str(shadow_dir), "2026-12")) == ["2026-W53"]
    assert _week_names(shadow_weeks_lines(str(shadow_dir), "2027-01")) == ["2027-W01"]


def test_empty_skipped_reason_is_na(tmp_path):
    shadow_dir = tmp_path / "shadow"
    _write_week(
        shadow_dir,
        "2026-W46",
        production_hit_rate=0.5,
        challenger_wins=False,
        gate_skipped_reason="",
        promoted=False,
    )

    lines = shadow_weeks_lines(str(shadow_dir), "2026-11")

    assert _table_rows(lines) == [
        "| 2026-W46 | 50.00% | N/A | N/A | N/A | N/A | false | N/A | false |",
    ]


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


def test_report_appends_section_after_order_gate(tmp_path):
    _weeks(tmp_path / "accuracy" / "shadow")

    text = _report(tmp_path)
    lines = text.splitlines()

    assert text.index(_ORDER_GATE_SECTION) < text.index(_SECTION)
    assert len(_table_rows(lines)) == 3
    start = lines.index(_SECTION)
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
        len(lines),
    )
    section = [line for line in lines[start:end] if line.strip()]
    assert section[-1] == "月の週数: 3、challenger が勝った週: 1、昇格した週: 1"


def test_report_trend_ignores_new_section(tmp_path):
    _weeks(tmp_path / "accuracy" / "shadow")

    text = _report(tmp_path)
    without = _report(tmp_path / "empty")

    row = parse_monthly_report(text, "2026-11")
    assert row is not None
    assert row == parse_monthly_report(without, "2026-11")
    assert parse_monthly_market_rows(text, "2026-11") == parse_monthly_market_rows(
        without, "2026-11"
    )
