"""月次レポートの「運用アラート」の節のテスト（#3303）"""

from __future__ import annotations

import json
from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.kpi import MonthlyKPI
from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
from src.reporting.monthly_ops_alerts import ops_alerts_lines
from src.reporting.monthly_report_trend import parse_monthly_market_rows, parse_monthly_report

_SECTION = "## 運用アラート"
_REGIME_SECTION = "## 紙のレジームレバレッジ戦略"
_NO_DATA = "運用アラートの記録データなし"
_DAYS_HEADER = "| 記録の日数 | dispatch ごとの日数 |"
_DAYS_SEPARATOR = "|---|---|"
_RULE_HEADER = "| ルール | 発動した日数 | 最大の連続回数 | threshold |"
_RULE_SEPARATOR = "|---|---|---|---|"
_DIFF_SUMMARY = {
    "tracked_count": 0,
    "comparable_count": 0,
    "avg_abs_price_diff": 0.0,
    "avg_abs_diff_ratio": 0.0,
    "avg_paper_slippage": 0.0,
    "avg_real_slippage": 0.0,
}


def _rule(rule_id: str, triggered, count, threshold) -> dict:
    return {
        "rule_id": rule_id,
        "triggered": triggered,
        "consecutive_count": count,
        "threshold": threshold,
    }


def _write(record_dir, date: str, dispatch, rules) -> None:
    record_dir.mkdir(parents=True, exist_ok=True)
    record: dict = {"dispatch": dispatch}
    if rules is not None:
        record["rules"] = rules
        record["triggered_rule_ids"] = [r["rule_id"] for r in rules if r["triggered"] is True]
    (record_dir / f"{date}.json").write_text(json.dumps(record), encoding="utf-8")


def _setup(record_dir) -> None:
    # 前の月と次の月の記録は数えない
    _write(record_dir, "2026-11-30", "sent", [_rule("NF-303-5", True, 9, 1)])
    _write(record_dir, "2027-01-01", "failed", [_rule("NF-303-5", True, 9, 1)])
    _write(
        record_dir,
        "2026-12-09",
        "sent",
        [_rule("NF-303-1", False, 0, 3), _rule("NF-303-5", True, 1, 1)],
    )
    _write(
        record_dir,
        "2026-12-10",
        "sent",
        [_rule("NF-303-1", False, 1, 3), _rule("NF-303-5", True, 2, 1)],
    )
    _write(
        record_dir,
        "2026-12-11",
        "not_sent",
        [_rule("NF-303-1", False, 0, 3), _rule("NF-303-5", False, 0, 1)],
    )
    # 12-12 は rules の無い記録で dispatch も null。日数には入るが、ほかの数には数えない
    _write(record_dir, "2026-12-12", None, None)
    # 12-13 は値が null のルール。発動・連続回数・threshold のどれにも数えない
    _write(record_dir, "2026-12-13", "not_sent", [_rule("NF-303-5", None, None, None)])
    _write(
        record_dir,
        "2026-12-14",
        "sent",
        [_rule("NF-303-1", False, 0, 3), _rule("NF-303-5", True, 3, 1)],
    )


def test_lines_count_within_month(tmp_path):
    record_dir = tmp_path / "ops_alerts"
    _setup(record_dir)

    lines = ops_alerts_lines(str(record_dir), "2026-12")

    # 日数 6（12-09〜12-14）。dispatch は出た順に sent 3・not_sent 2（null は数えない）
    # NF-303-5 は 09・10・14 の3日発動、連続回数の最大 3（前の月の 9 は数えない）
    assert lines == [
        _SECTION,
        "",
        _DAYS_HEADER,
        _DAYS_SEPARATOR,
        "| 6 | sent 3, not_sent 2 |",
        "",
        _RULE_HEADER,
        _RULE_SEPARATOR,
        "| NF-303-1 | 0 | 1 | 3 |",
        "| NF-303-2 | 0 | - | - |",
        "| NF-303-3 | 0 | - | - |",
        "| NF-303-4 | 0 | - | - |",
        "| NF-303-5 | 3 | 3 | 1 |",
        "",
    ]


def test_lines_extra_rule_and_all_null(tmp_path):
    record_dir = tmp_path / "ops_alerts"
    _write(record_dir, "2026-12-01", None, [_rule("NF-999", True, 2, 2)])
    _write(record_dir, "2026-12-02", None, None)

    lines = ops_alerts_lines(str(record_dir), "2026-12")

    assert lines[4] == "| 2 | - |"
    assert lines[-2] == "| NF-999 | 1 | 2 | 2 |"


def test_lines_no_data_when_no_records(tmp_path):
    lines = ops_alerts_lines(str(tmp_path / "ops_alerts"), "2026-12")

    assert lines == [_SECTION, "", _NO_DATA, ""]


def test_lines_no_data_when_month_has_no_records(tmp_path):
    record_dir = tmp_path / "ops_alerts"
    _setup(record_dir)

    assert ops_alerts_lines(str(record_dir), "2026-10") == [_SECTION, "", _NO_DATA, ""]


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


def test_report_appends_section_at_end(tmp_path):
    _setup(tmp_path / "ops_alerts")

    text = _report(tmp_path)
    lines = text.splitlines()

    assert text.index(_REGIME_SECTION) < text.index(_SECTION)
    start = lines.index(_SECTION)
    # 運用アラートの節は、次の「## 」の節の手前まで
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    section = [line for line in lines[start:end] if line.strip()]
    assert section[0] == _SECTION
    assert section[-1] == "| NF-303-5 | 3 | 3 | 1 |"


def test_report_trend_ignores_new_section(tmp_path):
    _setup(tmp_path / "ops_alerts")

    text = _report(tmp_path)
    without = _report(tmp_path / "empty")

    assert _SECTION in text
    row = parse_monthly_report(text, "2026-12")
    assert row is not None
    assert row == parse_monthly_report(without, "2026-12")
    assert parse_monthly_market_rows(text, "2026-12") == parse_monthly_market_rows(
        without, "2026-12"
    )
