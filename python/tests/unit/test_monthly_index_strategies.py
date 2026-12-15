"""月次レポートの「指数の流れの戦略のバックテスト」の節のテスト（#3347）"""

from __future__ import annotations

import json
from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.kpi import MonthlyKPI
from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
from src.reporting.monthly_index_strategies import index_strategies_lines
from src.reporting.monthly_report_trend import parse_monthly_market_rows, parse_monthly_report

_SECTION = "## 指数の流れの戦略のバックテスト"
_REGIME_SECTION = "## 紙のレジームレバレッジ戦略"
_OPS_SECTION = "## 運用アラート"
_HEADER = (
    "| strategy | cagr | max_drawdown | max_recovery_days | calmar | peak | trough | recovered |"
)
_DIFF_SUMMARY = {
    "tracked_count": 0,
    "comparable_count": 0,
    "avg_abs_price_diff": 0.0,
    "avg_abs_diff_ratio": 0.0,
    "avg_paper_slippage": 0.0,
    "avg_real_slippage": 0.0,
}


def _content(cagr: float, end: str) -> dict:
    return {
        "period": {"start": "2006-01-03", "end": end},
        "strategies": {
            "regime": {
                "cagr": cagr,
                "max_drawdown": -0.25,
                "max_recovery_days": 300,
                "calmar": 0.5,
            },
            "buy_and_hold_spy": {
                "cagr": 0.09,
                "max_drawdown": -0.55,
                "max_recovery_days": 1200,
                "calmar": 0.16,
            },
        },
        "max_drawdown_period": {
            "regime": {"peak": "2007-10-09", "trough": "2009-03-09", "recovered": "2010-01-04"},
        },
    }


def _write(result_dir, name: str, content) -> None:
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")


def test_lines_pick_latest_file_on_or_before_month_end(tmp_path):
    result_dir = tmp_path / "index_strategies"
    _write(result_dir, "2026-11-07", _content(0.11, "2026-11-06"))
    _write(result_dir, "2026-11-30", _content(0.12, "2026-11-28"))
    _write(result_dir, "2026-12-01", _content(0.99, "2026-11-30"))

    lines = index_strategies_lines(str(result_dir), "2026-11")

    assert lines == [
        _SECTION,
        "",
        "結果のファイル: 2026-11-30（期間 2006-01-03〜2026-11-28）",
        "",
        _HEADER,
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        "| regime | 0.12 | -0.25 | 300 | 0.5 | 2007-10-09 | 2009-03-09 | 2010-01-04 |",
        "| buy_and_hold_spy | 0.09 | -0.55 | 1200 | 0.16 | null | null | null |",
        "",
    ]


def test_lines_no_data_when_dir_is_none():
    assert index_strategies_lines(None, "2026-12") == [_SECTION, "", "データなし", ""]


def test_lines_no_data_when_no_file_on_or_before_month_end(tmp_path):
    result_dir = tmp_path / "index_strategies"
    _write(result_dir, "2026-12-01", _content(0.12, "2026-11-30"))

    assert index_strategies_lines(str(result_dir), "2026-11") == [_SECTION, "", "データなし", ""]
    assert index_strategies_lines(str(tmp_path / "missing"), "2026-11") == [
        _SECTION,
        "",
        "データなし",
        "",
    ]


def test_lines_failed_when_content_is_not_dict(tmp_path):
    result_dir = tmp_path / "index_strategies"
    _write(result_dir, "2026-11-30", [1, 2])

    with patch("src.reporting.monthly_index_strategies.logger") as logger:
        lines = index_strategies_lines(str(result_dir), "2026-11")

    assert lines == [_SECTION, "", "取得失敗", ""]
    logger.error.assert_called_once()


def test_lines_failed_when_json_is_broken(tmp_path):
    result_dir = tmp_path / "index_strategies"
    result_dir.mkdir(parents=True)
    (result_dir / "2026-11-30.json").write_text("{broken", encoding="utf-8")

    with patch("src.reporting.monthly_index_strategies.logger") as logger:
        lines = index_strategies_lines(str(result_dir), "2026-11")

    assert lines == [_SECTION, "", "取得失敗", ""]
    logger.error.assert_called_once()


def _report(tmp_path, result_dir=None) -> str:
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
        path = save_monthly_report_to_file(
            summary, analytics=analytics, index_strategies_dir=result_dir
        )
    return open(path, encoding="utf-8").read()


def _without_section(text: str) -> list[str]:
    lines = text.splitlines()
    start = lines.index(_SECTION)
    end = lines.index(_OPS_SECTION)
    return lines[:start] + lines[end:]


def test_report_places_section_between_regime_and_ops_alerts(tmp_path):
    result_dir = tmp_path / "index_strategies"
    _write(result_dir, "2026-12-05", _content(0.12, "2026-12-04"))

    text = _report(tmp_path, str(result_dir))

    assert text.index(_REGIME_SECTION) < text.index(_SECTION) < text.index(_OPS_SECTION)
    assert "| regime | 0.12 | -0.25 | 300 | 0.5 | 2007-10-09 | 2009-03-09 | 2010-01-04 |" in text


def test_report_saved_when_file_is_broken(tmp_path):
    result_dir = tmp_path / "index_strategies"
    result_dir.mkdir(parents=True)
    (result_dir / "2026-12-05.json").write_text("{broken", encoding="utf-8")

    with patch("src.reporting.monthly_index_strategies.logger") as logger:
        text = _report(tmp_path, str(result_dir))

    lines = text.splitlines()
    start = lines.index(_SECTION)
    assert lines[start + 2] == "取得失敗"
    logger.error.assert_called_once()


def test_report_other_text_and_trend_unchanged(tmp_path):
    result_dir = tmp_path / "index_strategies"
    _write(result_dir, "2026-12-05", _content(0.12, "2026-12-04"))

    text = _report(tmp_path, str(result_dir))
    without = _report(tmp_path, None)

    # 生成日時の行（3行目）だけは回ごとに変わるので比べない
    assert _without_section(text)[:2] == _without_section(without)[:2]
    assert _without_section(text)[3:] == _without_section(without)[3:]
    row = parse_monthly_report(text, "2026-12")
    assert row is not None
    assert row == parse_monthly_report(without, "2026-12")
    assert parse_monthly_market_rows(text, "2026-12") == parse_monthly_market_rows(
        without, "2026-12"
    )
