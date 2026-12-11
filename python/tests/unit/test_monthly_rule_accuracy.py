"""月次レポートの「ルールシグナルの的中率と基準（28日・5日先）」の節のテスト（#2616）"""

from __future__ import annotations

import json
from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.kpi import MonthlyKPI
from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
from src.reporting.monthly_report_trend import parse_monthly_market_rows, parse_monthly_report
from src.reporting.monthly_rule_accuracy import rule_accuracy_lines

_SECTION = "## ルールシグナルの的中率と基準（28日・5日先）"
_HEADER = "| ルール | 向き | n | 的中率 | 基準 | 差 | 平均の損益 |"
_NO_DATA = "ルールの採点データなし"
_PAPER_SECTION = "## 紙の売買の週の成績"
_DIFF_SUMMARY = {
    "tracked_count": 0,
    "comparable_count": 0,
    "avg_abs_price_diff": 0.0,
    "avg_abs_diff_ratio": 0.0,
    "avg_paper_slippage": 0.0,
    "avg_real_slippage": 0.0,
}


def _stats(n, hit, base, edge, ret):
    return {
        "n": n,
        "hit_rate": hit,
        "baseline_rate": base,
        "edge": edge,
        "mean_signed_return": ret,
    }


def _write_day(accuracy_dir, day: str, edge: float) -> None:
    """28d と all の窓を持つ1日のファイル。edge で日ごとの値を見分ける。"""
    accuracy_dir.mkdir(parents=True, exist_ok=True)
    window_28d = {
        "rules": {
            "bollinger_band": {
                "buy": {
                    "1": _stats(99, 0.9, 0.9, 0.9, 0.9),
                    "5": _stats(0, None, None, None, None),
                },
                "sell": {"5": _stats(480, 0.45, 0.488, edge, -0.0012)},
            },
            "macd_cross": {
                "buy": {"5": _stats(12, 0.5, None, None, 0.003)},
            },
        },
        "overall": {
            "buy": {"5": _stats(30, 0.6, 0.55, 0.05, 0.004)},
            "sell": {"5": _stats(569, 0.46, 0.487, -0.027, -0.001)},
        },
    }
    window_all = {
        "rules": {"rsi": {"buy": {"5": _stats(7, 0.1, 0.1, 0.1, 0.1)}}},
        "overall": {"buy": {"5": _stats(7, 0.1, 0.1, 0.1, 0.1)}},
    }
    report = {"market": "jp", "windows": {"28d": window_28d, "all": window_all}}
    (accuracy_dir / f"{day}.json").write_text(json.dumps(report), encoding="utf-8")


def _three_months(accuracy_dir) -> None:
    _write_day(accuracy_dir, "2026-10-31", -0.111)
    _write_day(accuracy_dir, "2026-11-10", -0.222)
    _write_day(accuracy_dir, "2026-11-30", -0.038)
    _write_day(accuracy_dir, "2026-12-01", -0.333)


def _table_rows(lines: list[str]) -> list[str]:
    return [line for line in lines if line.startswith("| ") and line not in (_HEADER,)]


def test_uses_latest_file_in_target_month_only(tmp_path):
    accuracy_dir = tmp_path / "rule_accuracy"
    _three_months(accuracy_dir)

    lines = rule_accuracy_lines(str(accuracy_dir), "2026-11")

    assert lines[0] == _SECTION
    assert "採点の日付: 2026-11-30（jp）" in lines
    text = "\n".join(lines)
    # 11-30 の edge だけが載り、11-10・10-31・12-01 の値は載らない
    assert "-3.80pt" in text
    assert "-22.20pt" not in text
    assert "-11.10pt" not in text
    assert "-33.30pt" not in text


def test_rows_are_28d_horizon5_overall_then_rules(tmp_path):
    accuracy_dir = tmp_path / "rule_accuracy"
    _three_months(accuracy_dir)

    lines = rule_accuracy_lines(str(accuracy_dir), "2026-11")

    assert _HEADER in lines
    assert _table_rows(lines) == [
        "| overall | buy | 30 | 60.00% | 55.00% | +5.00pt | 0.40% |",
        "| overall | sell | 569 | 46.00% | 48.70% | -2.70pt | -0.10% |",
        # n=0 の bollinger_band の buy の5日先と、1日先・all の窓の rsi は出ない
        "| bollinger_band | sell | 480 | 45.00% | 48.80% | -3.80pt | -0.12% |",
        # null の値は N/A
        "| macd_cross | buy | 12 | 50.00% | N/A | N/A | 0.30% |",
    ]
    assert lines[-1] == ""


def test_no_file_shows_no_data(tmp_path):
    lines = rule_accuracy_lines(str(tmp_path / "rule_accuracy"), "2026-11")

    assert lines == [_SECTION, "", _NO_DATA, ""]


def test_no_file_in_target_month_shows_no_data(tmp_path):
    accuracy_dir = tmp_path / "rule_accuracy"
    _three_months(accuracy_dir)

    lines = rule_accuracy_lines(str(accuracy_dir), "2026-09")

    assert lines == [_SECTION, "", _NO_DATA, ""]


def _write_raw(accuracy_dir, day: str, report: dict) -> None:
    accuracy_dir.mkdir(parents=True, exist_ok=True)
    (accuracy_dir / f"{day}.json").write_text(json.dumps(report), encoding="utf-8")


def test_file_in_month_without_positive_n_rows_shows_no_data(tmp_path):
    accuracy_dir = tmp_path / "rule_accuracy"
    window_28d = {
        "rules": {
            # 5日先が n=0
            "bollinger_band": {"buy": {"5": _stats(0, None, None, None, None)}},
            # 5日先の鍵が無い（1日先だけ n が1以上）
            "macd_cross": {"sell": {"1": _stats(40, 0.5, 0.5, 0.0, 0.001)}},
        },
        "overall": {
            "buy": {"5": _stats(0, None, None, None, None)},
            "sell": {"1": _stats(40, 0.5, 0.5, 0.0, 0.001)},
        },
    }
    # 28d 以外の窓の5日先に n が1以上の行があっても載らない
    window_all = {
        "rules": {"rsi": {"buy": {"5": _stats(7, 0.1, 0.1, 0.1, 0.1)}}},
        "overall": {"buy": {"5": _stats(7, 0.1, 0.1, 0.1, 0.1)}},
    }
    _write_raw(
        accuracy_dir,
        "2026-11-20",
        {"market": "jp", "windows": {"28d": window_28d, "all": window_all}},
    )

    lines = rule_accuracy_lines(str(accuracy_dir), "2026-11")

    assert lines == [_SECTION, "", "採点の日付: 2026-11-20（jp）", "", _NO_DATA, ""]


def test_file_without_market_shows_na_market(tmp_path):
    accuracy_dir = tmp_path / "rule_accuracy"
    window_28d = {
        "rules": {"bollinger_band": {"sell": {"5": _stats(480, 0.45, 0.488, -0.038, -0.0012)}}},
        "overall": {"sell": {"5": _stats(569, 0.46, 0.487, -0.027, -0.001)}},
    }
    _write_raw(accuracy_dir, "2026-11-30", {"windows": {"28d": window_28d}})

    lines = rule_accuracy_lines(str(accuracy_dir), "2026-11")

    # market の無いファイルは表の読み手が行を作らないため、日付の行の後は「データなし」になる
    assert lines == [_SECTION, "", "採点の日付: 2026-11-30（N/A）", "", _NO_DATA, ""]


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


def test_report_appends_section_after_paper_weeks(tmp_path):
    _three_months(tmp_path / "rule_accuracy")

    text = _report(tmp_path)
    lines = text.splitlines()

    assert text.index("## ドリフト状況") < text.index(_PAPER_SECTION) < text.index(_SECTION)
    assert lines[lines.index(_PAPER_SECTION) - 2] == "閾値超過銘柄数: 3"
    assert lines[lines.index(_SECTION) - 2] == "紙の週の成績データなし"
    assert "| bollinger_band | sell | 480 | 45.00% | 48.80% | -3.80pt | -0.12% |" in lines


def test_report_trend_ignores_new_section(tmp_path):
    _three_months(tmp_path / "rule_accuracy")

    text = _report(tmp_path)
    row = parse_monthly_report(text, "2026-11")
    market_rows = parse_monthly_market_rows(text, "2026-11")

    without = _report(tmp_path / "empty")
    assert row == parse_monthly_report(without, "2026-11")
    assert row is not None
    assert row["drift_symbol_count"] == "3"
    assert market_rows == parse_monthly_market_rows(without, "2026-11")
    assert market_rows is not None
    assert not any(r["market"] in ("overall", "bollinger_band") for r in market_rows)
