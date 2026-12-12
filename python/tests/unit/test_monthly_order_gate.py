"""月次レポートの「発注の門」の節のテスト（#2753）"""

from __future__ import annotations

import json
from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.kpi import MonthlyKPI
from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
from src.reporting.monthly_order_gate import order_gate_lines
from src.reporting.monthly_report_trend import parse_monthly_market_rows, parse_monthly_report

_SECTION = "## 発注の門"
_HEADER = (
    "| 道 | 記録の日数 | 新規買いの数 | 相関の門で止めた日数 "
    "| リスクの門で止めた日数 | 予想が古かった日数 |"
)
_NO_DATA = "発注の記録データなし"
_RULE_SECTION = "## ルールシグナルの的中率と基準（28日・5日先）"
# 相関の門が新規の候補を止めた日の skip_reasons（#3130）
_CORR_SKIP = {"correlation_gate": 1}
_DIFF_SUMMARY = {
    "tracked_count": 0,
    "comparable_count": 0,
    "avg_abs_price_diff": 0.0,
    "avg_abs_diff_ratio": 0.0,
    "avg_paper_slippage": 0.0,
    "avg_real_slippage": 0.0,
}


def _write(dir_path, day: str, record: dict) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    (dir_path / f"{day}.json").write_text(json.dumps({"date": day, **record}), encoding="utf-8")


def _morning(orders_dir, day: str, **record) -> None:
    _write(orders_dir, day, {"mode": "paper", **record})


def _rule(orders_dir, day: str, **record) -> None:
    _write(orders_dir / "rule", day, {"mode": "paper", **record})


def _setup(orders_dir) -> None:
    # 前の月と次の月の記録は数えない
    _morning(
        orders_dir,
        "2026-10-31",
        buy_orders=9,
        correlation_blocked=True,
        skip_reasons=_CORR_SKIP,
    )
    _morning(orders_dir, "2026-12-01", buy_orders=9, trading_stopped=True)
    _rule(
        orders_dir,
        "2026-10-30",
        buy_orders=9,
        correlation_gate_allowed=False,
        skip_reasons=_CORR_SKIP,
    )
    # 8:50: 3日。相関の門 2日、リスクの門 1日、予想が古い 1日。欠けは数えない
    # 相関の門は skip_reasons の correlation_gate で数える（#3130）
    _morning(
        orders_dir,
        "2026-11-04",
        buy_orders=2,
        correlation_blocked=False,
        trading_stopped=False,
        stale_prediction_reason=None,
    )
    _morning(
        orders_dir,
        "2026-11-05",
        buy_orders=0,
        correlation_blocked=True,
        trading_stopped=True,
        stale_prediction_reason="predictions are old",
        skip_reasons=_CORR_SKIP,
    )
    _morning(
        orders_dir,
        "2026-11-06",
        buy_orders=None,
        correlation_blocked=True,
        skip_reasons=_CORR_SKIP,
    )
    _morning(orders_dir, "2026-11-07", correlation_blocked=None, trading_stopped=None)
    # 16:30: 2日。相関の門 1日、リスクの門 1日
    _rule(
        orders_dir,
        "2026-11-04",
        buy_orders=1,
        correlation_gate_allowed=False,
        risk_gate_allowed=True,
        skip_reasons=_CORR_SKIP,
    )
    _rule(
        orders_dir,
        "2026-11-05",
        buy_orders=3,
        correlation_gate_allowed=True,
        risk_gate_allowed=False,
    )
    _rule(orders_dir, "2026-11-06", correlation_gate_allowed=None)


def test_lines_count_per_route_within_month(tmp_path):
    orders_dir = tmp_path / "orders"
    _setup(orders_dir)

    lines = order_gate_lines(str(orders_dir), "2026-11")

    assert lines == [
        _SECTION,
        "",
        _HEADER,
        "|---|---|---|---|---|---|",
        "| 0850 | 4 | 2 | 2 | 1 | 1 |",
        "| 1630 | 3 | 4 | 1 | 1 | 0 |",
        "",
    ]


def test_lines_only_route_with_records(tmp_path):
    orders_dir = tmp_path / "orders"
    _rule(
        orders_dir,
        "2026-11-10",
        buy_orders=1,
        correlation_gate_allowed=False,
        skip_reasons=_CORR_SKIP,
    )

    lines = order_gate_lines(str(orders_dir), "2026-11")

    assert lines[4:] == ["| 1630 | 1 | 1 | 1 | 0 | 0 |", ""]


def test_lines_count_max_positions_morning_as_risk_gate(tmp_path):
    # 保有の上限の不合格は stop_active が False で trading_stopped は false のまま（#3115）
    orders_dir = tmp_path / "orders"
    _morning(
        orders_dir,
        "2026-11-10",
        buy_orders=0,
        trading_stopped=False,
        reason_code="max_positions",
    )
    _rule(orders_dir, "2026-11-10", buy_orders=0, risk_gate_allowed=False)

    lines = order_gate_lines(str(orders_dir), "2026-11")

    assert lines[4:] == [
        "| 0850 | 1 | 0 | 0 | 1 | 0 |",
        "| 1630 | 1 | 0 | 0 | 1 | 0 |",
        "",
    ]


def test_lines_count_risk_reason_codes_and_skip_unevaluated(tmp_path):
    # reason_code が文字の朝を数え、null の朝と鍵の無い古い記録は数えない（#3115）
    orders_dir = tmp_path / "orders"
    _morning(orders_dir, "2026-11-02", trading_stopped=True, reason_code="daily_loss_limit")
    _morning(orders_dir, "2026-11-03", trading_stopped=True, reason_code="consecutive_losses")
    _morning(
        orders_dir,
        "2026-11-04",
        trading_stopped=False,
        reason_code="daily_loss_source_unavailable",
    )
    # 評価しなかった朝: 例外で落ちた朝・トークンが取れない朝は reason_code が null
    _morning(
        orders_dir,
        "2026-11-05",
        trading_stopped=False,
        reason_code=None,
        entry_error="boom",
    )
    _morning(
        orders_dir,
        "2026-11-06",
        trading_stopped=False,
        reason_code=None,
        token_error="no token",
    )
    _morning(orders_dir, "2026-11-09", trading_stopped=False, reason_code=None)
    # 鍵の無い古い記録
    _morning(orders_dir, "2026-11-10", buy_orders=1)
    _morning(orders_dir, "2026-11-11", trading_stopped=False)

    lines = order_gate_lines(str(orders_dir), "2026-11")

    assert lines[4:] == ["| 0850 | 8 | 1 | 0 | 3 | 0 |", ""]


def test_lines_count_correlation_days_only_when_gate_stopped_buys(tmp_path):
    # 相関の門の日数は skip_reasons の correlation_gate が1以上の朝・日だけを数える（#3130）
    orders_dir = tmp_path / "orders"
    # 評価したが新規の候補が無く、何も止めなかった朝
    _morning(orders_dir, "2026-11-02", correlation_blocked=True, skip_reasons={})
    # リスクのゲートで先に止めた朝。相関の門は評価したが、飛ばした理由はリスクの門だけ
    _morning(
        orders_dir,
        "2026-11-03",
        correlation_blocked=True,
        trading_stopped=True,
        reason_code="consecutive_losses",
        skip_reasons={"risk_gate": 3},
    )
    # 相関の門が新規の候補を止めた朝
    _morning(
        orders_dir,
        "2026-11-04",
        correlation_blocked=True,
        skip_reasons={"correlation_gate": 2, "risk_gate": 0},
    )
    # skip_reasons が null・鍵の無い記録は数えない
    _morning(orders_dir, "2026-11-05", correlation_blocked=True, skip_reasons=None)
    _morning(orders_dir, "2026-11-06", correlation_blocked=True)
    # 16:30: 相関の門が候補を止めた日だけを数える
    _rule(
        orders_dir,
        "2026-11-04",
        correlation_gate_allowed=False,
        skip_reasons={"correlation_gate": 1},
    )
    _rule(orders_dir, "2026-11-05", correlation_gate_allowed=False, skip_reasons={})
    _rule(orders_dir, "2026-11-06", correlation_gate_allowed=False, skip_reasons=None)
    _rule(orders_dir, "2026-11-09", risk_gate_allowed=False, skip_reasons={"risk_gate": 2})

    lines = order_gate_lines(str(orders_dir), "2026-11")

    assert lines[4:] == [
        "| 0850 | 5 | 0 | 1 | 1 | 0 |",
        "| 1630 | 4 | 0 | 1 | 1 | 0 |",
        "",
    ]


def test_lines_count_no_correlation_days_without_skip_column(tmp_path):
    # どの記録にも correlation_gate の鍵が無い月は 0 日
    orders_dir = tmp_path / "orders"
    _morning(orders_dir, "2026-11-02", correlation_blocked=True, skip_reasons={})
    _rule(orders_dir, "2026-11-02", correlation_gate_allowed=False)

    lines = order_gate_lines(str(orders_dir), "2026-11")

    assert lines[4:] == [
        "| 0850 | 1 | 0 | 0 | 0 | 0 |",
        "| 1630 | 1 | 0 | 0 | 0 | 0 |",
        "",
    ]


def test_lines_no_data_when_no_records(tmp_path):
    assert order_gate_lines(str(tmp_path / "orders"), "2026-11") == [_SECTION, "", _NO_DATA, ""]


def test_lines_no_data_when_month_has_no_records(tmp_path):
    orders_dir = tmp_path / "orders"
    _setup(orders_dir)

    assert order_gate_lines(str(orders_dir), "2026-09") == [_SECTION, "", _NO_DATA, ""]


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


def test_report_appends_section_last(tmp_path):
    _setup(tmp_path / "orders")

    text = _report(tmp_path)
    lines = text.splitlines()

    assert text.index(_RULE_SECTION) < text.index(_SECTION)
    assert lines[lines.index(_SECTION) - 2] == "ルールの採点データなし"
    start = lines.index(_SECTION)
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
        len(lines),
    )
    section = [line for line in lines[start:end] if line.strip()]
    assert section[-1] == "| 1630 | 3 | 4 | 1 | 1 | 0 |"


def test_report_trend_ignores_new_section(tmp_path):
    _setup(tmp_path / "orders")

    text = _report(tmp_path)
    without = _report(tmp_path / "empty")

    row = parse_monthly_report(text, "2026-11")
    assert row is not None
    assert row == parse_monthly_report(without, "2026-11")
    assert parse_monthly_market_rows(text, "2026-11") == parse_monthly_market_rows(
        without, "2026-11"
    )
