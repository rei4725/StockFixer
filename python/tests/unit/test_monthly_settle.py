"""月次レポートの「紙の約定の行き先」の節のテスト（#3479）"""

from __future__ import annotations

import json
from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.kpi import MonthlyKPI
from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
from src.reporting.monthly_report_trend import parse_monthly_market_rows, parse_monthly_report
from src.reporting.monthly_settle import SETTLE_SECTION, settle_lines

_INDEX_SECTION = "## 指数の流れの戦略のバックテスト"
_OPS_SECTION = "## 運用アラート"
_HEADER = "| last_outcome | 注文数 |"
_SEPARATOR = "|---|---|"
_NO_DATA = ["## 紙の約定の行き先", "", "データなし", ""]
_DIFF_SUMMARY = {
    "tracked_count": 0,
    "comparable_count": 0,
    "avg_abs_price_diff": 0.0,
    "avg_abs_diff_ratio": 0.0,
    "avg_paper_slippage": 0.0,
    "avg_real_slippage": 0.0,
}


def _order(order_id: str, outcome, symbol: str = "6753") -> dict:
    order: dict = {"order_id": order_id, "symbol": symbol, "side": 2, "reason": ""}
    if outcome is not None:
        order["outcome"] = outcome
    return order


def _write(record_dir, stem: str, orders, run_at: str | None = None) -> None:
    record_dir.mkdir(parents=True, exist_ok=True)
    payload: dict = {"date": stem[:10], "counts": {}, "orders": orders}
    if run_at is not None:
        payload["run_at_jst"] = run_at
    (record_dir / f"{stem}.json").write_text(json.dumps(payload), encoding="utf-8")


def _run_at(stem: str) -> str:
    return f"{stem[:10]}T{stem[11:13]}:{stem[13:15]}:{stem[15:17]}+09:00"


def _write_run(record_dir, stem: str, orders) -> None:
    _write(record_dir, stem, orders, _run_at(stem))


def test_section_name():
    assert SETTLE_SECTION == "## 紙の約定の行き先"


def test_held_then_filled_counts_once_as_filled(tmp_path):
    record_dir = tmp_path / "settle"
    _write_run(record_dir, "2026-12-16_090501_585609", [_order("a", "held_no_bar")])
    _write_run(record_dir, "2026-12-16_092501_880976", [_order("a", "filled")])

    assert settle_lines(str(record_dir), "2026-12") == [
        SETTLE_SECTION,
        "",
        _HEADER,
        _SEPARATOR,
        "| filled | 1 |",
        "",
        "月の注文数: 1（据え置きを経た注文: 1）",
        "",
    ]


def test_counts_by_last_outcome_sorted_by_count(tmp_path):
    record_dir = tmp_path / "settle"
    _write_run(
        record_dir,
        "2026-12-16_090501_585609",
        [
            _order("a", "expired"),
            _order("b", "filled"),
            _order("c", "filled"),
            _order("d", "rejected_cash"),
        ],
    )

    lines = settle_lines(str(record_dir), "2026-12")

    assert lines[4:7] == ["| filled | 2 |", "| expired | 1 |", "| rejected_cash | 1 |"]
    assert lines[8] == "月の注文数: 4（据え置きを経た注文: 0）"


def test_orders_outside_month_not_counted(tmp_path):
    record_dir = tmp_path / "settle"
    _write_run(record_dir, "2026-11-30_090501_000001", [_order("old", "filled")])
    # 11月に出て12月に終わった注文も、最初の回の月で数える
    _write_run(record_dir, "2026-11-30_092501_000001", [_order("carry", "held_no_bar")])
    _write_run(record_dir, "2026-12-01_090501_000001", [_order("carry", "filled")])
    _write_run(record_dir, "2026-12-01_090501_000002", [_order("new", "expired")])
    _write_run(record_dir, "2027-01-04_090501_000001", [_order("next", "filled")])

    lines = settle_lines(str(record_dir), "2026-12")

    assert lines[4:5] == ["| expired | 1 |"]
    assert lines[6] == "月の注文数: 1（据え置きを経た注文: 0）"


def test_missing_last_outcome_counted_as_null(tmp_path):
    record_dir = tmp_path / "settle"
    _write_run(record_dir, "2026-12-16_090501_585609", [_order("a", None), _order("b", "filled")])

    lines = settle_lines(str(record_dir), "2026-12")

    assert lines[4:6] == ["| filled | 1 |", "| null | 1 |"]
    assert lines[7] == "月の注文数: 2（据え置きを経た注文: 0）"


def test_missing_first_run_at_not_counted(tmp_path):
    record_dir = tmp_path / "settle"
    _write(record_dir, "2026-12-16_090501_585609", [_order("a", "filled")], None)

    assert settle_lines(str(record_dir), "2026-12") == _NO_DATA


def test_broken_file_skipped_and_section_shown(tmp_path):
    record_dir = tmp_path / "settle"
    _write_run(record_dir, "2026-12-16_090501_585609", [_order("a", "filled")])
    (record_dir / "2026-12-16_092501_880976.json").write_text("{broken", encoding="utf-8")

    lines = settle_lines(str(record_dir), "2026-12")

    assert lines[:5] == [SETTLE_SECTION, "", _HEADER, _SEPARATOR, "| filled | 1 |"]


def test_no_data_when_dir_missing_or_month_empty(tmp_path):
    assert settle_lines(str(tmp_path / "missing"), "2026-12") == _NO_DATA
    record_dir = tmp_path / "settle"
    record_dir.mkdir()
    assert settle_lines(str(record_dir), "2026-12") == _NO_DATA
    _write_run(record_dir, "2026-11-16_090501_585609", [_order("a", "filled")])
    assert settle_lines(str(record_dir), "2026-12") == _NO_DATA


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
    start = lines.index(SETTLE_SECTION)
    end = lines.index(_OPS_SECTION)
    return lines[:start] + lines[end:]


def test_report_places_section_between_index_strategies_and_ops_alerts(tmp_path):
    _write_run(tmp_path / "settle", "2026-12-16_090501_585609", [_order("a", "filled")])

    text = _report(tmp_path)

    assert text.index(_INDEX_SECTION) < text.index(SETTLE_SECTION) < text.index(_OPS_SECTION)
    assert "| filled | 1 |" in text


def test_report_other_lines_and_trend_unchanged(tmp_path):
    with_dir = tmp_path / "with"
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    _write_run(with_dir / "settle", "2026-12-16_090501_585609", [_order("a", "filled")])

    text = _report(with_dir)
    without = _report(empty_dir)

    assert "| filled | 1 |" not in without
    # 生成日時の行（3行目）だけは回ごとに変わるので比べない
    assert _without_section(text)[:2] == _without_section(without)[:2]
    assert _without_section(text)[3:] == _without_section(without)[3:]
    row = parse_monthly_report(text, "2026-12")
    assert row is not None
    assert row == parse_monthly_report(without, "2026-12")
    assert parse_monthly_market_rows(text, "2026-12") == parse_monthly_market_rows(
        without, "2026-12"
    )
