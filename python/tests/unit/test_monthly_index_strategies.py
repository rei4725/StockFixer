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


_PARAMS = {"lev_ratio": 0.8, "regime_leverage": 2.0, "atr_mult": 3.0}
_SWEEP = [
    {
        "leverage": 1.0,
        "regime": {"cagr": 0.1, "max_drawdown": -0.2, "calmar": 0.5, "max_recovery_days": 200},
        "regime_atr_stop": {
            "cagr": 0.09,
            "max_drawdown": -0.18,
            "calmar": 0.5,
            "max_recovery_days": 180,
        },
    },
    {
        "leverage": 2.0,
        "regime": {"cagr": 0.18, "max_drawdown": -0.4, "calmar": 0.45, "max_recovery_days": 400},
        "regime_atr_stop": {
            "cagr": 0.16,
            "max_drawdown": -0.35,
            "calmar": 0.46,
            "max_recovery_days": 350,
        },
    },
]
_PARAMS_LINE = "計算の値: lev_ratio=0.8, regime_leverage=2.0, atr_mult=3.0"
_LEVERAGE_TITLE = "レバレッジごとの regime の成績:"
_LEVERAGE_ROWS = [
    "| leverage | regime_cagr | regime_max_drawdown | regime_calmar | regime_max_recovery_days"
    " | regime_atr_stop_cagr | regime_atr_stop_max_drawdown | regime_atr_stop_calmar"
    " | regime_atr_stop_max_recovery_days |",
    "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    # 表の整形（format_index_strategies_markdown）は 1.0 を 1 と出す。値はそのまま
    "| 1 | 0.1 | -0.2 | 0.5 | 200 | 0.09 | -0.18 | 0.5 | 180 |",
    "| 2 | 0.18 | -0.4 | 0.45 | 400 | 0.16 | -0.35 | 0.46 | 350 |",
]
_STRATEGY_ROWS = [
    _HEADER,
    "| --- | --- | --- | --- | --- | --- | --- | --- |",
    "| regime | 0.12 | -0.25 | 300 | 0.5 | 2007-10-09 | 2009-03-09 | 2010-01-04 |",
    "| buy_and_hold_spy | 0.09 | -0.55 | 1200 | 0.16 | null | null | null |",
]
# 版を残す前の結果（code_version の無いファイル）の頭の行（#3933）
_NO_VERSION = "、コードの版: 版の記録なし（版を残す前のコードの結果）"
_FILE_LINE = "結果のファイル: 2026-11-30（期間 2006-01-03〜2026-11-28）" + _NO_VERSION


def _full_content(cagr: float, end: str, params: bool = True, sweep: bool = True) -> dict:
    content = _content(cagr, end)
    if params:
        content["params"] = dict(_PARAMS)
    if sweep:
        content["regime_leverage_sweep"] = list(_SWEEP)
    return content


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
        _FILE_LINE,
        "",
        _HEADER,
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        "| regime | 0.12 | -0.25 | 300 | 0.5 | 2007-10-09 | 2009-03-09 | 2010-01-04 |",
        "| buy_and_hold_spy | 0.09 | -0.55 | 1200 | 0.16 | null | null | null |",
        "",
    ]


def test_lines_add_params_and_leverage_table(tmp_path):
    result_dir = tmp_path / "index_strategies"
    _write(result_dir, "2026-11-30", _full_content(0.12, "2026-11-28"))

    lines = index_strategies_lines(str(result_dir), "2026-11")

    assert lines == [
        _SECTION,
        "",
        _FILE_LINE,
        _PARAMS_LINE,
        "",
        *_STRATEGY_ROWS,
        "",
        _LEVERAGE_TITLE,
        "",
        *_LEVERAGE_ROWS,
        "",
    ]


def test_lines_add_only_params_when_sweep_is_missing(tmp_path):
    result_dir = tmp_path / "index_strategies"
    _write(result_dir, "2026-11-30", _full_content(0.12, "2026-11-28", sweep=False))

    lines = index_strategies_lines(str(result_dir), "2026-11")

    assert lines == [_SECTION, "", _FILE_LINE, _PARAMS_LINE, "", *_STRATEGY_ROWS, ""]


def test_lines_add_only_leverage_table_when_params_is_missing(tmp_path):
    result_dir = tmp_path / "index_strategies"
    _write(result_dir, "2026-11-30", _full_content(0.12, "2026-11-28", params=False))

    lines = index_strategies_lines(str(result_dir), "2026-11")

    assert lines == [
        _SECTION,
        "",
        _FILE_LINE,
        "",
        *_STRATEGY_ROWS,
        "",
        _LEVERAGE_TITLE,
        "",
        *_LEVERAGE_ROWS,
        "",
    ]


def test_lines_add_nothing_when_params_and_sweep_are_missing(tmp_path):
    result_dir = tmp_path / "index_strategies"
    _write(result_dir, "2026-11-30", _full_content(0.12, "2026-11-28", params=False, sweep=False))

    lines = index_strategies_lines(str(result_dir), "2026-11")

    assert _PARAMS_LINE not in lines
    assert _LEVERAGE_TITLE not in lines
    assert lines == [_SECTION, "", _FILE_LINE, "", *_STRATEGY_ROWS, ""]


def test_lines_add_nothing_when_params_and_sweep_are_empty(tmp_path):
    result_dir = tmp_path / "index_strategies"
    content = _content(0.12, "2026-11-28")
    content["params"] = {}
    content["regime_leverage_sweep"] = []
    _write(result_dir, "2026-11-30", content)

    lines = index_strategies_lines(str(result_dir), "2026-11")

    assert lines == [_SECTION, "", _FILE_LINE, "", *_STRATEGY_ROWS, ""]


_ALLOCATION_SWEEP = [
    {
        "lev_ratio": 0.5,
        "rebalance_days": 20,
        "cagr": 0.11,
        "max_drawdown": -0.22,
        "calmar": 0.5,
        "max_recovery_days": 210,
    },
    {
        "lev_ratio": 0.8,
        "rebalance_days": 20,
        "cagr": 0.15,
        "max_drawdown": -0.36,
        "calmar": 0.42,
        "max_recovery_days": 380,
    },
]
_YEARLY_RETURNS = {
    "allocation": {"2024": 0.3, "2025": -0.12},
    "regime": {"2024": 0.25, "2025": -0.05},
    "regime_atr_stop": {"2024": 0.22, "2025": -0.04},
    "buy_and_hold_qqq": {"2024": 0.27, "2025": -0.08},
    "buy_and_hold_spy": {"2024": 0.24, "2025": 0.06},
}
_ALLOCATION_TITLE = "TQQQ の割合ごとの成績:"
_ALLOCATION_ROWS = [
    "| lev_ratio | rebalance_days | cagr | max_drawdown | calmar | max_recovery_days |",
    "| --- | --- | --- | --- | --- | --- |",
    "| 0.5 | 20 | 0.11 | -0.22 | 0.5 | 210 |",
    "| 0.8 | 20 | 0.15 | -0.36 | 0.42 | 380 |",
]
_YEARLY_TITLE = "暦の年ごとの騰落:"
_YEARLY_ROWS = [
    "| year | allocation | regime | regime_atr_stop | buy_and_hold_qqq | buy_and_hold_spy |",
    "| --- | --- | --- | --- | --- | --- |",
    "| 2024 | 0.3 | 0.25 | 0.22 | 0.27 | 0.24 |",
    "| 2025 | -0.12 | -0.05 | -0.04 | -0.08 | 0.06 |",
]


def _content_with_tables(allocation: bool, yearly: bool) -> dict:
    content = _full_content(0.12, "2026-11-28")
    if allocation:
        content["allocation_ratio_sweep"] = list(_ALLOCATION_SWEEP)
    if yearly:
        content["yearly_returns"] = dict(_YEARLY_RETURNS)
    return content


_HEAD_WITH_LEVERAGE = [
    _SECTION,
    "",
    _FILE_LINE,
    _PARAMS_LINE,
    "",
    *_STRATEGY_ROWS,
    "",
    _LEVERAGE_TITLE,
    "",
    *_LEVERAGE_ROWS,
    "",
]


def test_lines_add_allocation_and_yearly_tables_after_leverage(tmp_path):
    result_dir = tmp_path / "index_strategies"
    _write(result_dir, "2026-11-30", _content_with_tables(allocation=True, yearly=True))

    lines = index_strategies_lines(str(result_dir), "2026-11")

    assert lines == [
        *_HEAD_WITH_LEVERAGE,
        _ALLOCATION_TITLE,
        "",
        *_ALLOCATION_ROWS,
        "",
        _YEARLY_TITLE,
        "",
        *_YEARLY_ROWS,
        "",
    ]


def test_lines_add_only_allocation_table_when_yearly_is_missing(tmp_path):
    result_dir = tmp_path / "index_strategies"
    _write(result_dir, "2026-11-30", _content_with_tables(allocation=True, yearly=False))

    lines = index_strategies_lines(str(result_dir), "2026-11")

    assert lines == [*_HEAD_WITH_LEVERAGE, _ALLOCATION_TITLE, "", *_ALLOCATION_ROWS, ""]


def test_lines_add_only_yearly_table_when_allocation_is_missing(tmp_path):
    result_dir = tmp_path / "index_strategies"
    _write(result_dir, "2026-11-30", _content_with_tables(allocation=False, yearly=True))

    lines = index_strategies_lines(str(result_dir), "2026-11")

    assert lines == [*_HEAD_WITH_LEVERAGE, _YEARLY_TITLE, "", *_YEARLY_ROWS, ""]


def test_lines_add_no_allocation_or_yearly_table_when_empty(tmp_path):
    result_dir = tmp_path / "index_strategies"
    content = _full_content(0.12, "2026-11-28")
    content["allocation_ratio_sweep"] = []
    content["yearly_returns"] = {}
    _write(result_dir, "2026-11-30", content)

    lines = index_strategies_lines(str(result_dir), "2026-11")

    assert _ALLOCATION_TITLE not in lines
    assert _YEARLY_TITLE not in lines
    assert lines == _HEAD_WITH_LEVERAGE


def test_report_with_allocation_and_yearly_keeps_trend_unchanged(tmp_path):
    result_dir = tmp_path / "index_strategies"
    content = _content_with_tables(allocation=True, yearly=True)
    content["period"]["end"] = "2026-12-04"
    _write(result_dir, "2026-12-05", content)

    text = _report(tmp_path, str(result_dir))
    without = _report(tmp_path, None)

    assert _ALLOCATION_TITLE in text
    assert _YEARLY_TITLE in text
    assert _without_section(text)[:2] == _without_section(without)[:2]
    assert _without_section(text)[3:] == _without_section(without)[3:]
    assert parse_monthly_report(text, "2026-12") == parse_monthly_report(without, "2026-12")
    assert parse_monthly_market_rows(text, "2026-12") == parse_monthly_market_rows(
        without, "2026-12"
    )


def test_lines_show_code_version_in_head_line(tmp_path):
    result_dir = tmp_path / "index_strategies"
    content = _content(0.12, "2026-11-28")
    content["code_version"] = "3a1f9c0e"
    _write(result_dir, "2026-11-30", content)

    lines = index_strategies_lines(str(result_dir), "2026-11")

    assert lines[2] == (
        "結果のファイル: 2026-11-30（期間 2006-01-03〜2026-11-28）、コードの版: 3a1f9c0e"
    )
    assert lines[3:] == ["", *_STRATEGY_ROWS, ""]


def test_lines_say_no_code_version_record_for_old_file(tmp_path):
    result_dir = tmp_path / "index_strategies"
    _write(result_dir, "2026-11-30", _content(0.12, "2026-11-28"))

    lines = index_strategies_lines(str(result_dir), "2026-11")

    assert lines[2] == _FILE_LINE
    assert lines[2].endswith(_NO_VERSION)
    assert sum(_NO_VERSION in line for line in lines) == 1


def test_lines_say_no_code_version_record_when_version_is_empty(tmp_path):
    result_dir = tmp_path / "index_strategies"
    content = _content(0.12, "2026-11-28")
    content["code_version"] = ""
    _write(result_dir, "2026-11-30", content)

    lines = index_strategies_lines(str(result_dir), "2026-11")

    assert lines[2] == _FILE_LINE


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


def test_report_with_params_and_sweep_keeps_trend_unchanged(tmp_path):
    result_dir = tmp_path / "index_strategies"
    _write(result_dir, "2026-12-05", _full_content(0.12, "2026-12-04"))

    text = _report(tmp_path, str(result_dir))
    without = _report(tmp_path, None)

    assert _PARAMS_LINE in text
    assert _LEVERAGE_TITLE in text
    assert _without_section(text)[:2] == _without_section(without)[:2]
    assert _without_section(text)[3:] == _without_section(without)[3:]
    row = parse_monthly_report(text, "2026-12")
    assert row is not None
    assert row == parse_monthly_report(without, "2026-12")
    assert parse_monthly_market_rows(text, "2026-12") == parse_monthly_market_rows(
        without, "2026-12"
    )
