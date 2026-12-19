"""月次レポートの「日次の取得」の節のテスト（#3541）"""

from __future__ import annotations

import json
import logging
from unittest.mock import patch

import pandas as pd

from src.infrastructure.in_memory import InMemoryAnalyticsQuery
from src.reporting.kpi import MonthlyKPI
from src.reporting.monthly import run_monthly_report, save_monthly_report_to_file
from src.reporting.monthly_data_fetch import DATA_FETCH_SECTION, data_fetch_lines
from src.reporting.monthly_report_trend import parse_monthly_market_rows, parse_monthly_report

_SETTLE_SECTION = "## 紙の約定の行き先"
_OPS_SECTION = "## 運用アラート"
_NO_DATA = ["## 日次の取得", "", "データなし", ""]
_MARKET_HEADER = (
    "| 市場 | 記録の日数 | skipped | skipped_price_step | skipped_macro | skipped_other"
    " | failed | stale_bar_lags |"
)
_SYMBOL_HEADER = "| 種類 | 市場 | 銘柄 | 日数 |"
_DIFF_SUMMARY = {
    "tracked_count": 0,
    "comparable_count": 0,
    "avg_abs_price_diff": 0.0,
    "avg_abs_diff_ratio": 0.0,
    "avg_paper_slippage": 0.0,
    "avg_real_slippage": 0.0,
}


def _market(market: str, **counts) -> dict:
    return {"market": market, **counts}


def _counts(skipped=0, step=0, macro=0, other=0, failed=0, stale=0) -> dict:
    return {
        "skipped": skipped,
        "skipped_price_step": step,
        "skipped_macro": macro,
        "skipped_other": other,
        "failed": failed,
        "stale_bar_lags": stale,
    }


def _write(record_dir, date: str, markets: list[dict], **lists) -> None:
    record_dir.mkdir(parents=True, exist_ok=True)
    payload: dict = {"date": date, "total": 0, "markets": markets, **lists}
    (record_dir / f"{date}.json").write_text(json.dumps(payload), encoding="utf-8")


def _row(lines: list[str], market: str) -> str:
    return next(line for line in lines if line.startswith(f"| {market} |"))


def test_section_name():
    assert DATA_FETCH_SECTION == "## 日次の取得"


def test_sums_only_days_in_target_month(tmp_path):
    record_dir = tmp_path / "data_fetch"
    _write(record_dir, "2026-11-30", [_market("us", **_counts(skipped=100, failed=100))])
    _write(record_dir, "2026-12-01", [_market("us", **_counts(skipped=4, other=4, failed=1))])
    _write(
        record_dir,
        "2026-12-02",
        [
            _market("us", **_counts(skipped=5, step=1, other=4, stale=2)),
            _market("jp", **_counts(skipped=1, macro=1)),
        ],
    )
    _write(record_dir, "2027-01-04", [_market("us", **_counts(skipped=100, failed=100))])

    lines = data_fetch_lines(str(record_dir), "2026-12")

    assert lines[:4] == [
        DATA_FETCH_SECTION,
        "",
        _MARKET_HEADER,
        "|---|---|---|---|---|---|---|---|",
    ]
    assert _row(lines, "us") == "| us | 2 | 9 | 1 | 0 | 8 | 1 | 2 |"
    # jp は 12-01 の記録に無いので、その日は欠けとして数え 0 とは分ける
    assert _row(lines, "jp") == (
        "| jp | 2 | 1（欠け 1） | 0（欠け 1） | 1（欠け 1） | 0（欠け 1）"
        " | 0（欠け 1） | 0（欠け 1） |"
    )


def test_missing_field_kept_apart_from_zero(tmp_path):
    record_dir = tmp_path / "data_fetch"
    full = _counts(skipped=3, other=3)
    partial = _counts(skipped=2, other=2)
    del partial["stale_bar_lags"]
    _write(record_dir, "2026-12-01", [_market("us", **full)])
    _write(record_dir, "2026-12-02", [_market("us", **partial)])
    _write(record_dir, "2026-12-03", [_market("us", **_counts())])

    row = _row(data_fetch_lines(str(record_dir), "2026-12"), "us")

    assert row == "| us | 3 | 5 | 0 | 0 | 5 | 0 | 0（欠け 1） |"


def test_all_days_missing_shown_as_null(tmp_path):
    record_dir = tmp_path / "data_fetch"
    _write(record_dir, "2026-12-01", [_market("us", **_counts(skipped=1))])

    row = _row(data_fetch_lines(str(record_dir), "2026-12"), "jp")

    assert row == "| jp | 1 | null | null | null | null | null | null |"


def test_symbol_days_counted_within_month(tmp_path):
    record_dir = tmp_path / "data_fetch"
    aes = [{"market": "us", "symbol": "AES"}]
    kvue = [{"market": "us", "symbol": "KVUE"}]
    _write(record_dir, "2026-11-30", [], skipped_other_symbols=aes + kvue)
    _write(record_dir, "2026-12-01", [], skipped_other_symbols=aes + kvue)
    _write(record_dir, "2026-12-02", [], skipped_other_symbols=aes, failed_symbols=kvue)
    _write(record_dir, "2027-01-04", [], skipped_other_symbols=kvue)

    lines = data_fetch_lines(str(record_dir), "2026-12")

    start = lines.index(_SYMBOL_HEADER)
    rows = lines[start + 2 : start + 5]
    assert rows == [
        "| skipped_other | us | AES | 2 |",
        "| failed | us | KVUE | 1 |",
        "| skipped_other | us | KVUE | 1 |",
    ]
    assert lines[start + 5] == ""


def test_no_symbols_line_when_lists_empty(tmp_path):
    record_dir = tmp_path / "data_fetch"
    _write(record_dir, "2026-12-01", [_market("us", **_counts())], skipped_other_symbols=[])

    lines = data_fetch_lines(str(record_dir), "2026-12")

    assert _SYMBOL_HEADER not in lines
    assert lines[-2:] == ["一覧に載った銘柄なし", ""]


def test_no_data_when_dir_missing_or_month_empty(tmp_path):
    assert data_fetch_lines(str(tmp_path / "missing"), "2026-12") == _NO_DATA
    record_dir = tmp_path / "data_fetch"
    record_dir.mkdir()
    assert data_fetch_lines(str(record_dir), "2026-12") == _NO_DATA
    _write(record_dir, "2026-11-30", [_market("us", **_counts(skipped=1))])
    assert data_fetch_lines(str(record_dir), "2026-12") == _NO_DATA


def test_broken_record_warned_as_data_fetch_record(tmp_path, caplog):
    record_dir = tmp_path / "data_fetch"
    _write(record_dir, "2026-12-01", [_market("us", **_counts(skipped=2, other=2))])
    broken = record_dir / "2026-12-02.json"
    broken.write_text("{broken", encoding="utf-8")
    name = "src.reporting.monthly_data_fetch"

    with caplog.at_level(logging.WARNING, logger=name):
        lines = data_fetch_lines(str(record_dir), "2026-12")

    assert _row(lines, "us") == "| us | 1 | 2 | 0 | 0 | 2 | 0 | 0 |"
    messages = [r.getMessage() for r in caplog.records if r.name == name]
    assert len(messages) == 1
    assert messages[0].startswith(f"日次の取得の記録を読めず飛ばす: {broken} (")
    assert not [r for r in caplog.records if r.name == "src.reporting.drift_check_trend"]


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
    start = lines.index(DATA_FETCH_SECTION)
    end = lines.index(_OPS_SECTION)
    return lines[:start] + lines[end:]


def _write_sample(record_dir) -> None:
    _write(
        record_dir,
        "2026-12-17",
        [_market("us", **_counts(skipped=4, other=4))],
        skipped_other_symbols=[{"market": "us", "symbol": "AES"}],
    )


def test_report_places_section_between_settle_and_ops_alerts(tmp_path):
    _write_sample(tmp_path / "data_fetch")

    text = _report(tmp_path)

    assert text.index(_SETTLE_SECTION) < text.index(DATA_FETCH_SECTION) < text.index(_OPS_SECTION)
    assert "| skipped_other | us | AES | 1 |" in text


def test_report_other_lines_and_trend_unchanged(tmp_path):
    with_dir = tmp_path / "with"
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    _write_sample(with_dir / "data_fetch")

    text = _report(with_dir)
    without = _report(empty_dir)

    assert "| skipped_other | us | AES | 1 |" not in without
    # 生成日時の行（3行目）だけは回ごとに変わるので比べない
    assert _without_section(text)[:2] == _without_section(without)[:2]
    assert _without_section(text)[3:] == _without_section(without)[3:]
    row = parse_monthly_report(text, "2026-12")
    assert row is not None
    assert row == parse_monthly_report(without, "2026-12")
    assert parse_monthly_market_rows(text, "2026-12") == parse_monthly_market_rows(
        without, "2026-12"
    )
