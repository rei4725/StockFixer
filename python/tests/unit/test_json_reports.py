"""reporting/json_reports.read_json_reports と、それを呼ぶ2つの読み込みのテスト（#2440）。"""

import json
import logging
from pathlib import Path

from src.reporting import paper_weekly_trend, volatility_compare_trend
from src.reporting.json_reports import read_json_reports

_LOGGER = logging.getLogger("test_json_reports")


def _write(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _messages(caplog, name: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == name]


def test_reads_in_file_name_order_and_sets_name_key(tmp_path):
    _write(tmp_path / "2026-W03.json", {"v": 3})
    _write(tmp_path / "2026-W01.json", {"v": 1})
    _write(tmp_path / "2026-W02.json", {"v": 2})

    reports = read_json_reports(str(tmp_path), "*.json", "week", "テストの JSON", _LOGGER)

    assert reports == [
        {"v": 1, "week": "2026-W01"},
        {"v": 2, "week": "2026-W02"},
        {"v": 3, "week": "2026-W03"},
    ]


def test_does_not_overwrite_existing_name_key(tmp_path):
    _write(tmp_path / "2026-W01.json", {"date": "kept"})

    reports = read_json_reports(str(tmp_path), "*.json", "date", "テストの JSON", _LOGGER)

    assert reports == [{"date": "kept"}]


def test_filters_by_glob_pattern(tmp_path):
    _write(tmp_path / "2026-W01.json", {"v": 1})
    _write(tmp_path / "summary.json", {"v": 0})
    _write(tmp_path / "2026-W02.txt", {"v": 2})

    reports = read_json_reports(str(tmp_path), "*-W*.json", "week", "テストの JSON", _LOGGER)

    assert reports == [{"v": 1, "week": "2026-W01"}]


def test_skips_broken_and_non_dict_with_warnings(tmp_path, caplog):
    (tmp_path / "2026-W01.json").write_text("{broken", encoding="utf-8")
    _write(tmp_path / "2026-W02.json", [1, 2])
    _write(tmp_path / "2026-W03.json", {"v": 3})

    with caplog.at_level(logging.WARNING, logger=_LOGGER.name):
        reports = read_json_reports(str(tmp_path), "*.json", "week", "テストの JSON", _LOGGER)

    assert reports == [{"v": 3, "week": "2026-W03"}]
    messages = _messages(caplog, _LOGGER.name)
    assert len(messages) == 2
    assert messages[0].startswith(f"テストの JSON を読めず飛ばす: {tmp_path / '2026-W01.json'} (")
    assert messages[1] == f"テストの JSON の形が違うため飛ばす: {tmp_path / '2026-W02.json'}"


def test_empty_or_missing_directory_returns_empty(tmp_path):
    assert read_json_reports(str(tmp_path), "*.json", "week", "x", _LOGGER) == []
    assert read_json_reports(str(tmp_path / "none"), "*.json", "week", "x", _LOGGER) == []


def _fill_mixed_dir(directory: Path) -> None:
    _write(directory / "2026-W02.json", {"market": "jp"})
    _write(directory / "2026-W01.json", {"week": "W1-own", "market": "us"})
    (directory / "2026-W03.json").write_text("{broken", encoding="utf-8")
    _write(directory / "2026-W04.json", "not a dict")
    _write(directory / "other.json", {"market": "other"})


def test_load_paper_weekly_reports_keeps_result_and_warnings(tmp_path, caplog):
    _fill_mixed_dir(tmp_path)
    name = paper_weekly_trend.logger.name

    with caplog.at_level(logging.WARNING, logger=name):
        reports = paper_weekly_trend.load_paper_weekly_reports(str(tmp_path))

    assert name == "src.reporting.paper_weekly_trend"
    assert reports == [
        {"week": "W1-own", "market": "us"},
        {"market": "jp", "week": "2026-W02"},
    ]
    messages = _messages(caplog, name)
    assert len(messages) == 2
    assert messages[0].startswith(f"紙の週の JSON を読めず飛ばす: {tmp_path / '2026-W03.json'} (")
    assert messages[1] == f"紙の週の JSON の形が違うため飛ばす: {tmp_path / '2026-W04.json'}"


def test_load_compare_reports_keeps_result_and_warnings(tmp_path, caplog):
    _fill_mixed_dir(tmp_path)
    name = volatility_compare_trend.logger.name

    with caplog.at_level(logging.WARNING, logger=name):
        reports = volatility_compare_trend.load_compare_reports(str(tmp_path))

    assert name == "src.reporting.volatility_compare_trend"
    assert reports == [
        {"week": "W1-own", "market": "us"},
        {"market": "jp", "week": "2026-W02"},
        {"market": "other", "week": "other"},
    ]
    messages = _messages(caplog, name)
    assert len(messages) == 2
    assert messages[0].startswith(f"比べの JSON を読めず飛ばす: {tmp_path / '2026-W03.json'} (")
    assert messages[1] == f"比べの JSON の形が違うため飛ばす: {tmp_path / '2026-W04.json'}"
