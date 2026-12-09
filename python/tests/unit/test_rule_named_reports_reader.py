"""rule_accuracy_trend.read_named_rule_reports と、それを呼ぶ日・週の読み込みのテスト（#2880）。"""

import json
import logging
import re

import pytest

from src.reporting.rule_accuracy_trend import (
    load_rule_accuracy_reports,
    read_named_rule_reports,
)
from src.reporting.rule_weekly_trend import load_weekly_reports

_DAY_LOGGER = "src.reporting.rule_accuracy_trend"
_WEEK_LOGGER = "src.reporting.rule_weekly_trend"


def _write(path, value) -> None:
    path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")


@pytest.fixture
def day_dir(tmp_path):
    d = tmp_path / "rule_accuracy"
    d.mkdir()
    _write(d / "2026-11-10.json", {"market": "jp", "_file_date": "old"})
    _write(d / "2026-11-08.json", {"market": "us"})
    _write(d / "2026-11-09.json", "{broken")
    _write(d / "2026-11-11.json", [1, 2])
    _write(d / "latest.json", {"market": "jp"})
    _write(d / "2026-W45.json", {"market": "jp"})
    return d


@pytest.fixture
def week_dir(tmp_path):
    d = tmp_path / "weekly"
    d.mkdir()
    _write(d / "2026-W46.json", {"market": "jp", "_file_week": "old"})
    _write(d / "2026-W45.json", {"market": "us"})
    _write(d / "2026-W47.json", "{broken")
    _write(d / "2026-W48.json", [1, 2])
    _write(d / "notes.json", {"market": "jp"})
    _write(d / "2026-11-10.json", {"market": "jp"})
    return d


def _warnings(caplog) -> list[tuple[str, str]]:
    return [(r.name, r.getMessage()) for r in caplog.records if r.levelno == logging.WARNING]


def test_day_reports_keep_order_content_messages_and_logger(day_dir, caplog):
    with caplog.at_level(logging.WARNING):
        reports = load_rule_accuracy_reports(str(day_dir))

    assert reports == [
        {"market": "us", "_file_date": "2026-11-08"},
        {"market": "jp", "_file_date": "2026-11-10"},
    ]
    warnings = _warnings(caplog)
    assert len(warnings) == 2
    assert warnings[0][0] == _DAY_LOGGER
    assert warnings[0][1].startswith(
        "ルールの採点の JSON を読めず飛ばす: " + str(day_dir / "2026-11-09.json") + " ("
    )
    assert warnings[1] == (
        _DAY_LOGGER,
        "ルールの採点の JSON の形が違うため飛ばす: " + str(day_dir / "2026-11-11.json"),
    )


def test_week_reports_keep_order_content_messages_and_logger(week_dir, caplog):
    with caplog.at_level(logging.WARNING):
        reports = load_weekly_reports(str(week_dir))

    assert reports == [
        {"market": "us", "_file_week": "2026-W45"},
        {"market": "jp", "_file_week": "2026-W46"},
    ]
    warnings = _warnings(caplog)
    assert len(warnings) == 2
    assert warnings[0][0] == _WEEK_LOGGER
    assert warnings[0][1].startswith(
        "週のルールの採点の JSON を読めず飛ばす: " + str(week_dir / "2026-W47.json") + " ("
    )
    assert warnings[1] == (
        _WEEK_LOGGER,
        "週のルールの採点の JSON の形が違うため飛ばす: " + str(week_dir / "2026-W48.json"),
    )


def test_reader_skips_unmatched_names_silently_and_overwrites_key(tmp_path, caplog):
    _write(tmp_path / "a1.json", {"name": "kept"})
    _write(tmp_path / "zz.json", "{broken")
    _write(tmp_path / "a2.json", {"name": "old"})
    log = logging.getLogger("test.rule_named_reports_reader")

    with caplog.at_level(logging.WARNING):
        reports = read_named_rule_reports(
            str(tmp_path), re.compile(r"^a\d\.json$"), "頭", "name", log
        )

    assert reports == [{"name": "a1"}, {"name": "a2"}]
    assert _warnings(caplog) == []


def test_reader_warns_with_label_on_given_logger(tmp_path, caplog):
    _write(tmp_path / "a1.json", "null")
    log = logging.getLogger("test.rule_named_reports_reader")

    with caplog.at_level(logging.WARNING):
        reports = read_named_rule_reports(
            str(tmp_path), re.compile(r"^a\d\.json$"), "頭", "name", log
        )

    assert reports == []
    assert _warnings(caplog) == [
        ("test.rule_named_reports_reader", "頭 の形が違うため飛ばす: " + str(tmp_path / "a1.json"))
    ]
