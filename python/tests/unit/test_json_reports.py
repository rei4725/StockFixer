"""reporting/json_reports.read_json_reports と、それを呼ぶ2つの読み込みのテスト（#2440）。"""

import json
import logging
import math
import re
from pathlib import Path
from typing import Any

import pytest

from src.reporting import (
    db_maintenance_trend,
    drift_check_trend,
    json_reports,
    paper_weekly_trend,
    prediction_coverage_trend,
    prediction_run_stats_trend,
    rule_accuracy_trend,
    volatility_compare_trend,
)
from src.reporting.json_reports import (
    bool_or_none,
    exact_int_or_none,
    finite_number,
    float_or_none,
    int_or_none,
    number_or_nan,
    read_json_reports,
    read_named_json_files,
    text_or_none,
)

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


# --- read_named_json_files（#2572） ---

_DATE_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2})\.json$")


def _fill_dated_dir(directory: Path) -> None:
    _write(directory / "2026-01-03.json", {"v": 3})
    _write(directory / "2026-01-01.json", {"v": 1})
    _write(directory / "notes.json", {"v": 0})
    (directory / "2026-01-02.json").write_text("{broken", encoding="utf-8")
    _write(directory / "2026-01-04.json", [1, 2])
    _write(directory / "2026-01-05.txt", {"v": 5})


def test_named_reads_in_name_order_and_returns_first_group(tmp_path):
    _write(tmp_path / "2026-01-03.json", {"v": 3})
    _write(tmp_path / "2026-01-01.json", {"v": 1})
    _write(tmp_path / "2026-01-02.json", {"v": 2})

    records = read_named_json_files(str(tmp_path), _DATE_PATTERN, "テストの記録", _LOGGER)

    assert records == [
        ("2026-01-01", {"v": 1}),
        ("2026-01-02", {"v": 2}),
        ("2026-01-03", {"v": 3}),
    ]


def test_named_skips_bad_name_broken_and_non_dict_with_warnings(tmp_path, caplog):
    _fill_dated_dir(tmp_path)

    with caplog.at_level(logging.WARNING, logger=_LOGGER.name):
        records = read_named_json_files(str(tmp_path), _DATE_PATTERN, "テストの記録", _LOGGER)

    assert records == [("2026-01-01", {"v": 1}), ("2026-01-03", {"v": 3})]
    messages = _messages(caplog, _LOGGER.name)
    assert len(messages) == 3
    assert messages[0].startswith(f"テストの記録を読めず飛ばす: {tmp_path / '2026-01-02.json'} (")
    assert messages[1] == f"テストの記録の形が違うため飛ばす: {tmp_path / '2026-01-04.json'}"
    assert messages[2] == f"テストの記録の名前の形が違うため飛ばす: {tmp_path / 'notes.json'}"


def test_named_empty_or_missing_directory_returns_empty(tmp_path):
    assert read_named_json_files(str(tmp_path), _DATE_PATTERN, "x", _LOGGER) == []
    assert read_named_json_files(str(tmp_path / "none"), _DATE_PATTERN, "x", _LOGGER) == []


def _assert_dated_reader_keeps_result_and_warnings(tmp_path, caplog, module, reader, label):
    _fill_dated_dir(tmp_path)
    name = module.logger.name

    with caplog.at_level(logging.WARNING, logger=name):
        records = reader(str(tmp_path))

    assert records == [("2026-01-01", {"v": 1}), ("2026-01-03", {"v": 3})]
    messages = _messages(caplog, name)
    assert len(messages) == 3
    assert messages[0].startswith(f"{label}を読めず飛ばす: {tmp_path / '2026-01-02.json'} (")
    assert messages[1] == f"{label}の形が違うため飛ばす: {tmp_path / '2026-01-04.json'}"
    assert messages[2] == f"{label}の名前の形が違うため飛ばす: {tmp_path / 'notes.json'}"


def test_read_dated_json_files_uses_given_logger_and_label(tmp_path, caplog):
    def reader(directory: str) -> list[tuple[str, dict]]:
        return json_reports.read_dated_json_files(directory, "テストの記録", _LOGGER)

    holder = type("Holder", (), {"logger": _LOGGER})
    _assert_dated_reader_keeps_result_and_warnings(tmp_path, caplog, holder, reader, "テストの記録")


def test_dated_json_name_pattern_matches_only_dates():
    pattern = json_reports.DATED_JSON_NAME_PATTERN
    match = pattern.match("2026-01-02.json")
    assert match is not None and match.group(1) == "2026-01-02"
    assert pattern.match("notes.json") is None
    assert pattern.match("2026-01-02.txt") is None
    assert pattern.match("x2026-01-02.json") is None


def test_read_drift_check_files_keeps_result_and_warnings(tmp_path, caplog):
    _assert_dated_reader_keeps_result_and_warnings(
        tmp_path,
        caplog,
        drift_check_trend,
        drift_check_trend.read_drift_check_files,
        "ドリフトチェックの記録",
    )


def test_read_prediction_coverage_files_keeps_result_and_warnings(tmp_path, caplog):
    _assert_dated_reader_keeps_result_and_warnings(
        tmp_path,
        caplog,
        prediction_coverage_trend,
        prediction_coverage_trend.read_prediction_coverage_files,
        "予想の回の記録",
    )


def test_read_db_maintenance_files_keeps_result_and_warnings(tmp_path, caplog):
    _assert_dated_reader_keeps_result_and_warnings(
        tmp_path,
        caplog,
        db_maintenance_trend,
        db_maintenance_trend.read_db_maintenance_files,
        "週次の DB の手入れの記録",
    )


def test_read_run_stats_files_keeps_result_and_warnings(tmp_path, caplog):
    _write(tmp_path / "2026-01-02_evening.json", {"v": 3})
    _write(tmp_path / "2026-01-01_morning.json", {"v": 2})
    _write(tmp_path / "2026-01-01_evening.json", {"v": 1})
    _write(tmp_path / "2026-01-01_a-b_c9.json", {"v": 0})
    _write(tmp_path / "2026-01-01_bad.label.json", {"v": -1})
    _write(tmp_path / "2026-01-01_.json", {"v": -2})
    (tmp_path / "2026-01-03_broken.json").write_text("{broken", encoding="utf-8")
    _write(tmp_path / "2026-01-04_list.json", [1, 2])
    _write(tmp_path / "notes.json", {"v": -3})
    name = prediction_run_stats_trend.logger.name

    with caplog.at_level(logging.WARNING, logger=name):
        records = prediction_run_stats_trend.read_run_stats_files(str(tmp_path))

    assert records == [
        ("2026-01-01", "a-b_c9", {"v": 0}),
        ("2026-01-01", "evening", {"v": 1}),
        ("2026-01-01", "morning", {"v": 2}),
        ("2026-01-02", "evening", {"v": 3}),
    ]
    label = "予想の回の記録"
    messages = _messages(caplog, name)
    assert len(messages) == 5
    assert messages[0] == f"{label}の名前の形が違うため飛ばす: {tmp_path / '2026-01-01_.json'}"
    assert messages[1] == (
        f"{label}の名前の形が違うため飛ばす: {tmp_path / '2026-01-01_bad.label.json'}"
    )
    assert messages[2].startswith(f"{label}を読めず飛ばす: {tmp_path / '2026-01-03_broken.json'} (")
    assert messages[3] == f"{label}の形が違うため飛ばす: {tmp_path / '2026-01-04_list.json'}"
    assert messages[4] == f"{label}の名前の形が違うため飛ばす: {tmp_path / 'notes.json'}"


# --- finite_number（#2653） ---


def _old_number(value: Any) -> float | None:
    """置き換えの前の accuracy_trend と rule_accuracy_trend の _number の本文の写し。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return None if math.isnan(number) else number


@pytest.mark.parametrize(
    "value",
    [
        0,
        3,
        -7,
        0.25,
        -1.5,
        math.nan,
        math.inf,
        -math.inf,
        True,
        False,
        None,
        "0.5",
        "",
        {"v": 1},
        [1],
    ],
)
def test_finite_number_matches_old_number(value):
    expected = _old_number(value)
    actual = finite_number(value)

    assert actual == expected
    assert type(actual) is type(expected)


def test_finite_number_values():
    assert finite_number(3) == 3.0
    assert isinstance(finite_number(3), float)
    assert finite_number(0.25) == 0.25
    assert finite_number(math.nan) is None
    assert finite_number(math.inf) == math.inf
    assert finite_number(True) is None
    assert finite_number(False) is None
    assert finite_number(None) is None
    assert finite_number("1") is None
    assert finite_number({"v": 1}) is None


# --- number_or_nan（#2769） ---


def _old_number_nan(value: Any) -> float:
    """置き換えの前の accuracy_breakdown_trend と top_misses_trend の _number の本文の写し。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return math.nan
    return float(value)


@pytest.mark.parametrize(
    "value",
    [
        0,
        3,
        -7,
        0.25,
        -1.5,
        math.nan,
        math.inf,
        -math.inf,
        True,
        False,
        None,
        "0.5",
        "",
        {"v": 1},
        [1],
    ],
)
def test_number_or_nan_matches_old_number(value):
    expected = _old_number_nan(value)
    actual = number_or_nan(value)

    assert type(actual) is type(expected)
    if math.isnan(expected):
        assert math.isnan(actual)
    else:
        assert actual == expected


def test_number_or_nan_values():
    assert number_or_nan(3) == 3.0
    assert isinstance(number_or_nan(3), float)
    assert number_or_nan(0.25) == 0.25
    assert math.isnan(number_or_nan(math.nan))
    assert number_or_nan(math.inf) == math.inf
    assert number_or_nan(-math.inf) == -math.inf
    assert math.isnan(number_or_nan(True))
    assert math.isnan(number_or_nan(False))
    assert math.isnan(number_or_nan(None))
    assert math.isnan(number_or_nan("1"))
    assert math.isnan(number_or_nan({"v": 1}))


# --- float_or_none（#2779） ---


def _old_number_keep_nan(value: Any) -> float | None:
    """置き換えの前の db_maintenance_trend と drift_check_symbol_trend の _number の本文の写し。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


@pytest.mark.parametrize(
    "value",
    [
        0,
        3,
        -7,
        0.25,
        -1.5,
        math.nan,
        math.inf,
        -math.inf,
        True,
        False,
        None,
        "0.5",
        "",
        {"v": 1},
        [1],
    ],
)
def test_float_or_none_matches_old_number(value):
    expected = _old_number_keep_nan(value)
    actual = float_or_none(value)

    assert type(actual) is type(expected)
    if expected is not None and math.isnan(expected):
        assert actual is not None and math.isnan(actual)
    else:
        assert actual == expected


def test_float_or_none_values():
    assert float_or_none(3) == 3.0
    assert isinstance(float_or_none(3), float)
    assert float_or_none(0.25) == 0.25
    nan_value = float_or_none(math.nan)
    assert nan_value is not None and math.isnan(nan_value)
    assert float_or_none(math.inf) == math.inf
    assert float_or_none(-math.inf) == -math.inf
    assert float_or_none(True) is None
    assert float_or_none(False) is None
    assert float_or_none(None) is None
    assert float_or_none("1") is None
    assert float_or_none({"v": 1}) is None
    assert float_or_none([1]) is None


# --- int_or_none（#2694） ---


def test_int_or_none_values():
    assert int_or_none(3) == 3
    assert type(int_or_none(3)) is int
    assert int_or_none(3.7) == 3
    assert type(int_or_none(3.7)) is int
    assert int_or_none(True) is None
    assert int_or_none(False) is None
    assert int_or_none(None) is None
    assert int_or_none("3") is None


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_int_or_none_keeps_raising_on_nan_and_inf(value):
    # 置き換えの前の _integer と同じく、NaN・inf の float は int() が投げるまま（直さない）
    with pytest.raises((ValueError, OverflowError)):
        int_or_none(value)


# --- exact_int_or_none（#2840） ---


def _count_before(value: Any) -> int | None:
    # 置き換えの前の accuracy_skip_trend と horizon_exit_trend の _count の本文
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


@pytest.mark.parametrize("value", [3, 0, -2, True, False, 1.0, math.nan, None, "3"])
def test_exact_int_or_none_matches_previous_count(value):
    assert exact_int_or_none(value) == _count_before(value)
    assert type(exact_int_or_none(value)) is type(_count_before(value))


def test_exact_int_or_none_values():
    assert exact_int_or_none(3) == 3
    assert exact_int_or_none(0) == 0
    assert exact_int_or_none(-2) == -2
    # int_or_none と違い、float は切り捨てずに None にする
    assert exact_int_or_none(1.0) is None
    assert exact_int_or_none(math.nan) is None
    assert exact_int_or_none(True) is None
    assert exact_int_or_none(False) is None
    assert exact_int_or_none(None) is None
    assert exact_int_or_none("3") is None


# --- text_or_none・bool_or_none（#2709） ---


def test_text_or_none_values():
    assert text_or_none("a") == "a"
    # 空の文字列も文字列のまま返す（置き換えの前の _text と同じ）
    assert text_or_none("") == ""
    assert text_or_none(1) is None
    assert text_or_none(True) is None
    assert text_or_none(None) is None


def test_bool_or_none_values():
    assert bool_or_none(True) is True
    assert bool_or_none(False) is False
    assert bool_or_none(1) is None
    assert bool_or_none(0) is None
    assert bool_or_none("true") is None
    assert bool_or_none(None) is None


# --- read_named_rule_reports（#2880 を json_reports へ移す） ---

_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}\.json$")


def test_read_named_rule_reports_skips_unmatched_names_without_warning(tmp_path, caplog):
    _write(tmp_path / "2026-01-02.json", {"v": 2})
    _write(tmp_path / "2026-01-01.json", {"v": 1})
    _write(tmp_path / "latest.json", {"v": 9})
    (tmp_path / "2026-01-03.txt").write_text("x", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger=_LOGGER.name):
        reports = json_reports.read_named_rule_reports(
            str(tmp_path), _DAY, "テストの JSON", "_file_date", _LOGGER
        )

    assert reports == [
        {"v": 1, "_file_date": "2026-01-01"},
        {"v": 2, "_file_date": "2026-01-02"},
    ]
    assert _messages(caplog, _LOGGER.name) == []


def test_read_named_rule_reports_overwrites_name_key(tmp_path):
    _write(tmp_path / "2026-01-01.json", {"_file_date": "old", "v": 1})

    reports = json_reports.read_named_rule_reports(
        str(tmp_path), _DAY, "テストの JSON", "_file_date", _LOGGER
    )

    assert reports == [{"_file_date": "2026-01-01", "v": 1}]


def test_read_named_rule_reports_warns_with_label_and_skips_bad_files(tmp_path, caplog):
    (tmp_path / "2026-01-01.json").write_text("{broken", encoding="utf-8")
    _write(tmp_path / "2026-01-02.json", [1, 2])
    _write(tmp_path / "2026-01-03.json", {"v": 3})

    with caplog.at_level(logging.WARNING, logger=_LOGGER.name):
        reports = json_reports.read_named_rule_reports(
            str(tmp_path), _DAY, "テストの JSON", "_file_date", _LOGGER
        )

    assert reports == [{"v": 3, "_file_date": "2026-01-03"}]
    messages = _messages(caplog, _LOGGER.name)
    assert len(messages) == 2
    assert messages[0].startswith("テストの JSON を読めず飛ばす: ")
    assert str(tmp_path / "2026-01-01.json") in messages[0]
    assert messages[1] == (f"テストの JSON の形が違うため飛ばす: {tmp_path / '2026-01-02.json'}")


def test_rule_accuracy_trend_reexports_read_named_rule_reports():
    assert rule_accuracy_trend.read_named_rule_reports is json_reports.read_named_rule_reports
