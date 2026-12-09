"""json_reports.read_listed_json_files のテスト（#2943）。"""

import json
import logging
import re
from pathlib import Path
from unittest.mock import MagicMock

from src.reporting.json_reports import read_listed_json_files

_PATTERN = re.compile(r"^(\d{8}_\d{6})(?:_(\d+))?\.json$")


def _write(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _sort_key(name: str) -> tuple[str, int]:
    match = _PATTERN.match(name)
    if match is None:
        return name, 0
    return match.group(1), int(match.group(2) or 1)


def _fill(directory: Path) -> None:
    _write(directory / "20261101_000000.json", {"n": 1})
    _write(directory / "20261101_000000_2.json", {"n": 2})
    _write(directory / "20261101_000000_10.json", {"n": 10})
    _write(directory / "state.json", {"n": 0})
    (directory / "20261102_000000.json").write_text("{broken", encoding="utf-8")
    _write(directory / "20261103_000000.json", [1, 2])
    _write(directory / "20261104_000000.json", {"n": 4})


def test_missing_directory_warns_once_and_returns_empty(tmp_path):
    logger = MagicMock(spec=logging.Logger)
    missing = str(tmp_path / "none")
    assert read_listed_json_files(missing, _PATTERN, "昇格ゲートの記録", logger) == []
    assert logger.warning.call_count == 1
    fmt, *args = logger.warning.call_args[0]
    assert (fmt % tuple(args)).startswith(f"昇格ゲートの記録の置き場を読めない: {missing} (")


def test_skips_unmatched_silently_and_warns_broken_and_non_dict(tmp_path):
    _fill(tmp_path)
    logger = MagicMock(spec=logging.Logger)
    records = read_listed_json_files(str(tmp_path), _PATTERN, "仮の入れ替えの記録", logger)
    names = [name for name, _ in records]
    assert "state.json" not in names
    assert [data["n"] for _, data in records] == [1, 10, 2, 4]
    assert logger.warning.call_count == 2
    messages = [c[0][0] % tuple(c[0][1:]) for c in logger.warning.call_args_list]
    broken = str(tmp_path / "20261102_000000.json")
    wrong = str(tmp_path / "20261103_000000.json")
    assert messages[0].startswith(f"仮の入れ替えの記録の JSON を読めず飛ばす: {broken} (")
    assert messages[1] == f"仮の入れ替えの記録の JSON の形が違うため飛ばす: {wrong}"


def test_sort_key_changes_order(tmp_path):
    _fill(tmp_path)
    logger = MagicMock(spec=logging.Logger)
    by_name = read_listed_json_files(str(tmp_path), _PATTERN, "x", logger)
    by_key = read_listed_json_files(str(tmp_path), _PATTERN, "x", logger, sort_key=_sort_key)
    assert [name for name, _ in by_name] == [
        "20261101_000000.json",
        "20261101_000000_10.json",
        "20261101_000000_2.json",
        "20261104_000000.json",
    ]
    assert [name for name, _ in by_key] == [
        "20261101_000000.json",
        "20261101_000000_2.json",
        "20261101_000000_10.json",
        "20261104_000000.json",
    ]


def test_messages_match_promotion_gate_wording(tmp_path):
    (tmp_path / "20261102_000000_promotion_result.json").write_text("{x", encoding="utf-8")
    _write(tmp_path / "20261103_000000_promotion_result.json", "s")
    pattern = re.compile(r"^(\d{8}_\d{6})_promotion_result\.json$")
    logger = MagicMock(spec=logging.Logger)
    assert read_listed_json_files(str(tmp_path), pattern, "昇格ゲートの記録", logger) == []
    messages = [c[0][0] % tuple(c[0][1:]) for c in logger.warning.call_args_list]
    broken = str(tmp_path / "20261102_000000_promotion_result.json")
    wrong = str(tmp_path / "20261103_000000_promotion_result.json")
    assert messages[0].startswith(f"昇格ゲートの記録の JSON を読めず飛ばす: {broken} (")
    assert messages[1] == f"昇格ゲートの記録の JSON の形が違うため飛ばす: {wrong}"
