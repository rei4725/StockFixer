"""write_json_atomic の単体テスト（#2243）。"""

import json
import os
import re
from datetime import datetime, timezone

import pytest

from src.utils import atomic_json
from src.utils.atomic_json import corrupt_path, write_json_atomic
from src.utils.scheduler_state_read import find_quarantined_state


def test_writes_json_with_ensure_ascii_false_and_indent_2(tmp_path):
    path = tmp_path / "state.json"
    data = {"名前": "トヨタ", "events": [1, 2]}

    write_json_atomic(path, data)

    text = path.read_text(encoding="utf-8")
    assert text == json.dumps(data, ensure_ascii=False, indent=2)
    assert json.loads(text) == data
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


def test_accepts_str_path_and_overwrites(tmp_path):
    path = tmp_path / "state.json"
    write_json_atomic(str(path), {"a": 1})
    write_json_atomic(str(path), {"a": 2})

    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 2}
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


def test_creates_missing_parent_dirs(tmp_path):
    path = tmp_path / "a" / "b" / "state.json"

    write_json_atomic(path, {"ok": True})

    assert json.loads(path.read_text(encoding="utf-8")) == {"ok": True}


def test_replace_failure_removes_temp_and_keeps_old(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    write_json_atomic(path, {"old": 1})

    def _boom(*_args, **_kwargs):
        raise OSError("replace failed")

    monkeypatch.setattr(atomic_json.os, "replace", _boom)

    with pytest.raises(OSError, match="replace failed"):
        write_json_atomic(path, {"new": 2})

    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]
    assert json.loads(path.read_text(encoding="utf-8")) == {"old": 1}


def test_allow_nan_false_raises_and_keeps_old_without_temp(tmp_path):
    path = tmp_path / "state.json"
    write_json_atomic(path, {"old": 1})

    with pytest.raises(ValueError):
        write_json_atomic(path, {"new": float("nan")}, allow_nan=False)

    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]
    assert json.loads(path.read_text(encoding="utf-8")) == {"old": 1}


def test_allow_nan_default_writes_nan_as_before(tmp_path):
    path = tmp_path / "state.json"

    write_json_atomic(path, {"v": float("nan")})

    assert path.read_text(encoding="utf-8") == json.dumps(
        {"v": float("nan")}, ensure_ascii=False, indent=2
    )


def test_default_str_writes_datetime_as_text(tmp_path):
    path = tmp_path / "result.json"
    stamp = datetime(2026, 12, 3, 8, 0, 0)
    data = {"started": stamp, "名前": "入れ替え"}

    write_json_atomic(path, data, default=str)

    text = path.read_text(encoding="utf-8")
    assert text == json.dumps(data, ensure_ascii=False, indent=2, default=str)
    assert json.loads(text)["started"] == "2026-12-03 08:00:00"
    assert [p.name for p in tmp_path.iterdir()] == ["result.json"]


def test_without_default_datetime_raises_and_leaves_no_temp(tmp_path):
    path = tmp_path / "result.json"

    with pytest.raises(TypeError):
        write_json_atomic(path, {"started": datetime(2026, 12, 3)})

    assert list(tmp_path.iterdir()) == []


def test_corrupt_path_has_corrupt_suffix_and_utc_stamp(tmp_path):
    path = str(tmp_path / "scheduler_queue_state.json")

    result = corrupt_path(path)

    assert re.fullmatch(re.escape(path) + r"\.corrupt-\d{8}T\d{12}Z", result)


class _FixedDatetime:
    """now だけを決まった時刻で返す datetime の代わり。"""

    current = datetime(2026, 1, 1, tzinfo=timezone.utc)

    @classmethod
    def now(cls, tz=None):
        return cls.current if tz is None else cls.current.astimezone(tz)


def test_find_quarantined_state_picks_later_corrupt_path(tmp_path, monkeypatch):
    state_path = str(tmp_path / "scheduler_queue_state.json")
    monkeypatch.setattr(atomic_json, "datetime", _FixedDatetime)

    _FixedDatetime.current = datetime(2026, 12, 19, 9, 0, 0, 5, tzinfo=timezone.utc)
    earlier = corrupt_path(state_path)
    _FixedDatetime.current = datetime(2026, 12, 19, 10, 0, 0, 1, tzinfo=timezone.utc)
    later = corrupt_path(state_path)
    # 後の名前を先に置いても、並びの順でなく名前で選ぶことを確かめる
    for name in (later, earlier):
        with open(name, "w", encoding="utf-8") as file:
            file.write("{")

    assert earlier != later
    assert find_quarantined_state(state_path) == os.path.basename(later)
