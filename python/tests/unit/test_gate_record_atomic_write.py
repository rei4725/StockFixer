"""gate_record._write_record が書く途中で落ちても前のファイルを壊さないことを確かめる（#2465）。"""

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from src.trading.execution.gate_record import _write_record


def _partial_dump(data: Any, file: Any, **kwargs: Any) -> None:
    file.write('{"date": "2026-12-0')
    raise OSError("disk full")


def test_write_record_keeps_previous_file_when_dump_fails(tmp_path: Path) -> None:
    dest = tmp_path / "orders" / "2026-12-03.json"
    _write_record(dest, {"date": "2026-12-03", "buy_orders": 1})

    with patch("src.utils.atomic_json.json.dump", side_effect=_partial_dump):
        with pytest.raises(OSError, match="disk full"):
            _write_record(dest, {"date": "2026-12-03", "buy_orders": 2})

    assert json.loads(dest.read_text(encoding="utf-8")) == {
        "date": "2026-12-03",
        "buy_orders": 1,
    }
    assert sorted(p.name for p in dest.parent.iterdir()) == ["2026-12-03.json"]


def test_write_record_writes_same_json_shape(tmp_path: Path) -> None:
    dest = tmp_path / "rule" / "2026-12-03.json"
    payload = {"date": "2026-12-03", "stop_reason": "日次損失"}

    _write_record(dest, payload)

    assert dest.read_text(encoding="utf-8") == json.dumps(payload, ensure_ascii=False, indent=2)
