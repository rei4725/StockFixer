"""watchlist と保有の台帳の書き手が、壊さずに置き換えて書くことのテスト（#2358）。

- 書いたバイト列が、前の書き方（open して json.dump、ensure_ascii=False, indent=2）と同じ
- json.dump が途中で例外を出しても、前のファイルの中身がそのまま残る
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

import pytest

from src.screening import positions as positions_mod
from src.watchlist import manager as manager_mod
from src.watchlist.manager import WatchlistDiff

_WATCHLIST = {"us": ["AAPL", "MSFT"], "jp": ["7203.T", "285A.T"], "名前": "日本株"}
_POSITIONS = [
    {"symbol": "AAPL", "status": "保有", "entry_price": 123.45, "note": None},
    {"symbol": "7203.T", "status": "撤退", "entry_price": 2500, "note": "利確"},
]
_OLD_CONTENT = '{"old": "前の中身"}'


def _legacy_bytes(path: Path, data: Any) -> bytes:
    """直す前の書き方で書いたバイト列を返す。"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path.read_bytes()


def _save_watchlist(path: Path, data: Any) -> None:
    with patch("src.watchlist.manager.get_watchlist_path", return_value=str(path)):
        manager_mod._save_watchlist(data)


def _append_audit(path: Path, _data: Any) -> None:
    diff = WatchlistDiff(market="jp", added=["285A.T"], removed=["9999.T"])
    with patch("src.watchlist.manager.get_watchlist_audit_log_path", return_value=str(path)):
        manager_mod._append_audit_log([diff])


def _save_positions(path: Path, data: Any) -> None:
    with patch.object(positions_mod, "get_multibagger_positions_path", lambda: str(path)):
        positions_mod._save_raw(data)


def test_save_watchlist_bytes_match_legacy(tmp_path: Path) -> None:
    target = tmp_path / "watchlist.json"
    _save_watchlist(target, _WATCHLIST)
    expected = _legacy_bytes(tmp_path / "legacy.json", _WATCHLIST)
    assert target.read_bytes() == expected


def test_append_audit_log_bytes_match_legacy(tmp_path: Path) -> None:
    target = tmp_path / "watchlist_audit_log.json"
    target.write_text(json.dumps([{"existing": "既存"}]), encoding="utf-8")
    _append_audit(target, None)
    written = json.loads(target.read_text(encoding="utf-8"))
    assert written[0] == {"existing": "既存"}
    assert written[1]["markets"]["jp"]["added"] == ["285A.T"]
    expected = _legacy_bytes(tmp_path / "legacy.json", written)
    assert target.read_bytes() == expected


def test_save_positions_bytes_match_legacy(tmp_path: Path) -> None:
    target = tmp_path / "config" / "multibagger_positions.json"
    _save_positions(target, _POSITIONS)
    expected = _legacy_bytes(tmp_path / "legacy.json", _POSITIONS)
    assert target.read_bytes() == expected


def _broken_dump(obj: Any, fp: Any, **_kwargs: Any) -> None:
    """書きかけで落ちる json.dump の代わり。"""
    fp.write('{"half": ')
    raise RuntimeError("書き込みの途中で落ちた")


@pytest.mark.parametrize(
    "writer,data",
    [
        (_save_watchlist, _WATCHLIST),
        (_append_audit, None),
        (_save_positions, _POSITIONS),
    ],
    ids=["save_watchlist", "append_audit_log", "save_positions"],
)
def test_failed_dump_keeps_previous_file(
    tmp_path: Path, writer: Callable[[Path, Any], None], data: Any
) -> None:
    target = tmp_path / "ledger.json"
    old = '[{"old": "前の中身"}]' if writer is _append_audit else _OLD_CONTENT
    target.write_text(old, encoding="utf-8")

    with patch("json.dump", side_effect=_broken_dump):
        with pytest.raises(RuntimeError):
            writer(target, data)

    assert target.read_text(encoding="utf-8") == old
    assert [p.name for p in tmp_path.iterdir()] == ["ledger.json"]
