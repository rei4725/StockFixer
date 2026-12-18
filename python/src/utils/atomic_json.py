"""
JSON を壊さずに書く道具。

同じ置き場の一時ファイルに書いて fsync してから置き換える。途中で落ちても、
前のファイルはそのまま残り、一時ファイルは消す。
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Union

CORRUPT_SUFFIX = ".corrupt-"
_CORRUPT_STAMP_FORMAT = "%Y%m%dT%H%M%S%fZ"


def corrupt_path(path: str) -> str:
    """壊れたファイルの退避先の名前（<path>.corrupt-<UTC の時刻>）を返す。

    時刻は文字の順に並ぶ形なので、読む側は名前の最大で最新を選べる。
    """
    stamp = datetime.now(timezone.utc).strftime(_CORRUPT_STAMP_FORMAT)
    return f"{path}{CORRUPT_SUFFIX}{stamp}"


def write_json_atomic(
    path: Union[str, Path],
    data: Any,
    *,
    allow_nan: bool = True,
    default: Optional[Callable[[Any], Any]] = None,
) -> None:
    """data を JSON（ensure_ascii=False, indent=2）で path に置き換えの形で書く。

    allow_nan と default は json.dump にそのまま渡す（既定の値なら前と同じ出力）。
    親のフォルダが無ければ作る。失敗したら一時ファイルを消して投げ直す。
    """
    target = os.path.abspath(os.fspath(path))
    parent = os.path.dirname(target)
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=parent, prefix=f".{os.path.basename(target)}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2,
                allow_nan=allow_nan,
                default=default,
            )
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
