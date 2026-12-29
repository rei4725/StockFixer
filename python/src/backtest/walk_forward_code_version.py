"""
週の Walk-Forward レポートのバックテストのコードの版（#3922）

バックテストの約定の動きを直した週は、成績の段差が銘柄ごとの悪化に見えた。回ごとに
バックテストの結果を決めるコード（BACKTEST_CODE_SCOPE の .py）の版を測り、銘柄の行と
md に残して、前回と版が違うか・1つの wf_summary に版が混ざっているかを書く。
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

_PYTHON_DIR = Path(__file__).resolve().parents[2]
# 版を測る範囲（python/ からの相対パス）
BACKTEST_CODE_SCOPE = ["src/backtest"]
CODE_VERSION_COLUMN = "code_version"
UNKNOWN_VERSION = "unknown"
# 版の列が無い（版を残す前の）行の版の呼び名
UNRECORDED_VERSION = "unrecorded"


def backtest_code_version() -> str:
    """BACKTEST_CODE_SCOPE の .py のハッシュの先頭12桁。測れないときは unknown。

    相対パスの順に、パスと中身を sha256 に入れる。__pycache__ は除き、改行は LF にそろえる。
    """
    try:
        files: list[tuple[str, Path]] = []
        for rel in BACKTEST_CODE_SCOPE:
            base = _PYTHON_DIR / rel
            if base.is_file():
                files.append((base.relative_to(_PYTHON_DIR).as_posix(), base))
                continue
            if not base.exists():
                continue
            for path in base.rglob("*.py"):
                if "__pycache__" in path.parts:
                    continue
                files.append((path.relative_to(_PYTHON_DIR).as_posix(), path))
        digest = hashlib.sha256()
        for rel, path in sorted(files):
            digest.update(rel.encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
            digest.update(b"\0")
        return digest.hexdigest()[:12]
    except OSError:
        logger.error("[WF] バックテストのコードの版を測れなかった", exc_info=True)
        return UNKNOWN_VERSION


def _version_of(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return UNRECORDED_VERSION
    return str(value)


def version_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    """行の版ごとの銘柄の数。版の列が無い行は unrecorded に数える。"""
    counts = Counter(_version_of(r.get(CODE_VERSION_COLUMN)) for r in rows)
    return dict(sorted(counts.items()))


def previous_versions(prev_df: Optional[pd.DataFrame]) -> Optional[list[str]]:
    """前回の wf_summary の版の列。列が無ければ None。"""
    if prev_df is None or CODE_VERSION_COLUMN not in prev_df.columns:
        return None
    return sorted({_version_of(v) for v in prev_df[CODE_VERSION_COLUMN].tolist()})


def version_markdown_lines(
    version: str,
    counts: dict[str, int],
    has_previous: bool,
    prev_versions: Optional[list[str]],
) -> list[str]:
    """md の頭に置く版の行。前回と版が違う・前回に版の記録が無い・今回に版が混ざる旨を書く。"""
    lines = [f"- {CODE_VERSION_COLUMN}: {version}"]
    if has_previous:
        if prev_versions is None:
            lines.append(
                "- 前回の wf_summary にバックテストのコードの版の記録が無いので、"
                "前回と版が同じか分からない。差は銘柄の変化だけではないかもしれない"
            )
        elif prev_versions != [version]:
            lines.append(
                f"- 前回と版が違う（前回 {', '.join(prev_versions)} → 今回 {version}）ので、"
                "差は銘柄の変化だけではない"
            )
    if len(counts) > 1:
        lines.append("- この wf_summary には版の違う行が混ざっている。版ごとの銘柄の数:")
        lines.extend(f"  - {ver}: {n}" for ver, n in counts.items())
    return lines
