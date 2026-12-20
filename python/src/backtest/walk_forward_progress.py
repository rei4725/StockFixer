"""
週の Walk-Forward レポートの途中の結果（#1931）

全銘柄に約6時間かかり、デプロイの起き直しで回が消える。銘柄ごとの結果の行を、週の鍵が
名前で分かる途中のファイルに1行ずつ書き足し、同じ週の補完の回では済んだ銘柄を飛ばす。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from src.utils.japan_time import JAPAN_TIMEZONE, iso_week_name
from src.utils.logger import get_logger

logger = get_logger(__name__)

# スケジューラの週の鍵（scheduler_queue の _build_period_key）と同じ暦で数える
_JST = JAPAN_TIMEZONE
_PARAMS_KEY = "_params"
_WRITING_KEY = "_writing"
_DONE_KEY = "_done"
_TARGETS_KEY = "_targets"


def week_key_at(moment: Optional[datetime] = None) -> str:
    """その時点の ISO 週の鍵（例: 2026-W46）を JST で返す。"""
    now = moment.astimezone(_JST) if moment is not None else datetime.now(_JST)
    return iso_week_name(now)


def partial_path(report_dir: Path, week_key: str) -> Path:
    return report_dir / f"wf_partial_{week_key}.jsonl"


def remove_other_weeks(report_dir: Path, week_key: str) -> None:
    """ほかの週の途中のファイルは続きに使わないので消す。"""
    keep = partial_path(report_dir, week_key).name
    for path in report_dir.glob("wf_partial_*.jsonl"):
        if path.name != keep:
            logger.info(f"[WF] 別の週の途中のファイルを消す: {path.name}")
            path.unlink(missing_ok=True)


@dataclass
class PartialState:
    """途中のファイルの中身。条件が違う・無いときは空のまま。"""

    rows: list[dict[str, Any]] = field(default_factory=list)
    # wf_summary を書き始めた回の時刻。書いた後に消えた回の名前を補完で使い回す（#2950）
    writing_ts: Optional[str] = None
    # 全部済んだ回の戻り値。あれば補完の回は回さずにこれを返す（#2950）
    done: Optional[dict[str, Any]] = None
    # ほかの対象の組の回も含めた印の行。書き直しでも消さない（#3152）
    marks: list[dict[str, Any]] = field(default_factory=list)


def targets_key(keys: Iterable[tuple[str, str]]) -> str:
    """対象の銘柄の組の鍵。印はこの鍵が同じ回のときだけ使う（#3152）。"""
    joined = "\n".join(f"{m}/{s}" for m, s in sorted(set(keys)))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def load_partial_rows(path: Path, params: dict[str, Any]) -> list[dict[str, Any]]:
    """途中のファイルから済んだ行を読む。条件が違う・無いときは空を返し、頭から回す。"""
    return load_partial_state(path, params).rows


def load_partial_state(
    path: Path, params: dict[str, Any], targets: Optional[str] = None
) -> PartialState:
    """途中のファイルから済んだ行と印を読む。条件が違う・無いときは空を返し、頭から回す。

    印は対象の組の鍵 targets が同じものだけを writing_ts・done に入れる（#3152）。
    """
    if not path.exists():
        return PartialState()
    rows: list[dict[str, Any]] = []
    marks: list[dict[str, Any]] = []
    writing_ts: Optional[str] = None
    done: Optional[dict[str, Any]] = None
    header: Optional[dict[str, Any]] = None
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError:
                # 消えた回が書きかけた最後の行は読まずに飛ばす
                logger.warning(f"[WF] 途中のファイルの壊れた行を飛ばす: {path.name}:{line_no}")
                continue
            if not isinstance(record, dict):
                continue
            if _PARAMS_KEY in record:
                header = record[_PARAMS_KEY]
                continue
            if _WRITING_KEY in record:
                marks.append(record)
                if record.get(_TARGETS_KEY) == targets:
                    writing_ts = str(record[_WRITING_KEY])
                continue
            if _DONE_KEY in record:
                marks.append(record)
                if record.get(_TARGETS_KEY) == targets and isinstance(record[_DONE_KEY], dict):
                    done = record[_DONE_KEY]
                continue
            rows.append(record)
    if header != params:
        logger.warning(f"[WF] 途中のファイルの条件が違うので使わず頭から回す: {path.name}")
        return PartialState()
    return PartialState(rows=rows, writing_ts=writing_ts, done=done, marks=marks)


def start_partial(
    path: Path,
    params: dict[str, Any],
    rows: list[dict[str, Any]],
    marks: Optional[list[dict[str, Any]]] = None,
) -> None:
    """途中のファイルを、条件の行と済んだ行と印の行で書き直す。

    ほかの対象の組の回の済んだ行と印も渡して残し、試しの回が全銘柄の分を消さない（#3152）。
    """
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({_PARAMS_KEY: params}, ensure_ascii=False) + "\n")
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, default=float) + "\n")
        for mark in marks or []:
            fh.write(json.dumps(mark, ensure_ascii=False, default=float) + "\n")


def mark_writing(path: Path, ts: str, targets: Optional[str] = None) -> None:
    """wf_summary を書き始める前に、その名前の時刻を対象の組の鍵と残す（#2950・#3152）。"""
    append_partial_row(path, {_WRITING_KEY: ts, _TARGETS_KEY: targets})


def mark_done(path: Path, result: dict[str, Any], targets: Optional[str] = None) -> None:
    """全部済んだ回の戻り値を、対象の組の鍵と済んだ印として残す（#2950・#3152）。"""
    append_partial_row(path, {_DONE_KEY: result, _TARGETS_KEY: targets})


def other_done_totals(marks: list[dict[str, Any]], targets: Optional[str]) -> list[int]:
    """ほかの対象の組で全部済んだ回の銘柄の数（#3163）。"""
    totals: list[int] = []
    for mark in marks:
        done = mark.get(_DONE_KEY)
        if not isinstance(done, dict) or mark.get(_TARGETS_KEY) == targets:
            continue
        try:
            totals.append(int(done.get("total", 0)))
        except (TypeError, ValueError):
            continue
    return totals


def append_partial_row(path: Path, row: dict[str, Any]) -> None:
    """1銘柄の結果の行を書き足す。"""
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, default=float) + "\n")
        fh.flush()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row.get("market")), str(row.get("symbol")))


def done_keys(rows: list[dict[str, Any]]) -> set[tuple[str, str]]:
    return {row_key(r) for r in rows}


def drop_error_rows(rows: list[dict[str, Any]], keys: set[tuple[str, str]]) -> list[dict[str, Any]]:
    """keys の銘柄の失敗の行を除く。一時の失敗の銘柄を続きの回で回し直すため（#3759）。"""
    return [r for r in rows if r.get("error") is None or row_key(r) not in keys]
