"""日次の DB バックアップの結果を results/backup に残す（#2848）。

今までは大きさ・かかった秒・掃除した数・成否がログと Discord にしか無く、
ログが回ると DB の大きさの伸びとバックアップの遅れ・失敗の日を読み返せなかった。
ここでは1日1件の JSON（ファイル名は JST の日付）を書くだけで、pg_dump・世代の掃除・知らせには効かない。
同じ日のやり直しは上書きする。書けなくても例外は外に出さず、logger.error に残す。
error の文字は pg_dump の出力が混じるため書かず、失敗したかだけを残す。
書き方は alert_record.py（#2838）に合わせる。
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Mapping

from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import get_results_dir
from src.utils.japan_time import isoformat_utc, now_jst
from src.utils.logger import get_logger

logger = get_logger(__name__)

BACKUP_RECORD_SUBDIR = "backup"


def get_backup_record_dir() -> str:
    """記録の置き場（results/backup）を返す。"""
    return os.path.join(get_results_dir(), BACKUP_RECORD_SUBDIR)


def _backup_dir_name(backup_path: Any) -> str | None:
    """backup_path（<root>/<YYYYMMDD_HHMMSS>/stockfixer.dump）からフォルダの名前だけを返す。"""
    if not backup_path:
        return None
    return os.path.basename(os.path.dirname(str(backup_path))) or None


def write_backup_record(
    result: Mapping[str, Any],
    out_dir: str | None = None,
    now: datetime | None = None,
) -> str | None:
    """その日のバックアップの結果を <out_dir>/<JST の日付>.json に書き、書いたパスを返す（失敗したら None）。

    result は run_db_backup の戻り値で、読むだけで変えない。
    """
    try:
        stamp = now if now is not None else now_jst()
        target_dir = out_dir if out_dir is not None else get_backup_record_dir()
        os.makedirs(target_dir, exist_ok=True)
        date_key = stamp.strftime("%Y-%m-%d")
        payload = {
            "date": date_key,
            "recorded_at": isoformat_utc(),
            "size_mb": float(result.get("size_mb") or 0.0),
            "elapsed_seconds": float(result.get("elapsed_seconds") or 0.0),
            "pruned_count": int(result.get("pruned_count") or 0),
            "failed": bool(result.get("error")),
            "backup_dir": _backup_dir_name(result.get("backup_path")),
        }
        path = os.path.join(target_dir, f"{date_key}.json")
        write_json_atomic(path, payload)
        return path
    except Exception as e:
        logger.error("バックアップの日次の記録を書けず: %s", e, exc_info=True)
        return None
