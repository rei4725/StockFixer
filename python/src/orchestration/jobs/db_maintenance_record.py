"""週次の DB の手入れの1回を results/db_maintenance に残す（#2532）。

今までは前後の DB の大きさ・retention の表ごとの削除行数・VACUUM の有無・所要時間・エラーが
ログの行と Discord の知らせにだけあり、ログが回った後は週をまたいで読み返せなかった。
ここでは1日1件の JSON（ファイル名は JST の日付。同じ日のやり直しは上書き）を書くだけで、
retention・VACUUM・知らせ・大きさの警告には効かない。書けなくても例外は外に出さず、
logger.error に残す。
"""

import os
from datetime import datetime
from typing import Any

from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import get_results_dir
from src.utils.japan_time import isoformat_utc, now_jst, to_jst
from src.utils.logger import get_logger

logger = get_logger(__name__)

DB_MAINTENANCE_SUBDIR = "db_maintenance"


def get_db_maintenance_record_dir() -> str:
    """記録の置き場（results/db_maintenance）を返す。"""
    return os.path.join(get_results_dir(), DB_MAINTENANCE_SUBDIR)


def write_db_maintenance_record(
    size_before_mb: float,
    size_after_mb: float,
    deleted_rows: dict[str, int] | None,
    vacuumed: bool,
    elapsed_seconds: float,
    error: str | None,
    out_dir: str | None = None,
    now: datetime | None = None,
) -> str | None:
    """1回の手入れを <out_dir>/<JST の日付>.json に書き、書いたパスを返す（失敗したら None）。"""
    try:
        stamp = to_jst(now) if now is not None else now_jst()
        target_dir = out_dir if out_dir is not None else get_db_maintenance_record_dir()
        os.makedirs(target_dir, exist_ok=True)
        date_key = stamp.strftime("%Y-%m-%d")
        rows = dict(deleted_rows) if deleted_rows is not None else None
        payload: dict[str, Any] = {
            "date": date_key,
            "size_before_mb": size_before_mb,
            "size_after_mb": size_after_mb,
            "deleted_rows": rows,
            "deleted_total": sum(rows.values()) if rows is not None else None,
            "vacuumed": vacuumed,
            "elapsed_seconds": elapsed_seconds,
            "error": error,
            "recorded_at": isoformat_utc(),
        }
        path = os.path.join(target_dir, f"{date_key}.json")
        write_json_atomic(path, payload)
        return path
    except Exception as e:
        logger.error("週次 DB メンテナンスの記録を書けず: %s", e, exc_info=True)
        return None
