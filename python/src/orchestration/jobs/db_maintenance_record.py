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

# 大きい表の上位10件（索引と TOAST を含む pg_total_relation_size の順。#2737）
_TOP_TABLES_SQL = """
SELECT n.nspname || '.' || c.relname AS table_name,
       pg_total_relation_size(c.oid) AS size_bytes
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE c.relkind IN ('r', 'p', 'm')
  AND n.nspname NOT IN ('pg_catalog', 'information_schema')
ORDER BY size_bytes DESC
LIMIT 10
"""


def fetch_top_tables(con: Any) -> list[dict[str, Any]] | None:
    """大きい表の上位10件を [{"table": 名前, "size_mb": MB}] で返す（取れなければ None）。"""
    try:
        rows = con.execute(_TOP_TABLES_SQL).fetchall()
        return [
            {"table": str(name), "size_mb": round(float(size or 0) / (1024 * 1024), 1)}
            for name, size in rows
        ]
    except Exception as e:
        logger.warning("大きい表の上位を取れず: %s", e)
        return None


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
    top_tables: list[dict[str, Any]] | None = None,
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
            "top_tables": list(top_tables) if top_tables is not None else None,
            "recorded_at": isoformat_utc(),
        }
        path = os.path.join(target_dir, f"{date_key}.json")
        write_json_atomic(path, payload)
        return path
    except Exception as e:
        logger.error("週次 DB メンテナンスの記録を書けず: %s", e, exc_info=True)
        return None
