"""results/db_maintenance の週次の DB の手入れの記録を読み返し、1回1行の表を作る（#2560）。

書く側（orchestration/jobs/db_maintenance_record.py、#2532）は1日1件の JSON
（名前は JST の日付 YYYY-MM-DD.json）で、DB の大きさの週ごとの伸びや retention の削除行数の
推移を見るにはファイルを1つずつ開くしかなかった。ここでは読むだけで、日付の順に1回1行の表
（DataFrame）にする。本番のジョブ・retention・VACUUM・知らせには効かない。

- 名前が YYYY-MM-DD.json でないファイル、読めないファイル、壊れた JSON、
  オブジェクトでない JSON は警告を出して飛ばす
- 無い項目は空（None）にし、0 と分ける。deleted_rows が None の回は表ごとの列をすべて空にする
- size_change_mb は size_after_mb - size_before_mb。どちらかが空なら空
- 表ごとの削除行数は deleted_<表> の列を、記録に出てきた表の名前の順に足す
"""

import glob
import json
import os
import re
from typing import Any

import pandas as pd

from src.reporting.drift_check_trend import format_drift_check_csv, format_drift_check_markdown
from src.utils.logger import get_logger

logger = get_logger(__name__)

BASE_COLUMNS: list[str] = [
    "date",
    "size_before_mb",
    "size_after_mb",
    "size_change_mb",
    "deleted_total",
    "vacuumed",
    "elapsed_seconds",
    "error",
]

_NAME_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2})\.json$")


def read_db_maintenance_files(record_dir: str) -> list[tuple[str, dict]]:
    """record_dir の YYYY-MM-DD.json を日付の順に読み、(名前の日付, 中身) を返す。"""
    records: list[tuple[str, dict]] = []
    for path in sorted(glob.glob(os.path.join(record_dir, "*.json"))):
        match = _NAME_PATTERN.match(os.path.basename(path))
        if match is None:
            logger.warning("週次の DB の手入れの記録の名前の形が違うため飛ばす: %s", path)
            continue
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
            logger.warning("週次の DB の手入れの記録を読めず飛ばす: %s (%s)", path, e)
            continue
        if not isinstance(data, dict):
            logger.warning("週次の DB の手入れの記録の形が違うため飛ばす: %s", path)
            continue
        records.append((match.group(1), data))
    return sorted(records, key=lambda r: r[0])


def _integer(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _flag(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _deleted_rows(data: dict) -> dict[str, Any] | None:
    rows = data.get("deleted_rows")
    return {str(t): v for t, v in rows.items()} if isinstance(rows, dict) else None


def table_columns(tables: list[str]) -> list[str]:
    """表ごとの削除行数の列の名前（deleted_<表>）。"""
    return [f"deleted_{table}" for table in tables]


def _tables(records: list[tuple[str, dict]]) -> list[str]:
    names: set[str] = set()
    for _, data in records:
        names |= set((_deleted_rows(data) or {}).keys())
    return sorted(names)


def build_db_maintenance_trend(records: list[tuple[str, dict]]) -> pd.DataFrame:
    """(名前の日付, 中身) の並びから、日付の順に1回1行の表を作る。"""
    tables = _tables(records)
    columns = BASE_COLUMNS + table_columns(tables)
    rows: list[dict] = []
    for name_date, data in sorted(records, key=lambda r: r[0]):
        before = _number(data.get("size_before_mb"))
        after = _number(data.get("size_after_mb"))
        row: dict[str, Any] = {
            "date": _text(data.get("date")) or name_date,
            "size_before_mb": before,
            "size_after_mb": after,
            "size_change_mb": (
                (after - before) if before is not None and after is not None else None
            ),
            "deleted_total": _integer(data.get("deleted_total")),
            "vacuumed": _flag(data.get("vacuumed")),
            "elapsed_seconds": _number(data.get("elapsed_seconds")),
            "error": _text(data.get("error")),
        }
        deleted = _deleted_rows(data) or {}
        for table in tables:
            row[f"deleted_{table}"] = _integer(deleted.get(table))
        rows.append(row)
    df = pd.DataFrame(rows, columns=columns)
    # 空が混じっても 30.0 でなく 30 と出るよう、欠けを持てる整数の列にする
    int_columns = ["deleted_total"] + table_columns(tables)
    df = df.astype(dict.fromkeys(int_columns, "Int64"))
    float_columns = ["size_before_mb", "size_after_mb", "size_change_mb", "elapsed_seconds"]
    df = df.astype(dict.fromkeys(float_columns, "float64"))
    df["vacuumed"] = df["vacuumed"].astype("boolean")
    return df


def load_db_maintenance_trend(record_dir: str) -> pd.DataFrame:
    """record_dir の記録を読み、回ごとの表を返す。"""
    return build_db_maintenance_trend(read_db_maintenance_files(record_dir))


def format_db_maintenance_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（欠けは null。行が無ければ「データなし」）。"""
    return format_drift_check_markdown(df)


def format_db_maintenance_csv(df: pd.DataFrame) -> str:
    """表を CSV にする（欠けは null）。"""
    return format_drift_check_csv(df)
