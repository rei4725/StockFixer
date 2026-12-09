"""results/backup の日次の DB バックアップの記録を読み返し、日ごとに1行の表を作る（#2877）。

書く側（orchestration/jobs/backup_record.py、#2848）は1日1件の JSON で、DB の大きさの伸び・
かかった秒の伸び・失敗の日を見るにはファイルを1つずつ開くしかなかった。
ここでは読むだけで、日ごとに1行の表（DataFrame）にする。バックアップ・世代の掃除・知らせ・
記録の書き方には効かない。

- 名前が YYYY-MM-DD.json でないファイル、読めないファイル、壊れた JSON、
  オブジェクトでない JSON は警告を出して飛ばす（ops_alerts_trend.py と同じ扱い）
- 無い項目・型の違う項目は空（None）にし、0・False と分ける
- size_change_mb は前の行の size_mb との差（小数2桁に丸める）。最初の行と、どちらかが空の行は空
"""

from typing import Any

import pandas as pd

from src.reporting.drift_check_trend import (
    format_drift_check_csv,
    format_drift_check_markdown,
    read_drift_check_files,
)
from src.reporting.json_reports import bool_or_none, exact_int_or_none, float_or_none, text_or_none

COLUMNS: list[str] = [
    "date",
    "size_mb",
    "size_change_mb",
    "elapsed_seconds",
    "pruned_count",
    "failed",
    "backup_dir",
]


def build_backup_trend(records: list[tuple[str, dict]]) -> pd.DataFrame:
    """(日付, 中身) の並びから、日の順に1日1行の表を作る。"""
    rows: list[dict] = []
    previous: float | None = None
    for date, data in sorted(records, key=lambda r: r[0]):
        size = float_or_none(data.get("size_mb"))
        change = round(size - previous, 2) if size is not None and previous is not None else None
        row: dict[str, Any] = {
            "date": date,
            "size_mb": size,
            "size_change_mb": change,
            "elapsed_seconds": float_or_none(data.get("elapsed_seconds")),
            "pruned_count": exact_int_or_none(data.get("pruned_count")),
            "failed": bool_or_none(data.get("failed")),
            "backup_dir": text_or_none(data.get("backup_dir")),
        }
        rows.append(row)
        previous = size
    df = pd.DataFrame(rows, columns=COLUMNS)
    # 空が混じっても 3.0 でなく 3 と出るよう、欠けを持てる整数・真偽の列にする
    df = df.astype(dict.fromkeys(["size_mb", "size_change_mb", "elapsed_seconds"], "float64"))
    df["pruned_count"] = df["pruned_count"].astype("Int64")
    df["failed"] = df["failed"].astype("boolean")
    return df


def load_backup_trend(record_dir: str) -> pd.DataFrame:
    """record_dir の記録を読み、日ごとの表を返す。"""
    return build_backup_trend(read_drift_check_files(record_dir))


def format_backup_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（欠けは null。行が無ければ「データなし」）。"""
    return format_drift_check_markdown(df)


def format_backup_csv(df: pd.DataFrame) -> str:
    """表を CSV にする（欠けは null）。"""
    return format_drift_check_csv(df)
