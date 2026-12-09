"""results/horizon_exit のホライズン決済の内訳の記録を読み返し、流れの表を作る（#2687）。

書く側（orchestration/jobs/horizon_exit_record.py、#2675）は1回の決済ごとに
<JST の日付>_<HHMMSS_ffffff>.json を書くが、読み返す道が無く、保有なし・株数0・約定待ち・
失敗の日ごとの動きを表で読めなかった。ここでは読むだけで、1回ごとに1行の表（DataFrame）にする。
本番の決済・記録の書き方・ログには効かない。

- 名前が YYYY-MM-DD_HHMMSS_ffffff.json でないファイル、読めないファイル、壊れた JSON、
  オブジェクトでない JSON は警告を出して飛ばす
- 同じ日の2回（8:50 と 9:00）は別の行にする。対象なしの日（件数が全部0）も1行で出す
- counts の鍵が無い・数でない値は、0 でなく欠け（null）にする
- targets_long・targets_short は対象の銘柄の数（リストでなければ欠け）
- failed・no_position・exited・zero_qty・pending の銘柄名は ; でつなぐ（空のリストは空の文字列、リストでなければ欠け）
"""

import re
from typing import Any

import pandas as pd

from src.reporting.accuracy_skip_trend import tail_days as _tail_days
from src.reporting.drift_check_trend import format_drift_check_csv
from src.reporting.json_reports import exact_int_or_none, read_named_json_files
from src.reporting.markdown_table import format_markdown_table, null_cell
from src.utils.logger import get_logger

logger = get_logger(__name__)

COUNT_KEYS: list[str] = ["exited", "no_position", "zero_qty", "pending", "failed"]

_TARGET_COLUMNS: list[str] = ["targets_long", "targets_short"]

# 前からの2列の後に、exited・zero_qty・pending を足す（#2878）。既存の列の並びは変えない
_SYMBOL_KEYS: list[str] = ["failed", "no_position", "exited", "zero_qty", "pending"]

SYMBOL_COLUMNS: list[str] = [f"{key}_symbols" for key in _SYMBOL_KEYS]

COLUMNS: list[str] = ["date", "run_at_jst"] + _TARGET_COLUMNS + COUNT_KEYS + SYMBOL_COLUMNS

# 1つ目の組に「日付_時刻」をまとめて取り、日付（先頭10文字）を分ける
_NAME_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{6}_\d{6})\.json$")


def read_horizon_exit_files(record_dir: str) -> list[tuple[str, dict]]:
    """record_dir の YYYY-MM-DD_HHMMSS_ffffff.json を名前の順に読み、(名前, 中身) を返す。"""
    records = read_named_json_files(record_dir, _NAME_PATTERN, "ホライズン決済の内訳の記録", logger)
    records.sort(key=lambda r: r[0])
    return records


def _length(value: Any) -> int | None:
    return len(value) if isinstance(value, list) else None


def _joined(value: Any) -> str | None:
    if not isinstance(value, list):
        return None
    return ";".join(str(v) for v in value)


def _row(stem: str, data: dict) -> dict[str, Any]:
    run_at = data.get("run_at_jst")
    targets = data.get("targets")
    targets = targets if isinstance(targets, dict) else {}
    counts = data.get("counts")
    counts = counts if isinstance(counts, dict) else {}
    row: dict[str, Any] = {
        "date": stem[:10],
        "run_at_jst": run_at if isinstance(run_at, str) else None,
        "targets_long": _length(targets.get("long")),
        "targets_short": _length(targets.get("short")),
    }
    for key in COUNT_KEYS:
        row[key] = exact_int_or_none(counts.get(key))
    for key, column in zip(_SYMBOL_KEYS, SYMBOL_COLUMNS):
        row[column] = _joined(data.get(key))
    return row


def build_horizon_exit_trend(records: list[tuple[str, dict]]) -> pd.DataFrame:
    """(名前, 中身) の並びから、名前の順に1回ごとに1行の表を作る。"""
    ordered = sorted(records, key=lambda r: r[0])
    df = pd.DataFrame([_row(stem, data) for stem, data in ordered], columns=COLUMNS)
    # 欠けが混じっても 3.0 でなく 3 と出るよう、欠けを持てる整数の列にする
    return df.astype(dict.fromkeys(_TARGET_COLUMNS + COUNT_KEYS, "Int64"))


def load_horizon_exit_trend(record_dir: str) -> pd.DataFrame:
    """record_dir の記録を読み、流れの表を返す。"""
    return build_horizon_exit_trend(read_horizon_exit_files(record_dir))


def tail_days(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """直近 days 日の行だけを残す（同じ日の2回はどちらも残す）。"""
    return _tail_days(df, days)


def format_horizon_exit_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（欠けは null。行が無ければ「データなし」）。"""
    return format_markdown_table(df, null_cell)


def format_horizon_exit_csv(df: pd.DataFrame) -> str:
    """表を CSV の文字列にする（欠けは null と書き、0 と分ける）。"""
    return format_drift_check_csv(df)
