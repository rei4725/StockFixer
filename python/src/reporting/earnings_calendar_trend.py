"""results/earnings_calendar の決算日の取り直しの記録を読み返し、回ごとに1行の表を作る（#2910）。

書く側（orchestration/jobs/earnings_calendar_record.py、#2863）は段の1回ごとに
<JST の日付>_<HHMMSS_ffffff>.json を書く。取れない銘柄・失敗の日ごとの動きを見るには
ファイルを1つずつ開くしかなかった。ここでは読むだけで、回ごとに1行の表（DataFrame）にする。
決算日の取り直し・記録の書き方には効かない。

- 名前の形が違うファイル、読めないファイル、壊れた JSON、オブジェクトでない JSON は
  警告を出して飛ばす（read_named_json_files）
- 無い項目・型の違う項目は空（None）にし、0 と分ける。段ごと落ちた回は数が空で error が出る
- empty・failed の銘柄は「;」でつないだ文字列にする。書く側の1件は銘柄の文字列
  （EarningsRefreshResult.failed は list[str]）。文字列でない1件は、dict なら symbol の文字列、
  null は null、ほかは str() で読む。リストでなければ空（None）
"""

import re
from typing import Any

import pandas as pd

from src.reporting.drift_check_trend import format_drift_check_csv, format_drift_check_markdown
from src.reporting.json_reports import exact_int_or_none, read_named_json_files, text_or_none
from src.utils.logger import get_logger

logger = get_logger(__name__)

_NAME_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{6}_\d{6})\.json$")

COLUMNS: list[str] = [
    "date",
    "run_at_jst",
    "targets",
    "saved",
    "empty_count",
    "failed_count",
    "empty_symbols",
    "failed_symbols",
    "error",
]

_COUNT_COLUMNS = ["targets", "saved", "empty_count", "failed_count"]


def _symbol_text(item: Any) -> str:
    """銘柄の並びの1件を文字列にする。"""
    if isinstance(item, str):
        return item
    if item is None:
        return "null"
    if isinstance(item, dict) and isinstance(item.get("symbol"), str):
        return str(item["symbol"])
    return str(item)


def _symbols_or_none(value: Any) -> str | None:
    """銘柄の並びを「;」でつなぐ。リストでなければ None。"""
    if not isinstance(value, list):
        return None
    return ";".join(_symbol_text(item) for item in value)


def read_earnings_calendar_files(record_dir: str) -> list[tuple[str, dict]]:
    """record_dir の記録を名前の順に読み、(名前, 中身) を返す（読めないものは飛ばす）。"""
    return read_named_json_files(record_dir, _NAME_PATTERN, "決算日の取り直しの記録", logger)


def build_earnings_calendar_trend(records: list[tuple[str, dict]]) -> pd.DataFrame:
    """(名前, 中身) の並びから、名前（JST の日付と時刻）の順に1回1行の表を作る。"""
    rows: list[dict[str, Any]] = []
    for name, data in sorted(records, key=lambda r: r[0]):
        date = text_or_none(data.get("date"))
        row: dict[str, Any] = {
            "date": date if date is not None else name[:10],
            "run_at_jst": text_or_none(data.get("run_at_jst")),
            "targets": exact_int_or_none(data.get("targets")),
            "saved": exact_int_or_none(data.get("saved")),
            "empty_count": exact_int_or_none(data.get("empty_count")),
            "failed_count": exact_int_or_none(data.get("failed_count")),
            "empty_symbols": _symbols_or_none(data.get("empty")),
            "failed_symbols": _symbols_or_none(data.get("failed")),
            "error": text_or_none(data.get("error")),
        }
        rows.append(row)
    df = pd.DataFrame(rows, columns=COLUMNS)
    # 空が混じっても 3.0 でなく 3 と出るよう、欠けを持てる整数の列にする
    for column in _COUNT_COLUMNS:
        df[column] = df[column].astype("Int64")
    return df


def load_earnings_calendar_trend(record_dir: str) -> pd.DataFrame:
    """record_dir の記録を読み、回ごとの表を返す。"""
    return build_earnings_calendar_trend(read_earnings_calendar_files(record_dir))


def format_earnings_calendar_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（欠けは null。行が無ければ「データなし」）。"""
    return format_drift_check_markdown(df)


def format_earnings_calendar_csv(df: pd.DataFrame) -> str:
    """表を CSV にする（欠けは null）。"""
    return format_drift_check_csv(df)
