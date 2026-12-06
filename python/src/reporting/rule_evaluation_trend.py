"""results/rule_evaluation の週次ルール評価の回の記録を読み返し、回ごとに1行の表を作る（#2559）。

書く側（orchestration/jobs/rule_evaluation_record.py、#2533）は回ごとに1件の JSON
（名前は JST の日付と時刻 YYYY-MM-DD_HHMMSS.json）で、有効な銘柄の数の週ごとの動きや、
同じ銘柄が何週続けて落ちたかを見るにはファイルを1つずつ開くしかなかった。ここでは読むだけで、
回ごとに1行の表（DataFrame）にする。本番のジョブ・評価・知らせには効かない。

- 名前が YYYY-MM-DD_HHMMSS.json でないファイル、読めないファイル、壊れた JSON、
  オブジェクトでない JSON は警告を出して飛ばす
- 無い項目は空（None）にし、0 と分ける。failed_symbols が空のリストなら数は 0、名前は空の文字
- 落ちた銘柄の名前は空白でつなぐ（CSV の区切りとぶつけない）
- 選ばれたルールごとの数は「ルール名=数」を名前の順に空白でつなぐ。鍵の無い古い記録は空（#2722）
"""

import re
from typing import Any

import pandas as pd

from src.reporting.drift_check_trend import format_drift_check_csv, format_drift_check_markdown
from src.reporting.json_reports import int_or_none, read_named_json_files
from src.utils.logger import get_logger

logger = get_logger(__name__)

COUNT_COLUMNS: list[str] = [
    "evaluated",
    "effective",
    "skipped",
    "errors",
    "symbol_errors",
    "other_errors",
]

COLUMNS: list[str] = (
    ["run", "recorded_at", "market"]
    + COUNT_COLUMNS
    + ["n_failed_symbols", "failed_symbols", "skipped_kept_sell_only", "best_rule_counts"]
)

_NAME_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{6})\.json$")


def read_rule_evaluation_files(record_dir: str) -> list[tuple[str, dict]]:
    """record_dir の YYYY-MM-DD_HHMMSS.json を回の順に読み、(名前の時刻, 中身) を返す。"""
    return sorted(
        read_named_json_files(record_dir, _NAME_PATTERN, "週次ルール評価の回の記録", logger),
        key=lambda r: r[0],
    )


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _failed_symbols(value: Any) -> tuple[int | None, str | None]:
    if not isinstance(value, list):
        return None, None
    names = [str(s) for s in value]
    return len(names), " ".join(names)


def _best_rule_counts(value: Any) -> str | None:
    # 鍵が無い古い記録（#2722 の前）とオブジェクトでない値は欠けにする
    if not isinstance(value, dict):
        return None
    return " ".join(f"{name}={value[name]}" for name in sorted(value, key=str))


def build_rule_evaluation_trend(records: list[tuple[str, dict]]) -> pd.DataFrame:
    """(名前の時刻, 中身) の並びから、回の順に1回1行の表を作る。"""
    rows: list[dict] = []
    for run, data in sorted(records, key=lambda r: r[0]):
        n_failed, failed = _failed_symbols(data.get("failed_symbols"))
        row: dict[str, Any] = {
            "run": run,
            "recorded_at": _text(data.get("recorded_at")),
            "market": _text(data.get("market")),
        }
        for column in COUNT_COLUMNS:
            row[column] = int_or_none(data.get(column))
        row["n_failed_symbols"] = n_failed
        row["failed_symbols"] = failed
        row["skipped_kept_sell_only"] = int_or_none(data.get("skipped_kept_sell_only"))
        row["best_rule_counts"] = _best_rule_counts(data.get("best_rule_counts"))
        rows.append(row)
    df = pd.DataFrame(rows, columns=COLUMNS)
    # 空が混じっても 28.0 でなく 28 と出るよう、欠けを持てる整数の列にする
    int_columns = COUNT_COLUMNS + ["n_failed_symbols", "skipped_kept_sell_only"]
    return df.astype(dict.fromkeys(int_columns, "Int64"))


def load_rule_evaluation_trend(record_dir: str) -> pd.DataFrame:
    """record_dir の記録を読み、回ごとの表を返す。"""
    return build_rule_evaluation_trend(read_rule_evaluation_files(record_dir))


def format_rule_evaluation_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（欠けは null。行が無ければ「データなし」）。"""
    return format_drift_check_markdown(df)


def format_rule_evaluation_csv(df: pd.DataFrame) -> str:
    """表を CSV にする（欠けは null）。"""
    return format_drift_check_csv(df)
