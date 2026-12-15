"""results/accuracy_skips の採点で飛ばした理由の記録を読み返し、流れの表を作る（#2674）。

書く側（prediction/accuracy_skip_record.py、#2648）は1日・1 model_name ごとに
<JST の日付>_<model_name>.json を書くが、読み返す道が無く、理由ごとの件数の日ごとの動きを
表で読めなかった。ここでは読むだけで、日・model_name ごとに1行の表（DataFrame）にする。
本番のジョブ・採点・保存には効かない。

- 名前が YYYY-MM-DD_<model_name>.json でないファイル、読めないファイル、壊れた JSON、
  オブジェクトでない JSON は警告を出して飛ばす
- 理由ごとの件数は skipped_<理由> の列にする。列は記録に出てきた順（日と model_name の順に読む）
- その日の記録に理由の鍵が無ければ、0 でなく欠け（null）にする。数でない値も欠けにする
- まだデータなしの行の一覧（#2786）があれば、件数といちばん古い predicted_at の列を末尾に足す
"""

import logging
import re
from typing import Any

import pandas as pd

from src.reporting.drift_check_trend import format_drift_check_csv
from src.reporting.json_reports import exact_int_or_none, read_named_json_files
from src.reporting.markdown_table import format_markdown_table, null_cell
from src.utils.logger import get_logger

logger = get_logger(__name__)

BASE_COLUMNS: list[str] = ["date", "model_name", "horizon", "loaded", "scored", "saved"]

_COUNT_COLUMNS: list[str] = ["horizon", "loaded", "scored", "saved"]

SKIP_COLUMN_PREFIX = "skipped_"

# まだデータなしの行の一覧（#2786）の件数と、いちばん古い predicted_at の列。
# どれかの記録に一覧の鍵があるときだけ、理由の列の後ろに足す。鍵の無い記録の行は欠け
NO_FUTURE_COLUMNS: list[str] = ["no_future_rows", "oldest_no_future_predicted_at"]

# 1つ目の組に「日付_model_name」をまとめて取り、日付（先頭10文字）と model_name に分ける
_NAME_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2}_.+)\.json$")


def read_dated_model_files(
    record_dir: str, label: str, log: logging.Logger
) -> list[tuple[str, str, dict]]:
    """record_dir の YYYY-MM-DD_<model_name>.json を日と model_name の順に読む。

    飛ばしたファイルの警告は、渡された log から label 付きで出す（#3336）。
    """
    records: list[tuple[str, str, dict]] = []
    for stem, data in read_named_json_files(record_dir, _NAME_PATTERN, label, log):
        records.append((stem[:10], stem[11:], data))
    records.sort(key=lambda r: (r[0], r[1]))
    return records


def read_accuracy_skip_files(record_dir: str) -> list[tuple[str, str, dict]]:
    """record_dir の YYYY-MM-DD_<model_name>.json を日と model_name の順に読む。"""
    return read_dated_model_files(record_dir, "採点で飛ばした理由の記録", logger)


def skipped_counts(data: dict) -> dict[str, Any]:
    """記録の skipped を、鍵を文字列にした辞書で返す（辞書でなければ空）。"""
    skipped = data.get("skipped")
    return {str(k): v for k, v in skipped.items()} if isinstance(skipped, dict) else {}


def skip_reason_columns(records: list[tuple[str, str, dict]]) -> tuple[list[str], list[str]]:
    """記録に出た順に理由を集め、(理由, skipped_<理由> の列名) を返す。"""
    reasons: list[str] = []
    for _, _, data in records:
        for reason in skipped_counts(data):
            if reason not in reasons:
                reasons.append(reason)
    return reasons, [SKIP_COLUMN_PREFIX + reason for reason in reasons]


def _no_future(data: dict) -> tuple[int | None, str | None]:
    """一覧の件数と、いちばん古い predicted_at を返す（一覧でなければ両方とも欠け）。"""
    rows = data.get("no_future_rows")
    if not isinstance(rows, list):
        return None, None
    stamps = [
        r["predicted_at"]
        for r in rows
        if isinstance(r, dict) and isinstance(r.get("predicted_at"), str)
    ]
    return len(rows), (min(stamps) if stamps else None)


def build_accuracy_skip_trend(records: list[tuple[str, str, dict]]) -> pd.DataFrame:
    """(日付, model_name, 中身) の並びから、日・model_name の順に1行ずつの表を作る。"""
    ordered = sorted(records, key=lambda r: (r[0], r[1]))
    reasons, reason_columns = skip_reason_columns(ordered)
    has_no_future = any("no_future_rows" in data for _, _, data in ordered)
    extra_columns = NO_FUTURE_COLUMNS if has_no_future else []

    rows: list[dict] = []
    for date, model_name, data in ordered:
        row: dict[str, Any] = {"date": date, "model_name": model_name}
        for column in _COUNT_COLUMNS:
            row[column] = exact_int_or_none(data.get(column))
        skipped = skipped_counts(data)
        for reason, column in zip(reasons, reason_columns):
            row[column] = exact_int_or_none(skipped.get(reason))
        if has_no_future:
            row[NO_FUTURE_COLUMNS[0]], row[NO_FUTURE_COLUMNS[1]] = _no_future(data)
        rows.append(row)
    df = pd.DataFrame(rows, columns=BASE_COLUMNS + reason_columns + extra_columns)
    # 欠けが混じっても 3.0 でなく 3 と出るよう、欠けを持てる整数の列にする
    return df.astype(dict.fromkeys(_COUNT_COLUMNS + reason_columns + extra_columns[:1], "Int64"))


def load_accuracy_skip_trend(record_dir: str, model_name: str | None = None) -> pd.DataFrame:
    """record_dir の記録を読み、流れの表を返す（model_name を渡すとそのモデルだけ）。"""
    records = read_accuracy_skip_files(record_dir)
    if model_name is not None:
        records = [r for r in records if r[1] == model_name]
    return build_accuracy_skip_trend(records)


def tail_days(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """直近 days 日の行だけを残す。"""
    if days <= 0:
        return df.iloc[0:0].reset_index(drop=True)
    keep = sorted(df["date"].unique())[-days:]
    return df[df["date"].isin(keep)].reset_index(drop=True)


def format_accuracy_skip_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（欠けは null。行が無ければ「データなし」）。"""
    return format_markdown_table(df, null_cell)


def format_accuracy_skip_csv(df: pd.DataFrame) -> str:
    """表を CSV の文字列にする（欠けは null と書き、0 と分ける）。"""
    return format_drift_check_csv(df)
