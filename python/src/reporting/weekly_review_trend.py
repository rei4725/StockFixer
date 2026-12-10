"""results/weekly_review の週の講評の記録を読み返し、週ごとに1行の表を作る（#2983）。

書く側（reporting/weekly_review_record.py、#2936）は週次レポートの回ごとに <week_start>.json に
講評と Claude に渡した要約の文を書くが、読み返す道が無く、講評が欠けた週や前の週の懸念点を
ファイルを1つずつ開かずに見られなかった。ここでは JSON を読むだけで、週ごとに1行の表
（DataFrame）にし、1つの週の講評と要約の文を取り出す。講評の生成・記録の書き方には効かない。

- 週はファイル名（YYYY-MM-DD.json）の日付で、名前の順に並べる
- 名前の形が違うファイル、読めないファイル、壊れた JSON、オブジェクトでない JSON は警告を出して飛ばす
- has_review は講評が空でない文字列のときだけ True。null の週は False
- review_chars・digest_chars は文字列のときの字数。文字列でなければ欠け（null）
"""

import re
from typing import Any

import pandas as pd

from src.reporting.drift_check_trend import format_drift_check_csv
from src.reporting.json_reports import read_named_json_files, text_or_none
from src.reporting.markdown_table import format_markdown_table, null_cell
from src.utils.logger import get_logger

logger = get_logger(__name__)

COLUMNS: list[str] = [
    "week_start",
    "recorded_at",
    "model",
    "has_review",
    "review_chars",
    "digest_chars",
]

_NAME_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2})\.json$")


def read_weekly_review_files(record_dir: str) -> list[tuple[str, dict]]:
    """record_dir の <week_start>.json を週の順に読み、(週の月曜, 中身) を返す。"""
    return read_named_json_files(record_dir, _NAME_PATTERN, "週の講評の記録", logger)


def _chars(value: Any) -> int | None:
    return len(value) if isinstance(value, str) else None


def build_weekly_review_trend(records: list[tuple[str, dict]]) -> pd.DataFrame:
    """(週の月曜, 中身) の並び（週の順）から、週ごとに1行の表を作る。"""
    rows: list[dict] = []
    for week_start, data in records:
        review = data.get("review")
        rows.append(
            {
                "week_start": week_start,
                "recorded_at": text_or_none(data.get("recorded_at")),
                "model": text_or_none(data.get("model")),
                "has_review": isinstance(review, str) and review != "",
                "review_chars": _chars(review),
                "digest_chars": _chars(data.get("digest")),
            }
        )
    df = pd.DataFrame(rows, columns=COLUMNS)
    # 欠けが混じっても 3.0 でなく 3 と出るよう、欠けを持てる整数の列にする
    return df.astype(dict.fromkeys(["review_chars", "digest_chars"], "Int64"))


def load_weekly_review_trend(record_dir: str) -> pd.DataFrame:
    """record_dir の記録を読み、週ごとの表を返す。"""
    return build_weekly_review_trend(read_weekly_review_files(record_dir))


def tail_weeks(df: pd.DataFrame, weeks: int) -> pd.DataFrame:
    """直近 weeks 週の行だけを残す。"""
    if weeks <= 0:
        return df.iloc[0:0].reset_index(drop=True)
    keep = sorted(df["week_start"].unique())[-weeks:]
    return df[df["week_start"].isin(keep)].reset_index(drop=True)


def find_week(records: list[tuple[str, dict]], week_start: str) -> dict | None:
    """週の月曜が week_start の記録の中身を返す。無ければ None。"""
    for name, data in records:
        if name == week_start:
            return data
    return None


def _text_or_null(value: Any) -> str:
    return value if isinstance(value, str) else "null"


def format_week_text(week_start: str, data: dict) -> str:
    """1つの週の講評と要約の文を、手を加えずに並べた文字列にする（無い値は null）。"""
    return (
        f"# week_start: {week_start}\n"
        f"- recorded_at: {_text_or_null(data.get('recorded_at'))}\n"
        f"- model: {_text_or_null(data.get('model'))}\n"
        f"\n## review\n{_text_or_null(data.get('review'))}\n"
        f"\n## digest\n{_text_or_null(data.get('digest'))}\n"
    )


def format_weekly_review_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（欠けは null。行が無ければ「データなし」）。"""
    return format_markdown_table(df, null_cell)


def format_weekly_review_csv(df: pd.DataFrame) -> str:
    """表を CSV にする（欠けは null と書き、0 と分ける）。"""
    return format_drift_check_csv(df)
