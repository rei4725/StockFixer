"""results/settle の紙の約定の回の記録を読み返し、回ごとに1行の表を作る（#2909）。

書く側（orchestration/jobs/settle_record.py、#2876）は 9:05 とやり直しの回ごとに
<JST の日付>_<HHMMSS_ffffff>.json を書くが、読み返す道が無く、据え置き・失効・断りの数の
日ごとの動きを表で読めなかった。ここでは読むだけで、回ごとに1行の表（DataFrame）にする。
約定・DB・知らせ・記録の書き方には効かない。

- 名前が YYYY-MM-DD_HHMMSS_ffffff.json でないファイル、読めないファイル、壊れた JSON、
  オブジェクトでない JSON は警告を出して飛ばす
- 行き先ごとの件数は count_<行き先> の列にする。列は記録に出てきた順（名前の順に読む）
- その回の counts に行き先の鍵が無い・counts が無い（約定の処理ごと落ちた回）・数でない値は、
  0 でなく欠け（null）にする
- total は counts の件数の和（counts が dict でない、または int でない値があれば欠け）
- held_symbols は held_ で始まる行き先の銘柄を、出た順に重ねずに空白で並べる。
  orders が一覧でなければ欠け、据え置きが無ければ空の文字列
"""

import re
from typing import Any

import pandas as pd

from src.reporting.drift_check_trend import format_drift_check_csv
from src.reporting.json_reports import exact_int_or_none, read_named_json_files, text_or_none
from src.reporting.markdown_table import format_markdown_table, null_cell
from src.utils.logger import get_logger

logger = get_logger(__name__)

BASE_COLUMNS: list[str] = ["date", "run_at_jst", "total"]
TAIL_COLUMNS: list[str] = ["held_symbols", "error"]

COUNT_COLUMN_PREFIX = "count_"
HELD_PREFIX = "held_"

_NAME_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{6}_\d{6})\.json$")


def read_settle_files(record_dir: str) -> list[tuple[str, dict]]:
    """record_dir の <日付>_<時刻>.json を名前の順に読み、(日付, 中身) を返す。"""
    return [
        (stem[:10], data)
        for stem, data in read_named_json_files(
            record_dir, _NAME_PATTERN, "紙の約定の回の記録", logger
        )
    ]


def _counts(data: dict) -> dict[str, Any] | None:
    counts = data.get("counts")
    return {str(k): v for k, v in counts.items()} if isinstance(counts, dict) else None


def _total(counts: dict[str, Any] | None) -> int | None:
    if counts is None:
        return None
    values = [exact_int_or_none(v) for v in counts.values()]
    if any(v is None for v in values):
        return None
    return sum(v for v in values if v is not None)


def _held_symbols(data: dict) -> str | None:
    orders = data.get("orders")
    if not isinstance(orders, list):
        return None
    symbols: list[str] = []
    for order in orders:
        if not isinstance(order, dict):
            continue
        outcome, symbol = order.get("outcome"), order.get("symbol")
        if not isinstance(outcome, str) or not outcome.startswith(HELD_PREFIX):
            continue
        if isinstance(symbol, str) and symbol not in symbols:
            symbols.append(symbol)
    return " ".join(symbols)


def build_settle_trend(records: list[tuple[str, dict]]) -> pd.DataFrame:
    """(日付, 中身) の並び（名前の順）から、回ごとに1行の表を作る。"""
    outcomes: list[str] = []
    for _, data in records:
        for outcome in _counts(data) or {}:
            if outcome not in outcomes:
                outcomes.append(outcome)
    count_columns = [COUNT_COLUMN_PREFIX + outcome for outcome in outcomes]

    rows: list[dict] = []
    for date, data in records:
        counts = _counts(data)
        row: dict[str, Any] = {
            "date": date,
            "run_at_jst": text_or_none(data.get("run_at_jst")),
            "total": _total(counts),
        }
        for outcome, column in zip(outcomes, count_columns):
            row[column] = exact_int_or_none((counts or {}).get(outcome))
        row["held_symbols"] = _held_symbols(data)
        row["error"] = text_or_none(data.get("error"))
        rows.append(row)
    df = pd.DataFrame(rows, columns=BASE_COLUMNS + count_columns + TAIL_COLUMNS)
    # 欠けが混じっても 3.0 でなく 3 と出るよう、欠けを持てる整数の列にする
    return df.astype(dict.fromkeys(["total"] + count_columns, "Int64"))


def load_settle_trend(record_dir: str) -> pd.DataFrame:
    """record_dir の記録を読み、回ごとの表を返す。"""
    return build_settle_trend(read_settle_files(record_dir))


def tail_days(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """直近 days 日の行（その日の回はすべて）だけを残す。"""
    if days <= 0:
        return df.iloc[0:0].reset_index(drop=True)
    keep = sorted(df["date"].unique())[-days:]
    return df[df["date"].isin(keep)].reset_index(drop=True)


def format_settle_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（欠けは null。行が無ければ「データなし」）。"""
    return format_markdown_table(df, null_cell)


def format_settle_csv(df: pd.DataFrame) -> str:
    """表を CSV にする（欠けは null と書き、0 と分ける）。"""
    return format_drift_check_csv(df)
