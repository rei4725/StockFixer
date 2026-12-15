"""results/accuracy_rescore の採点の付け直しの記録を読み返し、流れの表を作る（#2911）。

書く側（prediction/accuracy_rescore_record.py、#2869）は1日・1 model_name ごとに
<JST の日付>_<model_name>.json を書くが、読み返す道が無く、直した件数と基準の足が合わない
件数・銘柄の日ごとの動きを表で読めなかった。ここでは読むだけで、日・model_name ごとに1行の
表（DataFrame）にする。本番のジョブ・採点・保存には効かない。

- 名前が YYYY-MM-DD_<model_name>.json でないファイル、読めないファイル、壊れた JSON、
  オブジェクトでない JSON は警告を出して飛ばす（名前の形は accuracy_skip_trend と同じ）
- 理由ごとの件数は skipped_<理由> の列にする。列は記録に出てきた順（日と model_name の順に読む）
- その日の記録に理由の鍵が無ければ、0 でなく欠け（null）にする。数でない値も欠けにする
- base_mismatch_rows が一覧（list）なら、その件数と、symbol を重ねずに並べた文字列を
  末尾の列にする。一覧でなければ両方とも欠け
"""

from typing import Any

import pandas as pd

from src.reporting.accuracy_skip_trend import (  # noqa: F401 SKIP_COLUMN_PREFIX は前の名前のまま出す
    SKIP_COLUMN_PREFIX,
    read_dated_model_files,
    skip_reason_columns,
    skipped_counts,
)
from src.reporting.drift_check_trend import format_drift_check_csv
from src.reporting.json_reports import exact_int_or_none
from src.reporting.markdown_table import format_markdown_table, null_cell
from src.utils.logger import get_logger

logger = get_logger(__name__)

BASE_COLUMNS: list[str] = ["date", "model_name", "horizon", "loaded", "seen", "fixed"]

_COUNT_COLUMNS: list[str] = ["horizon", "loaded", "seen", "fixed"]

# 基準の足が合わないで飛ばした行の件数と、銘柄を並べた文字列の列（理由の列の後ろ）
MISMATCH_COLUMNS: list[str] = ["base_mismatch_count", "base_mismatch_symbols"]


def read_accuracy_rescore_files(record_dir: str) -> list[tuple[str, str, dict]]:
    """record_dir の YYYY-MM-DD_<model_name>.json を日と model_name の順に読む。"""
    return read_dated_model_files(record_dir, "採点の付け直しの記録", logger)


def _base_mismatch(data: dict) -> tuple[int | None, str | None]:
    """一覧の件数と、symbol を重ねずに並べた文字列を返す（一覧でなければ両方とも欠け）。"""
    rows = data.get("base_mismatch_rows")
    if not isinstance(rows, list):
        return None, None
    symbols = {
        r["symbol"] for r in rows if isinstance(r, dict) and isinstance(r.get("symbol"), str)
    }
    return len(rows), ",".join(sorted(symbols))


def build_accuracy_rescore_trend(records: list[tuple[str, str, dict]]) -> pd.DataFrame:
    """(日付, model_name, 中身) の並びから、日・model_name の順に1行ずつの表を作る。"""
    ordered = sorted(records, key=lambda r: (r[0], r[1]))
    reasons, reason_columns = skip_reason_columns(ordered)

    rows: list[dict] = []
    for date, model_name, data in ordered:
        row: dict[str, Any] = {"date": date, "model_name": model_name}
        for column in _COUNT_COLUMNS:
            row[column] = exact_int_or_none(data.get(column))
        skipped = skipped_counts(data)
        for reason, column in zip(reasons, reason_columns):
            row[column] = exact_int_or_none(skipped.get(reason))
        row[MISMATCH_COLUMNS[0]], row[MISMATCH_COLUMNS[1]] = _base_mismatch(data)
        rows.append(row)
    df = pd.DataFrame(rows, columns=BASE_COLUMNS + reason_columns + MISMATCH_COLUMNS)
    # 欠けが混じっても 3.0 でなく 3 と出るよう、欠けを持てる整数の列にする
    return df.astype(dict.fromkeys(_COUNT_COLUMNS + reason_columns + MISMATCH_COLUMNS[:1], "Int64"))


def load_accuracy_rescore_trend(record_dir: str, model_name: str | None = None) -> pd.DataFrame:
    """record_dir の記録を読み、流れの表を返す（model_name を渡すとそのモデルだけ）。"""
    records = read_accuracy_rescore_files(record_dir)
    if model_name is not None:
        records = [r for r in records if r[1] == model_name]
    return build_accuracy_rescore_trend(records)


def format_accuracy_rescore_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（欠けは null。行が無ければ「データなし」）。"""
    return format_markdown_table(df, null_cell)


def format_accuracy_rescore_csv(df: pd.DataFrame) -> str:
    """表を CSV の文字列にする（欠けは null と書き、0 と分ける）。"""
    return format_drift_check_csv(df)
