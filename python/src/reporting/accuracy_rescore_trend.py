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

import re
from typing import Any

import pandas as pd

from src.reporting.drift_check_trend import format_drift_check_csv
from src.reporting.json_reports import exact_int_or_none, read_named_json_files
from src.reporting.markdown_table import format_markdown_table, null_cell
from src.utils.logger import get_logger

logger = get_logger(__name__)

BASE_COLUMNS: list[str] = ["date", "model_name", "horizon", "loaded", "seen", "fixed"]

_COUNT_COLUMNS: list[str] = ["horizon", "loaded", "seen", "fixed"]

SKIP_COLUMN_PREFIX = "skipped_"

# 基準の足が合わないで飛ばした行の件数と、銘柄を並べた文字列の列（理由の列の後ろ）
MISMATCH_COLUMNS: list[str] = ["base_mismatch_count", "base_mismatch_symbols"]

# 1つ目の組に「日付_model_name」をまとめて取り、日付（先頭10文字）と model_name に分ける
_NAME_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2}_.+)\.json$")


def read_accuracy_rescore_files(record_dir: str) -> list[tuple[str, str, dict]]:
    """record_dir の YYYY-MM-DD_<model_name>.json を日と model_name の順に読む。"""
    records: list[tuple[str, str, dict]] = []
    for stem, data in read_named_json_files(
        record_dir, _NAME_PATTERN, "採点の付け直しの記録", logger
    ):
        records.append((stem[:10], stem[11:], data))
    records.sort(key=lambda r: (r[0], r[1]))
    return records


def _skipped(data: dict) -> dict[str, Any]:
    skipped = data.get("skipped")
    return {str(k): v for k, v in skipped.items()} if isinstance(skipped, dict) else {}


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
    reasons: list[str] = []
    for _, _, data in ordered:
        for reason in _skipped(data):
            if reason not in reasons:
                reasons.append(reason)
    reason_columns = [SKIP_COLUMN_PREFIX + reason for reason in reasons]

    rows: list[dict] = []
    for date, model_name, data in ordered:
        row: dict[str, Any] = {"date": date, "model_name": model_name}
        for column in _COUNT_COLUMNS:
            row[column] = exact_int_or_none(data.get(column))
        skipped = _skipped(data)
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
