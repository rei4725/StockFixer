"""月報の「採点で飛ばした行」の節（#3632）。

採点で飛ばした行の記録（results/accuracy_skips の YYYY-MM-DD_<model_name>.json、
prediction/accuracy_skip_record.py）は手で流す accuracy_skip_trend.py でしか読み返せず、
その月に production と challenger が何件を何の理由で採点できなかったかが月報から読めなかった。
ここでは読むだけで、accuracy_skip_trend.py の load_accuracy_skip_trend で読んだ表から
日付が対象の月に入る行だけを使い、2つの表にする。

- 表1: model_name ごとに1行。記録の日数と、loaded・scored・saved の月の合計
- 表2: model_name と理由ごとに、月の延べが1以上のものだけ1行。延べの件数と0でなかった日数
- 欠けた値は合計から外す（全部欠けなら null）。記録が無い月は「データなし」
- monthly_report_trend.py は知らない節を読み飛ばすので、月報の読み返しの値は変わらない
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.reporting.accuracy_skip_trend import SKIP_COLUMN_PREFIX, load_accuracy_skip_trend
from src.reporting.markdown_table import format_markdown_table, null_cell

ACCURACY_SKIP_SECTION = "## 採点で飛ばした行"
_NO_DATA = "データなし"
_NO_REASON = "延べ1以上の理由なし"
_SUM_COLUMNS: list[str] = ["loaded", "scored", "saved"]


def _total(values: pd.Series) -> Any:
    """欠けを外した合計（全部欠けなら None）。"""
    present = values.dropna()
    return int(present.sum()) if len(present) else None


def _totals_table(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_name, group in df.groupby("model_name", sort=True):
        row: dict[str, Any] = {"model_name": model_name, "days": int(group["date"].nunique())}
        for column in _SUM_COLUMNS:
            row[column] = _total(group[column])
        rows.append(row)
    return pd.DataFrame(rows, columns=["model_name", "days", *_SUM_COLUMNS])


def _reasons_table(df: pd.DataFrame) -> pd.DataFrame:
    reason_columns = [c for c in df.columns if str(c).startswith(SKIP_COLUMN_PREFIX)]
    rows: list[dict[str, Any]] = []
    for model_name, group in df.groupby("model_name", sort=True):
        for column in reason_columns:
            present = group[column].dropna()
            total = int(present.sum()) if len(present) else 0
            if total < 1:
                continue
            rows.append(
                {
                    "model_name": model_name,
                    "reason": str(column)[len(SKIP_COLUMN_PREFIX) :],
                    "skipped": total,
                    "days_nonzero": int((present > 0).sum()),
                }
            )
    return pd.DataFrame(rows, columns=["model_name", "reason", "skipped", "days_nonzero"])


def accuracy_skip_lines(record_dir: str, target_month: str) -> list[str]:
    """日付が target_month（YYYY-MM）に入る採点で飛ばした行の記録を読み、節の行を返す。"""
    lines = [ACCURACY_SKIP_SECTION, ""]
    trend = load_accuracy_skip_trend(record_dir)
    df = trend[trend["date"].astype(str).str.startswith(f"{target_month}-")]
    if df.empty:
        return lines + [_NO_DATA, ""]
    lines += format_markdown_table(_totals_table(df), null_cell).split("\n") + [""]
    reasons = _reasons_table(df)
    if reasons.empty:
        return lines + [_NO_REASON, ""]
    return lines + format_markdown_table(reasons, null_cell).split("\n") + [""]
