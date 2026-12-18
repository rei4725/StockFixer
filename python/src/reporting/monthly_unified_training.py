"""月報の「統合モデルの学習」の節（#3609）。

統合モデルの学習の記録（results/unified_training の YYYY-MM-DD_<model_name>.json、
prediction/training_record.py）は手で流す unified_training_trend.py でしか読み返せず、
その月の学習が早く止まった回（best_iteration 0）や検証の数字のずれが月報から読めなかった。
ここでは読むだけで、日付が対象の月に入る記録を unified_training_trend.py の
load_unified_training_records と build_unified_training_trend に当て、1回の学習ごとに1行の表にする。

- 欠けた項目は null と書く。記録が無い月は「データなし」
- monthly_report_trend.py は知らない節を読み飛ばすので、月報の読み返しの値は変わらない
"""

from __future__ import annotations

from src.reporting.markdown_table import format_markdown_table, null_cell
from src.reporting.unified_training_trend import (
    build_unified_training_trend,
    load_unified_training_records,
)

UNIFIED_TRAINING_SECTION = "## 統合モデルの学習"
_NO_DATA = "データなし"
_COLUMNS: list[str] = [
    "date",
    "model_name",
    "best_iteration",
    "trees",
    "val_rows",
    "val_direction_accuracy",
    "val_rank_corr",
    "up_rate_gap",
]


def unified_training_lines(record_dir: str, target_month: str) -> list[str]:
    """日付が target_month（YYYY-MM）に入る統合モデルの学習の記録を読み、節の行を返す。"""
    lines = [UNIFIED_TRAINING_SECTION, ""]
    rows = [
        row
        for row in load_unified_training_records(record_dir)
        if str(row["date"]).startswith(f"{target_month}-")
    ]
    if not rows:
        return lines + [_NO_DATA, ""]
    df = build_unified_training_trend(rows)[_COLUMNS]
    return lines + format_markdown_table(df, null_cell).split("\n") + [""]
