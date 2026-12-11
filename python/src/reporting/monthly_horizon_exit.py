"""月報の「ホライズン決済」の節（#2982）。

ホライズン決済の内訳の記録（results/horizon_exit の YYYY-MM-DD_HHMMSS_ffffff.json、
1日2回）は月報に出ず、月にいくつ決済し、約定待ち・失敗で保有を何回残したかを月の単位で
読めなかった。日付が対象の月に入る記録を数え、1行の表にする。読むのは
reporting/horizon_exit_trend.py の load_horizon_exit_trend で、値は変えない。
欠け（null）はどの数にも数えない。monthly_report_trend.py は知らない節を読み飛ばすので、
月報の読み返しの値は変わらない。
no_position は、期限の過ぎた BUY の行が残るが保有が無い（多くは先に閉じた）銘柄の数（#3048）。
対象の延べ数は exited・no_position・zero_qty・pending・failed の和と合う。
"""

from __future__ import annotations

import pandas as pd

from src.reporting.horizon_exit_trend import load_horizon_exit_trend

HORIZON_EXIT_SECTION = "## ホライズン決済"
_NO_DATA = "ホライズン決済の記録データなし"
_HEADER = (
    "| 記録の回数 | 記録の日数 | 対象の延べ数 | exited | no_position | zero_qty | pending "
    "| failed | failed が1以上の日数 |"
)
_SEPARATOR = "|---|---|---|---|---|---|---|---|---|"
_SUM_COLUMNS = ["exited", "no_position", "zero_qty", "pending", "failed"]


def _total(df: pd.DataFrame, column: str) -> int:
    """column の和（欠けは数えない）。"""
    return int(df[column].sum(skipna=True))


def horizon_exit_lines(record_dir: str, target_month: str) -> list[str]:
    """日付が target_month（YYYY-MM）に入るホライズン決済の記録を数え、節の行を返す。"""
    lines = [HORIZON_EXIT_SECTION, ""]
    df = load_horizon_exit_trend(record_dir)
    if not df.empty:
        df = df[df["date"].astype(str).str.startswith(f"{target_month}-")]
    if df.empty:
        return lines + [_NO_DATA, ""]
    runs = len(df)
    days = int(df["date"].nunique())
    targets = _total(df, "targets_long") + _total(df, "targets_short")
    sums = " | ".join(str(_total(df, column)) for column in _SUM_COLUMNS)
    failed_days = int(df.loc[df["failed"].fillna(0) >= 1, "date"].nunique())
    row = f"| {runs} | {days} | {targets} | {sums} | {failed_days} |"
    return lines + [_HEADER, _SEPARATOR, row, ""]
