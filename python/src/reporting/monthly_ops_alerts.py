"""月報の「運用アラート」の節（#3303）。

運用アラートの日次の記録（results/ops_alerts の YYYY-MM-DD.json、1日1件）は月報に出ず、
ルールが月に何日発動し、何日送ったかを月の単位で読めなかった。日付が対象の月に入る記録を数え、
記録の日数・dispatch ごとの日数と、ルールごとの発動した日数・連続回数の月の最大・threshold を
表にする。読むのは reporting/ops_alerts_trend.py の load_ops_alerts_trend で、値は変えない。
欠け（rules の無い記録・null）は記録の日数のほかには数えない。threshold は月の中で最後に
出た値。monthly_report_trend.py は知らない節を読み飛ばすので、月報の読み返しの値は変わらない。
"""

from __future__ import annotations

import pandas as pd

from src.reporting.ops_alerts_trend import load_ops_alerts_trend

OPS_ALERTS_SECTION = "## 運用アラート"
_NO_DATA = "運用アラートの記録データなし"
_DAYS_HEADER = "| 記録の日数 | dispatch ごとの日数 |"
_DAYS_SEPARATOR = "|---|---|"
_RULE_HEADER = "| ルール | 発動した日数 | 最大の連続回数 | threshold |"
_RULE_SEPARATOR = "|---|---|---|---|"
_EMPTY = "-"
_TRIGGERED_PREFIX = "triggered_"
# triggered_rule_ids の列と分けるため、ルールの名前は count_<id> の列から取る
_COUNT_PREFIX = "count_"


def _dispatch_text(df: pd.DataFrame) -> str:
    """dispatch の値ごとの日数（出た値の順。欠けは数えない）。"""
    values = df["dispatch"].dropna()
    if values.empty:
        return _EMPTY
    counts = values.value_counts(sort=False)
    return ", ".join(f"{value} {int(counts[value])}" for value in values.unique())


def _rule_row(df: pd.DataFrame, rule_id: str) -> str:
    triggered = int(df[f"{_TRIGGERED_PREFIX}{rule_id}"].fillna(False).astype(bool).sum())
    counts = df[f"{_COUNT_PREFIX}{rule_id}"].dropna()
    max_count = str(int(counts.max())) if not counts.empty else _EMPTY
    thresholds = df[f"threshold_{rule_id}"].dropna()
    threshold = str(int(thresholds.iloc[-1])) if not thresholds.empty else _EMPTY
    return f"| {rule_id} | {triggered} | {max_count} | {threshold} |"


def ops_alerts_lines(record_dir: str, target_month: str) -> list[str]:
    """日付が target_month（YYYY-MM）に入る運用アラートの記録を数え、節の行を返す。"""
    lines = [OPS_ALERTS_SECTION, ""]
    df = load_ops_alerts_trend(record_dir)
    if not df.empty:
        df = df[df["date"].astype(str).str.startswith(f"{target_month}-")]
    if df.empty:
        return lines + [_NO_DATA, ""]
    days = int(df["date"].nunique())
    rule_ids = [
        str(column)[len(_COUNT_PREFIX) :]
        for column in df.columns
        if str(column).startswith(_COUNT_PREFIX)
    ]
    lines += [_DAYS_HEADER, _DAYS_SEPARATOR, f"| {days} | {_dispatch_text(df)} |", ""]
    lines += [_RULE_HEADER, _RULE_SEPARATOR]
    lines += [_rule_row(df, rule_id) for rule_id in rule_ids]
    return lines + [""]
