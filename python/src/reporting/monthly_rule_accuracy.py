"""月報の「ルールシグナルの的中率と基準（28日・5日先）」の節（#2616）。

ルールシグナルの日々の採点（results/rule_accuracy の YYYY-MM-DD.json）は月報に出なかった。
ファイルの日付が対象の月に入る最新の1ファイルの 28d の窓・5日先から、overall の buy/sell と、
n が1以上のルール×向きを1行ずつ書く。読むのは reporting/rule_accuracy_trend.py の関数で、
値は変えない。見出しは monthly_report_trend.py の前方一致に当たらないので、読み返しの値は
変わらない。
"""

from __future__ import annotations

import math
from typing import Any, Optional

import pandas as pd

from src.reporting.monthly_format import _pct, _pt
from src.reporting.rule_accuracy_trend import (
    OVERALL_RULE,
    build_rule_accuracy_summary_trend,
    build_rule_accuracy_trend,
    filter_rule_trend,
    load_rule_accuracy_reports,
)

RULE_ACCURACY_SECTION = "## ルールシグナルの的中率と基準（28日・5日先）"
_WINDOW = "28d"
_HORIZON = "5"
_NO_DATA = "ルールの採点データなし"
_HEADER = "| ルール | 向き | n | 的中率 | 基準 | 差 | 平均の損益 |"


def _value(value: Any) -> Optional[float]:
    if value is None:
        return None
    number = float(value)
    return None if math.isnan(number) else number


def _rows(df: pd.DataFrame) -> list[str]:
    df = filter_rule_trend(df, window=_WINDOW, horizon=_HORIZON)
    df = df[df["n"].fillna(0) >= 1]
    return [
        f"| {r.rule} | {r.direction} | {int(r.n)} "
        f"| {_pct(_value(r.hit_rate))} | {_pct(_value(r.baseline_rate))} "
        f"| {_pt(_value(r.edge))} | {_pct(_value(r.mean_signed_return))} |"
        for r in df.itertuples(index=False)
    ]


def rule_accuracy_lines(accuracy_dir: str, target_month: str) -> list[str]:
    """ファイルの日付が target_month（YYYY-MM）に入る最新の1ファイルの節の行を返す。"""
    lines = [RULE_ACCURACY_SECTION, ""]
    in_month = [
        report
        for report in load_rule_accuracy_reports(accuracy_dir)
        if str(report.get("_file_date", "")).startswith(f"{target_month}-")
    ]
    if not in_month:
        return lines + [_NO_DATA, ""]
    latest = in_month[-1]
    overall = filter_rule_trend(build_rule_accuracy_summary_trend([latest]), rule=OVERALL_RULE)
    rows = _rows(overall) + _rows(build_rule_accuracy_trend([latest]))
    lines.append(f"採点の日付: {latest['_file_date']}（{latest.get('market', 'N/A')}）")
    lines.append("")
    if not rows:
        return lines + [_NO_DATA, ""]
    return lines + [_HEADER, "|---|---|---|---|---|---|---|", *rows, ""]
