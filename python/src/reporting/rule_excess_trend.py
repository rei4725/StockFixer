"""ルールの採点の行の超過の騰落の表（#3281）

rule_signal_outcomes の行（呼び出し側が DB から読んで渡す）を、ルール・向き・ホライズンごとに
n・hit_rate・mean_signed_return・n_excess・mean_signed_excess_return の表にする。
signed_excess_return は同じ日・同じ市場・同じホライズンの全銘柄の平均を引いた騰落に向きを
掛けたもの（#2520）。ルールをまたぐ overall の行も足す。読むだけで、何も書かない。
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any

import pandas as pd

from src.reporting.markdown_table import format_markdown_table

OVERALL = "overall"
EXCESS_TREND_COLUMNS = [
    "rule_name",
    "direction",
    "horizon",
    "n",
    "hit_rate",
    "mean_signed_return",
    "n_excess",
    "mean_signed_excess_return",
]
_DIRECTIONS: tuple[tuple[str, int], ...] = (("buy", 1), ("sell", -1))


def filter_signal_window(df: pd.DataFrame, days: int, as_of: date) -> pd.DataFrame:
    """signal_date が as_of の days 日前以後の行だけ残す（days が 0 以下なら全行）。"""
    if days <= 0 or df.empty:
        return df
    start = as_of - timedelta(days=days)
    signal_dates = pd.to_datetime(df["signal_date"]).dt.date
    return df[signal_dates >= start]


def _mean(values: pd.Series) -> float:
    nums = pd.to_numeric(values, errors="coerce").dropna()
    return float(nums.mean()) if len(nums) else math.nan


def _stats(rule: str, direction: str, horizon: int, sub: pd.DataFrame) -> dict[str, Any]:
    excess = pd.to_numeric(sub["signed_excess_return"], errors="coerce").dropna()
    hits = sub["hit"].dropna().astype(float)
    return {
        "rule_name": rule,
        "direction": direction,
        "horizon": int(horizon),
        "n": int(len(sub)),
        "hit_rate": float(hits.mean()) if len(hits) else math.nan,
        "mean_signed_return": _mean(sub["signed_return"]),
        "n_excess": int(len(excess)),
        "mean_signed_excess_return": float(excess.mean()) if len(excess) else math.nan,
    }


def _group_rows(rule: str, sub: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for direction, signal in _DIRECTIONS:
        by_dir = sub[sub["signal"] == signal]
        for horizon in sorted(by_dir["horizon"].unique()):
            rows.append(_stats(rule, direction, horizon, by_dir[by_dir["horizon"] == horizon]))
    return rows


def build_rule_excess_trend(outcomes: pd.DataFrame) -> pd.DataFrame:
    """ルール × 向き × ホライズンごとの表と、ルールをまたぐ overall の行を返す。"""
    if outcomes.empty:
        return pd.DataFrame(columns=EXCESS_TREND_COLUMNS)
    rows: list[dict[str, Any]] = []
    for rule in sorted(outcomes["rule_name"].astype(str).unique()):
        rows.extend(_group_rows(rule, outcomes[outcomes["rule_name"].astype(str) == rule]))
    rows.extend(_group_rows(OVERALL, outcomes))
    return pd.DataFrame(rows, columns=EXCESS_TREND_COLUMNS)


def _cell(value: Any) -> str:
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.4f}"
    return str(value)


def format_rule_excess_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（行が無ければ「データなし」）。NaN は空で出す。"""
    return format_markdown_table(df, _cell)
