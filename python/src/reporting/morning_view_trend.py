"""朝の目線の記録 morning_view_log を日ごとに1行で読み返す表を作る（#2806）。

書く側（reporting/morning_view_store.py）は東証の営業日ごとに目線と source を書き、
15:45 に答え合わせの騰落率を書き足すが、読み返すのは告知の文の集計だけで、
どの日にどの目線を出し、どの source で、当たったかを日の並びで読む道が無かった。
ここでは ViewRecord の並びを受け取るだけの純粋な関数で表（DataFrame）にする。
告知・記録の書き方には効かない。

- 答えは morning_view.judge_outcome で決める（前日の終値比の騰落率の符号）
- 答え合わせ前（actual_change_pct が欠け）と引き分け（0）の日は、outcome と hit の列を欠けにする
- hit の列を数えた数は、同じ並びに morning_view.tally を当てた全期間の勝ち負けと一致する
"""

from collections.abc import Sequence
from typing import Any

import pandas as pd

from src.reporting.markdown_table import format_markdown_table, null_cell
from src.reporting.morning_view import ViewRecord, judge_outcome

HIT_COLUMNS: list[str] = ["view_hit", "futures_hit", "always_up_hit"]

COLUMNS: list[str] = [
    "day",
    "view",
    "source",
    "futures_view",
    "actual_change_pct",
    "outcome",
] + HIT_COLUMNS


def _outcome(record: ViewRecord) -> str | None:
    if record.actual_change_pct is None:
        return None
    return judge_outcome(0.0, record.actual_change_pct)


def _row(record: ViewRecord) -> dict[str, Any]:
    outcome = _outcome(record)
    said = [record.view, record.futures_view, "up"]
    hits: list[bool | None] = [None if outcome is None else s == outcome for s in said]
    row: dict[str, Any] = {
        "day": record.day.isoformat(),
        "view": record.view,
        "source": record.source,
        "futures_view": record.futures_view,
        "actual_change_pct": record.actual_change_pct,
        "outcome": outcome,
    }
    row.update(zip(HIT_COLUMNS, hits))
    return row


def build_morning_view_trend(records: Sequence[ViewRecord]) -> pd.DataFrame:
    """ViewRecord の並びから、日の順に1日1行の表を作る。"""
    ordered = sorted(records, key=lambda r: r.day)
    df = pd.DataFrame([_row(r) for r in ordered], columns=COLUMNS)
    df["actual_change_pct"] = df["actual_change_pct"].astype("float64")
    # 欠けを None のまま持たせ、NaN の文字列の列にしない
    df["outcome"] = pd.Series([_outcome(r) for r in ordered], index=df.index, dtype=object)
    return df.astype(dict.fromkeys(HIT_COLUMNS, "boolean"))


def tail_days(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """直近 days 日の行だけを残す。"""
    if days <= 0:
        return df.iloc[0:0].reset_index(drop=True)
    return df.tail(days).reset_index(drop=True)


def format_morning_view_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（欠けは null。行が無ければ「データなし」）。"""
    return format_markdown_table(df, null_cell)


def format_morning_view_csv(df: pd.DataFrame) -> str:
    """表を CSV の文字列にする（欠けは null と書き、0・False と分ける）。"""
    return df.to_csv(index=False, na_rep="null")
