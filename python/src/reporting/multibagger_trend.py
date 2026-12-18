"""results/multibagger の月次 multibagger の記録を読み返し、回ごとと候補の銘柄ごとの表を作る（#3590）。

書く側（orchestration/jobs/multibagger_record.py）は1回1件の JSON
（<JST の日付>_<時刻>_<マイクロ秒>.json）で、前の月と候補の出入りや保有の判定を比べるには
ファイルを1つずつ開くしかなかった。ここでは読むだけで、2つの表（DataFrame）にする。
本番のジョブには組み込まない。

- 名前の形が違うファイル、読めないファイル、壊れた JSON、オブジェクトでない JSON は
  警告を出して飛ばす
- 無い鍵・形の違う値は空にする。候補の一覧が読めない回の次の回は、出入りの数を空にする
- 補完で同じ月に2回あれば、両方を行にする
"""

import re
from collections import Counter
from typing import Any

import pandas as pd

from src.reporting.json_reports import (
    bool_or_none,
    exact_int_or_none,
    finite_number,
    read_named_json_files,
    text_or_none,
)
from src.reporting.markdown_table import format_markdown_table, null_cell
from src.utils.logger import get_logger

logger = get_logger(__name__)

RUN_COLUMNS: list[str] = [
    "date",
    "run",
    "market",
    "n_candidates",
    "n_new",
    "n_dropped",
    "n_hold",
    "n_scale_out",
    "n_exit",
    "n_other_action",
    "n_skipped",
    "screen_failed",
    "fundamentals_failed",
    "fundamentals_missing",
    "fundamentals_stale",
    "n_close_failed",
    "notified",
]

SYMBOL_COLUMNS: list[str] = [
    "market",
    "symbol",
    "n_runs",
    "first_date",
    "last_date",
    "last_score",
]

# 保有の判定の action（multibagger_job の _classify_position）と数える列
_ACTION_COLUMNS: dict[str, str] = {
    "HOLD": "n_hold",
    "SCALE_OUT": "n_scale_out",
    "EXIT": "n_exit",
}
_OTHER_ACTION_COLUMN = "n_other_action"

_FUNDAMENTALS_COLUMNS: dict[str, str] = {
    "fundamentals_failed": "failed",
    "fundamentals_missing": "missing",
    "fundamentals_stale": "stale",
}

_INT_COLUMNS: list[str] = [
    "n_candidates",
    "n_new",
    "n_dropped",
    *_ACTION_COLUMNS.values(),
    _OTHER_ACTION_COLUMN,
    "n_skipped",
    *_FUNDAMENTALS_COLUMNS,
    "n_close_failed",
]
_BOOL_COLUMNS: list[str] = ["screen_failed", "notified"]

_NAME_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{6}_\d{6})\.json$")


def _candidates(data: dict) -> list[dict] | None:
    """記録の候補のうち symbol が文字列の行（一覧が list でなければ None）。"""
    entries = data.get("candidates")
    if not isinstance(entries, list):
        return None
    return [e for e in entries if isinstance(e, dict) and isinstance(e.get("symbol"), str)]


def _list_len(value: Any) -> int | None:
    return len(value) if isinstance(value, list) else None


def _action_counts(data: dict) -> dict[str, int | None]:
    """保有の判定の action ごとの数（一覧が list でなければすべて空）。"""
    columns = [*_ACTION_COLUMNS.values(), _OTHER_ACTION_COLUMN]
    actions = data.get("position_actions")
    if not isinstance(actions, list):
        return dict.fromkeys(columns)
    counts: Counter[str] = Counter()
    for entry in actions:
        action = entry.get("action") if isinstance(entry, dict) else None
        column = _ACTION_COLUMNS.get(action) if isinstance(action, str) else None
        counts[column or _OTHER_ACTION_COLUMN] += 1
    return {column: counts.get(column, 0) for column in columns}


def _fundamentals(data: dict) -> dict[str, int | None]:
    fundamentals = data.get("fundamentals")
    if not isinstance(fundamentals, dict):
        return dict.fromkeys(_FUNDAMENTALS_COLUMNS)
    return {
        column: exact_int_or_none(fundamentals.get(key))
        for column, key in _FUNDAMENTALS_COLUMNS.items()
    }


def load_multibagger_records(record_dir: str) -> list[dict]:
    """record_dir の記録を名前（日時）の順に読み、中身に run（拡張子を除いた名前）を足して返す。"""
    records: list[dict] = []
    for run, data in read_named_json_files(
        record_dir, _NAME_PATTERN, "月次 multibagger の記録", logger
    ):
        records.append({**data, "run": run})
    return records


def _run_row(data: dict, previous: set[str] | None) -> tuple[dict, set[str] | None]:
    candidates = _candidates(data)
    symbols = None if candidates is None else {c["symbol"] for c in candidates}
    row: dict[str, Any] = {
        "date": text_or_none(data.get("date")),
        "run": data.get("run"),
        "market": text_or_none(data.get("market")),
        "n_candidates": None if candidates is None else len(candidates),
        "n_new": None,
        "n_dropped": None,
        "n_skipped": _list_len(data.get("skipped_positions")),
        "screen_failed": bool_or_none(data.get("screen_failed")),
        "n_close_failed": _list_len(data.get("close_failed")),
        "notified": bool_or_none(data.get("notified")),
    }
    if symbols is not None and previous is not None:
        row["n_new"] = len(symbols - previous)
        row["n_dropped"] = len(previous - symbols)
    row.update(_action_counts(data))
    row.update(_fundamentals(data))
    return row, symbols


def build_multibagger_runs(records: list[dict]) -> pd.DataFrame:
    """回ごとに1行の表にする（records は日時の順。最初の回の出入りの数は空）。"""
    rows: list[dict] = []
    previous: set[str] | None = None
    for data in records:
        row, previous = _run_row(data, previous)
        rows.append(row)
    df = pd.DataFrame(rows, columns=RUN_COLUMNS)
    # 空が混じっても 3.0 でなく 3 と出るよう、欠けを持てる整数・真偽の列にする
    df = df.astype(
        {**dict.fromkeys(_INT_COLUMNS, "Int64"), **dict.fromkeys(_BOOL_COLUMNS, "boolean")}
    )
    return df.reset_index(drop=True)


def build_multibagger_symbols(records: list[dict]) -> pd.DataFrame:
    """候補の銘柄ごとに1行の表にする（載った回の多い順、同じなら市場・銘柄の順）。"""
    table: dict[tuple[str | None, str], dict] = {}
    for data in records:
        candidates = _candidates(data)
        if candidates is None:
            continue
        market = text_or_none(data.get("market"))
        date = text_or_none(data.get("date"))
        seen: set[str] = set()
        for candidate in candidates:
            symbol = candidate["symbol"]
            entry = table.setdefault(
                (market, symbol),
                {"market": market, "symbol": symbol, "n_runs": 0, "first_date": date},
            )
            if symbol not in seen:
                entry["n_runs"] += 1
                seen.add(symbol)
            entry["last_date"] = date
            entry["last_score"] = finite_number(candidate.get("score"))
    df = pd.DataFrame(list(table.values()), columns=SYMBOL_COLUMNS)
    df = df.astype({"n_runs": "Int64", "last_score": "Float64"})
    df = df.sort_values(
        ["n_runs", "market", "symbol"], ascending=[False, True, True], kind="stable"
    )
    return df.reset_index(drop=True)


def format_multibagger_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（欠けは null。行が無ければ「データなし」）。"""
    return format_markdown_table(df, null_cell)


def format_multibagger_csv(df: pd.DataFrame) -> str:
    """表を CSV の文字列にする（欠けは null と書き、False・0 と分ける）。"""
    return df.to_csv(index=False, na_rep="null")
