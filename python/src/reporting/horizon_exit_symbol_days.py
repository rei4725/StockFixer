"""ホライズン決済の記録の銘柄の一覧を、種類・銘柄ごとに1行の表にする（#3304）。

書く側（orchestration/jobs/horizon_exit_record.py）は1回の決済ごとに failed・no_position・
pending・zero_qty・exited の銘柄の一覧を書くが、読み返しの表（horizon_exit_trend.py）は
1回1行で銘柄を ; でつなぐだけで、同じ銘柄が何日残り続けたかは読めなかった。
ここでは読むだけで、種類・銘柄ごとに、載った日数・載った回数・最初の日・最後の日・
その種類の鍵があった日数を1行にする。本番の決済・記録の書き方には効かない。

- 読み方は horizon_exit_trend.read_horizon_exit_files と同じ（壊れたファイルは警告で飛ばす）
- 日付はファイルの名前の先頭10文字（JST の日付）。同じ日の2回（8:50 と 9:00）は1日と数え、回数は2と数える
- 一覧の鍵が無いか null の記録は、その種類の recorded_days に数えない（空のリストは数える）
- 一覧の項目は空でない文字だけを銘柄にする。1回の中で同じ銘柄が2度載っても1回と数える
"""

from typing import Any

import pandas as pd

from src.reporting.horizon_exit_trend import read_horizon_exit_files
from src.reporting.markdown_table import format_markdown_table, null_str_cell

# 種類の名前（記録の鍵と同じ）。表の並びもこの順にする
SYMBOL_KINDS: tuple[str, ...] = ("failed", "no_position", "pending", "zero_qty", "exited")

HORIZON_EXIT_SYMBOL_DAYS_COLUMNS: list[str] = [
    "kind",
    "symbol",
    "days",
    "runs",
    "first_date",
    "last_date",
    "recorded_days",
]


def _symbols(entries: list[Any]) -> list[str]:
    """一覧から空でない文字の銘柄を、重なりを除いて載った順に返す。"""
    seen: list[str] = []
    for item in entries:
        if isinstance(item, str) and item and item not in seen:
            seen.append(item)
    return seen


def build_horizon_exit_symbol_days(records: list[tuple[str, dict]]) -> pd.DataFrame:
    """(名前, 中身) の並びから、種類・銘柄ごとに1行の表を作る。"""
    recorded: dict[str, set[str]] = {}
    dates: dict[tuple[str, str], list[str]] = {}
    runs: dict[tuple[str, str], int] = {}
    for stem, data in sorted(records, key=lambda r: r[0]):
        date = stem[:10]
        for kind in SYMBOL_KINDS:
            entries = data.get(kind)
            if not isinstance(entries, list):
                continue
            recorded.setdefault(kind, set()).add(date)
            for symbol in _symbols(entries):
                row_key = (kind, symbol)
                days = dates.setdefault(row_key, [])
                if not days or days[-1] != date:
                    days.append(date)
                runs[row_key] = runs.get(row_key, 0) + 1

    order = {kind: i for i, kind in enumerate(SYMBOL_KINDS)}
    rows: list[list] = [
        [kind, symbol, len(days), runs[(kind, symbol)], days[0], days[-1], len(recorded[kind])]
        for (kind, symbol), days in sorted(dates.items(), key=lambda i: (order[i[0][0]], i[0][1]))
    ]
    df = pd.DataFrame(rows, columns=HORIZON_EXIT_SYMBOL_DAYS_COLUMNS)
    return df.astype({"days": "int64", "runs": "int64", "recorded_days": "int64"})


def _tail_days(records: list[tuple[str, dict]], tail: int) -> list[tuple[str, dict]]:
    """直近 tail 日の記録だけを残す（同じ日の2回はどちらも残す）。"""
    if tail <= 0:
        return []
    kept_dates = set(sorted({stem[:10] for stem, _ in records})[-tail:])
    return [r for r in records if r[0][:10] in kept_dates]


def load_horizon_exit_symbol_days(record_dir: str, tail: int | None = None) -> pd.DataFrame:
    """record_dir の記録を読み、銘柄ごとの表を返す（tail を渡せば直近 N 日の記録だけ）。"""
    records = read_horizon_exit_files(record_dir)
    if tail is not None:
        records = _tail_days(records, tail)
    return build_horizon_exit_symbol_days(records)


def format_horizon_exit_symbol_days_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（行が無ければ「データなし」）。"""
    return format_markdown_table(df, null_str_cell)


def format_horizon_exit_symbol_days_csv(df: pd.DataFrame) -> str:
    """表を CSV にする。"""
    return df.to_csv(index=False, na_rep="null")
