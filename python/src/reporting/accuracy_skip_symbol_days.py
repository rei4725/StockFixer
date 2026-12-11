"""採点のまだデータなしの行を、model_name・銘柄・予想ごとに1行の表にする（#3043）。

書く側（prediction/accuracy_skip_record.py、#2786）は、まだデータなしで飛ばした行の一覧
no_future_rows（market・symbol・predicted_at・last_bar_date）を1日・1 model_name ごとに書くが、
日ごとの表（accuracy_skip_trend.py）は件数といちばん古い predicted_at しか読まず、どの予想が
何日続けて飛ばされたかは読めなかった。ここでは読むだけで、model_name・market・symbol・
predicted_at ごとに、載った日数・最初の日・最後の日・最後に載った日の last_bar_date を1行にする。
本番のジョブ・採点・記録には効かない。

- 読み方は accuracy_skip_trend.read_accuracy_skip_files と同じ（壊れたファイルは警告で飛ばす）
- no_future_rows の鍵が無い記録と、一覧でない値は飛ばす
- 一覧の項目は dict で symbol のあるものだけを読む。market・predicted_at が無ければ欠け（null）
- 同じ日に同じ組が2度載っても1日と数える（last_bar_date はその日の後の項目の値）
"""

from typing import Any

import pandas as pd

from src.reporting.accuracy_skip_trend import read_accuracy_skip_files
from src.reporting.markdown_table import format_markdown_table, null_str_cell

ACCURACY_SKIP_SYMBOL_DAYS_COLUMNS: list[str] = [
    "model_name",
    "market",
    "symbol",
    "predicted_at",
    "days",
    "first_date",
    "last_date",
    "last_bar_date",
]

_RowKey = tuple[str, str | None, str, str | None]


def _text(value: Any) -> str | None:
    return None if value is None else str(value)


def _entry(item: Any) -> tuple[str | None, str, str | None, Any] | None:
    """一覧の項目から (market, symbol, predicted_at, last_bar_date) を返す。読めなければ None。"""
    if not isinstance(item, dict):
        return None
    symbol = item.get("symbol")
    if symbol is None or symbol == "":
        return None
    return (
        _text(item.get("market")),
        str(symbol),
        _text(item.get("predicted_at")),
        item.get("last_bar_date"),
    )


def _sort_key(key: _RowKey) -> tuple:
    return tuple((part is None, part or "") for part in key)


def build_accuracy_skip_symbol_days(records: list[tuple[str, str, dict]]) -> pd.DataFrame:
    """(日付, model_name, 中身) の並びから、model_name・銘柄・予想ごとに1行の表を作る。"""
    dates: dict[_RowKey, list[str]] = {}
    last_bars: dict[_RowKey, Any] = {}
    for date, model_name, data in sorted(records, key=lambda r: (r[0], r[1])):
        entries = data.get("no_future_rows")
        if not isinstance(entries, list):
            continue
        for item in entries:
            parsed = _entry(item)
            if parsed is None:
                continue
            row_key: _RowKey = (model_name, parsed[0], parsed[1], parsed[2])
            days = dates.setdefault(row_key, [])
            if not days or days[-1] != date:
                days.append(date)
            last_bars[row_key] = parsed[3]

    rows: list[list] = [
        [*key, len(days), days[0], days[-1], last_bars[key]]
        for key, days in sorted(dates.items(), key=lambda item: _sort_key(item[0]))
    ]
    df = pd.DataFrame(rows, columns=ACCURACY_SKIP_SYMBOL_DAYS_COLUMNS)
    return df.astype({"days": "int64"})


def load_accuracy_skip_symbol_days(
    record_dir: str, model_name: str | None = None, tail: int | None = None
) -> pd.DataFrame:
    """record_dir の記録を読み、表を返す（model_name でそのモデルだけ、tail で直近 N 日の記録だけ）。"""
    records = read_accuracy_skip_files(record_dir)
    if model_name is not None:
        records = [r for r in records if r[1] == model_name]
    if tail is not None:
        keep = set(sorted({r[0] for r in records})[-tail:]) if tail > 0 else set()
        records = [r for r in records if r[0] in keep]
    return build_accuracy_skip_symbol_days(records)


def format_accuracy_skip_symbol_days_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（欠けは null。行が無ければ「データなし」）。"""
    return format_markdown_table(df, null_str_cell)


def format_accuracy_skip_symbol_days_csv(df: pd.DataFrame) -> str:
    """表を CSV にする（欠けは null）。"""
    return df.to_csv(index=False, na_rep="null")
