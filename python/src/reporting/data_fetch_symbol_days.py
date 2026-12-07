"""results/data_fetch の記録の銘柄の一覧を、銘柄ごとに1行の表にする（#2785）。

書く側（orchestration/jobs/fetch_record.py）は毎日の記録に5つの銘柄の一覧（エラー・段差・
足の欠け・相場の指標のスキップ・ほかのスキップ）を書くが、日ごとの表（data_fetch_trend.py）は
数しか読まず、どの銘柄が何日飛ばされ続けたかは読めなかった。ここでは読むだけで、
種類・市場・銘柄ごとに、載った日数・最初の日・最後の日を1行にする。本番のジョブには効かない。

- 読み方は data_fetch_trend と同じ（YYYY-MM-DD.json だけ、壊れたファイルは警告で飛ばす）
- 一覧の鍵が無い記録（一覧を書く前の古い形）は、その種類の日数に数えない。
  その種類の鍵があった日数を recorded_days に出し、「載らなかった」と「記録が無い」を分ける
- 同じ日に同じ銘柄が2度載っても1日と数える。market か symbol の無い項目は飛ばす
"""

import pandas as pd

from src.reporting.drift_check_trend import read_drift_check_files
from src.reporting.markdown_table import format_markdown_table, null_str_cell

# (種類の名前, 記録の鍵)。表の並びもこの順にする
SYMBOL_LISTS: tuple[tuple[str, str], ...] = (
    ("failed", "failed_symbols"),
    ("price_step", "price_step_symbols"),
    ("stale_bar", "stale_bar_symbols"),
    ("skipped_macro", "skipped_macro_symbols"),
    ("skipped_other", "skipped_other_symbols"),
)

SYMBOL_DAYS_COLUMNS: list[str] = [
    "kind",
    "market",
    "symbol",
    "days",
    "first_date",
    "last_date",
    "recorded_days",
]


def _symbol_keys(entries: list) -> set[tuple[str, str]]:
    """一覧の項目から (市場, 銘柄) の組を返す（形の違う項目は飛ばす）。"""
    keys: set[tuple[str, str]] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        market, symbol = entry.get("market"), entry.get("symbol")
        if market is None or symbol is None:
            continue
        keys.add((str(market), str(symbol)))
    return keys


def build_data_fetch_symbol_days(records: list[tuple[str, dict]]) -> pd.DataFrame:
    """(日付, 中身) の並びから、種類・市場・銘柄ごとに1行の表を作る。"""
    recorded: dict[str, int] = dict.fromkeys((kind for kind, _ in SYMBOL_LISTS), 0)
    dates: dict[tuple[str, str, str], list[str]] = {}
    for date, data in sorted(records, key=lambda r: r[0]):
        for kind, key in SYMBOL_LISTS:
            entries = data.get(key)
            if not isinstance(entries, list):
                continue
            recorded[kind] += 1
            for market, symbol in _symbol_keys(entries):
                dates.setdefault((kind, market, symbol), []).append(date)

    order = {kind: i for i, (kind, _) in enumerate(SYMBOL_LISTS)}
    rows: list[list] = [
        [kind, market, symbol, len(days), days[0], days[-1], recorded[kind]]
        for (kind, market, symbol), days in sorted(
            dates.items(), key=lambda item: (order[item[0][0]], item[0][1], item[0][2])
        )
    ]
    df = pd.DataFrame(rows, columns=SYMBOL_DAYS_COLUMNS)
    return df.astype({"days": "int64", "recorded_days": "int64"})


def load_data_fetch_symbol_days(record_dir: str, tail: int | None = None) -> pd.DataFrame:
    """record_dir の記録を読み、銘柄ごとの表を返す（tail を渡せば直近 N 日の記録だけ）。"""
    records = sorted(read_drift_check_files(record_dir), key=lambda r: r[0])
    if tail is not None:
        records = records[-tail:] if tail > 0 else []
    return build_data_fetch_symbol_days(records)


def format_symbol_days_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（行が無ければ「データなし」）。"""
    return format_markdown_table(df, null_str_cell)


def format_symbol_days_csv(df: pd.DataFrame) -> str:
    """表を CSV にする。"""
    return df.to_csv(index=False, na_rep="null")
