"""引け前の評価の記録を、銘柄と型ごとに1行の表にする（#3305）。

日ごとの表（pre_close_alerts_trend.py）は、損切りと利確の推奨の銘柄を日ごとの文字の列にするだけで、
銘柄ごとに推奨が何日続いたかや、その間の含み益の率は読めなかった。ここでは読むだけで、
銘柄と alert_type ごとに、載った日数・最初の日・最後の日・最後の日の hold_pnl_ratio と
diff_ratio を1行にし、銘柄の今の型（最後に載った日の型）の行に、その型が最後の日まで続いた
日数（current_streak）を置く。評価・推奨の判断・記録の書き方には効かない。

- 読み方は pre_close_alerts_trend.read_pre_close_alert_files と同じ（壊れたファイルは警告で飛ばす）
- skip_reason のある日（評価しなかった日・保有0件の日）は、日数に数えない
- positions が一覧でない日は、評価しなかった日として続きを切らない。positions が一覧の日
  （保有0件の日の [] も）にその銘柄が載らなければ、続きはそこで切れる
- symbol の無い項目・辞書でない項目は飛ばす。同じ日に同じ銘柄が2度載ったら、最後の項目を使う
- 比が数でなければ欠け（null）にする
"""

import pandas as pd

from src.reporting.json_reports import float_or_none
from src.reporting.markdown_table import format_markdown_table, null_str_cell
from src.reporting.pre_close_alerts_trend import KNOWN_TYPES, read_pre_close_alert_files

PRE_CLOSE_SYMBOL_DAYS_COLUMNS: list[str] = [
    "symbol",
    "alert_type",
    "days",
    "first_date",
    "last_date",
    "last_hold_pnl_ratio",
    "last_diff_ratio",
    "current_streak",
]


def _day_entries(data: dict) -> dict[str, dict] | None:
    """その日の銘柄ごとの項目を返す。positions が一覧でなければ None。"""
    positions = data.get("positions")
    if not isinstance(positions, list):
        return None
    entries: dict[str, dict] = {}
    for position in positions:
        if not isinstance(position, dict):
            continue
        symbol = position.get("symbol")
        alert_type = position.get("alert_type")
        if symbol is None or symbol == "" or not isinstance(alert_type, str):
            continue
        entries[str(symbol)] = position
    return entries


def _type_order(alert_type: str) -> tuple[int, str]:
    if alert_type in KNOWN_TYPES:
        return KNOWN_TYPES.index(alert_type), ""
    return len(KNOWN_TYPES), alert_type


def build_pre_close_symbol_days(records: list[tuple[str, dict]]) -> pd.DataFrame:
    """(日付, 中身) の並びから、銘柄と型ごとに1行の表を作る。"""
    dates: dict[tuple[str, str], list[str]] = {}
    last: dict[tuple[str, str], dict] = {}
    # 銘柄ごとの (今の型, 続いた日数, 最後に載った評価の日の番号)
    streaks: dict[str, tuple[str, int, int]] = {}
    evaluated = 0
    for date, data in sorted(records, key=lambda r: r[0]):
        entries = _day_entries(data)
        if entries is None:
            continue
        evaluated += 1
        if data.get("skip_reason") is not None:
            continue
        for symbol, position in entries.items():
            alert_type = position["alert_type"]
            key = (symbol, alert_type)
            dates.setdefault(key, []).append(date)
            last[key] = position
            prev = streaks.get(symbol)
            if prev is not None and prev[0] == alert_type and prev[2] == evaluated - 1:
                streaks[symbol] = (alert_type, prev[1] + 1, evaluated)
            else:
                streaks[symbol] = (alert_type, 1, evaluated)

    rows: list[list] = []
    for (symbol, alert_type), days in sorted(
        dates.items(), key=lambda item: (item[0][0], _type_order(item[0][1]))
    ):
        position = last[(symbol, alert_type)]
        current_type, streak, _ = streaks[symbol]
        rows.append(
            [
                symbol,
                alert_type,
                len(days),
                days[0],
                days[-1],
                float_or_none(position.get("hold_pnl_ratio")),
                float_or_none(position.get("diff_ratio")),
                streak if alert_type == current_type else None,
            ]
        )
    df = pd.DataFrame(rows, columns=PRE_CLOSE_SYMBOL_DAYS_COLUMNS)
    return df.astype(
        {
            "days": "int64",
            "last_hold_pnl_ratio": "float64",
            "last_diff_ratio": "float64",
            "current_streak": "Int64",
        }
    )


def load_pre_close_symbol_days(record_dir: str, tail: int | None = None) -> pd.DataFrame:
    """record_dir の記録を読み、銘柄ごとの表を返す（tail を渡せば直近 N 日の記録だけ）。"""
    records = read_pre_close_alert_files(record_dir)
    if tail is not None:
        records = records[-tail:] if tail > 0 else []
    return build_pre_close_symbol_days(records)


def format_pre_close_symbol_days_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（欠けは null。行が無ければ「データなし」）。"""
    return format_markdown_table(df, null_str_cell)


def format_pre_close_symbol_days_csv(df: pd.DataFrame) -> str:
    """表を CSV にする（欠けは null）。"""
    return df.to_csv(index=False, na_rep="null")
