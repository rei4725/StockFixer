"""16:00 のルールのシグナルの向きを、日・ルールごとに数える表を作る（#3282）。

書く側（rule_engine/pipeline.py）は、判定できた銘柄ごとに rule_daily_signals へ1行
（signal_date・market・symbol・rule_name・signal・price）を書く。ここでは、その行を読んだ
DataFrame を受け、日・ルールごとに1行の表を作る純粋な集計だけをする。DB は読まない
（読むのは CLI の run_rule_signal_direction_trend.py。reporting は scoring を import できない）。

- 列は signal_date・rule_name・n_buy（signal 1）・n_sell（-1）・n_hold（0）・n_total・sell_share
- sell_share は買いと売りの和に占める売りの割合。和が0なら空（NaN。0 と分ける）
- 同じ日のルールをまたぐ rule_name が all の行も足す
- start より前の日は落とす
- signal が 1・-1・0 以外の行は数えず、警告を出す
本番のジョブ・知らせ・発注には組み込まない。
"""

from datetime import date, timedelta

import pandas as pd

from src.reporting.markdown_table import format_markdown_table
from src.utils.logger import get_logger

logger = get_logger(__name__)

ALL_RULES = "all"
COLUMNS: tuple[str, ...] = (
    "signal_date",
    "rule_name",
    "n_buy",
    "n_sell",
    "n_hold",
    "n_total",
    "sell_share",
)
_COUNT_COLUMNS: tuple[str, ...] = ("n_buy", "n_sell", "n_hold", "n_total")
_SIGNAL_TO_COLUMN: dict[int, str] = {1: "n_buy", -1: "n_sell", 0: "n_hold"}


def window_start(today: date, days: int) -> date:
    """直近 days 日の窓の最初の日（today から days 日前。この日を含む）。"""
    return today - timedelta(days=max(days, 0))


def _empty() -> pd.DataFrame:
    df = pd.DataFrame(columns=list(COLUMNS))
    for column in _COUNT_COLUMNS:
        df[column] = df[column].astype("int64")
    df["sell_share"] = df["sell_share"].astype("float64")
    return df


def _valid_rows(signals: pd.DataFrame, start: date | None) -> pd.DataFrame:
    """日を date にそろえ、窓の外の日と 1・-1・0 以外の signal の行を落とす。"""
    df = signals[["signal_date", "rule_name", "signal"]].copy()
    df["signal_date"] = pd.to_datetime(df["signal_date"]).dt.date
    if start is not None:
        df = df[df["signal_date"] >= start]
    numeric = pd.to_numeric(df["signal"], errors="coerce")
    valid = numeric.isin(list(_SIGNAL_TO_COLUMN))
    if not valid.all():
        bad = df.loc[~valid, "signal"]
        logger.warning(
            "1・-1・0 以外の signal の行を数えない: %d 行（値: %s）",
            len(bad),
            sorted({str(v) for v in bad}),
        )
    df = df[valid].copy()
    df["signal"] = numeric[valid].astype(int)
    return df


def _count(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    counts = (
        df.assign(column=df["signal"].map(_SIGNAL_TO_COLUMN))
        .groupby(keys + ["column"])
        .size()
        .unstack("column", fill_value=0)
        .reindex(columns=list(_SIGNAL_TO_COLUMN.values()), fill_value=0)
        .reset_index()
    )
    counts.columns.name = None
    return counts


def build_rule_signal_direction_trend(
    signals: pd.DataFrame, start: date | None = None
) -> pd.DataFrame:
    """日・ルールごとと日ごとの all の、買い・売り・見送りの数と売りの割合の表。

    signals は load_rule_signals の形（signal_date・rule_name・signal の列があればよい）。
    並びは日の順、日の中はルール名の順で、all の行はその日の最後。
    """
    if signals.empty:
        return _empty()
    df = _valid_rows(signals, start)
    if df.empty:
        return _empty()
    per_rule = _count(df, ["signal_date", "rule_name"])
    per_day = _count(df, ["signal_date"]).assign(rule_name=ALL_RULES)
    per_rule["_order"] = 0
    per_day["_order"] = 1
    table = pd.concat([per_rule, per_day], ignore_index=True)
    table = table.sort_values(["signal_date", "_order", "rule_name"], kind="stable")
    for column in ("n_buy", "n_sell", "n_hold"):
        table[column] = table[column].astype("int64")
    table["n_total"] = table["n_buy"] + table["n_sell"] + table["n_hold"]
    directed = table["n_buy"] + table["n_sell"]
    table["sell_share"] = (table["n_sell"] / directed.where(directed > 0)).astype("float64")
    table["signal_date"] = table["signal_date"].map(lambda d: d.isoformat())
    return table[list(COLUMNS)].reset_index(drop=True)


def format_rule_signal_direction_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（sell_share の空は空のセル。行が無ければ「データなし」）。"""
    return format_markdown_table(df)


def format_rule_signal_direction_csv(df: pd.DataFrame) -> str:
    """表を CSV の文字列にする（sell_share の空は空の欄）。"""
    return df.to_csv(index=False)
