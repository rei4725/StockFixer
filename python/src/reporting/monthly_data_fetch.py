"""月報の「日次の取得」の節（#3541）。

日次の取得の記録（results/data_fetch の YYYY-MM-DD.json、orchestration/jobs/fetch_record.py）は
手で流す run_data_fetch_trend.py でしか読み返せず、市場ごとのスキップ・エラー・足の欠けの量と、
月の中で飛ばされ続けた銘柄が月報から読めなかった。ここでは読むだけで、日付が対象の月に入る記録を
data_fetch_trend.py の build_data_fetch_trend と data_fetch_symbol_days.py の
build_data_fetch_symbol_days に当て、市場ごとの延べと銘柄ごとの日数の2つの表にする。

- 記録に無い項目（None）は延べに足さず、欠けた日の数を「（欠け N）」と添えて 0 と分ける。
  その月のどの日にも無い項目は null と書く
- 記録の日数は、その月の記録のファイルの数（市場の記録が無い日は、その市場の欠けに数える）
- 銘柄の表は日数の多い順、同じ日数なら種類（SYMBOL_LISTS の順）・市場・銘柄の順
- monthly_report_trend.py は知らない節を読み飛ばすので、月報の読み返しの値は変わらない
"""

from __future__ import annotations

import pandas as pd

from src.reporting.data_fetch_symbol_days import SYMBOL_LISTS, build_data_fetch_symbol_days
from src.reporting.data_fetch_trend import build_data_fetch_trend
from src.reporting.json_reports import read_dated_json_files
from src.utils.logger import get_logger

logger = get_logger(__name__)

DATA_FETCH_SECTION = "## 日次の取得"
_NO_DATA = "データなし"
_NO_SYMBOLS = "一覧に載った銘柄なし"
_NULL = "null"

# 市場の表に出す項目（data_fetch_trend.MARKET_FIELDS のうち total・succeeded を除いたもの）
_SUM_FIELDS: tuple[str, ...] = (
    "skipped",
    "skipped_price_step",
    "skipped_macro",
    "skipped_other",
    "failed",
    "stale_bar_lags",
)
_MARKET_HEADER = "| 市場 | 記録の日数 | " + " | ".join(_SUM_FIELDS) + " |"
_MARKET_SEPARATOR = "|" + "---|" * (len(_SUM_FIELDS) + 2)
_SYMBOL_HEADER = "| 種類 | 市場 | 銘柄 | 日数 |"
_SYMBOL_SEPARATOR = "|---|---|---|---|"


def _sum_cell(column: pd.Series) -> str:
    """欠けを除いた和。欠けた日があれば数を添え、すべて欠けなら null。"""
    missing = int(column.isna().sum())
    if missing == len(column):
        return _NULL
    total = int(column.dropna().sum())
    return f"{total}（欠け {missing}）" if missing else str(total)


def _market_lines(records: list[tuple[str, dict]]) -> list[str]:
    df = build_data_fetch_trend(records)
    # 市場の列は total_<市場> の形で、jp・us と記録にある市場の順に並ぶ
    markets = [c[len("total_") :] for c in df.columns if c.startswith("total_")]
    rows = [
        "| "
        + " | ".join([market, str(len(df))] + [_sum_cell(df[f"{f}_{market}"]) for f in _SUM_FIELDS])
        + " |"
        for market in markets
    ]
    return [_MARKET_HEADER, _MARKET_SEPARATOR, *rows, ""]


def _symbol_lines(records: list[tuple[str, dict]]) -> list[str]:
    df = build_data_fetch_symbol_days(records)
    if df.empty:
        return [_NO_SYMBOLS, ""]
    order = {kind: i for i, (kind, _) in enumerate(SYMBOL_LISTS)}
    df = df.assign(_order=df["kind"].map(order)).sort_values(
        ["days", "_order", "market", "symbol"], ascending=[False, True, True, True]
    )
    rows = [
        f"| {kind} | {market} | {symbol} | {days} |"
        for kind, market, symbol, days in zip(df["kind"], df["market"], df["symbol"], df["days"])
    ]
    return [_SYMBOL_HEADER, _SYMBOL_SEPARATOR, *rows, ""]


def data_fetch_lines(record_dir: str, target_month: str) -> list[str]:
    """日付が target_month（YYYY-MM）に入る取得の記録を読み、節の行を返す。"""
    lines = [DATA_FETCH_SECTION, ""]
    records = [
        (date, data)
        for date, data in read_dated_json_files(record_dir, "日次の取得の記録", logger)
        if date.startswith(f"{target_month}-")
    ]
    if not records:
        return lines + [_NO_DATA, ""]
    return lines + _market_lines(records) + _symbol_lines(records)
