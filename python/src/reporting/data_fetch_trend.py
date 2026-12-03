"""results/data_fetch の日次の取得の記録を読み返し、日ごとに1行の表を作る（#2515）。

書く側（orchestration/jobs/fetch_record.py、#2478）は1日1件の JSON で、市場ごとのスキップと
エラーと足の欠けが何日続いたかを見るにはファイルを1つずつ開くしかなかった。
ここでは読むだけで、日ごとに1行の表（DataFrame）にする。本番のジョブ・取得の線の判定には効かない。

- 名前が YYYY-MM-DD.json でないファイル、読めないファイル、壊れた JSON、
  オブジェクトでない JSON は警告を出して飛ばす（drift_check_trend.py と同じ扱い）
- 無い項目は空（None）にし、0 と分ける。markets の無い記録は市場の列をすべて空にし、
  記録に無い市場の列も空にする
- 市場の列は jp・us を必ず置き、記録に他の市場があれば名前の順に足す
"""

from typing import Any

import pandas as pd

from src.reporting.drift_check_trend import (
    format_drift_check_csv,
    format_drift_check_markdown,
    read_drift_check_files,
)

BASE_COLUMNS: list[str] = ["date", "total", "failed_symbol_count"]

# 市場ごとの記録（MarketFetchCounts）の項目。列の名前は <項目>_<市場>
MARKET_FIELDS: tuple[str, ...] = (
    "total",
    "succeeded",
    "skipped",
    "skipped_price_step",
    "skipped_macro",
    "skipped_other",
    "failed",
    "stale_bar_lags",
)

DEFAULT_MARKETS: tuple[str, ...] = ("jp", "us")


def _integer(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _market_counts(data: dict) -> dict[str, dict] | None:
    """記録の markets を市場ごとの dict にする（無い・形が違うなら None）。"""
    markets = data.get("markets")
    if not isinstance(markets, list):
        return None
    return {
        str(m["market"]): m for m in markets if isinstance(m, dict) and m.get("market") is not None
    }


def _failed_symbol_count(data: dict) -> int | None:
    symbols = data.get("failed_symbols")
    if not isinstance(symbols, list):
        return None
    return len(symbols)


def market_columns(markets: list[str]) -> list[str]:
    """市場ごとの列の名前（市場ごとに MARKET_FIELDS の順）。"""
    return [f"{name}_{market}" for market in markets for name in MARKET_FIELDS]


def _markets(records: list[tuple[str, dict]]) -> list[str]:
    extra: set[str] = set()
    for _, data in records:
        extra |= set((_market_counts(data) or {}).keys())
    return list(DEFAULT_MARKETS) + sorted(extra - set(DEFAULT_MARKETS))


def build_data_fetch_trend(records: list[tuple[str, dict]]) -> pd.DataFrame:
    """(日付, 中身) の並びから、日の順に1日1行の表を作る。"""
    markets = _markets(records)
    columns = BASE_COLUMNS + market_columns(markets)
    rows: list[dict] = []
    for date, data in sorted(records, key=lambda r: r[0]):
        row: dict[str, Any] = {
            "date": date,
            "total": _integer(data.get("total")),
            "failed_symbol_count": _failed_symbol_count(data),
        }
        counts = _market_counts(data) or {}
        for market in markets:
            entry = counts.get(market, {})
            for name in MARKET_FIELDS:
                row[f"{name}_{market}"] = _integer(entry.get(name))
        rows.append(row)
    df = pd.DataFrame(rows, columns=columns)
    # 空が混じっても 16.0 でなく 16 と出るよう、欠けを持てる整数の列にする
    return df.astype(dict.fromkeys(columns[1:], "Int64"))


def load_data_fetch_trend(record_dir: str) -> pd.DataFrame:
    """record_dir の記録を読み、日ごとの表を返す。"""
    return build_data_fetch_trend(read_drift_check_files(record_dir))


def format_data_fetch_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（欠けは null。行が無ければ「データなし」）。"""
    return format_drift_check_markdown(df)


def format_data_fetch_csv(df: pd.DataFrame) -> str:
    """表を CSV にする（欠けは null）。"""
    return format_drift_check_csv(df)
