"""results/challenger_direction の日次の記録を読み返し、日ごとに1行の表を作る（#2517）。

書く側（orchestration/jobs/challenger_direction_record.py、#2505）は1日1件の JSON で、
Challenger の影の予想が何日続けて同じ向きに偏ったかを見るにはファイルを1つずつ開くしかなかった。
ここでは読むだけで、production の表（prediction_invariants_trend.py、#2458）と同じ市場の列を持つ
日ごとに1行の表（DataFrame）にする。本番のジョブ・判定・運用アラートには効かない。

- 名前が YYYY-MM-DD.json でないファイル、読めないファイル、壊れた JSON、
  オブジェクトでない JSON は警告を出して飛ばす（drift_check_trend.py と同じ扱い）
- 無い項目は空（None）にし、0 と分ける。direction_counts の無い記録は市場の列をすべて空にする
- biased_markets は「,」でつなぐ。偏りの無い日は空の文字列、項目の無い記録は空（None）
- 市場の列は jp・us を必ず置き、記録に他の市場があれば名前の順に足す
"""

from typing import Any

import pandas as pd

from src.reporting.drift_check_trend import (
    format_drift_check_csv,
    format_drift_check_markdown,
    read_drift_check_files,
)
from src.reporting.prediction_invariants_trend import (
    _direction_counts,
    _market_cells,
    _markets,
    market_columns,
)

BASE_COLUMNS: list[str] = ["date", "biased_markets"]


def _biased_markets(data: dict) -> str | None:
    markets = data.get("biased_markets")
    if not isinstance(markets, list):
        return None
    return ",".join(str(m) for m in markets)


def build_challenger_direction_trend(records: list[tuple[str, dict]]) -> pd.DataFrame:
    """(日付, 中身) の並びから、日の順に1日1行の表を作る。"""
    markets = _markets(records)
    columns = BASE_COLUMNS + market_columns(markets)
    rows: list[dict] = []
    for date, data in sorted(records, key=lambda r: r[0]):
        row: dict[str, Any] = {"date": date, "biased_markets": _biased_markets(data)}
        counts = _direction_counts(data)
        for market in markets:
            total, share = _market_cells(None if counts is None else counts.get(market))
            row[f"up_share_{market}"] = share
            row[f"total_{market}"] = total
        rows.append(row)
    df = pd.DataFrame(rows, columns=columns)
    # 空が混じっても 16.0 でなく 16 と出るよう、欠けを持てる整数の列にする
    df = df.astype(dict.fromkeys([f"total_{m}" for m in markets], "Int64"))
    return df


def load_challenger_direction_trend(record_dir: str) -> pd.DataFrame:
    """record_dir の記録を読み、日ごとの表を返す。"""
    return build_challenger_direction_trend(read_drift_check_files(record_dir))


def format_challenger_direction_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（欠けは null。行が無ければ「データなし」）。"""
    return format_drift_check_markdown(df)


def format_challenger_direction_csv(df: pd.DataFrame) -> str:
    """表を CSV にする（欠けは null）。"""
    return format_drift_check_csv(df)
