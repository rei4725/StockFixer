"""results/prediction_invariants の日次の記録を読み返し、日ごとに1行の表を作る（#2458）。

書く側（orchestration/jobs/invariant_record.py、#2421）は1日1件の JSON で、全銘柄が同じ向きの日
（A-4）や予想の数の急減（B-1）が何日続いたかを見るにはファイルを1つずつ開くしかなかった。
ここでは読むだけで、日ごとに1行の表（DataFrame）にする。本番のジョブ・判定・運用アラートには効かない。

- 名前が YYYY-MM-DD.json でないファイル、読めないファイル、壊れた JSON、
  オブジェクトでない JSON は警告を出して飛ばす（drift_check_trend.py と同じ扱い）
- 無い項目は空（None）にし、0 と分ける。direction_counts の無い記録は市場の列をすべて空にする
- 市場の列は jp・us を必ず置き、記録に他の市場があれば名前の順に足す
"""

from typing import Any

import pandas as pd

from src.reporting.drift_check_trend import (
    format_drift_check_csv,
    format_drift_check_markdown,
    read_drift_check_files,
)

BASE_COLUMNS: list[str] = [
    "date",
    "violation_ids",
    "symbol_count",
    "median_model_count",
    "diff_ratio_stdev",
    "compared_with_previous",
]

DEFAULT_MARKETS: tuple[str, ...] = ("jp", "us")


def _number(value: Any) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def _integer(value: Any) -> int | None:
    number = _number(value)
    return int(number) if number is not None else None


def _direction_counts(data: dict) -> dict[str, dict] | None:
    counts = data.get("direction_counts")
    if not isinstance(counts, dict):
        return None
    return {str(m): c for m, c in counts.items() if isinstance(c, dict)}


def _violation_ids(data: dict) -> str | None:
    ids = data.get("violation_ids")
    if not isinstance(ids, list):
        return None
    return ",".join(str(i) for i in ids)


def _market_cells(counts: dict | None) -> tuple[int | None, float | None]:
    """市場の (total, up/total)。無い・形が違う・total が 0 なら空にする。"""
    if counts is None:
        return None, None
    total = _number(counts.get("total"))
    up = _number(counts.get("up"))
    if total is None:
        return None, None
    share = float(up) / float(total) if up is not None and total > 0 else None
    return _integer(total), share


def market_columns(markets: list[str]) -> list[str]:
    """市場ごとの列の名前（up_share_<market>・total_<market> の順）。"""
    columns: list[str] = []
    for market in markets:
        columns += [f"up_share_{market}", f"total_{market}"]
    return columns


def _markets(records: list[tuple[str, dict]]) -> list[str]:
    extra: set[str] = set()
    for _, data in records:
        extra |= set((_direction_counts(data) or {}).keys())
    return list(DEFAULT_MARKETS) + sorted(extra - set(DEFAULT_MARKETS))


def build_prediction_invariants_trend(records: list[tuple[str, dict]]) -> pd.DataFrame:
    """(日付, 中身) の並びから、日の順に1日1行の表を作る。"""
    markets = _markets(records)
    columns = BASE_COLUMNS + market_columns(markets)
    rows: list[dict] = []
    for date, data in sorted(records, key=lambda r: r[0]):
        details = data.get("details")
        details = details if isinstance(details, dict) else {}
        compared = details.get("compared_with_previous")
        row: dict[str, Any] = {
            "date": date,
            "violation_ids": _violation_ids(data),
            "symbol_count": _integer(details.get("symbol_count")),
            "median_model_count": _number(details.get("median_model_count")),
            "diff_ratio_stdev": _number(details.get("diff_ratio_stdev")),
            "compared_with_previous": compared if isinstance(compared, bool) else None,
        }
        counts = _direction_counts(data)
        for market in markets:
            total, share = _market_cells(None if counts is None else counts.get(market))
            row[f"up_share_{market}"] = share
            row[f"total_{market}"] = total
        rows.append(row)
    df = pd.DataFrame(rows, columns=columns)
    # 空が混じっても 16.0 でなく 16 と出るよう、欠けを持てる整数の列にする
    int_columns = ["symbol_count"] + [f"total_{m}" for m in markets]
    df = df.astype(dict.fromkeys(int_columns, "Int64"))
    df["compared_with_previous"] = df["compared_with_previous"].astype("boolean")
    return df


def load_prediction_invariants_trend(record_dir: str) -> pd.DataFrame:
    """record_dir の記録を読み、日ごとの表を返す。"""
    return build_prediction_invariants_trend(read_drift_check_files(record_dir))


def format_prediction_invariants_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（欠けは null。行が無ければ「データなし」）。"""
    return format_drift_check_markdown(df)


def format_prediction_invariants_csv(df: pd.DataFrame) -> str:
    """表を CSV にする（欠けは null）。"""
    return format_drift_check_csv(df)
