"""results/drift_check の記録の超えた銘柄の一覧を、銘柄ごとの表にまとめる（#2291）。

drift_check_trend.py の表は日ごとに1行で、銘柄ごとに窓の中で何日超えたか、そのうち
何日が fresh_skipped（直近に学び直したため外した）だったかは見えなかった。ここでは
読むだけで、(market, symbol) ごとに1行の表を作る。本番のジョブと判定には効かない。

- 一覧（triggered_symbols）の無い記録・形の違う記録は飛ばし、その日を別に返す
- 空の一覧（超えた銘柄が0の日）は一覧のある日に数える
- 判定した銘柄が0の日（n_evaluated が0、または not_evaluated のある日）は一覧のある日に
  数えず、判定していない日として別に返す（#3435。語は日ごとの表 #3325・週報・月報にそろえる）
- 同じ日に同じ銘柄が重なっても1日と数え、その日の値は後の行を使う
- 並びは超えた日の数の多い順、同じなら market・symbol の順
"""

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.reporting.drift_check_trend import (
    format_drift_check_csv,
    format_drift_check_markdown,
    read_drift_check_files,
    triggered_entries,
)
from src.reporting.json_reports import float_or_none

# 書く側（orchestration/jobs/drift_record.py）の扱いの値と、表の列の名前
_DISPOSITION_COLUMNS: dict[str, str] = {
    "fresh_skipped": "n_fresh_skipped",
    "retrained": "n_retrained",
    "retrain_failed": "n_retrain_failed",
    "over_cap": "n_over_cap",
}
_OTHER_COLUMN = "n_other"

SYMBOL_TREND_COLUMNS: list[str] = [
    "market",
    "symbol",
    "n_days",
    "first_date",
    "last_date",
    *_DISPOSITION_COLUMNS.values(),
    _OTHER_COLUMN,
    "last_mean_abs_error",
    "last_direction_accuracy",
]


@dataclass
class DriftSymbolTrend:
    """銘柄ごとの表と、一覧のある日・無い日・判定していない日の数。"""

    table: pd.DataFrame
    n_days_with_list: int = 0
    days_without_list: list[str] = field(default_factory=list)
    days_not_evaluated: list[str] = field(default_factory=list)

    @property
    def n_days_without_list(self) -> int:
        return len(self.days_without_list)

    @property
    def n_days_not_evaluated(self) -> int:
        return len(self.days_not_evaluated)


def _is_not_evaluated(data: dict) -> bool:
    """判定した銘柄が0の日か。n_evaluated の鍵が無い記録は判定した日と見る。"""
    if isinstance(data.get("not_evaluated"), dict):
        return True
    n_evaluated = data.get("n_evaluated")
    return isinstance(n_evaluated, int) and not isinstance(n_evaluated, bool) and n_evaluated == 0


def _new_row(market: str, symbol: str, date: str) -> dict:
    row: dict[str, Any] = dict.fromkeys(SYMBOL_TREND_COLUMNS, 0)
    row.update(market=market, symbol=symbol, first_date=date)
    return row


def build_drift_symbol_trend(records: list[tuple[str, dict]]) -> DriftSymbolTrend:
    """(日付, 中身) の日の順の並びから、銘柄ごとの表を作る。"""
    rows: dict[tuple[str, str], dict] = {}
    with_list = 0
    without_list: list[str] = []
    not_evaluated: list[str] = []
    for date, data in sorted(records, key=lambda r: r[0]):
        if _is_not_evaluated(data):
            not_evaluated.append(date)
            continue
        entries = triggered_entries(data)
        if entries is None:
            without_list.append(date)
            continue
        with_list += 1
        day: dict[tuple[str, str], dict] = {}
        for entry in entries:
            day[(str(entry.get("market")), str(entry.get("symbol")))] = entry
        for key, entry in day.items():
            row = rows.setdefault(key, _new_row(*key, date))
            row["n_days"] += 1
            row["last_date"] = date
            column = _DISPOSITION_COLUMNS.get(str(entry.get("disposition")), _OTHER_COLUMN)
            row[column] += 1
            row["last_mean_abs_error"] = float_or_none(entry.get("mean_abs_error"))
            row["last_direction_accuracy"] = float_or_none(entry.get("direction_accuracy"))
    ordered = sorted(rows.values(), key=lambda r: (-r["n_days"], r["market"], r["symbol"]))
    table = pd.DataFrame(ordered, columns=SYMBOL_TREND_COLUMNS)
    return DriftSymbolTrend(
        table=table,
        n_days_with_list=with_list,
        days_without_list=without_list,
        days_not_evaluated=not_evaluated,
    )


def load_drift_symbol_trend(record_dir: str) -> DriftSymbolTrend:
    """record_dir の記録を読み、銘柄ごとの表を返す。"""
    return build_drift_symbol_trend(read_drift_check_files(record_dir))


def format_drift_symbol_trend_markdown(df: pd.DataFrame) -> str:
    """銘柄ごとの表を Markdown にする（欠けは null。行が無ければ「データなし」）。"""
    return format_drift_check_markdown(df)


def format_drift_symbol_trend_csv(df: pd.DataFrame) -> str:
    """銘柄ごとの表を CSV にする（欠けは null）。"""
    return format_drift_check_csv(df)
