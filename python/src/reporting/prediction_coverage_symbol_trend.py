"""results/prediction_coverage の予想を出せなかった銘柄を、銘柄ごとの表にまとめる（#2774）。

prediction_coverage_trend.py の表は日と節ごとの数だけで、同じ銘柄が何日続けて予想を
出せなかったかは見えなかった。ここでは読むだけで、(section, market, symbol) ごとに1行の
表を作る。本番のジョブには効かない。

- 種類は stale_symbols・error_symbols・other_symbols の3つで、n_stale・n_error・n_other に数える
- 一覧の鍵が無い・形の違う種類（古い記録や challenger の other_symbols など）は、その種類を数えない
- 節と種類ごとに、その一覧の鍵があった日の数を recorded_days に出し、「載らなかった」と
  「記録が無い」を分ける（#3485）。節が無い日はその節のどの種類にも数えない。
  n_record_days は読んだ記録の日の数のまま
- 同じ日に同じ銘柄が重なっても1日と数える（種類ごとにも1日に1回まで）
- 並びは n_days の多い順、同じなら section（production が先）・market・symbol の順
"""

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.reporting.prediction_coverage_trend import (
    SECTIONS,
    format_prediction_coverage_csv,
    format_prediction_coverage_markdown,
    read_prediction_coverage_files,
)

# 書く側（prediction/unified_run_summary.py）の一覧の鍵と、表の列の名前
_KIND_COLUMNS: dict[str, str] = {
    "stale_symbols": "n_stale",
    "error_symbols": "n_error",
    "other_symbols": "n_other",
}

# 書く側の一覧の鍵と、recorded_days の種類の名前
_KIND_NAMES: dict[str, str] = {
    "stale_symbols": "stale",
    "error_symbols": "error",
    "other_symbols": "other",
}

SYMBOL_TREND_COLUMNS: list[str] = [
    "section",
    "market",
    "symbol",
    "n_days",
    "first_date",
    "last_date",
    *_KIND_COLUMNS.values(),
]


@dataclass
class PredictionCoverageSymbolTrend:
    """銘柄ごとの表と、読んだ記録の日の数と、節と種類ごとの一覧の鍵のあった日の数。"""

    table: pd.DataFrame
    n_record_days: int = 0
    # 節 -> 種類（stale・error・other） -> 一覧の鍵があった日の数
    recorded_days: dict[str, dict[str, int]] = field(default_factory=dict)


def _symbol_keys(section: dict, kind: str) -> set[tuple[str, str]] | None:
    """節の kind の一覧の銘柄の集合（一覧が無い・形が違うなら None）。"""
    entries = section.get(kind)
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        return None
    return {(str(e.get("market")), str(e.get("symbol"))) for e in entries}


def _new_row(section: str, market: str, symbol: str, date: str) -> dict:
    row: dict[str, Any] = dict.fromkeys(SYMBOL_TREND_COLUMNS, 0)
    row.update(section=section, market=market, symbol=symbol, first_date=date, last_date=date)
    return row


def _add_section_day(
    rows: dict[tuple[str, str, str], dict],
    recorded: dict[str, int],
    name: str,
    section: dict,
    date: str,
) -> None:
    """1日の1節の一覧を rows に足し、鍵のあった種類を recorded に数える。"""
    kinds_by_key: dict[tuple[str, str], set[str]] = {}
    for kind in _KIND_COLUMNS:
        keys = _symbol_keys(section, kind)
        if keys is not None:
            recorded[_KIND_NAMES[kind]] += 1
        for key in keys or ():
            kinds_by_key.setdefault(key, set()).add(kind)
    for (market, symbol), kinds in kinds_by_key.items():
        row = rows.setdefault((name, market, symbol), _new_row(name, market, symbol, date))
        row["n_days"] += 1
        row["last_date"] = date
        for kind in kinds:
            row[_KIND_COLUMNS[kind]] += 1


def build_prediction_coverage_symbol_trend(
    records: list[tuple[str, dict]],
) -> PredictionCoverageSymbolTrend:
    """(日付, 中身) の並びから、節と銘柄ごとの表を作る。"""
    rows: dict[tuple[str, str, str], dict] = {}
    recorded_days = {name: dict.fromkeys(_KIND_NAMES.values(), 0) for name in SECTIONS}
    ordered_records = sorted(records, key=lambda r: r[0])
    for date, data in ordered_records:
        for name in SECTIONS:
            section = data.get(name)
            if isinstance(section, dict):
                _add_section_day(rows, recorded_days[name], name, section, date)
    order = {name: i for i, name in enumerate(SECTIONS)}
    ordered = sorted(
        rows.values(),
        key=lambda r: (-r["n_days"], order[r["section"]], r["market"], r["symbol"]),
    )
    table = pd.DataFrame(ordered, columns=SYMBOL_TREND_COLUMNS)
    return PredictionCoverageSymbolTrend(
        table=table, n_record_days=len(ordered_records), recorded_days=recorded_days
    )


def load_prediction_coverage_symbol_trend(record_dir: str) -> PredictionCoverageSymbolTrend:
    """record_dir の記録を読み、節と銘柄ごとの表を返す。"""
    return build_prediction_coverage_symbol_trend(read_prediction_coverage_files(record_dir))


def format_prediction_coverage_symbol_trend_markdown(df: pd.DataFrame) -> str:
    """銘柄ごとの表を Markdown にする（欠けは null。行が無ければ「データなし」）。"""
    return format_prediction_coverage_markdown(df)


def format_recorded_days_lines(recorded_days: dict[str, dict[str, int]]) -> list[str]:
    """節ごとに、種類ごとの一覧の鍵のあった日の数を1行にする。"""
    return [
        f"一覧の鍵のあった日 {name}: "
        + ", ".join(f"{kind} {count}" for kind, count in kinds.items())
        for name, kinds in recorded_days.items()
    ]


def format_prediction_coverage_symbol_trend_csv(df: pd.DataFrame) -> str:
    """銘柄ごとの表を CSV にする（欠けは null）。"""
    return format_prediction_coverage_csv(df)
