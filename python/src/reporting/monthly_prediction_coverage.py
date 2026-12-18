"""月報の「予想の回」の節（#3589）。

予想の回の記録（results/prediction_coverage の YYYY-MM-DD.json、prediction/unified_run_summary.py）は
手で流す prediction_coverage_trend.py・prediction_coverage_symbol_trend.py でしか読み返せず、
その月に production と challenger が何銘柄の予想を出せず、どの銘柄が出せないまま続いたかが
月報から読めなかった。ここでは読むだけで、日付が対象の月に入る記録を、節ごとの延べと
銘柄ごとの日数の2つの表にする（monthly_data_fetch.py と同じ形）。

- 記録に無い項目（None・数でない値）は延べに足さず、欠けた日の数を「（欠け N）」と添えて 0 と分ける。
  その月のどの日にも無い項目は null と書く。節が無い日は、その節のすべての項目の欠けに数える
- 記録の日数は、その月の記録のファイルの数
- coverage の最小は、n_predicted / n_total の最も低い日（同じなら早い日）。出せる日が無ければ null
- 銘柄の表は build_prediction_coverage_symbol_trend の並び（日数の多い順、節・市場・銘柄の順）
- monthly_report_trend.py は知らない節を読み飛ばすので、月報の読み返しの値は変わらない
"""

from __future__ import annotations

import pandas as pd

from src.reporting.prediction_coverage_symbol_trend import build_prediction_coverage_symbol_trend
from src.reporting.prediction_coverage_trend import (
    SECTIONS,
    TREND_COLUMNS,
    load_prediction_coverage_records,
    read_prediction_coverage_files,
)

PREDICTION_COVERAGE_SECTION = "## 予想の回"
_NO_DATA = "データなし"
_NO_SYMBOLS = "一覧に載った銘柄なし"
_NULL = "null"

_SUM_FIELDS: tuple[str, ...] = ("n_predicted", "n_total", "n_stale", "n_error", "n_other")
_SECTION_HEADER = "| 節 | 記録の日数 | " + " | ".join(_SUM_FIELDS) + " | coverage の最小 |"
_SECTION_SEPARATOR = "|" + "---|" * (len(_SUM_FIELDS) + 3)
_SYMBOL_COUNT_FIELDS: tuple[str, ...] = ("n_stale", "n_error", "n_other")
_SYMBOL_HEADER = "| 節 | 市場 | 銘柄 | 日数 | " + " | ".join(_SYMBOL_COUNT_FIELDS) + " |"
_SYMBOL_SEPARATOR = "|" + "---|" * (len(_SYMBOL_COUNT_FIELDS) + 4)


def _sum_cell(column: pd.Series, absent_days: int) -> str:
    """欠けを除いた和。欠けた日（節の無い日を含む）があれば数を添え、すべて欠けなら null。"""
    values = pd.to_numeric(column, errors="coerce")
    missing = int(values.isna().sum()) + absent_days
    if values.notna().sum() == 0:
        return _NULL
    total = int(values.dropna().sum())
    return f"{total}（欠け {missing}）" if missing else str(total)


def _min_coverage_cell(df: pd.DataFrame) -> str:
    """coverage の最も低い日（同じなら早い日）。出せる日が無ければ null。"""
    known = df.dropna(subset=["coverage"]).sort_values(["coverage", "date"], kind="stable")
    if known.empty:
        return _NULL
    first = known.iloc[0]
    return f"{float(first['coverage']) * 100:.2f}%（{first['date']}）"


def _section_lines(rows: list[dict], n_days: int) -> list[str]:
    df = pd.DataFrame(rows, columns=TREND_COLUMNS)
    lines = [_SECTION_HEADER, _SECTION_SEPARATOR]
    for name in SECTIONS:
        part = df[df["section"] == name]
        absent = n_days - len(part)
        cells = [_sum_cell(part[f], absent) for f in _SUM_FIELDS]
        lines.append(
            "| " + " | ".join([name, str(n_days), *cells, _min_coverage_cell(part)]) + " |"
        )
    return lines + [""]


def _symbol_lines(records: list[tuple[str, dict]]) -> list[str]:
    df = build_prediction_coverage_symbol_trend(records).table
    if df.empty:
        return [_NO_SYMBOLS, ""]
    rows = [
        "| "
        + " | ".join(
            [str(r["section"]), str(r["market"]), str(r["symbol"]), str(r["n_days"])]
            + [str(r[f]) for f in _SYMBOL_COUNT_FIELDS]
        )
        + " |"
        for r in df.to_dict("records")
    ]
    return [_SYMBOL_HEADER, _SYMBOL_SEPARATOR, *rows, ""]


def prediction_coverage_lines(record_dir: str, target_month: str) -> list[str]:
    """日付が target_month（YYYY-MM）に入る予想の回の記録を読み、節の行を返す。"""
    lines = [PREDICTION_COVERAGE_SECTION, ""]
    prefix = f"{target_month}-"
    records = [
        (date, data)
        for date, data in read_prediction_coverage_files(record_dir)
        if date.startswith(prefix)
    ]
    if not records:
        return lines + [_NO_DATA, ""]
    rows = [
        row
        for row in load_prediction_coverage_records(record_dir)
        if str(row["date"]).startswith(prefix)
    ]
    return lines + _section_lines(rows, len(records)) + _symbol_lines(records)
