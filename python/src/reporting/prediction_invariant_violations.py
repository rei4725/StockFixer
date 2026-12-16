"""results/prediction_invariants の違反を1件1行で読み返す表を作る（#3462）。

日ごとの表（prediction_invariants_trend.py、#2458）は違反の ID をつないだ文字だけを持ち、
違反ごとの observed・threshold・description（書く側 invariant_record.py の details.violations）を
読まなかった。線をわずかに超えただけか大きく超えたかを読むには、ファイルを開くしかなかった。
ここでは読むだけで、違反1件を1行（date・id・observed・threshold・excess・description）の表にする。
本番のジョブ・判定・線・運用アラート・記録の書き方には効かない。

- ファイルの読み方は prediction_invariants_trend.py と同じ read_drift_check_files を使う
  （名前が YYYY-MM-DD.json でないファイル、読めないファイル、壊れた JSON、オブジェクトでない JSON は
  警告を出して飛ばす）
- 違反の無い日、details か details.violations の無い（または形が違う）記録は、行を作らない。
  この表は違反の表であり、違反の無い日を 0 の行で埋めない。違反の無い日を知るには日ごとの表を見る
- violations の中のオブジェクトでない要素は行にしない
- 数でない（無い・文字・真偽値の）observed・threshold は欠け（None）にし、0 と分ける。
  どちらかが欠けなら excess（observed − threshold）も欠けにする。id・description が無い・文字でないときも欠け
"""

from typing import Any

import pandas as pd

from src.reporting.drift_check_trend import (
    format_drift_check_csv,
    format_drift_check_markdown,
    read_drift_check_files,
)

COLUMNS: list[str] = ["date", "id", "observed", "threshold", "excess", "description"]


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _violations(data: dict) -> list[dict]:
    details = data.get("details")
    if not isinstance(details, dict):
        return []
    violations = details.get("violations")
    if not isinstance(violations, list):
        return []
    return [v for v in violations if isinstance(v, dict)]


def _row(date: str, violation: dict) -> dict[str, Any]:
    observed = _number(violation.get("observed"))
    threshold = _number(violation.get("threshold"))
    excess = observed - threshold if observed is not None and threshold is not None else None
    return {
        "date": date,
        "id": _text(violation.get("id")),
        "observed": observed,
        "threshold": threshold,
        "excess": excess,
        "description": _text(violation.get("description")),
    }


def build_prediction_invariant_violations(records: list[tuple[str, dict]]) -> pd.DataFrame:
    """(日付, 中身) の並びから、日の順・記録の中の順に、違反1件1行の表を作る。"""
    rows: list[dict] = []
    for date, data in sorted(records, key=lambda r: r[0]):
        rows += [_row(date, v) for v in _violations(data)]
    df = pd.DataFrame(rows, columns=COLUMNS)
    return df.astype(dict.fromkeys(["observed", "threshold", "excess"], "float64"))


def load_prediction_invariant_violations(
    record_dir: str, tail_days: int | None = None
) -> pd.DataFrame:
    """record_dir の記録を読み、違反の表を返す。

    tail_days を渡すと、読めた記録の日付のうち新しい方から tail_days 日だけを使う
    （違反の無い日も1日に数える）。
    """
    records = sorted(read_drift_check_files(record_dir), key=lambda r: r[0])
    if tail_days is not None:
        records = records[-tail_days:] if tail_days > 0 else []
    return build_prediction_invariant_violations(records)


def format_prediction_invariant_violations_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（欠けは null。行が無ければ「データなし」）。"""
    return format_drift_check_markdown(df)


def format_prediction_invariant_violations_csv(df: pd.DataFrame) -> str:
    """表を CSV にする（欠けは null）。"""
    return format_drift_check_csv(df)
