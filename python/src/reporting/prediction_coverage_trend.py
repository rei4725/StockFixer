"""results/prediction_coverage の予想の回の記録を読み返し、日と節ごとに1行の表を作る（#2459）。

書く側（prediction/unified_run_summary.py）は1日1件の JSON に、production・challenger の
節ごとに予想を出した数と出せなかった銘柄を書く。ここでは読むだけで、日と節ごとに1行の表
（DataFrame）にする。本番のジョブには組み込まない。

- 名前が YYYY-MM-DD.json でないファイル、読めないファイル、壊れた JSON、
  オブジェクトでない JSON は警告を出して飛ばす
- 無い節は行を出さない。無い項目は空（None）にする
- coverage は n_predicted / n_total で、n_total が 0 か無いなら空にする（0 と分ける）
- n_stale_repeated は前の記録の同じ節の stale_symbols と重なる数で、前が無ければ空にする
"""

import glob
import json
import math
import os
import re
from typing import Any

import pandas as pd

from src.reporting.markdown_table import format_markdown_table
from src.utils.logger import get_logger

logger = get_logger(__name__)

SECTIONS: list[str] = ["production", "challenger"]

TREND_COLUMNS: list[str] = [
    "date",
    "section",
    "n_predicted",
    "n_total",
    "coverage",
    "n_stale",
    "n_error",
    "n_other",
    "n_stale_repeated",
]

_INT_COLUMNS: list[str] = [
    "n_predicted",
    "n_total",
    "n_stale",
    "n_error",
    "n_other",
    "n_stale_repeated",
]

_DATE_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2})\.json$")


def read_prediction_coverage_files(record_dir: str) -> list[tuple[str, dict]]:
    """record_dir の YYYY-MM-DD.json を日の順に読み、(日付, 中身) を返す（読めないものは飛ばす）。"""
    records: list[tuple[str, dict]] = []
    for path in sorted(glob.glob(os.path.join(record_dir, "*.json"))):
        match = _DATE_PATTERN.match(os.path.basename(path))
        if match is None:
            logger.warning("予想の回の記録の名前の形が違うため飛ばす: %s", path)
            continue
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
            logger.warning("予想の回の記録を読めず飛ばす: %s (%s)", path, e)
            continue
        if not isinstance(data, dict):
            logger.warning("予想の回の記録の形が違うため飛ばす: %s", path)
            continue
        records.append((match.group(1), data))
    return records


def _stale_keys(section: dict) -> set[tuple[str, str]] | None:
    """節の古い銘柄の集合（一覧が無い・形が違うなら None）。"""
    entries = section.get("stale_symbols")
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        return None
    return {(str(e.get("market")), str(e.get("symbol"))) for e in entries}


def _coverage(n_predicted: Any, n_total: Any) -> float | None:
    """n_predicted / n_total（どちらかが数でない、または n_total が 0 なら None）。"""
    if isinstance(n_predicted, bool) or isinstance(n_total, bool):
        return None
    if not isinstance(n_predicted, (int, float)) or not isinstance(n_total, (int, float)):
        return None
    if n_total == 0:
        return None
    return float(n_predicted) / float(n_total)


def load_prediction_coverage_records(record_dir: str) -> list[dict]:
    """record_dir の記録を日の順に読み、日と節ごとの行を返す。"""
    rows: list[dict] = []
    previous: dict[str, set[tuple[str, str]] | None] = {}
    for date, data in read_prediction_coverage_files(record_dir):
        for name in SECTIONS:
            section = data.get(name)
            if not isinstance(section, dict):
                continue
            current = _stale_keys(section)
            before = previous.get(name)
            row: dict[str, Any] = {
                "date": date,
                "section": name,
                "n_predicted": section.get("n_predicted"),
                "n_total": section.get("n_total"),
                "coverage": _coverage(section.get("n_predicted"), section.get("n_total")),
                "n_stale": section.get("n_stale"),
                "n_error": section.get("n_error"),
                "n_other": section.get("n_other"),
                "n_stale_repeated": (
                    len(current & before) if current is not None and before is not None else None
                ),
            }
            previous[name] = current
            rows.append(row)
    return rows


def build_prediction_coverage_trend(rows: list[dict]) -> pd.DataFrame:
    """行を日と節の順の表にする。"""
    df = pd.DataFrame(rows, columns=TREND_COLUMNS)
    # 空が混じっても 3.0 でなく 3 と出るよう、欠けを持てる整数の列にする
    df = df.astype(dict.fromkeys(_INT_COLUMNS, "Int64"))
    df["coverage"] = df["coverage"].astype("float64")
    order = {name: i for i, name in enumerate(SECTIONS)}
    df = df.assign(_order=df["section"].map(order))
    df = df.sort_values(["date", "_order"], kind="stable").drop(columns="_order")
    return df.reset_index(drop=True)


def load_prediction_coverage_trend(record_dir: str) -> pd.DataFrame:
    """record_dir の記録を読み、日と節ごとの表を返す。"""
    return build_prediction_coverage_trend(load_prediction_coverage_records(record_dir))


def _cell(value: Any) -> str:
    if value is None or value is pd.NA:
        return "null"
    if isinstance(value, float):
        return "null" if math.isnan(value) else f"{value:.4g}"
    return str(value)


def format_prediction_coverage_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（欠けは null。行が無ければ「データなし」）。"""
    return format_markdown_table(df, cell=_cell)


def format_prediction_coverage_csv(df: pd.DataFrame) -> str:
    """表を CSV の文字列にする（欠けは null と書き、0 と分ける）。"""
    return df.to_csv(index=False, na_rep="null")
