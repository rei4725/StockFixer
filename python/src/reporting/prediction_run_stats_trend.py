"""results/prediction_run_stats の回ごとの記録を読み返し、流れの表を作る（#2460）。

書く側（prediction/prediction_run_stats_record.py）は回ごとに <JST の日付>_<label>.json を書くが、
読み返す道が無く、予想のクリップと特徴量の0埋めの数の日ごとの動きを表で読めなかった。
ここでは読むだけで、日・label・市場・horizon ごとに1行の表（DataFrame）にする。
本番のジョブには組み込まない。

- 名前が YYYY-MM-DD_<label>.json でないファイル、読めないファイル、壊れた JSON、
  オブジェクトでない JSON は警告を出して飛ばす
- clip_share は (clipped_upper + clipped_lower) / total で、total が 0 や欠けなら空（null）にする
- top_filled_feature は filled_features で数のいちばん多い名前（同じ数なら名前の順、無ければ空）
"""

import glob
import json
import math
import os
import re
from typing import Any, Optional

import pandas as pd

from src.reporting.drift_check_trend import format_drift_check_csv
from src.reporting.markdown_table import format_markdown_table
from src.utils.logger import get_logger

logger = get_logger(__name__)

TREND_COLUMNS: list[str] = [
    "date",
    "label",
    "market",
    "horizon",
    "total",
    "clipped_upper",
    "clipped_lower",
    "clip_share",
    "no_atr",
    "filled_symbols",
    "fill_total",
    "top_filled_feature",
]

_COUNT_COLUMNS: list[str] = [
    "horizon",
    "total",
    "clipped_upper",
    "clipped_lower",
    "no_atr",
    "filled_symbols",
    "fill_total",
]

_NAME_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2})_([A-Za-z0-9_\-]+)\.json$")


def read_run_stats_files(record_dir: str) -> list[tuple[str, str, dict]]:
    """record_dir の YYYY-MM-DD_<label>.json を日と label の順に読み、(日付, label, 中身) を返す。"""
    records: list[tuple[str, str, dict]] = []
    for path in glob.glob(os.path.join(record_dir, "*.json")):
        match = _NAME_PATTERN.match(os.path.basename(path))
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
        records.append((match.group(1), match.group(2), data))
    records.sort(key=lambda r: (r[0], r[1]))
    return records


def _int_or_none(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def clip_share(total: Optional[int], upper: Optional[int], lower: Optional[int]) -> Optional[float]:
    """(upper + lower) / total。total が 0 か欠け、または upper・lower が欠けなら None。"""
    if not total or upper is None or lower is None:
        return None
    return (upper + lower) / total


def top_filled_feature(filled_features: Any) -> Optional[str]:
    """数のいちばん多い特徴量の名前（同じ数なら名前の順。無ければ None）。"""
    if not isinstance(filled_features, dict):
        return None
    counts = [
        (str(name), count)
        for name, count in filled_features.items()
        if _int_or_none(count) is not None and count > 0
    ]
    if not counts:
        return None
    return min(counts, key=lambda item: (-item[1], item[0]))[0]


def _group_row(date: str, label: str, group: dict) -> dict:
    row: dict[str, Any] = {"date": date, "label": label, "market": group.get("market")}
    for column in _COUNT_COLUMNS:
        row[column] = _int_or_none(group.get(column))
    row["clip_share"] = clip_share(row["total"], row["clipped_upper"], row["clipped_lower"])
    row["top_filled_feature"] = top_filled_feature(group.get("filled_features"))
    return row


def load_run_stats_records(record_dir: str, label: Optional[str] = None) -> list[dict]:
    """記録を読み、日・label・市場・horizon ごとの行を返す（label を渡すとその回だけ）。"""
    rows: list[dict] = []
    for date, file_label, data in read_run_stats_files(record_dir):
        if label is not None and file_label != label:
            continue
        groups = data.get("groups")
        if not isinstance(groups, list):
            logger.warning("予想の回の記録に groups が無いため飛ばす: %s_%s", date, file_label)
            continue
        for group in groups:
            if isinstance(group, dict):
                rows.append(_group_row(date, file_label, group))
    return rows


def build_run_stats_trend(rows: list[dict]) -> pd.DataFrame:
    """行を日・label・市場・horizon の順の表にする。"""
    df = pd.DataFrame(rows, columns=TREND_COLUMNS)
    # 欠けが混じっても 3.0 でなく 3 と出るよう、欠けを持てる整数の列にする
    df = df.astype(dict.fromkeys(_COUNT_COLUMNS, "Int64"))
    df["clip_share"] = df["clip_share"].astype("float64")
    order = ["date", "label", "market", "horizon"]
    return df.sort_values(order, kind="stable", na_position="last").reset_index(drop=True)


def load_run_stats_trend(record_dir: str, label: Optional[str] = None) -> pd.DataFrame:
    """record_dir の記録を読み、流れの表を返す。"""
    return build_run_stats_trend(load_run_stats_records(record_dir, label))


def tail_days(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """直近 days 日の行だけを残す。"""
    if days <= 0:
        return df.iloc[0:0].reset_index(drop=True)
    keep = sorted(df["date"].unique())[-days:]
    return df[df["date"].isin(keep)].reset_index(drop=True)


def _cell(value: Any) -> str:
    if value is None or value is pd.NA:
        return "null"
    if isinstance(value, float):
        return "null" if math.isnan(value) else f"{value:.4g}"
    return str(value)


def format_run_stats_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（欠けは null。行が無ければ「データなし」）。"""
    return format_markdown_table(df, cell=_cell)


def format_run_stats_csv(df: pd.DataFrame) -> str:
    """表を CSV の文字列にする（欠けは null と書き、0 と分ける）。"""
    return format_drift_check_csv(df)
