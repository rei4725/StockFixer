"""results/index_strategies_stage の週の段の記録を読み返し、1回1行の表を作る（#3608）。

書く側（orchestration/jobs/index_strategies_stage.py、#3348）は土曜の週の段の1回ごとに
1件の JSON（名前は JST の日付 YYYY-MM-DD.json）を書く。どの土曜に流した（written）・
新しいとみなして流さなかった（fresh）・落ちた（failed）かと渡した値を週ごとに見るには
ファイルを1つずつ開くしかなかった。ここでは読むだけで、日付の順に1回1行の表（DataFrame）に
する。本番のジョブ・バックテスト・知らせには効かない。

- 名前が YYYY-MM-DD.json でないファイル、読めないファイル、壊れた JSON、
  オブジェクトでない JSON は警告を出して飛ばす
- 無い項目は空（None）にし、0 と分ける。params が None の回は params_<鍵> の列をすべて空にする
- params の値は文字列・数・真偽だけを残し、ほかの形は空にする
- params_<鍵> の列は、記録に出てきた鍵の順（日付の順に読んで初めて出た順）に足す
"""

import re
from typing import Any

import pandas as pd

from src.reporting.drift_check_trend import format_drift_check_csv, format_drift_check_markdown
from src.reporting.json_reports import read_named_json_files, text_or_none
from src.utils.logger import get_logger

logger = get_logger(__name__)

BASE_COLUMNS: list[str] = ["date", "outcome", "path", "error", "recorded_at"]

_NAME_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2})\.json$")


def read_index_strategies_stage_files(record_dir: str) -> list[tuple[str, dict]]:
    """record_dir の YYYY-MM-DD.json を日付の順に読み、(名前の日付, 中身) を返す。"""
    return sorted(
        read_named_json_files(record_dir, _NAME_PATTERN, "指数の流れの戦略の段の記録", logger),
        key=lambda r: r[0],
    )


def _params(data: dict) -> dict[str, Any]:
    params = data.get("params")
    return {str(k): v for k, v in params.items()} if isinstance(params, dict) else {}


def _scalar_or_none(value: Any) -> Any:
    return value if isinstance(value, (str, int, float, bool)) else None


def param_columns(keys: list[str]) -> list[str]:
    """params の鍵ごとの列の名前（params_<鍵>）。"""
    return [f"params_{key}" for key in keys]


def _param_keys(records: list[tuple[str, dict]]) -> list[str]:
    keys: list[str] = []
    for _, data in records:
        for key in _params(data):
            if key not in keys:
                keys.append(key)
    return keys


def build_index_strategies_stage_trend(records: list[tuple[str, dict]]) -> pd.DataFrame:
    """(名前の日付, 中身) の並びから、日付の順に1回1行の表を作る。"""
    ordered = sorted(records, key=lambda r: r[0])
    keys = _param_keys(ordered)
    rows: list[dict[str, Any]] = []
    for name_date, data in ordered:
        row: dict[str, Any] = {
            "date": text_or_none(data.get("date")) or name_date,
            "outcome": text_or_none(data.get("outcome")),
            "path": text_or_none(data.get("path")),
            "error": text_or_none(data.get("error")),
            "recorded_at": text_or_none(data.get("recorded_at")),
        }
        params = _params(data)
        for key in keys:
            row[f"params_{key}"] = _scalar_or_none(params.get(key))
        rows.append(row)
    # 欠けが混じっても 504 が 504.0 にならないよう、値の形をそのまま持つ object の列にする
    return pd.DataFrame(rows, columns=BASE_COLUMNS + param_columns(keys), dtype=object)


def load_index_strategies_stage_trend(record_dir: str) -> pd.DataFrame:
    """record_dir の記録を読み、回ごとの表を返す。"""
    return build_index_strategies_stage_trend(read_index_strategies_stage_files(record_dir))


def format_index_strategies_stage_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（欠けは null。行が無ければ「データなし」）。"""
    return format_drift_check_markdown(df)


def format_index_strategies_stage_csv(df: pd.DataFrame) -> str:
    """表を CSV にする（欠けは null）。"""
    return format_drift_check_csv(df)
