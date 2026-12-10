"""results/pre_close_alerts の引け前の評価の記録を読み返し、日ごとに1行の表を作る（#2963）。

書く側（trading/pre_close_record.py、#2896・#2924）は 15:00 の評価ごとに <JST の日付>.json を
書くが、読み返す道が無く、利確・損切り推奨と予想なしの数の日ごとの動きを表で読めなかった。
ここでは JSON の文字列だけを読み、日ごとに1行の表（DataFrame）にする。評価・知らせ・記録の
書き方には効かない。

- 名前が YYYY-MM-DD.json でないファイル、読めないファイル、壊れた JSON、
  オブジェクトでない JSON は警告を出して飛ばす
- 型ごとの数は count_<型> の列にする。書く側の4つの型を先に、記録に出てきたほかの型を後に並べる
- 評価しなかった日（n_positions・counts が null）と、数でない値は 0 でなく欠け（null）にする
- stop_loss_symbols・take_profit_symbols はその型の銘柄を、出た順に重ねずに空白で並べる。
  positions が一覧でなければ欠け、その型が無ければ空の文字列
"""

import re
from typing import Any

import pandas as pd

from src.reporting.drift_check_trend import format_drift_check_csv
from src.reporting.json_reports import exact_int_or_none, read_named_json_files, text_or_none
from src.reporting.markdown_table import format_markdown_table, null_cell
from src.utils.logger import get_logger

logger = get_logger(__name__)

COUNT_COLUMN_PREFIX = "count_"
# 書く側の型（pre_close_alert_service.AlertType の名前の小文字）。trading を import しないため文字で持つ
KNOWN_TYPES: list[str] = ["take_profit", "stop_loss", "hold", "no_prediction"]

BASE_COLUMNS: list[str] = ["date", "predicted_at", "skip_reason", "n_positions"]
COUNT_COLUMNS: list[str] = [COUNT_COLUMN_PREFIX + t for t in KNOWN_TYPES]
TAIL_COLUMNS: list[str] = ["stop_loss_symbols", "take_profit_symbols"]

_NAME_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2})\.json$")


def read_pre_close_alert_files(record_dir: str) -> list[tuple[str, dict]]:
    """record_dir の <日付>.json を日の順に読み、(日付, 中身) を返す。"""
    return read_named_json_files(record_dir, _NAME_PATTERN, "引け前の評価の記録", logger)


def _counts(data: dict) -> dict[str, Any] | None:
    counts = data.get("counts")
    return {str(k): v for k, v in counts.items()} if isinstance(counts, dict) else None


def _symbols(data: dict, alert_type: str) -> str | None:
    positions = data.get("positions")
    if not isinstance(positions, list):
        return None
    symbols: list[str] = []
    for position in positions:
        if not isinstance(position, dict) or position.get("alert_type") != alert_type:
            continue
        symbol = position.get("symbol")
        if isinstance(symbol, str) and symbol not in symbols:
            symbols.append(symbol)
    return " ".join(symbols)


def build_pre_close_alerts_trend(records: list[tuple[str, dict]]) -> pd.DataFrame:
    """(日付, 中身) の並び（日の順）から、日ごとに1行の表を作る。"""
    types = list(KNOWN_TYPES)
    for _, data in records:
        for alert_type in _counts(data) or {}:
            if alert_type not in types:
                types.append(alert_type)
    count_columns = [COUNT_COLUMN_PREFIX + t for t in types]

    rows: list[dict] = []
    for date, data in records:
        counts = _counts(data)
        row: dict[str, Any] = {
            "date": date,
            "predicted_at": text_or_none(data.get("predicted_at")),
            "skip_reason": text_or_none(data.get("skip_reason")),
            "n_positions": exact_int_or_none(data.get("n_positions")),
        }
        for alert_type, column in zip(types, count_columns):
            row[column] = exact_int_or_none((counts or {}).get(alert_type))
        row["stop_loss_symbols"] = _symbols(data, "stop_loss")
        row["take_profit_symbols"] = _symbols(data, "take_profit")
        rows.append(row)
    df = pd.DataFrame(rows, columns=BASE_COLUMNS + count_columns + TAIL_COLUMNS)
    # 欠けが混じっても 3.0 でなく 3 と出るよう、欠けを持てる整数の列にする
    return df.astype(dict.fromkeys(["n_positions"] + count_columns, "Int64"))


def load_pre_close_alerts_trend(record_dir: str) -> pd.DataFrame:
    """record_dir の記録を読み、日ごとの表を返す。"""
    return build_pre_close_alerts_trend(read_pre_close_alert_files(record_dir))


def tail_days(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """直近 days 日の行だけを残す。"""
    if days <= 0:
        return df.iloc[0:0].reset_index(drop=True)
    keep = sorted(df["date"].unique())[-days:]
    return df[df["date"].isin(keep)].reset_index(drop=True)


def format_pre_close_alerts_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（欠けは null。行が無ければ「データなし」）。"""
    return format_markdown_table(df, null_cell)


def format_pre_close_alerts_csv(df: pd.DataFrame) -> str:
    """表を CSV にする（欠けは null と書き、0 と分ける）。"""
    return format_drift_check_csv(df)
