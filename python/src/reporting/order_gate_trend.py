"""results/orders と results/orders/rule の日ごとの発注の記録を読み返し、流れの表を作る（#1836）。

書く側（trading/execution/gate_record.py）の JSON は1日1ファイルで、新規を飛ばした理由や
保有の判定漏れの流れを見るにはファイルを1つずつ開くしかなかった。ここでは読むだけで、
日・道（8:50 か 16:30）ごとに1行の表を作る。本番のジョブには組み込まない。

- 道は 8:50 の記録（results/orders/*.json）を ROUTE_MORNING、16:30 のルールの道
  （results/orders/rule/*.json）を ROUTE_RULE とする。片方の道しか無い日は、その道の行だけを作る
- mode・market は JSON の値をそのまま写す
- 値が null の数・鍵の無い数は欠け（pd.NA）にし、0 と分ける。skip_reasons の中で鍵の無い理由は
  その日その理由で飛ばした銘柄が無かったので 0、skip_reasons そのものが無い記録は欠けにする
- entry_error・token_error・new_buy_step_error は有無（True/False）に直す。鍵の無い記録は欠け
- ゲートの値（enc・avg_correlation・daily_loss・daily_loss_limit・threshold_scale・
  skipped_min_change・unavailable_count・risk_gate_allowed・correlation_gate_allowed）を列にする（#1958）。
  理由の列 reason_code は 8:50 の reason_code と 16:30 の risk_gate_reason_code をそろえ、
  stale_prediction_reason は有無にする。片方の道にしか無い鍵は他方の行で欠け。
  これらの列は足す前の列の並びを変えないよう、表の右端に置く
- 連続損失の数と上限（consecutive_losses・consecutive_loss_limit）は、どれかの記録に片方でも
  鍵があるときだけ、2つそろえてゲートの列のさらに右に置く（#2240）。鍵の無い記録・null は欠け
- 相関ゲートが ENC を数えた銘柄の数（correlation_n_symbols）は、どれかの記録に鍵があるときだけ、
  8:50 と 16:30 の記録から同じ鍵で読み、連続損失の列のさらに右に置く（#2262）。鍵の無い記録・null は欠け
- params が読めずに新規を止めた朝の理由（params_unreadable_reason）は、どれかの記録に鍵があるときだけ、
  有無にして銘柄の数の列のさらに右に置く（#2404）。文は True、null は False、鍵の無い記録（16:30 も）は欠け
- errors の列は記録の errors をそのまま写し、8:50 では params の門の1件と既定の線の保有も含む。
  それらを引いた注文の失敗の数（order_failure_count）は、どれかの記録に鍵があるときだけ、
  params の列のさらに右に置く（#2583）。鍵の無い古い記録と 16:30 の記録は欠け
- 株数0で飛ばした候補・SL/TP の断り・注文の断り・例外で落ちた注文の数（zero_qty_count・
  sl_tp_rejected_count・order_rejected_count・order_exception_count）は、鍵ごとに、どれかの記録に
  鍵があるときだけ、この順で注文の失敗の数の列のさらに右に置く（#2705）。鍵の無い記録・null は欠け
- 相関ゲートが ENC を数えた銘柄（correlation_symbols）は、どれかの記録に鍵があるときだけ、
  銘柄を記録の順に空白でつないだ文字列にして、断りの数の列のさらに右に置く（#2754）。
  空のリストは空の文字、鍵の無い記録・null は欠け
- DD の率と縮めの倍率（dd_ratio・dd_scale）は、どれかの記録に片方でも鍵があるときだけ、
  2つそろえて銘柄の列のさらに右に置く（#3375）。鍵の無い記録（今の 16:30 も）・null・数でない値は欠け
- VIX と縮めの倍率（vix・vix_scale）は、どれかの記録に片方でも鍵があるときだけ、
  2つそろえて DD の列のさらに右に置く（#3501）。鍵の無い記録・null・数でない値・bool は欠け
- 読めないファイル・形の違う JSON は警告を出して飛ばす
"""

import os
from typing import Any

import pandas as pd

from src.reporting.json_reports import bool_or_na, read_json_reports, text_or_na
from src.reporting.markdown_table import format_markdown_table, null_str_cell
from src.utils.logger import get_logger

logger = get_logger(__name__)

ROUTE_MORNING = "0850"
ROUTE_RULE = "1630"

# 明細の鍵の有無の分け方（key_status が返す値。#3755）
KEY_MISSING = "missing"
KEY_NULL = "null"
KEY_LIST = "list"

COUNT_COLUMNS: tuple[str, ...] = (
    "buy_orders",
    "sell_orders",
    "short_orders",
    "skipped",
    "errors",
)
FLAG_COLUMNS: tuple[str, ...] = (
    "trading_stopped",
    "correlation_blocked",
    "allow_new_buys",
)
ERROR_COLUMNS: tuple[str, ...] = (
    "entry_error",
    "token_error",
    "new_buy_step_error",
)
HELD_COLUMNS: tuple[str, ...] = (
    "held_without_prediction_count",
    "sl_tp_unevaluable_count",
    "unjudged_held_count",
    "unavailable_held_count",
)
# ゲートの値の列（#1958）。足す前の列の並びを変えないよう、skip_<理由> の列の後ろに置く
GATE_FLOAT_COLUMNS: tuple[str, ...] = (
    "enc",
    "avg_correlation",
    "daily_loss",
    "daily_loss_limit",
    "threshold_scale",
)
GATE_COUNT_COLUMNS: tuple[str, ...] = (
    "skipped_min_change",
    "unavailable_count",
)
GATE_FLAG_COLUMNS: tuple[str, ...] = (
    "risk_gate_allowed",
    "correlation_gate_allowed",
)
REASON_CODE_COLUMN = "reason_code"
STALE_COLUMN = "stale_prediction_reason"
# 理由の列は道ごとに読む鍵が違う。8:50 は reason_code、16:30 は risk_gate_reason_code
_REASON_CODE_KEYS = {ROUTE_MORNING: "reason_code", ROUTE_RULE: "risk_gate_reason_code"}
_GATE_COLUMNS = (
    list(GATE_FLOAT_COLUMNS)
    + list(GATE_COUNT_COLUMNS)
    + list(GATE_FLAG_COLUMNS)
    + [REASON_CODE_COLUMN, STALE_COLUMN]
)
# 連続損失の数と上限の列（#2240）。どれかの記録に鍵があるときだけ、表の右端に置く
CONSECUTIVE_COLUMNS: tuple[str, ...] = (
    "consecutive_losses",
    "consecutive_loss_limit",
)
# 相関ゲートの銘柄の数の列（#2262）。どれかの記録に鍵があるときだけ、表の右端に置く
N_SYMBOLS_COLUMN = "correlation_n_symbols"
# params が読めずに新規を止めた朝の有無の列（#2404）。どれかの記録に鍵があるときだけ、表の右端に置く
PARAMS_UNREADABLE_COLUMN = "params_unreadable_reason"
# 門と既定の線の保有を引いた注文の失敗の数の列（#2583）。どれかの記録に鍵があるときだけ、表の右端に置く
ORDER_FAILURE_COLUMN = "order_failure_count"
# 株数0・SL/TP の断り・注文の断り・例外の数の列（#2705）。鍵ごとに、どれかの記録にあるときだけ右端に置く
REJECT_COUNT_COLUMNS: tuple[str, ...] = (
    "zero_qty_count",
    "sl_tp_rejected_count",
    "order_rejected_count",
    "order_exception_count",
)
# 相関ゲートが ENC を数えた銘柄の列（#2754）。どれかの記録に鍵があるときだけ、表の右端に置く
CORRELATION_SYMBOLS_COLUMN = "correlation_symbols"
# DD の率と縮めの倍率の列（#3375）。どれかの記録に鍵があるときだけ、2つそろえて表の右端に置く
DD_COLUMNS: tuple[str, ...] = ("dd_ratio", "dd_scale")
# VIX と縮めの倍率の列（#3501）。どれかの記録に鍵があるときだけ、2つそろえて表の右端に置く
VIX_COLUMNS: tuple[str, ...] = ("vix", "vix_scale")
SKIP_PREFIX = "skip_"
_KEY_COLUMNS = ["date", "route"]
_BASE_COLUMNS = (
    _KEY_COLUMNS
    + ["market", "mode"]
    + list(COUNT_COLUMNS)
    + list(FLAG_COLUMNS)
    + list(ERROR_COLUMNS)
    + list(HELD_COLUMNS)
)


def read_order_records(dir_path: str, label: str = "発注の記録") -> list[dict]:
    """dir_path の日ごとの記録 *.json をファイル名の順に読む（#2371）。

    読めないファイル・dict でない JSON は label を頭にした WARNING を出して飛ばす。
    date の鍵が無い記録にはファイル名の語幹を date に足す（ある記録は上書きしない）。
    """
    return read_json_reports(dir_path, "*.json", "date", f"{label}の JSON", logger)


def key_status(record: dict, key: str) -> str:
    """記録の key の有無を分ける（#3755）。鍵が無ければ missing、list なら list、ほかは null。"""
    if key not in record:
        return KEY_MISSING
    return KEY_LIST if isinstance(record[key], list) else KEY_NULL


def _load_dir(dir_path: str, route: str) -> list[dict]:
    records = read_order_records(dir_path)
    for record in records:
        record["route"] = route
    return records


def load_order_gate_records(orders_dir: str) -> list[dict]:
    """orders_dir の 8:50 の記録と orders_dir/rule の 16:30 の記録を読む（読めないものは飛ばす）。

    返す記録には道の印 route（ROUTE_MORNING か ROUTE_RULE）を足す。
    """
    return _load_dir(orders_dir, ROUTE_MORNING) + _load_dir(
        os.path.join(orders_dir, "rule"), ROUTE_RULE
    )


def _count(value: Any) -> Any:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return pd.NA
    return int(value)


def _number(value: Any) -> Any:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return pd.NA
    return float(value)


def _symbols(value: Any) -> Any:
    if not isinstance(value, list):
        return pd.NA
    return " ".join(str(symbol) for symbol in value)


def _has_error(record: dict, key: str) -> Any:
    if key not in record:
        return pd.NA
    return record[key] is not None


def _row(record: dict) -> dict:
    row: dict[str, Any] = {
        "date": str(record.get("date", "")),
        "route": record["route"],
        "market": record.get("market"),
        "mode": record.get("mode"),
    }
    for key in COUNT_COLUMNS + HELD_COLUMNS:
        row[key] = _count(record.get(key))
    for key in FLAG_COLUMNS:
        row[key] = bool_or_na(record.get(key))
    for key in ERROR_COLUMNS:
        row[key] = _has_error(record, key)
    return row


def _gate_row(record: dict) -> dict:
    """ゲートの値の列（#1958）。道に無い鍵・null は欠け。stale_prediction_reason は有無にする。"""
    row: dict[str, Any] = {}
    for key in GATE_FLOAT_COLUMNS:
        row[key] = _number(record.get(key))
    for key in GATE_COUNT_COLUMNS:
        row[key] = _count(record.get(key))
    for key in GATE_FLAG_COLUMNS:
        row[key] = bool_or_na(record.get(key))
    reason_key = _REASON_CODE_KEYS.get(record["route"])
    row[REASON_CODE_COLUMN] = pd.NA if reason_key is None else text_or_na(record.get(reason_key))
    row[STALE_COLUMN] = _has_error(record, STALE_COLUMN)
    return row


def _skip_reasons(record: dict) -> dict[str, int] | None:
    reasons = record.get("skip_reasons")
    if not isinstance(reasons, dict):
        return None
    out: dict[str, int] = {}
    for key, value in reasons.items():
        number = _count(value)
        if number is not pd.NA:
            out[str(key)] = number
    return out


def build_order_gate_trend(records: list[dict]) -> pd.DataFrame:
    """日・道ごとに1行の表を返す。skip_reasons は理由ごとに skip_<理由> の列にする。"""
    rows: list[dict] = []
    reasons_by_row: list[dict[str, int] | None] = []
    gate_rows: list[dict] = []
    for record in records:
        rows.append(_row(record))
        reasons_by_row.append(_skip_reasons(record))
        gate_rows.append(_gate_row(record))
    reason_keys = sorted({k for reasons in reasons_by_row if reasons for k in reasons})
    for row, reasons, gate in zip(rows, reasons_by_row, gate_rows):
        for key in reason_keys:
            row[SKIP_PREFIX + key] = pd.NA if reasons is None else reasons.get(key, 0)
        row.update(gate)
    has_consecutive = any(key in r for r in records for key in CONSECUTIVE_COLUMNS)
    consecutive = list(CONSECUTIVE_COLUMNS) if has_consecutive else []
    if consecutive:
        for row, record in zip(rows, records):
            for key in consecutive:
                row[key] = _count(record.get(key))
    n_symbols = [N_SYMBOLS_COLUMN] if any(N_SYMBOLS_COLUMN in r for r in records) else []
    for row, record in zip(rows, records):
        for key in n_symbols:
            row[key] = _count(record.get(key))
    params = (
        [PARAMS_UNREADABLE_COLUMN] if any(PARAMS_UNREADABLE_COLUMN in r for r in records) else []
    )
    for row, record in zip(rows, records):
        for key in params:
            row[key] = _has_error(record, key)
    failures = [ORDER_FAILURE_COLUMN] if any(ORDER_FAILURE_COLUMN in r for r in records) else []
    for row, record in zip(rows, records):
        for key in failures:
            row[key] = _count(record.get(key))
    rejects = [k for k in REJECT_COUNT_COLUMNS if any(k in r for r in records)]
    for row, record in zip(rows, records):
        for key in rejects:
            row[key] = _count(record.get(key))
    symbols = (
        [CORRELATION_SYMBOLS_COLUMN]
        if any(CORRELATION_SYMBOLS_COLUMN in r for r in records)
        else []
    )
    for row, record in zip(rows, records):
        for key in symbols:
            row[key] = _symbols(record.get(key))
    dd = list(DD_COLUMNS) if any(key in r for r in records for key in DD_COLUMNS) else []
    for row, record in zip(rows, records):
        for key in dd:
            row[key] = _number(record.get(key))
    vix = list(VIX_COLUMNS) if any(key in r for r in records for key in VIX_COLUMNS) else []
    for row, record in zip(rows, records):
        for key in vix:
            row[key] = _number(record.get(key))
    columns = (
        _BASE_COLUMNS
        + [SKIP_PREFIX + k for k in reason_keys]
        + _GATE_COLUMNS
        + consecutive
        + n_symbols
        + params
        + failures
        + rejects
        + symbols
        + dd
        + vix
    )
    df = pd.DataFrame(rows, columns=columns)
    for column in symbols:
        df[column] = df[column].astype("string")
    for column in dd + vix:
        df[column] = df[column].astype("Float64")
    for column in consecutive + n_symbols + failures + rejects:
        df[column] = df[column].astype("Int64")
    for column in params:
        df[column] = df[column].astype("boolean")
    for column in list(COUNT_COLUMNS + HELD_COLUMNS) + [SKIP_PREFIX + k for k in reason_keys]:
        df[column] = df[column].astype("Int64")
    for column in FLAG_COLUMNS + ERROR_COLUMNS:
        df[column] = df[column].astype("boolean")
    for column in GATE_FLOAT_COLUMNS:
        df[column] = df[column].astype("Float64")
    for column in GATE_COUNT_COLUMNS:
        df[column] = df[column].astype("Int64")
    for column in GATE_FLAG_COLUMNS + (STALE_COLUMN,):
        df[column] = df[column].astype("boolean")
    df[REASON_CODE_COLUMN] = df[REASON_CODE_COLUMN].astype("string")
    return df.sort_values(_KEY_COLUMNS, kind="stable").reset_index(drop=True)


def load_order_gate_trend(orders_dir: str) -> pd.DataFrame:
    """orders_dir の JSON を読み、日・道ごとの表を返す。"""
    return build_order_gate_trend(load_order_gate_records(orders_dir))


def format_order_gate_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（欠けは null。行が無ければ「データなし」）。"""
    return format_markdown_table(df, null_str_cell)


def format_order_gate_csv(df: pd.DataFrame) -> str:
    """表を CSV の文字列にする（欠けは null と書き、0 と分ける）。"""
    return df.to_csv(index=False, na_rep="null")
