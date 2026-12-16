"""results/settle の紙の約定の回の記録を、注文ごとに1行の表にする（#3413）。

書く側（orchestration/jobs/settle_record.py、#2876）は 9:05 とやり直しの回ごとに注文ごとの
order_id・symbol・side・outcome・reason を書くが、読み返しの表（settle_trend.py、#2909）は
1回1行で、同じ注文が何回・何日据え置かれ、最後にどの行き先で終わったかは読めなかった。
ここでは読むだけで、注文ごとに、載った回数・日数・最初と最後の回の時刻・最後の行き先と理由・
据え置き（held_ で始まる行き先）だった回数を1行にする。約定・DB・記録の書き方には効かない。

- 読み方は settle_trend.read_settle_files と同じ（壊れたファイルは警告で飛ばす）
- 日付はファイルの名前の先頭10文字（JST の日付）。同じ日の何回でも1日と数える
- orders が一覧でない回（約定の処理ごと落ちた回）は数えない
- order_id が空でない文字でない行・dict でない行は飛ばす
- 1回の中で同じ注文が2度載れば、回数は1と数え、後の行を使う
- 銘柄・売り買いは最後に載った回の値（文字でない銘柄・int でない売り買いは欠け）
- 行の並びは最初に載った順（名前の順に読む）
"""

from typing import Any

import pandas as pd

from src.reporting.json_reports import exact_int_or_none, text_or_none
from src.reporting.markdown_table import format_markdown_table, null_cell
from src.reporting.settle_trend import HELD_PREFIX, read_settle_files

SETTLE_ORDER_DAYS_COLUMNS: list[str] = [
    "order_id",
    "symbol",
    "side",
    "runs",
    "days",
    "first_run_at_jst",
    "last_run_at_jst",
    "last_outcome",
    "last_reason",
    "held_runs",
]


def _orders_by_id(data: dict) -> dict[str, dict] | None:
    """1回の orders を order_id ごとにまとめる（一覧でなければ None）。"""
    orders = data.get("orders")
    if not isinstance(orders, list):
        return None
    by_id: dict[str, dict] = {}
    for order in orders:
        if not isinstance(order, dict):
            continue
        order_id = order.get("order_id")
        if isinstance(order_id, str) and order_id:
            by_id[order_id] = order
    return by_id


def build_settle_order_days(records: list[tuple[str, dict]]) -> pd.DataFrame:
    """(日付, 中身) の並び（名前の順）から、注文ごとに1行の表を作る。"""
    rows: dict[str, dict[str, Any]] = {}
    for date, data in records:
        by_id = _orders_by_id(data)
        if by_id is None:
            continue
        run_at = text_or_none(data.get("run_at_jst"))
        for order_id, order in by_id.items():
            row = rows.get(order_id)
            if row is None:
                row = {"runs": 0, "dates": [], "held_runs": 0, "first_run_at_jst": run_at}
                rows[order_id] = row
            outcome = text_or_none(order.get("outcome"))
            row["runs"] += 1
            if not row["dates"] or row["dates"][-1] != date:
                row["dates"].append(date)
            if outcome is not None and outcome.startswith(HELD_PREFIX):
                row["held_runs"] += 1
            row["symbol"] = text_or_none(order.get("symbol"))
            row["side"] = exact_int_or_none(order.get("side"))
            row["last_run_at_jst"] = run_at
            row["last_outcome"] = outcome
            row["last_reason"] = text_or_none(order.get("reason"))

    table: list[list[Any]] = [
        [
            order_id,
            row["symbol"],
            row["side"],
            row["runs"],
            len(row["dates"]),
            row["first_run_at_jst"],
            row["last_run_at_jst"],
            row["last_outcome"],
            row["last_reason"],
            row["held_runs"],
        ]
        for order_id, row in rows.items()
    ]
    df = pd.DataFrame(table, columns=SETTLE_ORDER_DAYS_COLUMNS)
    # 欠けが混じっても -1.0 でなく -1 と出るよう、欠けを持てる整数の列にする
    return df.astype({"side": "Int64", "runs": "int64", "days": "int64", "held_runs": "int64"})


def _tail_days(records: list[tuple[str, dict]], tail: int) -> list[tuple[str, dict]]:
    """直近 tail 日の記録だけを残す（同じ日の回はすべて残す）。"""
    if tail <= 0:
        return []
    kept_dates = set(sorted({date for date, _ in records})[-tail:])
    return [r for r in records if r[0] in kept_dates]


def load_settle_order_days(record_dir: str, tail: int | None = None) -> pd.DataFrame:
    """record_dir の記録を読み、注文ごとの表を返す（tail を渡せば直近 N 日の記録だけ）。"""
    records = read_settle_files(record_dir)
    if tail is not None:
        records = _tail_days(records, tail)
    return build_settle_order_days(records)


def format_settle_order_days_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（欠けは null。行が無ければ「データなし」）。"""
    return format_markdown_table(df, null_cell)


def format_settle_order_days_csv(df: pd.DataFrame) -> str:
    """表を CSV にする（欠けは null と書く）。"""
    return df.to_csv(index=False, na_rep="null")
