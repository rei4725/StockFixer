"""発注の記録の銘柄の一覧を、道・種類・銘柄ごとに1行の表にする（#2994）。

書く側（trading/execution/gate_record.py）は、8:50 の記録（results/orders）と 16:30 の記録
（results/orders/rule）に、飛ばした保有・止めた新規・断られた注文などの銘柄の一覧を書くが、
日ごとの表（order_gate_trend.py）は数しか読まず、どの銘柄が何日続いたかは読めなかった。
ここでは読むだけで、道・種類・銘柄ごとに、載った日数・最初の日・最後の日・その種類の鍵が
あった日数・最後に載った項目の step か reason を1行にする。本番のジョブには効かない。

- 読み方は order_gate_trend.load_order_gate_records と同じ（壊れたファイルは警告で飛ばす）
- 一覧の項目は、文字ならそのまま銘柄、辞書なら symbol を銘柄にする。どちらでもない項目は飛ばす
- 一覧の鍵が無いか null の記録は、その種類の recorded_days に数えない（空のリストは数える）
- 同じ日に同じ銘柄が2度載っても1日と数える
- 8:50 のゲートで止めた新規買い（stopped_buy、#3821）と、16:30 の相関ゲートから外した保有の
  3つの一覧（correlation_excluded_*、#3817・#3836）も読む（#3860）
- 8:50 の相関ゲートから外した保有の2つの一覧（売り・約定待ちの売り）も同じ鍵で読む（#3945）
"""

from typing import Any

import pandas as pd

from src.reporting.markdown_table import format_markdown_table, null_str_cell
from src.reporting.order_gate_trend import ROUTE_MORNING, ROUTE_RULE, load_order_gate_records

# 道ごとの (種類の名前, 記録の鍵)。表の並びもこの順にする
SYMBOL_LISTS: dict[str, tuple[tuple[str, str], ...]] = {
    ROUTE_MORNING: (
        ("held_without_prediction", "held_without_prediction_symbols"),
        ("sl_tp_unevaluable", "sl_tp_unevaluable_symbols"),
        ("zero_qty_exit_skipped", "zero_qty_exit_skipped_symbols"),
        ("pending_exit_skipped", "pending_exit_skipped_symbols"),
        ("sl_tp_rejected", "sl_tp_rejected_symbols"),
        ("order_rejected", "order_rejected_symbols"),
        ("order_exception", "order_exception_symbols"),
        ("zero_qty", "zero_qty_symbols"),
        ("stopped_buy", "stopped_buy_symbols"),
        ("correlation_excluded_sell", "correlation_excluded_sells"),
        ("correlation_excluded_pending_sell", "correlation_excluded_pending_sells"),
    ),
    ROUTE_RULE: (
        ("unjudged_held", "unjudged_held_symbols"),
        ("unavailable_held", "unavailable_held_symbols"),
        ("pending_exit_skipped", "pending_exit_skipped_symbols"),
        ("stopped_buy", "stopped_buy_symbols"),
        ("failed", "failed_symbols"),
        ("correlation_excluded_sell", "correlation_excluded_sells"),
        ("correlation_excluded_horizon_exit", "correlation_excluded_horizon_exits"),
        ("correlation_excluded_pending_sell", "correlation_excluded_pending_sells"),
    ),
}

ORDER_SYMBOL_DAYS_COLUMNS: list[str] = [
    "route",
    "kind",
    "symbol",
    "days",
    "first_date",
    "last_date",
    "recorded_days",
    "last_detail",
]


def _entry(item: Any) -> tuple[str, Any] | None:
    """一覧の項目から (銘柄, step か reason) を返す。銘柄を読めない項目は None。"""
    if isinstance(item, str):
        return (item, None) if item else None
    if isinstance(item, dict):
        symbol = item.get("symbol")
        if symbol is None or symbol == "":
            return None
        detail = item.get("step")
        if detail is None:
            detail = item.get("reason")
        return str(symbol), detail
    return None


def build_order_symbol_days(records: list[dict]) -> pd.DataFrame:
    """道の印 route つきの記録の並びから、道・種類・銘柄ごとに1行の表を作る。"""
    recorded: dict[tuple[str, str], int] = {}
    dates: dict[tuple[str, str, str], list[str]] = {}
    details: dict[tuple[str, str, str], Any] = {}
    for record in sorted(records, key=lambda r: str(r.get("date"))):
        route = record.get("route")
        date = str(record.get("date"))
        for kind, key in SYMBOL_LISTS.get(str(route), ()):
            entries = record.get(key)
            if not isinstance(entries, list):
                continue
            recorded[(str(route), kind)] = recorded.get((str(route), kind), 0) + 1
            for item in entries:
                parsed = _entry(item)
                if parsed is None:
                    continue
                row_key = (str(route), kind, parsed[0])
                days = dates.setdefault(row_key, [])
                if not days or days[-1] != date:
                    days.append(date)
                details[row_key] = parsed[1]

    order = {
        (route, kind): (r_i, k_i)
        for r_i, (route, lists) in enumerate(SYMBOL_LISTS.items())
        for k_i, (kind, _) in enumerate(lists)
    }
    rows: list[list] = [
        [
            route,
            kind,
            symbol,
            len(days),
            days[0],
            days[-1],
            recorded[(route, kind)],
            details[(route, kind, symbol)],
        ]
        for (route, kind, symbol), days in sorted(
            dates.items(), key=lambda item: (order[item[0][:2]], item[0][2])
        )
    ]
    df = pd.DataFrame(rows, columns=ORDER_SYMBOL_DAYS_COLUMNS)
    return df.astype({"days": "int64", "recorded_days": "int64"})


def _tail_per_route(records: list[dict], tail: int) -> list[dict]:
    kept: list[dict] = []
    for route in SYMBOL_LISTS:
        same = sorted(
            (r for r in records if r.get("route") == route), key=lambda r: str(r.get("date"))
        )
        kept.extend(same[-tail:] if tail > 0 else [])
    return kept


def load_order_symbol_days(orders_dir: str, tail: int | None = None) -> pd.DataFrame:
    """orders_dir の記録を読み、銘柄ごとの表を返す（tail を渡せば道ごとの直近 N 日の記録だけ）。"""
    records = load_order_gate_records(orders_dir)
    if tail is not None:
        records = _tail_per_route(records, tail)
    return build_order_symbol_days(records)


def format_order_symbol_days_markdown(df: pd.DataFrame) -> str:
    """表を Markdown にする（行が無ければ「データなし」）。"""
    return format_markdown_table(df, null_str_cell)


def format_order_symbol_days_csv(df: pd.DataFrame) -> str:
    """表を CSV にする。"""
    return df.to_csv(index=False, na_rep="null")
