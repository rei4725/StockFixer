"""8:50 の記録の placed_orders を読み返す表を作る（#3588）。

書く側（trading/execution/gate_record.py）は 8:50 の記録 results/orders/<日>.json に、出した注文の
明細 placed_orders（symbol・side・qty・price・is_market）とその数を書く（#3436）。ここでは読むだけで、
1件1行の表と、日ごとの要約を作る。本番のジョブには組み込まない。

- 読むのは results/orders/*.json（8:50 の記録）だけで、orders/rule/ の下は読まない
- 鍵の無い記録（#3436 より前）は key_status=missing、鍵が null の記録は key_status=null とし、
  どちらも行を作らず、要約の件数と和は null にする
- 鍵が空のリストの記録は key_status=list で、出した注文が0件の日として件数と和を 0 にする
- side の int は SIDE_NAMES で名前にする（reporting は trading を import しないので表をここに持つ）。
  知らない int は数の文字のまま残し、int でない値は null にする。要約ではどちらも other_side に数える
- 辞書でない行・symbol の無い行は飛ばす。数でない qty・price と真偽でない is_market は null にする
- 記録の mode の値は表に写さない
"""

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.reporting.json_reports import bool_or_none, exact_int_or_none, float_or_none, int_or_none
from src.reporting.markdown_table import format_markdown_table, null_str_cell
from src.reporting.order_gate_trend import read_order_records

# 直近 n 日を残す決まりは order_sector_cap_trend の1つに寄せる（#3442）
from src.reporting.order_sector_cap_trend import tail_days as tail_days  # noqa: F401

PLACED_ORDERS_KEY = "placed_orders"
KEY_MISSING = "missing"
KEY_NULL = "null"
KEY_LIST = "list"
# trading/brokers/base.py の OrderSide の値と名前（テストで照らす）
SIDE_NAMES: dict[int, str] = {1: "BUY", 2: "SELL", 3: "SHORT", 4: "SHORT_COVER"}
SIDE_COUNT_COLUMNS: tuple[str, ...] = tuple(name.lower() for name in SIDE_NAMES.values())
OTHER_SIDE_COLUMN = "other_side"
DAILY_COLUMNS: tuple[str, ...] = (
    "date",
    "symbol",
    "side",
    "qty",
    "price",
    "is_market",
    "dd_scale",
    "vix_scale",
)
SUMMARY_COLUMNS: tuple[str, ...] = (
    "date",
    "key_status",
    "placed",
    *SIDE_COUNT_COLUMNS,
    OTHER_SIDE_COLUMN,
    "qty_sum",
)


@dataclass(frozen=True)
class PlacedOrderRow:
    """出した注文の1行。side は名前（知らない int は数の文字、int でなければ None）。"""

    symbol: str
    side: str | None
    qty: int | None
    price: float | None
    is_market: bool | None


@dataclass(frozen=True)
class PlacedOrderDay:
    """1日分の記録。key_status が list でない日は rows が空。"""

    date: str
    key_status: str
    dd_scale: float | None
    vix_scale: float | None
    rows: tuple[PlacedOrderRow, ...]


def side_name(value: Any) -> str | None:
    """side の int を名前にする。知らない int は数の文字のまま、int でなければ None。"""
    side = exact_int_or_none(value)
    if side is None:
        return None
    return SIDE_NAMES.get(side, str(side))


def _to_row(item: Any) -> PlacedOrderRow | None:
    if not isinstance(item, dict):
        return None
    symbol = item.get("symbol")
    if symbol is None or str(symbol) == "":
        return None
    return PlacedOrderRow(
        symbol=str(symbol),
        side=side_name(item.get("side")),
        qty=int_or_none(item.get("qty")),
        price=float_or_none(item.get("price")),
        is_market=bool_or_none(item.get("is_market")),
    )


def _key_status(record: dict) -> str:
    if PLACED_ORDERS_KEY not in record:
        return KEY_MISSING
    return KEY_LIST if isinstance(record[PLACED_ORDERS_KEY], list) else KEY_NULL


def to_placed_order_days(records: list[dict]) -> list[PlacedOrderDay]:
    """記録をすべて日の順に返す（鍵の無い日と null の日も key_status で分けて残す）。"""
    days: list[PlacedOrderDay] = []
    for record in records:
        value = record.get(PLACED_ORDERS_KEY)
        items: list[Any] = value if isinstance(value, list) else []
        rows = tuple(row for row in (_to_row(item) for item in items) if row is not None)
        days.append(
            PlacedOrderDay(
                date=str(record.get("date", "")),
                key_status=_key_status(record),
                dd_scale=float_or_none(record.get("dd_scale")),
                vix_scale=float_or_none(record.get("vix_scale")),
                rows=rows,
            )
        )
    return sorted(days, key=lambda d: d.date)


def load_placed_order_days(orders_dir: str) -> list[PlacedOrderDay]:
    """orders_dir の 8:50 の記録だけを読み、日ごとの記録を返す（rule/ の下は読まない）。"""
    return to_placed_order_days(read_order_records(orders_dir, label="8:50 の記録"))


def build_placed_order_rows(days: list[PlacedOrderDay]) -> pd.DataFrame:
    """出した注文1件1行の表。日の中は銘柄の順。"""
    rows = [
        {
            "date": day.date,
            "symbol": row.symbol,
            "side": row.side,
            "qty": row.qty,
            "price": row.price,
            "is_market": row.is_market,
            "dd_scale": day.dd_scale,
            "vix_scale": day.vix_scale,
        }
        for day in days
        for row in day.rows
    ]
    df = pd.DataFrame(rows, columns=list(DAILY_COLUMNS))
    df["side"] = df["side"].astype(object)
    df["qty"] = df["qty"].astype("Int64")
    for column in ("price", "dd_scale", "vix_scale"):
        df[column] = df[column].astype("Float64")
    df["is_market"] = df["is_market"].astype("boolean")
    return df.sort_values(["date", "symbol"], kind="stable").reset_index(drop=True)


def _summary_row(day: PlacedOrderDay) -> dict[str, Any]:
    row: dict[str, Any] = {column: None for column in SUMMARY_COLUMNS}
    row["date"] = day.date
    row["key_status"] = day.key_status
    if day.key_status != KEY_LIST:
        return row
    names = [r.side for r in day.rows]
    row["placed"] = len(day.rows)
    for name in SIDE_NAMES.values():
        row[name.lower()] = names.count(name)
    row[OTHER_SIDE_COLUMN] = sum(name not in SIDE_NAMES.values() for name in names)
    row["qty_sum"] = sum(r.qty for r in day.rows if r.qty is not None)
    return row


def build_placed_order_summary(days: list[PlacedOrderDay]) -> pd.DataFrame:
    """日ごとの要約。鍵の無い日と null の日は件数と和を null にし、空のリストの日は 0 にする。"""
    df = pd.DataFrame([_summary_row(day) for day in days], columns=list(SUMMARY_COLUMNS))
    for column in SUMMARY_COLUMNS[2:]:
        df[column] = df[column].astype("Int64")
    return df.reset_index(drop=True)


def format_placed_order_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（欠けは null。行が無ければ「データなし」）。"""
    return format_markdown_table(df, null_str_cell)


def format_placed_order_csv(df: pd.DataFrame) -> str:
    """表を CSV の文字列にする（欠けは null と書き、0 と分ける）。"""
    return df.to_csv(index=False, na_rep="null")
