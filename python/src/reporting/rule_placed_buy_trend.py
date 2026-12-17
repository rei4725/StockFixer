"""16:30 のルールの記録の placed_buy_symbols を読み返す表を作る（#3518）。

書く側（trading/execution/gate_record.py）は 16:30 の記録 results/orders/rule/<日>.json に、出した
新規買いの銘柄ごとの行 placed_buy_symbols（symbol・price・sized_qty・budget_cap_qty・qty）を書く
（#3396）。ここでは読むだけで、1件1行の表と、日ごとの要約を作る。本番のジョブには組み込まない。

- 読むのは results/orders/rule/*.json だけ
- 鍵の無い記録（#3396 より前）は key_status=missing、鍵が null の記録（株数の計算に入らなかった日）は
  key_status=null とし、どちらも行を作らず、要約の件数と和は null にする
- 鍵が空のリストの記録は key_status=list で、出した買いが0件の日として件数と和を 0 にする
- 辞書でない行・symbol の無い行は飛ばす。数でない値（null・文字・真偽）は null にする
- limited_by は qty を決めたもの。qty が budget_cap_qty と同じで sized_qty より小さければ
  budget_cap、qty が sized_qty と同じなら sized_qty、ほかは other、値が欠ければ null
- 読めないファイル・形の違う JSON は警告を出して飛ばす（rule_zero_qty_trend.py の読み方にそろえる）
"""

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.reporting.json_reports import float_or_none, int_or_none
from src.reporting.markdown_table import format_markdown_table, null_str_cell
from src.reporting.order_gate_trend import read_order_records

# 直近 n 日を残す決まりは order_sector_cap_trend の1つに寄せる（#3442）
from src.reporting.order_sector_cap_trend import tail_days as tail_days  # noqa: F401

PLACED_BUY_KEY = "placed_buy_symbols"
KEY_MISSING = "missing"
KEY_NULL = "null"
KEY_LIST = "list"
LIMIT_BUDGET_CAP = "budget_cap"
LIMIT_SIZED = "sized_qty"
LIMIT_OTHER = "other"
DAILY_COLUMNS: tuple[str, ...] = (
    "date",
    "symbol",
    "price",
    "sized_qty",
    "budget_cap_qty",
    "qty",
    "dd_scale",
    "vix_scale",
    "limited_by",
)
SUMMARY_COLUMNS: tuple[str, ...] = (
    "date",
    "key_status",
    "dd_scale",
    "vix_scale",
    "placed",
    "budget_capped",
    "sized_qty_sum",
    "qty_sum",
)


@dataclass(frozen=True)
class PlacedBuyRow:
    """出した新規買いの1行。数でない値は None。"""

    symbol: str
    price: float | None
    sized_qty: int | None
    budget_cap_qty: int | None
    qty: int | None

    @property
    def limited_by(self) -> str | None:
        """qty を決めたのが予算の上限か算出株数か（値が欠ければ None）。"""
        if self.qty is None or self.sized_qty is None:
            return None
        if (
            self.budget_cap_qty is not None
            and self.qty == self.budget_cap_qty
            and self.qty < self.sized_qty
        ):
            return LIMIT_BUDGET_CAP
        if self.qty == self.sized_qty:
            return LIMIT_SIZED
        return LIMIT_OTHER


@dataclass(frozen=True)
class PlacedBuyDay:
    """1日分の記録。key_status が list でない日は rows が空。"""

    date: str
    key_status: str
    dd_scale: float | None
    vix_scale: float | None
    rows: tuple[PlacedBuyRow, ...]


def _to_row(item: Any) -> PlacedBuyRow | None:
    if not isinstance(item, dict):
        return None
    symbol = item.get("symbol")
    if symbol is None or str(symbol) == "":
        return None
    return PlacedBuyRow(
        symbol=str(symbol),
        price=float_or_none(item.get("price")),
        sized_qty=int_or_none(item.get("sized_qty")),
        budget_cap_qty=int_or_none(item.get("budget_cap_qty")),
        qty=int_or_none(item.get("qty")),
    )


def _key_status(record: dict) -> str:
    if PLACED_BUY_KEY not in record:
        return KEY_MISSING
    return KEY_LIST if isinstance(record[PLACED_BUY_KEY], list) else KEY_NULL


def to_placed_buy_days(records: list[dict]) -> list[PlacedBuyDay]:
    """記録をすべて日の順に返す（鍵の無い日と null の日も key_status で分けて残す）。"""
    days: list[PlacedBuyDay] = []
    for record in records:
        status = _key_status(record)
        value = record.get(PLACED_BUY_KEY)
        items: list[Any] = value if isinstance(value, list) else []
        rows = tuple(row for row in (_to_row(item) for item in items) if row is not None)
        days.append(
            PlacedBuyDay(
                date=str(record.get("date", "")),
                key_status=status,
                dd_scale=float_or_none(record.get("dd_scale")),
                vix_scale=float_or_none(record.get("vix_scale")),
                rows=rows,
            )
        )
    return sorted(days, key=lambda d: d.date)


def load_placed_buy_days(rule_dir: str) -> list[PlacedBuyDay]:
    """rule_dir の 16:30 の記録を読み、日ごとの記録を返す。"""
    return to_placed_buy_days(read_order_records(rule_dir, label="ルールの道の記録"))


def build_placed_buy_rows(days: list[PlacedBuyDay]) -> pd.DataFrame:
    """出した買い1件1行の表。日の中は銘柄の順。"""
    rows = [
        {
            "date": day.date,
            "symbol": row.symbol,
            "price": row.price,
            "sized_qty": row.sized_qty,
            "budget_cap_qty": row.budget_cap_qty,
            "qty": row.qty,
            "dd_scale": day.dd_scale,
            "vix_scale": day.vix_scale,
            "limited_by": row.limited_by,
        }
        for day in days
        for row in day.rows
    ]
    df = pd.DataFrame(rows, columns=list(DAILY_COLUMNS))
    for column in ("price", "dd_scale", "vix_scale"):
        df[column] = df[column].astype("Float64")
    for column in ("sized_qty", "budget_cap_qty", "qty"):
        df[column] = df[column].astype("Int64")
    df["limited_by"] = df["limited_by"].astype(object)
    return df.sort_values(["date", "symbol"], kind="stable").reset_index(drop=True)


def _sum(values: list[int | None]) -> int:
    return sum(v for v in values if v is not None)


def _summary_row(day: PlacedBuyDay) -> dict[str, Any]:
    row: dict[str, Any] = {
        "date": day.date,
        "key_status": day.key_status,
        "dd_scale": day.dd_scale,
        "vix_scale": day.vix_scale,
        "placed": None,
        "budget_capped": None,
        "sized_qty_sum": None,
        "qty_sum": None,
    }
    if day.key_status == KEY_LIST:
        row["placed"] = len(day.rows)
        row["budget_capped"] = sum(r.limited_by == LIMIT_BUDGET_CAP for r in day.rows)
        row["sized_qty_sum"] = _sum([r.sized_qty for r in day.rows])
        row["qty_sum"] = _sum([r.qty for r in day.rows])
    return row


def build_placed_buy_summary(days: list[PlacedBuyDay]) -> pd.DataFrame:
    """日ごとの要約。鍵の無い日と null の日は件数と和を null にし、空のリストの日は 0 にする。"""
    df = pd.DataFrame([_summary_row(day) for day in days], columns=list(SUMMARY_COLUMNS))
    for column in ("dd_scale", "vix_scale"):
        df[column] = df[column].astype("Float64")
    for column in ("placed", "budget_capped", "sized_qty_sum", "qty_sum"):
        df[column] = df[column].astype("Int64")
    return df.reset_index(drop=True)


def format_placed_buy_markdown(df: pd.DataFrame) -> str:
    """表を Markdown の表の文字列にする（欠けは null。行が無ければ「データなし」）。"""
    return format_markdown_table(df, null_str_cell)


def format_placed_buy_csv(df: pd.DataFrame) -> str:
    """表を CSV の文字列にする（欠けは null と書き、0 と分ける）。"""
    return df.to_csv(index=False, na_rep="null")
