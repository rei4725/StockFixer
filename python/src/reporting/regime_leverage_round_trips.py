"""紙のレジームレバレッジ戦略の記録 regime_leverage_log から、1往復ごとの表を作る（#2222）。

build_regime_leverage_round_trips は、建てた行と次の決済の行を組にした1往復ごとの表を作る。
往復の組み方は iter_regime_round_trips の1か所に置き、含み損の表（regime_leverage_trip_excursions）も
それを使う（#3664）。日ごとの表と成績の1行は regime_leverage_trend.py にあり、ここから
行の型と日付・増減率の部品を import する（向こうからここは import しない。#3909）。
"""

import logging
from typing import Any, Iterable, Iterator, Optional

import pandas as pd

from src.reporting.regime_leverage_trend import (
    RegimeLeverageLogRow,
    _change_from_entry,
    to_jst_date,
)
from src.utils.logger import get_logger

_TRADE_COLUMNS = [
    "entry_date",
    "exit_date",
    "exit_reason",
    "equity_at_entry_jpy",
    "equity_after_exit_jpy",
    "return_rate",
    "holding_days",
]

logger = get_logger(__name__)


def entry_equity_jpy(entry: RegimeLeverageLogRow) -> float:
    """建てたときの評価額。建てた行の equity_at_entry_jpy、無ければ equity_now_jpy（#3664）。"""
    return (
        entry.equity_at_entry_jpy if entry.equity_at_entry_jpy is not None else entry.equity_now_jpy
    )


RoundTrip = tuple[RegimeLeverageLogRow, list[RegimeLeverageLogRow], Optional[RegimeLeverageLogRow]]


def iter_regime_round_trips(
    rows: Iterable[RegimeLeverageLogRow], log: logging.Logger
) -> Iterator[RoundTrip]:
    """行を id の順に並べ、(建てた行, 往復の行の並び, 決済の行か None) を1往復ずつ返す（#3664）。

    - reason == "regime_entry" の行から次の action == "exit" の行までを1往復にする。往復の行の
      並びは、建てた行・その間の行・決済の行（決済した往復のみ）を含む
    - 決済の行の無いまま次の regime_entry が来たら、前の建玉を決済の行 None で返し、log に WARNING
    - 建てる行の無い決済の行は飛ばし、log に WARNING。建玉の無い間の行も飛ばす
    - 最後に開いたままの建玉は決済の行 None で返す
    - 警告は呼び手のモジュールの logger（log）で出す
    """
    open_entry: Optional[RegimeLeverageLogRow] = None
    trip_rows: list[RegimeLeverageLogRow] = []
    for row in sorted(rows, key=lambda r: r.id):
        if row.reason == "regime_entry":
            if open_entry is not None:
                log.warning(
                    "決済の行の無いまま次の regime_entry が来た: id=%s の建玉を未決済として扱う",
                    open_entry.id,
                )
                yield open_entry, trip_rows, None
            open_entry = row
            trip_rows = [row]
        elif open_entry is None:
            if row.action == "exit":
                log.warning("建てる行の無い決済の行を飛ばす: id=%s reason=%s", row.id, row.reason)
        elif row.action == "exit":
            trip_rows.append(row)
            yield open_entry, trip_rows, row
            open_entry = None
            trip_rows = []
        else:
            trip_rows.append(row)
    if open_entry is not None:
        yield open_entry, trip_rows, None


def _open_trade_record(entry: RegimeLeverageLogRow) -> dict[str, Any]:
    return {
        "entry_date": to_jst_date(entry.executed_at).isoformat(),
        "exit_date": None,
        "exit_reason": None,
        "equity_at_entry_jpy": entry_equity_jpy(entry),
        "equity_after_exit_jpy": None,
        "return_rate": None,
        "holding_days": None,
    }


def build_regime_leverage_round_trips(rows: Iterable[RegimeLeverageLogRow]) -> pd.DataFrame:
    """regime_entry の行とその次の決済の行（action == "exit"）を組にし、1往復を1行にした表を返す（#2222）。

    - 行は id の順に並べ直してから組にする
    - 建てたときの評価額は建てた行の equity_at_entry_jpy（無ければ equity_now_jpy）、決済の後の
      評価額は決済の行の equity_now_jpy。return_rate は 決済の後 / 建てたとき - 1
    - holding_days は日本時間の日付で数えた、建てた日から決済の日までの日数
    - 決済の前で終わる建玉は、決済の欄（exit_date・exit_reason・equity_after_exit_jpy・
      return_rate・holding_days）を空にした1行にする
    - 建てる行の無い決済の行は飛ばし、WARNING を出す
    """
    records: list[dict[str, Any]] = []
    for entry, _, exit_row in iter_regime_round_trips(rows, logger):
        record = _open_trade_record(entry)
        if exit_row is not None:
            entry_day = to_jst_date(entry.executed_at)
            exit_day = to_jst_date(exit_row.executed_at)
            record.update(
                {
                    "exit_date": exit_day.isoformat(),
                    "exit_reason": exit_row.reason,
                    "equity_after_exit_jpy": exit_row.equity_now_jpy,
                    "return_rate": _change_from_entry(
                        exit_row.equity_now_jpy, record["equity_at_entry_jpy"]
                    ),
                    "holding_days": (exit_day - entry_day).days,
                }
            )
        records.append(record)
    df = pd.DataFrame(records, columns=_TRADE_COLUMNS)
    # 未決済の行があっても日数を整数のまま出す（float にすると CSV が "7.0" になる）
    df["holding_days"] = pd.Series(
        [r["holding_days"] for r in records], index=df.index, dtype=object
    )
    return df
