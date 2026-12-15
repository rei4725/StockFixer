"""紙のレジームレバレッジの往復ごとに、最大の含み損と損切りの線までの最小の余地を出す（#3390）。

regime_leverage_log の行を読むだけで、判定・記録・損切りの値は変えない。往復の組み方は
regime_leverage_trend.build_regime_leverage_round_trips と同じにする。
BC の独立の契約により trading の型は import せず、同じ名前の属性を持つ行を受け取る。
"""

from typing import Any, Iterable, Optional

import pandas as pd

from src.reporting.regime_leverage_trend import (
    RegimeLeverageLogRow,
    _change_from_entry,
    _stop_cushion,
    to_jst_date,
)
from src.utils.logger import get_logger

_EXCURSION_COLUMNS = [
    "entry_date",
    "exit_date",
    "exit_reason",
    "equity_at_entry_jpy",
    "worst_change",
    "worst_date",
    "best_change",
    "min_stop_cushion",
    "min_stop_cushion_date",
]

logger = get_logger(__name__)


def _lowest(values: list[tuple[float, str]]) -> tuple[Optional[float], Optional[str]]:
    """(値, 日付) の並びのうち最小の値と、それを最初に付けた日付。空なら (None, None)。"""
    if not values:
        return None, None
    return min(values, key=lambda v: v[0])


def _excursion_record(
    entry: RegimeLeverageLogRow,
    trip_rows: list[RegimeLeverageLogRow],
    exit_row: Optional[RegimeLeverageLogRow],
) -> dict[str, Any]:
    equity_at_entry = (
        entry.equity_at_entry_jpy if entry.equity_at_entry_jpy is not None else entry.equity_now_jpy
    )
    changes: list[tuple[float, str]] = []
    cushions: list[tuple[float, str]] = []
    for row in trip_rows:
        day = to_jst_date(row.executed_at).isoformat()
        change = _change_from_entry(row.equity_now_jpy, equity_at_entry)
        if change is not None:
            changes.append((change, day))
        cushion = _stop_cushion(
            getattr(row, "spy_price_usd", None),
            getattr(row, "usdjpy_rate", None),
            row.stop_price_jpy,
        )
        if cushion is not None:
            cushions.append((cushion, day))
    worst, worst_date = _lowest(changes)
    min_cushion, min_cushion_date = _lowest(cushions)
    return {
        "entry_date": to_jst_date(entry.executed_at).isoformat(),
        "exit_date": to_jst_date(exit_row.executed_at).isoformat() if exit_row else None,
        "exit_reason": exit_row.reason if exit_row else None,
        "equity_at_entry_jpy": equity_at_entry,
        "worst_change": worst,
        "worst_date": worst_date,
        "best_change": max(c for c, _ in changes) if changes else None,
        "min_stop_cushion": min_cushion,
        "min_stop_cushion_date": min_cushion_date,
    }


def build_regime_leverage_trip_excursions(rows: Iterable[RegimeLeverageLogRow]) -> pd.DataFrame:
    """1往復ごとに、建玉の間の最悪と最良の増減率と、損切りの線までの最小の余地を1行にした表を返す。

    - 往復の組み方は build_regime_leverage_round_trips と同じ。行を id の順に並べ、regime_entry の
      行から次の action == "exit" の行までを1往復にする。決済の前で終わる建玉、決済の行の無いまま
      次の regime_entry が来た建玉は、exit_date・exit_reason を空にした1行にする。建てる行の無い
      決済の行と、建玉の無い間の行は飛ばす
    - 往復の行は、建てた行・その間の行・決済の行（決済した往復のみ）を含む。決済の行を含めるので、
      損切りで終わる往復の worst_change は決済の後の評価額まで、min_stop_cushion は決済の行の値
      （損切りの線を割れば負）まで見る
    - 建てたときの評価額は建てた行の equity_at_entry_jpy（無ければ equity_now_jpy）。
      worst_change・best_change は往復の行の equity_now_jpy / 建てたときの評価額 - 1 の最小・最大
    - min_stop_cushion は往復の行の spy_price_usd * usdjpy_rate / stop_price_jpy - 1 の最小。
      値の無い行は飛ばし、全部無ければ空にする。分割の比では直さない（建てた日の単位のまま）
    - 日付は日本時間の日付で、同じ値が複数あれば最初の行の日付
    - 日次の回の行（daily_noop）の評価額と SPY の値はその日の安値で測った値なので、最悪の値は
      安値で測った値になる
    """
    records: list[dict[str, Any]] = []
    open_entry: Optional[RegimeLeverageLogRow] = None
    trip_rows: list[RegimeLeverageLogRow] = []
    for row in sorted(rows, key=lambda r: r.id):
        if row.reason == "regime_entry":
            if open_entry is not None:
                logger.warning(
                    "決済の行の無いまま次の regime_entry が来た: id=%s の建玉を未決済として扱う",
                    open_entry.id,
                )
                records.append(_excursion_record(open_entry, trip_rows, None))
            open_entry = row
            trip_rows = [row]
        elif open_entry is None:
            if row.action == "exit":
                logger.warning(
                    "建てる行の無い決済の行を飛ばす: id=%s reason=%s", row.id, row.reason
                )
        elif row.action == "exit":
            trip_rows.append(row)
            records.append(_excursion_record(open_entry, trip_rows, row))
            open_entry = None
            trip_rows = []
        else:
            trip_rows.append(row)
    if open_entry is not None:
        records.append(_excursion_record(open_entry, trip_rows, None))
    return pd.DataFrame(records, columns=_EXCURSION_COLUMNS, dtype=object)
