"""月報の「紙のレジームレバレッジ戦略」の節（#3140）。

方針の核にした紙のレジームレバレッジ戦略の月の騰落・最高値からの落ち込み・建てた／決済した
往復は、手で流す run_regime_leverage_trend.py にしか出なかった。月報の末尾に、対象の月の
月初と月末の評価額・月の騰落・最高値の日と最高値からの落ち込みの1行の表と、その月に建てたか
決済した往復の表を並べる。値は reporting/regime_leverage_trend.py と
reporting/regime_leverage_round_trips.py の部品で作り、変えない。

- 行は日本時間の日付で対象の月の末日までに絞る（月報を作る日の行は入れない）
- 月末は、対象の月の中で評価額のある最後の日。月初（月の騰落の起点）は、前の月までに評価額が
  あればその最後の日（月の境の値動きを対象の月に入れ、月の騰落をつなぐと期間の騰落になる。
  #3796）、無ければ対象の月の中で評価額のある最初の日
- 最高値と最高値からの落ち込みは、月末までの全期間の日次の評価額で測る
- 往復は、建てた日か決済した日が対象の月にあるもの。月末に決済の前の建玉は決済の欄を空にする
- 月の1行の後ろに、対象の月（日本時間の日付）の行の maintenance_ratio（記録された維持率、
  日次の回はその日の安値で測った値）の最小とその日を1行で書く（#3794）。取り方は
  regime_leverage_trip_excursions.py と同じで、値の無い行は飛ばし、同じ値は id の順で最初の行の
  日にする。値のある行が無い月はこの行と続く空行を書かない。線の値とは比べない

reporting は trading を import できないので、regime_leverage_log の行の読み手は合成ルート
（orchestration/jobs/periodic.py）から受け取る。読み手が無い回・対象の月に行が無い回は
「データなし」、読みが落ちた回は logger.error を出して「取得失敗」の1行にし、月報の保存は
止めない。monthly_report_trend.py は知らない節を読み飛ばすので、月報の読み返しの値は変わらない。
"""

from __future__ import annotations

from typing import Callable, Iterable, Optional

import pandas as pd

from src.reporting.markdown_table import format_markdown_table
from src.reporting.monthly_format import _MONTH_HEADER, _MONTH_SEPARATOR, _pct, _yen
from src.reporting.regime_leverage_round_trips import build_regime_leverage_round_trips
from src.reporting.regime_leverage_trend import (
    RegimeLeverageLogRow,
    build_regime_leverage_equity_series,
    build_regime_leverage_summary,
    to_jst_date,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

REGIME_LEVERAGE_SECTION = "## 紙のレジームレバレッジ戦略"
_NO_DATA = "紙のレジームレバレッジ戦略のデータなし"
_FAILED = "紙のレジームレバレッジ戦略の取得失敗"
_MONTH_LABEL = (
    "月の成績（最高値からの落ち込みは月末までの全期間で測る。"
    "日次の回の評価額はその日の安値で測った値）:"
)
_MIN_RATIO_LABEL = "月の最小の維持率（記録された値。日次の回はその日の安値で測った値）:"
_TRIPS_LABEL = "対象の月に建てたか決済した往復:"
_NO_TRIPS = "対象の月に建てたか決済した往復なし"

RegimeLeverageRowsLoader = Callable[[], Iterable[RegimeLeverageLogRow]]


def _month_row(equity: pd.Series, target_month: str) -> Optional[str]:
    """月末までの日次の評価額から、対象の月の1行を作る。対象の月に評価額が無ければ None。"""
    if equity.empty:
        return None
    months = pd.DatetimeIndex(equity.index).strftime("%Y-%m")
    in_month = equity[months == target_month]
    if in_month.empty:
        return None
    # 前の月までに評価額があれば、その最後の値を月の騰落の起点にする（#3796）
    before = equity[months < target_month]
    start = before if not before.empty else in_month
    start_index = -1 if not before.empty else 0
    first = float(start.iloc[start_index])
    last = float(in_month.iloc[-1])
    change = last / first - 1.0 if first != 0 else None
    empty_trips = build_regime_leverage_round_trips([])
    summary = build_regime_leverage_summary(equity, empty_trips, None, None, None).iloc[0]
    drawdown = summary["current_drawdown"]
    return (
        f"| {start.index[start_index].date().isoformat()} | {_yen(first)} "
        f"| {in_month.index[-1].date().isoformat()} | {_yen(last)} | {_pct(change)} "
        f"| {summary['peak_date']} | {_pct(None if drawdown is None else float(drawdown))} |"
    )


def _trip_lines(rows: list[RegimeLeverageLogRow], target_month: str) -> list[str]:
    trips = build_regime_leverage_round_trips(rows)
    in_month = trips[
        (trips["entry_date"].astype(str).str[:7] == target_month)
        | (trips["exit_date"].fillna("").astype(str).str[:7] == target_month)
    ]
    if in_month.empty:
        return [_NO_TRIPS]
    return format_markdown_table(in_month).splitlines()


def _min_ratio_lines(rows: list[RegimeLeverageLogRow], target_month: str) -> list[str]:
    """対象の月の記録された維持率の最小とその日の1行と空行。値のある行が無ければ空。"""
    ratios: list[tuple[float, str]] = []
    for row in sorted(rows, key=lambda r: r.id):
        day = to_jst_date(row.executed_at).isoformat()
        ratio = getattr(row, "maintenance_ratio", None)
        if day[:7] == target_month and ratio is not None:
            ratios.append((float(ratio), day))
    if not ratios:
        return []
    value, day = min(ratios, key=lambda v: v[0])
    return [f"{_MIN_RATIO_LABEL} {_pct(value)}（{day}）", ""]


def regime_leverage_lines(
    target_month: str, rows_loader: Optional[RegimeLeverageRowsLoader]
) -> list[str]:
    """紙のレジームレバレッジ戦略の対象の月の成績と往復を、節の行にして返す。

    rows_loader は regime_leverage_log の行を返す読み手（load_regime_leverage_log の形）。
    """
    lines = [REGIME_LEVERAGE_SECTION, ""]
    if rows_loader is None:
        return lines + [_NO_DATA, ""]
    try:
        rows = [
            r for r in rows_loader() if to_jst_date(r.executed_at).isoformat()[:7] <= target_month
        ]
        month_row = _month_row(build_regime_leverage_equity_series(rows), target_month)
        trip_lines = _trip_lines(rows, target_month) if month_row is not None else []
        min_ratio_lines = _min_ratio_lines(rows, target_month) if month_row is not None else []
    except Exception as e:
        logger.error("月報の紙のレジームレバレッジ戦略の読み込み失敗: %s", e, exc_info=True)
        return lines + [_FAILED, ""]
    if month_row is None:
        return lines + [_NO_DATA, ""]
    return lines + [
        _MONTH_LABEL,
        "",
        _MONTH_HEADER,
        _MONTH_SEPARATOR,
        month_row,
        "",
        *min_ratio_lines,
        _TRIPS_LABEL,
        "",
        *trip_lines,
        "",
    ]
