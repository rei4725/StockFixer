"""月報の「紙の配分戦略」の節（#3658）。

方針の核にした紙の配分戦略（TQQQ と短期債）の月の騰落と最高値からの落ち込みは、損益曲線の
図と CSV と、手で流す run_allocation_trend.py にしか出なかった。月報の本文に、紙のレジーム
レバレッジ戦略の節と同じ列の1行の表（月初の日・月初の評価額・月末の日・月末の評価額・
月の騰落・最高値の日・最高値からの落ち込み）を並べる。

- 評価額は対象の月の末日までに絞る（月報を作る日の行は入れない）
- 月末は、対象の月の中で評価額のある最後の日。月初（月の騰落の起点）は、前の月までに評価額が
  あればその最後の日（月の境の値動きを対象の月に入れ、月の騰落をつなぐと期間の騰落になる。
  #3796）、無ければ対象の月の中で評価額のある最初の日
- 最高値と最高値からの落ち込みは、読めた期間の全部（月末まで）の日次の評価額で測る。
  最高値の日は最高値を付けた日のうち最後の日、落ち込みは 1 - 月末の評価額 / 最高値
- 月の最後の米国の営業日に TQQQ か短期債の実際の終値が無い月は、評価額が前の終値で埋まって
  いるので、月末の評価額・月の騰落・最高値からの落ち込みを N/A にし、表の下に欠けの印の1行を
  置いて WARNING を出す（#3791）。終値の日は評価額の attrs["close_days"]（#3787）から読み、
  無い系列は確かめない

reporting は trading を import できないので、評価額の系列の読み手は合成ルート
（orchestration/jobs/periodic.py）から受け取る。読み手が無い回・対象の月に評価額が無い回は
「データなし」、読みが落ちた回は logger.error を出して「取得失敗」の1行にし、月報の保存は
止めない。monthly_report_trend.py は知らない節を読み飛ばすので、月報の読み返しの値は変わらない。
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Callable, Optional

import pandas as pd

from src.domain.business_days import count_us_business_days_behind
from src.domain.us_market_holidays import is_us_business_day
from src.reporting.monthly_format import _MONTH_HEADER, _MONTH_SEPARATOR, _pct, _yen
from src.utils.logger import get_logger

logger = get_logger(__name__)

ALLOCATION_SECTION = "## 紙の配分戦略"
_NO_DATA = "紙の配分戦略のデータなし"
_FAILED = "紙の配分戦略の取得失敗"
_MONTH_LABEL = "月の成績（最高値と最高値からの落ち込みは、読めた期間の全部で月末まで測る）:"
_MISSING_NOTE = (
    "※ 月の最後の営業日 {day} に TQQQ か短期債の実際の終値が無いため、"
    "月末の評価額・月の騰落・最高値からの落ち込みを欠け（N/A）にした"
)
# 評価額の attrs の、TQQQ と短期債の両方に実際の終値があった日の鍵。reporting は trading を
# import できないので、trading/allocation_strategy/equity.py の CLOSE_DAYS_ATTR と同じ字を置く
_CLOSE_DAYS_ATTR = "close_days"

AllocationEquityLoader = Callable[[], pd.Series]


def _until_month_end(equity: pd.Series, target_month: str) -> pd.Series:
    """日次の評価額を、日付の順に並べて対象の月の末日までに絞る（欠けた値は外す）。"""
    series = equity.dropna().astype(float)
    series.index = pd.DatetimeIndex(series.index).normalize()
    series = series.sort_index()
    months = pd.DatetimeIndex(series.index).strftime("%Y-%m")
    return series[months <= target_month]


def _missing_month_end_day(close_days: Optional[object], target_month: str) -> Optional[date]:
    """対象の月の最後の米国の営業日に実際の終値が無ければ、その日を返す（#3791）。

    月の末日以前の最後の終値の日から末日までに米国の営業日が残っていれば、その営業日の
    終値が欠けている。終値の日が分からない系列（attrs が無い・消えた）は確かめず None。
    """
    if close_days is None:
        return None
    month_end = pd.Period(target_month, freq="M").end_time.normalize()
    days = pd.DatetimeIndex(close_days).normalize()
    before = days[days <= month_end]
    if (
        not before.empty
        and count_us_business_days_behind(before.max().date(), month_end.date()) == 0
    ):
        return None
    last_business_day = month_end.date()
    while not is_us_business_day(last_business_day):
        last_business_day -= timedelta(days=1)
    return last_business_day


def _month_row(
    equity: pd.Series, target_month: str, missing_day: Optional[date] = None
) -> Optional[str]:
    """月末までの日次の評価額から、対象の月の1行を作る。対象の月に評価額が無ければ None。

    missing_day があれば、月末の評価額は前の終値で埋めた値なので、月末の評価額・月の騰落・
    最高値からの落ち込みを N/A にする（#3791）。
    """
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
    peak = float(equity.max())
    peak_date = equity.index[equity.to_numpy() == peak][-1]
    drawdown = 1.0 - last / peak if peak > 0 else None
    last_text = _yen(last)
    if missing_day is not None:
        last_text, change, drawdown = "N/A", None, None
    return (
        f"| {start.index[start_index].date().isoformat()} | {_yen(first)} "
        f"| {in_month.index[-1].date().isoformat()} | {last_text} | {_pct(change)} "
        f"| {peak_date.date().isoformat()} | {_pct(drawdown)} |"
    )


def allocation_lines(
    target_month: str, equity_loader: Optional[AllocationEquityLoader]
) -> list[str]:
    """紙の配分戦略の対象の月の成績を、節の行にして返す。

    equity_loader は日次の評価額の系列を返す読み手（get_allocation_equity_curve の形）。
    """
    lines = [ALLOCATION_SECTION, ""]
    if equity_loader is None:
        return lines + [_NO_DATA, ""]
    try:
        equity = equity_loader()
        # attrs は絞る・埋める演算で消えるので、絞る前に読む（#3791）
        missing_day = _missing_month_end_day(equity.attrs.get(_CLOSE_DAYS_ATTR), target_month)
        month_row = _month_row(_until_month_end(equity, target_month), target_month, missing_day)
    except Exception as e:
        logger.error("月報の紙の配分戦略の読み込み失敗: %s", e, exc_info=True)
        return lines + [_FAILED, ""]
    if month_row is None:
        return lines + [_NO_DATA, ""]
    table = [_MONTH_LABEL, "", _MONTH_HEADER, _MONTH_SEPARATOR, month_row]
    if missing_day is None:
        return lines + table + [""]
    logger.warning(
        "月報の紙の配分戦略: 月の最後の営業日 %s に TQQQ か短期債の実際の終値が無いため、"
        "月末の評価額・月の騰落・最高値からの落ち込みを欠けにする",
        missing_day.isoformat(),
    )
    return lines + table + [_MISSING_NOTE.format(day=missing_day.isoformat()), ""]
