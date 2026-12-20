"""月報の「紙の売買の週の成績」の節（#2577）。

月報の KPI サマリーは Walk-Forward の値で、紙の売買の週の成績（results/paper の
YYYY-Www.json）は月報に出なかった。end が対象の月に入る週を、週・市場ごとに1行で書く。
読むのは reporting/paper_weekly_trend.py の load_paper_weekly_reports で、値は変えない。
monthly_report_trend.py は知らない節を読み飛ばすので、月報の読み返しの値は変わらない。
投資比率の次に、日ごとの投資比率の週の最大 max_exposure を置く（#3198）。鍵の無い古い週は N/A。
表の後ろに、市場ごとにその月の最後の週（end の一番遅い週）の始まりからの最大の落ち込み・
年率・Calmar とベンチマークの同じ3つ（#2209 の6つ）の2つ目の表を置く（#3502）。1列目は市場で、
落ち込みと年率は百分率、Calmar は小数2桁、欠けは N/A。どの市場にも値の無い月は表を出さない。
cores.allocation のある週は market が allocation の行を両方の表に出す（#3693。null・鍵の無い週は無し）。
core_source が regime_leverage_log の行だけ、両方の表の市場の欄を「us（核 regime の評価額）」のように
Discord の文（paper_weekly_summary.py）と同じ語の印つきで書く。鍵の無い週と null の週は今のまま（#3731）。
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.reporting.monthly_format import _f2, _pct, _value
from src.reporting.paper_weekly_trend import (
    DRAWDOWN_METRICS,
    build_paper_weekly_trend,
    load_paper_weekly_reports,
)

PAPER_WEEKS_SECTION = "## 紙の売買の週の成績"
_NO_DATA = "紙の週の成績データなし"
_HEADER = (
    "| 週 | 市場 | 開始 | 終了 | 騰落率 | ベンチマーク | 超過 | 投資比率 | 最大投資比率 | 約定数 |"
)
_DD_TITLE = "始まりからの最大の落ち込み・年率・Calmar（市場ごとの月の最後の週）"
_DD_HEADER = (
    "| 市場 | 週 | 最大の落ち込み | 年率 | Calmar "
    "| ベンチマークの最大の落ち込み | ベンチマークの年率 | ベンチマークの Calmar |"
)
# 市場の行を核 regime の評価額で書いた印の値と、市場の欄に足す語（#3694 の Discord の文と同じ語。#3731）
_CORE_SOURCE = "regime_leverage_log"
_CORE_SOURCE_MARK = "（核 regime の評価額）"


def _fills(value: Any) -> str:
    number = _value(value)
    return "N/A" if number is None else str(int(number))


def _market(row: Any) -> str:
    """市場の欄。core_source が regime_leverage_log の行だけ印を足す（#3731）。"""
    mark = _CORE_SOURCE_MARK if row.core_source == _CORE_SOURCE else ""
    return f"{row.market}{mark}"


def _drawdown_lines(df: pd.DataFrame) -> list[str]:
    """市場ごとに end の一番遅い週の6つの値の表（どの市場にも値が無ければ空）。"""
    latest = (
        df.sort_values(["end", "week"], kind="stable")
        .groupby("market", sort=True)
        .tail(1)
        .sort_values("market", kind="stable")
    )
    if latest[list(DRAWDOWN_METRICS)].isna().all().all():
        return []
    rows = []
    for r in latest.itertuples(index=False):
        cells = [
            _f2(_value(getattr(r, m))) if "calmar" in m else _pct(_value(getattr(r, m)))
            for m in DRAWDOWN_METRICS
        ]
        rows.append(f"| {_market(r)} | {r.week} | " + " | ".join(cells) + " |")
    return [_DD_TITLE, "", _DD_HEADER, "|---|---|---|---|---|---|---|---|", *rows, ""]


def paper_weeks_lines(paper_dir: str, target_month: str) -> list[str]:
    """end が target_month（YYYY-MM）に入る週の、週・市場ごとの行を返す。"""
    lines = [PAPER_WEEKS_SECTION, ""]
    df = build_paper_weekly_trend(load_paper_weekly_reports(paper_dir), include_cores=True)
    if not df.empty:
        df = df[df["end"].fillna("").astype(str).str.startswith(f"{target_month}-")]
    if df.empty:
        return lines + [_NO_DATA, ""]
    rows = [
        f"| {r.week} | {_market(r)} | {r.start or 'N/A'} | {r.end} "
        f"| {_pct(_value(r.weekly_return))} | {_pct(_value(r.benchmark_return))} "
        f"| {_pct(_value(r.excess_return))} | {_pct(_value(r.exposure))} "
        f"| {_pct(_value(r.max_exposure))} | {_fills(r.fills)} |"
        for r in df.itertuples(index=False)
    ]
    sep = "|---|---|---|---|---|---|---|---|---|---|"
    return lines + [_HEADER, sep, *rows, "", *_drawdown_lines(df)]
