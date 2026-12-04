"""月報の「紙の売買の週の成績」の節（#2577）。

月報の KPI サマリーは Walk-Forward の値で、紙の売買の週の成績（results/paper の
YYYY-Www.json）は月報に出なかった。end が対象の月に入る週を、週・市場ごとに1行で書く。
読むのは reporting/paper_weekly_trend.py の load_paper_weekly_reports で、値は変えない。
monthly_report_trend.py は知らない節を読み飛ばすので、月報の読み返しの値は変わらない。
"""

from __future__ import annotations

import math
from typing import Any, Optional

from src.reporting.monthly_format import _pct
from src.reporting.paper_weekly_trend import build_paper_weekly_trend, load_paper_weekly_reports

PAPER_WEEKS_SECTION = "## 紙の売買の週の成績"
_NO_DATA = "紙の週の成績データなし"
_HEADER = "| 週 | 市場 | 開始 | 終了 | 騰落率 | ベンチマーク | 超過 | 投資比率 | 約定数 |"


def _value(value: Any) -> Optional[float]:
    if value is None:
        return None
    number = float(value)
    return None if math.isnan(number) else number


def _fills(value: Any) -> str:
    number = _value(value)
    return "N/A" if number is None else str(int(number))


def paper_weeks_lines(paper_dir: str, target_month: str) -> list[str]:
    """end が target_month（YYYY-MM）に入る週の、週・市場ごとの行を返す。"""
    lines = [PAPER_WEEKS_SECTION, ""]
    df = build_paper_weekly_trend(load_paper_weekly_reports(paper_dir))
    if not df.empty:
        df = df[df["end"].fillna("").astype(str).str.startswith(f"{target_month}-")]
    if df.empty:
        return lines + [_NO_DATA, ""]
    rows = [
        f"| {r.week} | {r.market} | {r.start or 'N/A'} | {r.end} "
        f"| {_pct(_value(r.weekly_return))} | {_pct(_value(r.benchmark_return))} "
        f"| {_pct(_value(r.excess_return))} | {_pct(_value(r.exposure))} | {_fills(r.fills)} |"
        for r in df.itertuples(index=False)
    ]
    return lines + [_HEADER, "|---|---|---|---|---|---|---|---|---|", *rows, ""]
