"""月報（results/monthly/YYYY-MM_report.md）の数の書き方（#2314）。

monthly.py・monthly_market_baseline.py・monthly_wf_market.py が同じ書き方で節を書く。
monthly_report_trend.py は "N/A" の字を読み返すので、書き方はここだけで変える。
節の数の読み方 _value（None と NaN を None にする）もここに置く（#2841）。
紙の配分戦略と紙のレジームレバレッジ戦略の節が並べる、月の成績の表の見出しと区切り、
金額の書き方 _yen もここに置く（#3754）。
"""

from __future__ import annotations

import math
from typing import Any, Optional

_MONTH_HEADER = (
    "| 月初の日 | 月初の評価額 | 月末の日 | 月末の評価額 | 月の騰落 "
    "| 最高値の日 | 最高値からの落ち込み |"
)
_MONTH_SEPARATOR = "|---|---|---|---|---|---|---|"


def _value(value: Any) -> Optional[float]:
    if value is None:
        return None
    number = float(value)
    return None if math.isnan(number) else number


def _pct(val: Optional[float]) -> str:
    return f"{val * 100:.2f}%" if val is not None else "N/A"


def _pt(val: Optional[float]) -> str:
    return f"{val * 100:+.2f}pt" if val is not None else "N/A"


def _f2(val: Optional[float]) -> str:
    return f"{val:.2f}" if val is not None else "N/A"


def _yen(value: float) -> str:
    return f"{value:,.0f}"
