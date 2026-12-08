"""月報（results/monthly/YYYY-MM_report.md）の数の書き方（#2314）。

monthly.py・monthly_market_baseline.py・monthly_wf_market.py が同じ書き方で節を書く。
monthly_report_trend.py は "N/A" の字を読み返すので、書き方はここだけで変える。
節の数の読み方 _value（None と NaN を None にする）もここに置く（#2841）。
"""

from __future__ import annotations

import math
from typing import Any, Optional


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
