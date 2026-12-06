"""月報の「ドリフト状況（直近30日）」の節（#2688）。

閾値超過銘柄数だけでは、判定した銘柄のうちのいくつか、jp と us のどちらに寄ったかが
読めない。判定した銘柄数・実効の線・市場ごとの判定と超過を、閾値超過銘柄数の行より前に書く。
値は reporting/kpi.py の _compute_drift_breakdown が閾値超過銘柄数と同じ窓と判定で出す。
monthly_report_trend.py は「閾値超過銘柄数:」の行だけを読み返すので、その行の形は変えない。
"""

from __future__ import annotations

from typing import Optional

from src.reporting.monthly_format import _pct
from src.reporting.types import DriftBreakdown

DRIFT_SECTION = "## ドリフト状況（直近30日）"


def drift_section_lines(drift_count: int, breakdown: Optional[DriftBreakdown]) -> list[str]:
    """節の Markdown の行を返す（breakdown が None なら閾値超過銘柄数の1行だけ）。"""
    lines = [DRIFT_SECTION, ""]
    if breakdown is not None:
        lines += [
            f"判定した銘柄数: {breakdown.n_evaluated}"
            f"（サンプル数の下限 {breakdown.min_samples} 件以上）",
            f"実効の線: MAE {breakdown.mae_threshold:.4f} 以上、"
            f"または Hit Rate {_pct(breakdown.hit_rate_threshold)} 以下",
            "",
        ]
        if breakdown.by_market:
            lines += [
                "| 市場 | 判定 | 超過 | 割合 |",
                "|---|---|---|---|",
                *(
                    f"| {m.market} | {m.evaluated} | {m.triggered} "
                    f"| {_pct(m.triggered / m.evaluated if m.evaluated else None)} |"
                    for m in breakdown.by_market
                ),
                "",
            ]
    return lines + [f"閾値超過銘柄数: {drift_count}", ""]
