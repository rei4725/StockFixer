"""月報の「ドリフト状況（銘柄ごとの直近30件の採点）」の節（#2688）。

閾値超過銘柄数だけでは、判定した銘柄のうちのいくつか、jp と us のどちらに寄ったかが
読めない。判定した銘柄数・実効の線・市場ごとの判定と超過を、閾値超過銘柄数の行より前に書く。
値は reporting/kpi.py の _compute_drift_breakdown が閾値超過銘柄数と同じ古さの線と判定で出す。
数えるのは銘柄ごとの直近30件の採点で、日数の窓ではない。最後の予想が DRIFT_STALE_DAYS（10日）
より古い銘柄は、日次のドリフト検査と同じく外す（#3870）。
monthly_report_trend.py は「## ドリフト状況」の前方一致と「閾値超過銘柄数:」の行だけを読み返すので、
その2つの形は変えない。
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from src.reporting.kpi import NO_CURRENT_SYMBOLS, NO_ROWS
from src.reporting.monthly_format import _pct
from src.reporting.types import DriftBreakdown, DriftNotEvaluatedMonth
from src.utils.japan_time import isoformat_utc

DRIFT_SECTION = "## ドリフト状況（銘柄ごとの直近30件の採点）"


def not_evaluated_line(reason: DriftNotEvaluatedMonth, since: Optional[datetime]) -> str:
    """判定0銘柄の月の1行を、週報の要注意の判定の行と同じ語で書く（#3420）。"""
    boundary = "境不明。" if since is None else f"版の境 {isoformat_utc(since)} の後の"
    below = f"最小サンプル数 {reason.min_samples} に届かない {reason.n_below_min_samples} 銘柄"
    if reason.reason == NO_ROWS:
        body = f"{boundary}採点の行が無い。{below}"
    elif reason.reason == NO_CURRENT_SYMBOLS:
        body = f"{boundary}採点の銘柄はどれも最後の予想が窓より古い。{below}"
    else:
        body = f"{boundary}採点が{below}"
    return f"判定していない: 0銘柄（{body}）"


def drift_section_lines(
    drift_count: int,
    breakdown: Optional[DriftBreakdown],
    not_evaluated: Optional[DriftNotEvaluatedMonth] = None,
    since: Optional[datetime] = None,
) -> list[str]:
    """節の Markdown の行を返す（breakdown が None なら閾値超過銘柄数の1行だけ）。

    not_evaluated があれば判定0銘柄の月として、理由の1行と「閾値超過銘柄数: N/A」を書く
    （流れの表は N/A を空に読む。#3420）。since は production の版の境。
    """
    lines = [DRIFT_SECTION, ""]
    if not_evaluated is not None:
        return lines + [
            not_evaluated_line(not_evaluated, since),
            "",
            "閾値超過銘柄数: N/A",
            "",
        ]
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
