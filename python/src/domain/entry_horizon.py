"""買いの保有の期限（営業日の数）を予想の行から決めるルール（#2195）。

8:50 の発注の道（trading/execution）とバックテストの Walk-Forward の道（backtest）が
同じ決まりを読むため、domain に置く。予想の行は pandas の Series でも dict でもよい。
"""

from __future__ import annotations

import math
from typing import Any, Mapping

# 1日先の予想の列と、多ホライズンの予想の列（期限の日数, 列の名前）
ONE_DAY_RATIO_COLUMN = "diff_ratio"
MULTI_HORIZON_RATIO_COLUMNS: tuple[tuple[int, str], ...] = (
    (3, "diff_ratio_3d"),
    (5, "diff_ratio_5d"),
    (10, "diff_ratio_10d"),
)


def _abs_ratio(value: Any) -> float | None:
    """値の絶対値を返す。None・NaN・数にならない値は None。"""
    if value is None:
        return None
    try:
        ratio = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(ratio):
        return None
    return abs(ratio)


def determine_entry_horizon(row: Mapping[str, Any]) -> int:
    """予想の行の中で、変化率の絶対値が最も大きいホライズン（日数）を返す。

    多ホライズンの列が無い・空の行（今の日次の予想は1日先だけ）は 1 を返す。
    """
    candidates: dict[int, float] = {1: abs(float(row.get(ONE_DAY_RATIO_COLUMN) or 0.0))}
    for horizon, col in MULTI_HORIZON_RATIO_COLUMNS:
        ratio = _abs_ratio(row.get(col))
        if ratio is not None:
            candidates[horizon] = ratio
    return max(candidates, key=lambda k: candidates[k])


def entry_horizon_for_one_day_prediction() -> int:
    """1日先だけを予想するモデルの買いに、8:50 の道と同じ決まりで付く期限を返す。

    Walk-Forward のモデルは日次の予想（predict_all_unified）と同じく1日先だけを出すので、
    多ホライズンの列の無い行を determine_entry_horizon に渡したときの期限になる。
    """
    return determine_entry_horizon({ONE_DAY_RATIO_COLUMN: 0.0})
