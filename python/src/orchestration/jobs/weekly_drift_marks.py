"""週報の要注意の印と、判定0銘柄の行を選ぶ（#3373・#3404）。

日次のドリフト検査と同じ select_drifted_symbols の物差しで印を付ける。境の後の採点が
最小サンプル数に届かず判定した銘柄が0の週は、印の無い表を「劣化なし」と読ませないよう、
印の代わりの1行を返す。言葉は日次の検査の not_evaluated にそろえる（drift_check.py）。
"""

from datetime import datetime
from typing import Any

from src.reporting.drift_thresholds import not_evaluated_line
from src.utils.logger import get_logger

logger = get_logger(__name__)

WeeklyDriftMarks = tuple[set[tuple[str, str]] | None, str | None]


def _not_evaluated_line(n_symbols: int, min_samples: int, changed_at: datetime | None) -> str:
    """判定0銘柄の行を、境・最小サンプル数・銘柄数で書く（Claude 講評の要約と同じ言葉、#3593）。"""
    return not_evaluated_line(n_symbols, min_samples, changed_at)


def weekly_skewed_weeks(horizon: int = 1) -> list[str]:
    """週報の連続低下の警告で判定しない、予想の向きの片寄りの週を返す（#3647）。

    月報のドリフト検知と同じ物差し（drift_monitor.one_sided_week_starts）で求める。
    読めないときは空を返し、週報は今の警告のまま送る。
    """
    from src.prediction.drift_monitor import one_sided_week_starts

    try:
        return one_sided_week_starts(horizon=horizon)
    except Exception as e:
        logger.error("週報: 予想の向きの片寄りの週を求められず今の警告で送る: %s", e, exc_info=True)
        return []


def weekly_drift_marks(summary: Any, changed_at: datetime | None) -> WeeklyDriftMarks:
    """要注意の印を付ける (market, symbol) と、判定0銘柄の週の行を返す。

    最小サンプル数に届かない銘柄を外し、線を全銘柄の中央値に合わせる（select_drifted_symbols）。
    線を読めなければ既定の線で判定する。空の表・表でない値・選べないときは (None, None) を返し、
    週報は今の印（正解率 0.45 以下）で送る。判定した銘柄があれば行は None。
    """
    import pandas as pd

    from src.reporting.drift_thresholds import (
        DriftThresholds,
        load_drift_thresholds,
        select_drifted_symbols,
    )

    if not isinstance(summary, pd.DataFrame) or summary.empty:
        return None, None
    try:
        thresholds = load_drift_thresholds()
    except Exception as e:
        logger.error("週報: ドリフトの線を読めず既定の線で印を付ける: %s", e, exc_info=True)
        thresholds = DriftThresholds()
    try:
        selection = select_drifted_symbols(summary, thresholds)
        triggered = selection.triggered
        flagged = {(str(m), str(s)) for m, s in zip(triggered["market"], triggered["symbol"])}
    except Exception as e:
        logger.error("週報: 要注意の銘柄を選べず今の印で送る: %s", e, exc_info=True)
        return None, None
    if selection.n_evaluated > 0:
        return flagged, None
    # 判定0銘柄を「超えた銘柄なし」と読み違えないよう書き分ける（#3404）
    return flagged, _not_evaluated_line(len(summary), thresholds.min_samples, changed_at)
