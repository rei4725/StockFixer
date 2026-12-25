"""週次学習の後のモデルドリフト警告（#3356）。

日次のドリフト検査（drift_check.py）と同じ物差しで銘柄を絞ってから送る。
予想が止まった銘柄を外し（drop_stale_symbols）、最小サンプル数に届かない銘柄を外し、
線を全銘柄の中央値に合わせて（select_drifted_symbols）、閾値を超えた銘柄だけを載せる。
表は日次の検査と同じ銘柄ごとの直近 DRIFT_RECENT_N 件で読んだものを受け取る（#3872）。
"""

from datetime import datetime, timedelta, timezone

import pandas as pd

from src.reporting.drift_thresholds import (
    DRIFT_STALE_DAYS,
    load_drift_thresholds,
    select_drifted_symbols,
)
from src.reporting.kpi import drop_stale_symbols
from src.utils.logger import get_logger

logger = get_logger(__name__)


def send_weekly_drift_alert(summary: pd.DataFrame | None, horizon: int = 1) -> bool:
    """採点の表を日次の検査と同じ物差しで絞り、閾値を超えた銘柄があれば警告を送る。

    Returns:
        送信したとき True、送る銘柄が無い・送信に失敗したとき False
    """
    if not isinstance(summary, pd.DataFrame) or summary.empty:
        logger.info("週次ドリフト警告: 精度データなし（送らない）")
        return False

    from src.reporting.discord.discord_utils import send_drift_alert

    thresholds = load_drift_thresholds()
    cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=DRIFT_STALE_DAYS)
    current = drop_stale_symbols(summary, cutoff)
    if current.empty:
        logger.info("週次ドリフト警告: 今の銘柄の精度データなし（送らない）")
        return False

    selection = select_drifted_symbols(current, thresholds)
    if selection.n_evaluated == 0:
        logger.info(
            "週次ドリフト警告: 判定0銘柄（境の後の採点が足りない）: "
            "採点が最小サンプル数=%s に届かない %s 銘柄（送らない）",
            thresholds.min_samples,
            len(current),
        )
        return False
    if selection.triggered.empty:
        logger.info(
            "週次ドリフト警告なし: 判定 %s 銘柄 (実効HitRate閾値=%.1f%%, 実効MAE閾値=%.2f%%)",
            selection.n_evaluated,
            selection.hit_rate_threshold * 100,
            selection.mae_threshold * 100,
        )
        return False

    logger.info(
        "週次ドリフト警告: 判定 %s 銘柄のうち %s 銘柄が閾値超え",
        selection.n_evaluated,
        len(selection.triggered),
    )
    return bool(
        send_drift_alert(
            selection.triggered,
            horizon=horizon,
            threshold=selection.hit_rate_threshold,
            mae_threshold=selection.mae_threshold,
        )
    )
