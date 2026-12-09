"""引け前ポジション再評価の結果を日ごとに残す（#2896）。

15:00 の評価（PreCloseEvaluation）の型ごとの数と保有ごとの欄を
results/pre_close_alerts/<JST の日付>.json に書く。同じ日のやり直しは上書きする。
書けなくても例外は出さず、logger.error に残す。Discord の文と分け方の線には効かない。
"""

import os
from typing import Any

from src.trading.pre_close_alert_service import AlertType, PreCloseEvaluation, SkipReason
from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import get_results_dir
from src.utils.japan_time import isoformat_utc, now_jst
from src.utils.logger import get_logger

logger = get_logger(__name__)

PRE_CLOSE_ALERTS_SUBDIR = "pre_close_alerts"


def _build_payload(date_key: str, evaluation: PreCloseEvaluation) -> dict[str, Any]:
    alerts = evaluation.alerts
    skip_reason = evaluation.skip_reason
    payload: dict[str, Any] = {
        "date": date_key,
        "recorded_at": isoformat_utc(),
        "predicted_at": evaluation.predicted_at,
        "skip_reason": skip_reason.name.lower() if skip_reason is not None else None,
    }
    # 保有を評価しなかった日は null にし、保有0件の日の 0 と [] と分ける（#2924、#2846 と同じ形）
    if skip_reason is not None and skip_reason != SkipReason.NO_POSITIONS:
        payload["n_positions"] = None
        payload["counts"] = None
        payload["positions"] = None
        return payload
    payload["n_positions"] = len(alerts)
    payload["counts"] = {
        t.name.lower(): sum(1 for a in alerts if a.alert_type == t) for t in AlertType
    }
    payload["positions"] = [
        {
            "symbol": a.symbol,
            "alert_type": a.alert_type.name.lower(),
            "qty": a.qty,
            "avg_price": a.avg_price,
            "current_price": a.current_price,
            "avg_pred_price": a.avg_pred_price,
            "diff_ratio": a.diff_ratio,
            "unrealized_pnl": a.unrealized_pnl,
            "hold_pnl_ratio": a.hold_pnl_ratio,
        }
        for a in alerts
    ]
    return payload


def write_pre_close_record(evaluation: PreCloseEvaluation) -> None:
    """引け前の評価をその日の記録に書く（失敗しても例外は出さない）。"""
    try:
        date_key = now_jst().strftime("%Y-%m-%d")
        path = os.path.join(get_results_dir(), PRE_CLOSE_ALERTS_SUBDIR, f"{date_key}.json")
        write_json_atomic(path, _build_payload(date_key, evaluation))
    except Exception as e:
        logger.error("引け前の評価の記録を書けず: %s", e, exc_info=True)
