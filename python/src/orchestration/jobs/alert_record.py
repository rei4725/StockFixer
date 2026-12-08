"""運用アラート（NF-303）の日ごとの評価と送りを results/ops_alerts に残す（#2830）。

今までは5つのルールの成立・連続回数・送れたかがログと Discord にしか無く、
ログが回ると損失上限・ドリフト・degraded の数えが何日続いたかを読み返せなかった。
ここでは1日1件の JSON（ファイル名は JST の日付）を書くだけで、判定・連続回数・送り方には効かない。
同じ日のやり直しは上書きする。書けなくても例外は外に出さず、logger.error に残す。
書き方は invariant_record.py（#2421）に合わせる。details は JSON にできるとは限らないため書かない。
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import TYPE_CHECKING, Sequence

from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import get_results_dir
from src.utils.japan_time import isoformat_utc, now_jst
from src.utils.logger import get_logger

if TYPE_CHECKING:
    from src.utils.alert_types import AlertDispatch, AlertResult

logger = get_logger(__name__)

OPS_ALERT_RECORD_SUBDIR = "ops_alerts"


def get_ops_alert_record_dir() -> str:
    """記録の置き場（results/ops_alerts）を返す。"""
    return os.path.join(get_results_dir(), OPS_ALERT_RECORD_SUBDIR)


def write_ops_alerts_record(
    results: Sequence["AlertResult"],
    dispatch: "AlertDispatch",
    out_dir: str | None = None,
    now: datetime | None = None,
) -> str | None:
    """その日の評価と送りを <out_dir>/<JST の日付>.json に書き、書いたパスを返す（失敗したら None）。

    results・dispatch は読むだけで変えない。
    """
    try:
        stamp = now if now is not None else now_jst()
        target_dir = out_dir if out_dir is not None else get_ops_alert_record_dir()
        os.makedirs(target_dir, exist_ok=True)
        date_key = stamp.strftime("%Y-%m-%d")
        payload = {
            "date": date_key,
            "recorded_at": isoformat_utc(),
            "dispatch": dispatch.value,
            "triggered_rule_ids": [r.rule_id for r in results if r.triggered],
            "rules": [
                {
                    "rule_id": r.rule_id,
                    "name": r.name,
                    "triggered": bool(r.triggered),
                    "consecutive_count": int(r.consecutive_count),
                    "threshold": int(r.threshold),
                }
                for r in results
            ],
        }
        path = os.path.join(target_dir, f"{date_key}.json")
        write_json_atomic(path, payload)
        return path
    except Exception as e:
        logger.error("運用アラートの日次の記録を書けず: %s", e, exc_info=True)
        return None
