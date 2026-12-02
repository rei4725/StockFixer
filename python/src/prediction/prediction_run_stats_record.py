"""予想の回ごとのクリップと0埋めの数を results/prediction_run_stats に残す（#2422）。

今までは collect_prediction_run_stats の数がログの行にだけあり、ログが回ると読み返せなかった。
ここでは回ごとに1件の JSON（ファイル名は JST の日付と回の名前）を書くだけで、
クリップ・0埋め・予想の値には効かない。同じ日のやり直しは上書きする。
書けなくても例外は外に出さず、logger.error に残す。
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import get_results_dir
from src.utils.japan_time import isoformat_utc, now_jst
from src.utils.logger import get_logger

if TYPE_CHECKING:
    from src.prediction.prediction_run_stats import ClipFillCounts

logger = get_logger(__name__)

RUN_STATS_RECORD_SUBDIR = "prediction_run_stats"


def get_run_stats_record_dir() -> str:
    """記録の置き場（results/prediction_run_stats）を返す。"""
    return os.path.join(get_results_dir(), RUN_STATS_RECORD_SUBDIR)


def _groups(counts: Dict[Tuple[str, int], "ClipFillCounts"]) -> List[Dict[str, Any]]:
    return [
        {
            "market": market,
            "horizon": horizon,
            "total": c.total,
            "clipped_upper": c.clipped_upper,
            "clipped_lower": c.clipped_lower,
            "no_atr": c.no_atr,
            "fill_total": c.fill_total,
            "filled_symbols": c.filled_symbols,
            "filled_features": dict(sorted(c.filled_features.items())),
        }
        for (market, horizon), c in sorted(counts.items())
    ]


def write_run_stats_record(
    label: str,
    counts: Dict[Tuple[str, int], "ClipFillCounts"],
    out_dir: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Optional[str]:
    """回の数を <out_dir>/<JST の日付>_<label>.json に書き、パスを返す（失敗したら None）。"""
    try:
        stamp = now if now is not None else now_jst()
        target_dir = out_dir if out_dir is not None else get_run_stats_record_dir()
        os.makedirs(target_dir, exist_ok=True)
        date_key = stamp.strftime("%Y-%m-%d")
        payload = {
            "date": date_key,
            "label": label,
            "recorded_at": isoformat_utc(),
            "groups": _groups(counts),
        }
        path = os.path.join(target_dir, f"{date_key}_{label}.json")
        write_json_atomic(path, payload)
        return path
    except Exception as e:
        logger.error("予想のクリップと0埋めの記録を書けず: %s", e, exc_info=True)
        return None
