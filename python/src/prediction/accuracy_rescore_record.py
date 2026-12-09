"""採点の付け直しで飛ばした行を results/accuracy_rescore に残す（#2869）。

今までは「基準の足が合わない」の件数が rescore_fixed_bars のログの1行にしか無く、どの銘柄・
どの予想の回かを読み返せなかった。ここでは1日・1 model_name ごとに1件の JSON（ファイル名は
JST の日付と model_name。同じ日のやり直しは上書き）を書くだけで、付け直しの判定・保存には
効かない。書き方は accuracy_skip_record にそろえ、書けなくても例外は外に出さず logger.error に残す。
"""

import os
from datetime import datetime
from typing import Any

from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import get_results_dir
from src.utils.japan_time import isoformat_utc, now_jst, to_jst
from src.utils.logger import get_logger

logger = get_logger(__name__)

ACCURACY_RESCORE_SUBDIR = "accuracy_rescore"


def get_accuracy_rescore_record_dir() -> str:
    """記録の置き場（results/accuracy_rescore）を返す。"""
    return os.path.join(get_results_dir(), ACCURACY_RESCORE_SUBDIR)


def write_accuracy_rescore_record(
    model_name: str,
    horizon: int,
    loaded: int,
    seen: int,
    fixed: int,
    skipped: dict[str, int],
    base_mismatch_rows: list[dict[str, Any]],
    out_dir: str | None = None,
    now: datetime | None = None,
) -> str | None:
    """1回の付け直しを <out_dir>/<JST の日付>_<model_name>.json に書き、パスを返す（失敗は None）。

    base_mismatch_rows は基準の足が合わないで飛ばした行（market・symbol・model_name・
    predicted_at・current_price・base_bar_date・base_close）で、上限なしで残す。
    """
    try:
        stamp = to_jst(now) if now is not None else now_jst()
        target_dir = out_dir if out_dir is not None else get_accuracy_rescore_record_dir()
        os.makedirs(target_dir, exist_ok=True)
        date_key = stamp.strftime("%Y-%m-%d")
        payload: dict[str, Any] = {
            "date": date_key,
            "model_name": model_name,
            "horizon": horizon,
            "loaded": loaded,
            "seen": seen,
            "fixed": fixed,
            "skipped": dict(skipped),
            "base_mismatch_rows": [dict(row) for row in base_mismatch_rows],
            "recorded_at": isoformat_utc(),
        }
        path = os.path.join(target_dir, f"{date_key}_{model_name}.json")
        write_json_atomic(path, payload)
        return path
    except Exception as e:
        logger.error("採点の付け直しの記録を書けず: %s", e, exc_info=True)
        return None
