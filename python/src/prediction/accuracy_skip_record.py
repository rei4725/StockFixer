"""予想の採点で飛ばした行の理由ごとの件数を results/accuracy_skips に残す（#2648）。

今までは run_accuracy_check の完了ログの1行にしか無く、ログが回った後は日をまたいで
読み返せなかった。ここでは1日・1 model_name ごとに1件の JSON（ファイル名は JST の日付と
model_name。同じ日のやり直しは上書き）を書くだけで、採点の行・保存・返す表には効かない。
results/accuracy の直下に置かないのは、accuracy_trend の読み手と混ざらないため。
書けなくても例外は外に出さず、logger.error に残す。
"""

import os
from datetime import datetime
from typing import Any

from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import get_results_dir
from src.utils.japan_time import isoformat_utc, now_jst, to_jst
from src.utils.logger import get_logger

logger = get_logger(__name__)

ACCURACY_SKIP_SUBDIR = "accuracy_skips"


def get_accuracy_skip_record_dir() -> str:
    """記録の置き場（results/accuracy_skips）を返す。"""
    return os.path.join(get_results_dir(), ACCURACY_SKIP_SUBDIR)


def write_accuracy_skip_record(
    model_name: str,
    horizon: int,
    loaded: int,
    scored: int,
    saved: int,
    skipped: dict[str, int],
    out_dir: str | None = None,
    now: datetime | None = None,
    *,
    no_future_rows: list[dict[str, str]] | None = None,
) -> str | None:
    """1回の採点を <out_dir>/<JST の日付>_<model_name>.json に書き、パスを返す（失敗は None）。

    no_future_rows を渡すと、まだデータなしで飛ばした行の一覧（market・symbol・
    predicted_at・last_bar_date）を上限なしで残す。None なら鍵を書かない（#2786）。
    """
    try:
        stamp = to_jst(now) if now is not None else now_jst()
        target_dir = out_dir if out_dir is not None else get_accuracy_skip_record_dir()
        os.makedirs(target_dir, exist_ok=True)
        date_key = stamp.strftime("%Y-%m-%d")
        payload: dict[str, Any] = {
            "date": date_key,
            "model_name": model_name,
            "horizon": horizon,
            "loaded": loaded,
            "scored": scored,
            "saved": saved,
            "skipped": dict(skipped),
            "recorded_at": isoformat_utc(),
        }
        if no_future_rows is not None:
            payload["no_future_rows"] = [dict(row) for row in no_future_rows]
        path = os.path.join(target_dir, f"{date_key}_{model_name}.json")
        write_json_atomic(path, payload)
        return path
    except Exception as e:
        logger.error("採点の飛ばした件数の記録を書けず: %s", e, exc_info=True)
        return None
