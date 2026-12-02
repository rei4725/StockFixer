"""日次の出力 invariant の評価を results/prediction_invariants に残す（#2421）。

今までは [3.1/6] の違反の一覧と統計がログの1行にだけあり、ログが回ると
全銘柄が同じ向きの日（A-4）や予想の数の急減（B-1）が何日続いたかを読み返せなかった。
ここでは1日1件の JSON（ファイル名は JST の日付）を書くだけで、判定・予想・運用アラートには効かない。
同じ日のやり直しは上書きする。書けなくても例外は外に出さず、logger.error に残す。
書き方は drift_record.py（#2050）に合わせる。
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
    from src.prediction.types import PredictionResult

logger = get_logger(__name__)

INVARIANT_RECORD_SUBDIR = "prediction_invariants"


def count_directions(output_rows: Sequence["PredictionResult"]) -> dict[str, dict[str, int]]:
    """市場ごとに、予想の上げ・下げ・0 の銘柄の数を数える（向きの分け方は A-4 と同じ）。"""
    counts: dict[str, dict[str, int]] = {}
    for r in output_rows:
        c = counts.setdefault(r.market, {"total": 0, "up": 0, "down": 0, "zero": 0})
        c["total"] += 1
        if r.diff_ratio > 0:
            c["up"] += 1
        elif r.diff_ratio < 0:
            c["down"] += 1
        else:
            c["zero"] += 1
    return {market: counts[market] for market in sorted(counts)}


def get_invariant_record_dir() -> str:
    """記録の置き場（results/prediction_invariants）を返す。"""
    return os.path.join(get_results_dir(), INVARIANT_RECORD_SUBDIR)


def write_prediction_invariants_record(
    violation_ids: list[str],
    details: dict,
    output_rows: Sequence["PredictionResult"],
    out_dir: str | None = None,
    now: datetime | None = None,
) -> str | None:
    """その日の評価を <out_dir>/<JST の日付>.json に書き、書いたパスを返す（失敗したら None）。

    violation_ids・details は読むだけで変えない。
    """
    try:
        stamp = now if now is not None else now_jst()
        target_dir = out_dir if out_dir is not None else get_invariant_record_dir()
        os.makedirs(target_dir, exist_ok=True)
        date_key = stamp.strftime("%Y-%m-%d")
        payload = {
            "date": date_key,
            "recorded_at": isoformat_utc(),
            "violation_ids": list(violation_ids),
            "details": details,
            "direction_counts": count_directions(output_rows),
        }
        path = os.path.join(target_dir, f"{date_key}.json")
        write_json_atomic(path, payload)
        return path
    except Exception as e:
        logger.error("出力 invariant の日次の記録を書けず: %s", e, exc_info=True)
        return None
