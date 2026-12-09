"""紙の約定の回の、注文ごとの行き先と理由を results/settle に残す（#2876）。

今までは据え置いた・失効した・断った・例外の注文と理由がログの文にしか無く、ログが回ると
読み返せなかった。ここでは 9:05 とやり直しの回ごとに1件の JSON（ファイル名は JST の日付と時刻。
同じ日の別の回が前の回を消さない）を書くだけで、約定の値段・DB の行・ログの文・知らせ・ジョブの
成否には効かない。書けなくても例外は外に出さず、logger.error に残す。
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from typing import Any, Optional

from src.trading.brokers.paper.settle_outcome import SettleOutcome
from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import get_results_dir
from src.utils.japan_time import isoformat_utc, now_jst, to_jst
from src.utils.logger import get_logger

logger = get_logger(__name__)

SETTLE_SUBDIR = "settle"


def get_settle_record_dir() -> str:
    """記録の置き場（results/settle）を返す。"""
    return os.path.join(get_results_dir(), SETTLE_SUBDIR)


def write_settle_record(
    outcomes: Any,
    error: Optional[str] = None,
    out_dir: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Optional[str]:
    """1回の約定を <out_dir>/<JST の日付>_<JST の時刻>.json に書き、パスを返す（失敗は None）。

    outcomes は SettleOutcome の list。約定の処理ごと落ちた回は None にし、error に例外の文を書く。
    list でない（約定の処理を差し替えた）回は内訳が無いので書かない。
    """
    if error is None and not isinstance(outcomes, list):
        return None
    try:
        orders: Optional[list[dict[str, Any]]] = None
        counts: Optional[dict[str, int]] = None
        if isinstance(outcomes, list):
            orders = [asdict(o) for o in outcomes if isinstance(o, SettleOutcome)]
            counts = dict(Counter(r["outcome"] for r in orders))
        stamp = to_jst(now) if now is not None else now_jst()
        date_key = stamp.strftime("%Y-%m-%d")
        payload: dict[str, Any] = {
            "date": date_key,
            "run_at_jst": stamp.isoformat(),
            "counts": counts,
            "orders": orders,
            "error": error,
            "recorded_at": isoformat_utc(),
        }
        target_dir = out_dir if out_dir is not None else get_settle_record_dir()
        os.makedirs(target_dir, exist_ok=True)
        path = os.path.join(target_dir, f"{date_key}_{stamp.strftime('%H%M%S_%f')}.json")
        write_json_atomic(path, payload)
        return path
    except Exception as e:
        logger.error("紙の約定の回の内訳の記録を書けず: %s", e, exc_info=True)
        return None
