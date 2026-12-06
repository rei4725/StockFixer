"""ホライズン決済の対象・決済・飛ばした銘柄を results/horizon_exit に残す（#2675）。

今までは内訳が exit_expired_positions の完了ログの1行にしか無く、失敗は呼び手のログにだけ
出たため、日をまたいで読み返せなかった。ここでは1回の決済ごとに1件の JSON（ファイル名は
JST の日付と時刻。8:50 と 9:00 の同じ日の2回目が1回目を消さない）を書くだけで、注文・返り値・
ログの文には効かない。書けなくても例外は外に出さず、logger.error に残す。
"""

import os
from datetime import datetime
from typing import Any

from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import get_results_dir
from src.utils.japan_time import isoformat_utc, now_jst, to_jst
from src.utils.logger import get_logger

logger = get_logger(__name__)

HORIZON_EXIT_SUBDIR = "horizon_exit"


def get_horizon_exit_record_dir() -> str:
    """記録の置き場（results/horizon_exit）を返す。"""
    return os.path.join(get_results_dir(), HORIZON_EXIT_SUBDIR)


def write_horizon_exit_record(
    long_symbols: list[str],
    short_symbols: list[str],
    exited: list[str],
    no_position: list[str],
    zero_qty: list[str],
    pending: list[str],
    failed: list[str],
    out_dir: str | None = None,
    now: datetime | None = None,
) -> str | None:
    """1回の決済を <out_dir>/<JST の日付>_<JST の時刻>.json に書き、パスを返す（失敗は None）。"""
    try:
        stamp = to_jst(now) if now is not None else now_jst()
        target_dir = out_dir if out_dir is not None else get_horizon_exit_record_dir()
        os.makedirs(target_dir, exist_ok=True)
        date_key = stamp.strftime("%Y-%m-%d")
        payload: dict[str, Any] = {
            "date": date_key,
            "run_at_jst": stamp.isoformat(),
            "targets": {"long": list(long_symbols), "short": list(short_symbols)},
            "counts": {
                "exited": len(exited),
                "no_position": len(no_position),
                "zero_qty": len(zero_qty),
                "pending": len(pending),
                "failed": len(failed),
            },
            "exited": list(exited),
            "no_position": list(no_position),
            "zero_qty": list(zero_qty),
            "pending": list(pending),
            "failed": list(failed),
            "recorded_at": isoformat_utc(),
        }
        path = os.path.join(target_dir, f"{date_key}_{stamp.strftime('%H%M%S_%f')}.json")
        write_json_atomic(path, payload)
        return path
    except Exception as e:
        logger.error("ホライズン決済の内訳の記録を書けず: %s", e, exc_info=True)
        return None
