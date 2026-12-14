"""週次ルール評価の回ごとの数を results/rule_evaluation に残す（#2533）。

今までは評価・有効・飛ばし・失敗の数と落ちた銘柄が Discord の知らせとログにだけあり、
有効な銘柄の数の週ごとの動きや、同じ銘柄が何週続けて落ちているかを読み返せなかった。
ここでは1回の評価を1件の JSON（ファイル名は JST の日付と時刻）に書く。日曜の補完の回は
同じ日にもう1回走るため、時刻まで名前に入れて前の回を上書きしない。
評価・知らせ・ジョブの失敗の判定には効かない。書けなくても例外は外に出さず、
logger.error に残す。
"""

import os
from datetime import datetime
from typing import Any

from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import get_results_dir
from src.utils.japan_time import isoformat_utc, now_utc, to_jst, to_utc
from src.utils.logger import get_logger

logger = get_logger(__name__)

RULE_EVALUATION_SUBDIR = "rule_evaluation"
SUMMARY_KEYS = (
    "evaluated",
    "effective",
    "skipped",
    "errors",
    "symbol_errors",
    "other_errors",
    "failed_symbols",
    # 飛ばしのうち売りだけで残した数と、選ばれたルールごとの銘柄の数（#2722）
    "skipped_kept_sell_only",
    "best_rule_counts",
    # 有効ルールなしで行を消した銘柄と売りだけで残した銘柄の名前（#3253）
    "skipped_deleted_symbols",
    "skipped_kept_sell_only_symbols",
)


def get_rule_evaluation_dir() -> str:
    """記録の置き場（results/rule_evaluation）を返す。"""
    return os.path.join(get_results_dir(), RULE_EVALUATION_SUBDIR)


def write_rule_evaluation_record(
    summary: dict[str, Any],
    market: str,
    out_dir: str | None = None,
    now: datetime | None = None,
) -> str | None:
    """1回の評価を <out_dir>/<JST の日付>_<HHMMSS>.json に書き、書いたパスを返す。

    summary に無い鍵は None（null）で残す。書けなかったときは None を返す。例外は出さない。
    """
    try:
        recorded = to_utc(now) if now is not None else now_utc()
        target_dir = out_dir if out_dir is not None else get_rule_evaluation_dir()
        name = to_jst(recorded).strftime("%Y-%m-%d_%H%M%S")
        path = os.path.join(target_dir, f"{name}.json")
        payload: dict[str, Any] = {"market": market}
        for key in SUMMARY_KEYS:
            payload[key] = summary.get(key)
        payload["recorded_at"] = isoformat_utc(recorded)
        write_json_atomic(path, payload)
        return path
    except Exception as e:
        logger.error("週次ルール評価の回の記録を書けず: %s", e, exc_info=True)
        return None
