"""決算日の取り直しの段の内訳を results/earnings_calendar に残す（#2863）。

今までは対象・書けた数が info のログの1行に、取れなかった銘柄と段ごとの失敗が warning の
ログにしか無く、ログが回ると読み返せなかった。ここでは段の1回ごとに1件の JSON（ファイル名は
JST の日付と時刻。同じ日の2回目が1回目を消さない）を書くだけで、earnings_calendar に書く行・
返り値・ログの文には効かない。書けなくても例外は外に出さず、logger.error に残す。
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import TYPE_CHECKING, Any, Optional

from src.utils.atomic_json import write_json_atomic
from src.utils.data_path_utils import get_results_dir
from src.utils.japan_time import isoformat_utc, now_jst, to_jst
from src.utils.logger import get_logger

if TYPE_CHECKING:
    from src.market_data.event_calendar import EarningsRefreshResult

logger = get_logger(__name__)

EARNINGS_CALENDAR_SUBDIR = "earnings_calendar"


def get_earnings_calendar_record_dir() -> str:
    """記録の置き場（results/earnings_calendar）を返す。"""
    return os.path.join(get_results_dir(), EARNINGS_CALENDAR_SUBDIR)


def write_earnings_calendar_record(
    result: Optional[EarningsRefreshResult],
    error: Optional[str] = None,
    saved: Optional[int] = None,
    out_dir: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Optional[str]:
    """1回の段を <out_dir>/<JST の日付>_<JST の時刻>.json に書き、パスを返す（失敗は None）。

    result が無い（段ごと落ちた）回は、内訳を null にして error に例外の文を書く。
    saved は result が無いのに書けた数だけ分かっている回のためのもの。
    """
    try:
        stamp = to_jst(now) if now is not None else now_jst()
        target_dir = out_dir if out_dir is not None else get_earnings_calendar_record_dir()
        os.makedirs(target_dir, exist_ok=True)
        date_key = stamp.strftime("%Y-%m-%d")
        payload: dict[str, Any] = {
            "date": date_key,
            "run_at_jst": stamp.isoformat(),
            "targets": result.targets if result is not None else None,
            "saved": result.saved if result is not None else saved,
            "empty_count": len(result.empty) if result is not None else None,
            "empty": list(result.empty) if result is not None else None,
            "failed_count": len(result.failed) if result is not None else None,
            "failed": list(result.failed) if result is not None else None,
            "error": error,
            "recorded_at": isoformat_utc(),
        }
        path = os.path.join(target_dir, f"{date_key}_{stamp.strftime('%H%M%S_%f')}.json")
        write_json_atomic(path, payload)
        return path
    except Exception as e:
        logger.error("決算日の取り直しの内訳の記録を書けず: %s", e, exc_info=True)
        return None
