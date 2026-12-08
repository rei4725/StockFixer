"""日次パイプラインの決算日の取り直しの段（#2201）。

earnings_calendar を書く道がどのジョブにも入っておらず、表が0行のままだった。
日次パイプラインの最後に、対象の jp 銘柄の決算日を取り直して書く。
予想・学習・発注の値は変えない（それらは今までどおり loader.get_earnings_dates を使う）。
1回ごとの内訳は results/earnings_calendar に残す（#2863）。
"""

from collections.abc import Iterable
from typing import Any, Optional

from src.orchestration.jobs.earnings_calendar_record import write_earnings_calendar_record
from src.utils.logger import get_logger

logger = get_logger(__name__)


def refresh_earnings_calendar_stage(tasks: Iterable[Any]) -> None:
    """決算日を取り直して earnings_calendar に書く。失敗しても投げず warning を出す。"""
    logger.info("[決算日] earnings_calendar 更新開始")
    result = None
    saved: Optional[int] = None
    error: Optional[str] = None
    try:
        from src.market_data.event_calendar import (
            pop_last_refresh_result,
            refresh_event_calendars,
        )

        pop_last_refresh_result()
        saved = refresh_event_calendars(tasks)
        result = pop_last_refresh_result()
        logger.info("[決算日] earnings_calendar 更新完了: %d 銘柄", saved)
    except Exception as e:
        error = str(e)
        logger.warning("[決算日] earnings_calendar 更新失敗: %s", e, exc_info=True)
    write_earnings_calendar_record(result, error=error, saved=saved)
