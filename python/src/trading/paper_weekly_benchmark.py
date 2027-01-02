"""紙の週の成績で比べるベンチマークの騰落の取得（#3947 で paper_equity.py から移した）。"""

from __future__ import annotations

from datetime import timedelta
from typing import Any, Callable, Optional

import pandas as pd

from src.domain.business_days import (
    count_business_days_behind,
    count_us_business_days_behind,
)
from src.utils.logger import get_logger

# 移す前のログの名前を残す（テストとログの検索がこの名前を見る）
logger = get_logger("src.trading.paper_equity")

# ベンチマークの起点の終値を base_day からさかのぼって探す営業日の数（年末年始や大型連休の休場をまたぐ幅）
_BENCHMARK_LOOKBACK_BDAYS = 10

BenchmarkFetcher = Callable[[str, str, str], dict[str, Any]]


def _reaches_week_end(result: dict[str, Any], end: str, market: Optional[str]) -> bool:
    """取得の終わりの日が、end の前日以前の最後の営業日に届いていれば True（#3786）。

    us は米国の休場日、jp は東証の休場日、ほかは土日だけを除いて数える。
    結果に終わりの日が無ければ確かめず True。
    """
    last_day = result.get("end")
    if last_day is None:
        return True
    week_end = pd.Timestamp(end).date() - timedelta(days=1)
    last = pd.Timestamp(last_day).date()
    if market == "us":
        behind = count_us_business_days_behind(last, week_end)
    else:
        behind = count_business_days_behind(last, week_end, market)
    if behind == 0:
        return True
    logger.warning(
        "ベンチマークの終わりの日 %s が週の終わり %s の最後の営業日に届かないため null にする: %s",
        last.isoformat(),
        week_end.isoformat(),
        result.get("ticker"),
    )
    return False


def _fetch_benchmark_return(
    fetcher: BenchmarkFetcher,
    ticker: str,
    base_day: pd.Timestamp,
    end: str,
    market: Optional[str] = None,
) -> Optional[float]:
    """base_day 以前の最後の終値から end の前日までのベンチマークの騰落率を返す。

    紙の売買の評価額は base_day が休場なら前の営業日の終値で評価するため、ベンチマークも
    同じ日の終値を起点にする（#1076）。fetcher は start より後の最初の行を起点にするので、
    返った起点の日が start と一致するまで営業日を1日ずつさかのぼる。
    取得できなければ None（週の道は止めない）。
    取得の終わりの日が market の暦で週の最後の営業日より前なら、評価額と期間がずれるため
    None にし、超過を欠けにする（#3786）。
    """
    for back in range(_BENCHMARK_LOOKBACK_BDAYS + 1):
        start = (base_day - pd.offsets.BDay(back)).date().isoformat()
        try:
            result = fetcher(ticker, start, end)
        except Exception:
            logger.warning("ベンチマーク取得失敗のため null にする: %s", ticker, exc_info=True)
            return None
        value = result.get("total_return")
        if value is None:
            # 取得が空・行が2つ未満・取得の形の誤りは、fetcher が None を返すだけなので理由を残す（#919）
            logger.warning(
                "ベンチマークの騰落率が取れないため null にする: %s (%s〜%s の前日まで)",
                ticker,
                start,
                end,
            )
            return None
        first_day = result.get("start")
        if first_day is None or pd.Timestamp(first_day) <= pd.Timestamp(start):
            return float(value) if _reaches_week_end(result, end, market) else None
    logger.warning(
        "ベンチマークの起点の終値が %s 以前に見つからないため null にする: %s",
        base_day.date().isoformat(),
        ticker,
    )
    return None
