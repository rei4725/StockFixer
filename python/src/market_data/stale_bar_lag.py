"""差分の足が空で、営業日の足が欠けた jp・us 銘柄の控え（#2320・#3027）

差分の足が空の銘柄は、遅れが線（STALE_BARS_MAX_WEEKDAYS）の内なら DB の古い足のまま
特徴量を作り、取得の成功に数えられる。jp の遅れは東証の休場日、us の遅れは米国の休場日を
除いて数えるので、遅れが1以上なら営業日の足が実際に欠けている。その銘柄を回の中で控え、
取得の記録（results/data_fetch）に載せる。[1/6] の知らせは jp の控えだけを使う。
遅れは引けた最後の足の日まで数え、まだ引けていない当日は欠けに数えない。
"""

import threading
from datetime import date, timedelta

import pandas as pd

from src.domain.business_days import count_business_days_behind
from src.domain.market_close import MARKET_CLOSE
from src.domain.types import StaleBarLag
from src.domain.us_market_holidays import is_us_business_day
from src.market_data import bar_close
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 控える市場と、ログに出す営業日の呼び名。jp は東証、us は米国の休場日を除いて遅れを数える
_EXCHANGE_NAMES = {"jp": "東証", "us": "米国"}

_lags: dict[tuple[str, str], StaleBarLag] = {}
_lags_lock = threading.Lock()


def last_closed_day(market: str, end_date: str) -> date:
    """end_date（YYYY-MM-DD）と、市場の引けた最後の日のうち早い方を返す。

    引けの時刻は domain/market_close.py の表を使う。表に無い市場は end_date を返す。
    """
    end_day = pd.Timestamp(end_date).date()
    if market not in MARKET_CLOSE:
        return end_day
    tz, close_time = MARKET_CLOSE[market]
    local_now = bar_close._utcnow().astimezone(tz)
    closed_day = local_now.date()
    if local_now.time() < close_time:
        closed_day -= timedelta(days=1)
    return min(end_day, closed_day)


def _business_days_behind(market: str, last_day: date, base_day: date) -> int:
    """last_day の翌日から base_day までの、その市場の営業日の数を返す。"""
    if market == "us":
        days = (last_day + timedelta(days=i) for i in range(1, (base_day - last_day).days + 1))
        return sum(1 for day in days if is_us_business_day(day))
    return count_business_days_behind(last_day, base_day, market)


def note_empty_diff(market: str, symbol: str, db_latest_date: pd.Timestamp, end_date: str) -> bool:
    """差分の足が空の jp・us 銘柄の、引けた最後の足までの営業日の遅れを見る。

    遅れが1以上なら銘柄・DB の最新の足・遅れの日数の WARNING を出し、回の控えに残して
    True を返す。jp・us でないか遅れが0（休場日だけの空き）なら何もせず False を返す。
    """
    exchange = _EXCHANGE_NAMES.get(market)
    if exchange is None:
        return False
    last_day = db_latest_date.date()
    days = _business_days_behind(market, last_day, last_closed_day(market, end_date))
    if days < 1:
        return False
    last_bar = last_day.strftime("%Y-%m-%d")
    logger.warning(
        f"差分データなし、{exchange}の営業日の足が欠けた: {market}/{symbol} "
        f"（DB の最新の足 {last_bar}、営業日で {days}日 遅れ。前の足のまま特徴量を作る）"
    )
    with _lags_lock:
        _lags[(market, symbol)] = StaleBarLag(market, symbol, last_bar, days)
    return True


def reset_stale_bar_lags() -> None:
    """回の初めに、前の回の控えを消す。"""
    with _lags_lock:
        _lags.clear()


def take_stale_bar_lags() -> list[StaleBarLag]:
    """回の中で営業日の足が欠けた jp・us 銘柄を返し、控えを空にする。"""
    with _lags_lock:
        lags = list(_lags.values())
        _lags.clear()
    return lags
