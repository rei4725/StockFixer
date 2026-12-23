"""紙の保有の評価に使う最新の終値を読む（paper_broker.py から分けた、#3826）

「今日」と「今」は呼ぶたびに読む関数で受ける。paper_broker の _today_jst・_now_jst を
テストで差し替えると、ここの判定（7暦日の古さと遅れの営業日数）にそのまま届く。
WARNING は呼び手のロガーに出す。
"""

import logging
import math
from collections.abc import Callable
from datetime import date, datetime

from src.domain.business_days import count_business_days_behind, previous_jp_business_day
from src.domain.market_close import MARKET_CLOSE
from src.domain.ports import MarketDataPort
from src.trading.brokers.paper.bar_timing import bar_date_jst as _bar_date_jst

# 保有の評価に使う最後の足の古さの上限（暦日）。連休の前の営業日の足は使い、売買停止の足は使わない
PRICE_MAX_AGE_DAYS = 7


def jp_days_behind_close(
    bar_date: date, today_jst: Callable[[], date], now_jst: Callable[[], datetime]
) -> int:
    """足の日が、引けた最後の東証の営業日から何営業日遅れているか（#3773）

    今が引けの後なら今日まで、前なら前の営業日までを数える。土日と休場日は数えない。
    日付は today_jst（7暦日の上限と同じ「今日」）、時刻は now_jst で見る。
    """
    today = today_jst()
    after_close = now_jst().time() >= MARKET_CLOSE["jp"][1]
    base = today if after_close else previous_jp_business_day(today)
    return count_business_days_behind(bar_date, base, "jp")


def latest_close(
    market_data: MarketDataPort,
    sym: str,
    today_jst: Callable[[], date],
    now_jst: Callable[[], datetime],
    log: logging.Logger,
) -> float:
    """保有の評価に使う最新の終値。取れない・NaN・最後の足が古いときは NaN（#844）

    取得元の値（買値・売値）で埋めると損益0に見え、SL/TP や DD の判定が黙って外れる。
    """
    try:
        hist = market_data.get_ohlcv(f"{sym}.T", "2d")
    except Exception:
        log.warning("[paper] %s: 株価取得失敗（評価できない）", sym, exc_info=True)
        return math.nan
    if hist.empty:
        log.warning(f"[paper] {sym}: 株価が空（評価できない）")
        return math.nan
    close = float(hist["Close"].iloc[-1])
    bar_date = _bar_date_jst(hist.index[-1])
    if math.isnan(close) or (today_jst() - bar_date).days > PRICE_MAX_AGE_DAYS:
        log.warning(f"[paper] {sym}: 終値が NaN か古い（最後の足={bar_date}、評価できない）")
        return math.nan
    return _refetch_if_behind(market_data, sym, close, bar_date, today_jst, now_jst, log)


def _refetch_if_behind(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    market_data: MarketDataPort,
    sym: str,
    close: float,
    bar_date: date,
    today_jst: Callable[[], date],
    now_jst: Callable[[], datetime],
    log: logging.Logger,
) -> float:
    """足が引けた最後の東証の営業日より古ければ1回だけ取り直し、日付の新しい方を返す（#3773）

    取り直しが例外・空・NaN・古い日付なら1回目の値に戻る。まだ古ければ遅れの営業日数を
    WARNING に出して値は使う（NaN にすると SL/TP の判定から外れ、損切りを確実に逃すため）。
    """
    behind = jp_days_behind_close(bar_date, today_jst, now_jst)
    if behind == 0:
        return close
    try:
        hist = market_data.get_ohlcv(f"{sym}.T", "2d")
        if not hist.empty:
            new_close = float(hist["Close"].iloc[-1])
            new_date = _bar_date_jst(hist.index[-1])
            if not math.isnan(new_close) and new_date > bar_date:
                close, bar_date = new_close, new_date
                behind = jp_days_behind_close(bar_date, today_jst, now_jst)
    except Exception:
        log.warning("[paper] %s: 終値の取り直しに失敗", sym, exc_info=True)
    if behind > 0:
        log.warning(
            f"[paper] {sym}: 終値が引けた最後の営業日より古いまま使う"
            f"（最後の足={bar_date}、{behind}営業日遅れ）"
        )
    return close
