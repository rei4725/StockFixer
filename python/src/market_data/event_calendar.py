"""
決算・イベントカレンダーヘルパー (I-256)

yfinance Ticker.calendar / get_earnings_dates からイベント日を取得し、
DuckDB にキャッシュして API 呼び出しを最小化する。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Optional, Union

import pandas as pd
import yfinance as yf

from src.utils.data_path_utils import get_ticker
from src.utils.db._bulk import bulk_upsert
from src.utils.db._connection import _db_connection
from src.utils.logger import get_logger

logger = get_logger(__name__)

_CACHE_TTL_DAYS = 7


def get_event_dates(market: str, symbol: str) -> pd.DatetimeIndex:
    """
    決算・イベント日を返す（DuckDB キャッシュ優先）。

    キャッシュが TTL 内であれば DB から返す。
    TTL 切れまたは未キャッシュの場合は yfinance から再取得して DB に保存する。
    取得失敗時は空の DatetimeIndex を返す。
    """
    cached = _load_cached_event_dates(market, symbol)
    if cached is not None:
        return cached
    dates = _fetch_event_dates_from_yfinance(market, symbol)
    _save_event_dates(market, symbol, dates)
    return dates


def is_near_event(
    check_date: Union[str, Any],
    market: str,
    symbol: str,
    days_before: int = 2,
    days_after: int = 1,
    event_dates: Optional[pd.DatetimeIndex] = None,
) -> bool:
    """
    指定日がイベント日の前後 days_before/days_after 日以内かどうかを判定する。

    Args:
        check_date: 判定する日付（date / datetime / str / Timestamp）
        market: マーケット識別子
        symbol: 銘柄シンボル
        days_before: イベント日の何日前からフィルタするか（デフォルト 2）
        days_after: イベント日の何日後までフィルタするか（デフォルト 1）
        event_dates: 事前取得済みのイベント日一覧（省略時は get_event_dates() で取得）

    Returns:
        True なら check_date はイベント近傍
    """
    if event_dates is None:
        event_dates = get_event_dates(market, symbol)
    if len(event_dates) == 0:
        return False
    check_ts = pd.Timestamp(check_date).normalize()
    for ev in event_dates:
        ev_ts = pd.Timestamp(ev).normalize()
        delta = (check_ts - ev_ts).days
        if -days_before <= delta <= days_after:
            return True
    return False


def _load_cached_event_dates(market: str, symbol: str) -> Optional[pd.DatetimeIndex]:
    """DuckDB キャッシュからイベント日を取得する。TTL 切れ・未登録の場合は None を返す。"""
    try:
        with _db_connection() as con:
            rows = con.execute(
                """
                SELECT event_date, fetched_at
                FROM earnings_calendar
                WHERE market = %s AND symbol = %s
                ORDER BY event_date
                """,
                [market, symbol],
            ).fetchall()
        if not rows:
            return None
        latest_fetch = max(pd.Timestamp(r[1]) for r in rows)
        if (pd.Timestamp.now() - latest_fetch).days > _CACHE_TTL_DAYS:
            return None
        dates = pd.DatetimeIndex([pd.Timestamp(r[0]) for r in rows])
        return dates
    except Exception as exc:
        logger.warning(
            "イベントカレンダーキャッシュ読込失敗 [%s/%s]: %s", market, symbol, exc, exc_info=True
        )
        return None


def _fetch_event_dates_from_yfinance(market: str, symbol: str) -> pd.DatetimeIndex:
    """yfinance から決算・イベント日を取得する。取得失敗時は空の DatetimeIndex を返す。"""
    ticker = get_ticker(market, symbol)
    dates: set[pd.Timestamp] = set()
    try:
        ticker_obj = yf.Ticker(ticker)
        # Ticker.calendar: 直近の予定イベント（日本株・米国株とも対応）
        try:
            cal = ticker_obj.calendar
            if cal is not None:
                _extract_calendar_dates(cal, dates)
        except Exception:
            logger.debug("calendar 取得スキップ [%s]", ticker, exc_info=True)
        # get_earnings_dates: 過去・将来の決算日リスト
        try:
            getter = getattr(ticker_obj, "get_earnings_dates", None)
            if callable(getter):
                earnings_df = getter(limit=12)
            else:
                earnings_df = getattr(ticker_obj, "earnings_dates", pd.DataFrame())
            if earnings_df is not None and len(earnings_df) > 0:
                raw = earnings_df.index if isinstance(earnings_df, pd.DataFrame) else earnings_df
                for d in pd.DatetimeIndex(pd.to_datetime(raw, errors="coerce")).dropna():
                    dates.add(_to_naive_day(d))
        except Exception:
            logger.debug("earnings_dates 取得スキップ [%s]", ticker, exc_info=True)
    except Exception as exc:
        logger.warning("イベント日取得失敗 [%s/%s]: %s", market, symbol, exc, exc_info=True)
    if not dates:
        return pd.DatetimeIndex([])
    return pd.DatetimeIndex(sorted(dates))


def _to_naive_day(ts: pd.Timestamp) -> pd.Timestamp:
    """tz の有る日は壁の時刻のまま tz を外し、日の始まりにそろえる（#2749）。

    calendar の tz の無い日と get_earnings_dates の tz の有る日を同じ set で
    並べられるようにする（loader.get_earnings_dates と同じ外し方）。
    """
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def _extract_calendar_dates(
    cal: Union[dict[str, Any], pd.DataFrame], dates: set[pd.Timestamp]
) -> None:
    """calendar オブジェクト（dict または DataFrame）から日付を抽出して dates に追加する。"""
    if isinstance(cal, dict):
        for key in ("Earnings Date", "earnings_date"):
            if key not in cal:
                continue
            v = cal[key]
            _add_dates(v if isinstance(v, (list, tuple)) else [v], dates)
    elif isinstance(cal, pd.DataFrame):
        for key in ("Earnings Date", "earnings_date"):
            if key not in cal.index:
                continue
            v = cal.loc[key]
            _add_dates(list(v.values) if hasattr(v, "values") else [v], dates)


def _add_dates(values: Iterable[Any], dates: set[pd.Timestamp]) -> None:
    """values の各値を日付として読み、NaT を除いて正規化した日を dates に足す。

    読めない値は飛ばして debug ログを出し、残りの値を読み続ける（#1821）。
    """
    for d in values:
        try:
            ts = pd.Timestamp(d)
        except (TypeError, ValueError, OverflowError):
            logger.debug("決算日の値を読めないので飛ばす: %r", d, exc_info=True)
            continue
        if not pd.isna(ts):
            dates.add(_to_naive_day(ts))


@dataclass(frozen=True)
class EarningsRefreshResult:
    """決算日の取り直しの1回の内訳（#2863）。"""

    targets: int
    saved: int
    empty: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


# 直前の refresh_event_calendars の内訳。段が返り値の int を変えずに内訳を読むための置き場（#2863）
_LAST_RESULT: list[EarningsRefreshResult] = []


def pop_last_refresh_result() -> Optional[EarningsRefreshResult]:
    """直前の refresh_event_calendars の内訳を返して消す。無ければ None。"""
    if not _LAST_RESULT:
        return None
    return _LAST_RESULT.pop()


def refresh_event_calendars(tasks: Iterable[Any], markets: tuple[str, ...] = ("jp",)) -> int:
    """tasks の銘柄の決算日を yfinance から取り直し、earnings_calendar に書く（#2201）。

    キャッシュの TTL を見ずに毎回取り直す。取れなかった銘柄・書けなかった銘柄は
    warning を出して飛ばす。書けた銘柄の数を返す。内訳は pop_last_refresh_result で読める。
    """
    _LAST_RESULT.clear()
    result = refresh_event_calendars_detail(tasks, markets)
    _LAST_RESULT.append(result)
    return result.saved


def refresh_event_calendars_detail(
    tasks: Iterable[Any], markets: tuple[str, ...] = ("jp",)
) -> EarningsRefreshResult:
    """refresh_event_calendars の中身。書けた数に加え、対象の数と取れなかった・落ちた銘柄を返す。"""
    seen: set[tuple[str, str]] = set()
    saved = 0
    empty: list[str] = []
    failed: list[str] = []
    for task in tasks:
        key = (str(getattr(task, "market", "")), str(getattr(task, "symbol", "")))
        if key[0] not in markets or not key[1] or key in seen:
            continue
        seen.add(key)
        try:
            dates = _fetch_event_dates_from_yfinance(*key)
        except Exception:
            logger.warning("決算日の取得で落ちた銘柄 [%s/%s]", *key, exc_info=True)
            failed.append(key[1])
            continue
        if len(dates) == 0:
            empty.append(key[1])
            continue
        if _save_event_dates(*key, dates):
            saved += 1
        else:
            failed.append(key[1])
    if empty:
        logger.warning("決算日が取れなかった銘柄 %d 件: %s", len(empty), empty[:20])
    if failed:
        logger.warning("決算日を取れず落ちた・書けなかった銘柄 %d 件: %s", len(failed), failed[:20])
    logger.info("earnings_calendar 更新: 書けた %d / 対象 %d 銘柄", saved, len(seen))
    return EarningsRefreshResult(targets=len(seen), saved=saved, empty=empty, failed=failed)


def _save_event_dates(market: str, symbol: str, dates: pd.DatetimeIndex) -> bool:
    """イベント日を DuckDB に保存する（既存レコードは fetched_at を更新）。

    書けたら True、日付が空か書き込みに失敗したら False を返す。
    """
    if len(dates) == 0:
        return False
    rows = [
        {
            "market": market,
            "symbol": symbol,
            "event_date": pd.Timestamp(d).strftime("%Y-%m-%d"),
            "event_type": "earnings",
        }
        for d in dates
    ]
    df = pd.DataFrame(rows)
    df["fetched_at"] = pd.Timestamp.now(tz="UTC").tz_localize(None)
    try:
        with _db_connection() as con:
            bulk_upsert(
                con,
                "earnings_calendar",
                df,
                key_cols=["market", "symbol", "event_date"],
                columns=["market", "symbol", "event_date", "event_type", "fetched_at"],
            )
    except Exception as exc:
        logger.warning("イベント日保存失敗 [%s/%s]: %s", market, symbol, exc, exc_info=True)
        return False
    return True
