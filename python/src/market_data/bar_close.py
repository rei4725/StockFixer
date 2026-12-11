"""
引けていない当日の足を落とす（#890）

場中や夜の補完で日次の取得が動くと、yfinance は当日の途中の足を返す。
それを確定の足として market_data_raw に残さないよう、市場の引けより前なら
その市場の当日以降の足を落とす。落とした日は DB の最新の日付にならないため、
次の回の差分取得で取り直される。
"""

from datetime import datetime, timezone

import pandas as pd

from src.domain.market_close import MARKET_CLOSE as _MARKET_CLOSE
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 1つでも欠けた足は落とす四本値の列（yfinance の列名）
_PRICE_COLUMNS = ("Open", "High", "Low", "Close")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def drop_unclosed_bars(df: pd.DataFrame | None, market: str) -> pd.DataFrame | None:
    """
    市場の引けより前なら、その市場の当日以降の日付の足を落とす。

    Args:
        df: 取得した OHLCV（日付の index）
        market: マーケット識別子 (例: "us", "jp")。不明な市場は落とさない

    Returns:
        引けていない足を除いた DataFrame。df が None か空ならそのまま返す。
    """
    if df is None or df.empty or market not in _MARKET_CLOSE:
        return df
    tz, close_time = _MARKET_CLOSE[market]
    local_now = _utcnow().astimezone(tz)
    if local_now.time() >= close_time:
        return df
    market_today = pd.Timestamp(local_now.date())
    index = pd.DatetimeIndex(pd.to_datetime(df.index))
    if index.tz is not None:
        index = index.tz_localize(None)
    unclosed = index.normalize() >= market_today
    if unclosed.any():
        logger.info(
            f"引けていない足を落とす: market={market} "
            f"{market_today.strftime('%Y-%m-%d')}以降 {int(unclosed.sum())}行"
            f"（現地 {local_now.strftime('%H:%M')} < 引け {close_time.strftime('%H:%M')}）"
        )
    return df[~unclosed]


def drop_nan_ohlc_bars(
    df: pd.DataFrame | None,
    market: str,
    symbol: str,
    retry_note: str = "次の回の差分で取り直す",
) -> pd.DataFrame | None:
    """
    四本値（Open・High・Low・Close）のどれかが欠けた足を落とし、落とした日を WARNING に出す（#3030）。

    yfinance は出来高だけある行を返すことがある。そのまま足すと特徴量では前の日の値で
    埋めた作り物の足になり、market_data_raw の保存は四本値の列が無くて落ちる。差分の道で
    落とした日は DB の最新の日付にならないため、次の回の重ねて取る差分で取り直される。
    埋め戻しの道は取り直し方が違うので、WARNING の言い方を retry_note で渡す（#3054）。

    Args:
        df: 取得した OHLCV（日付の index）
        market: マーケット識別子 (例: "us", "jp")
        symbol: 銘柄シンボル
        retry_note: 落とした日をどう取り直すかの WARNING の文

    Returns:
        四本値のそろった足だけの DataFrame。df が None か空、四本値の列が無ければそのまま返す。
    """
    if df is None or df.empty:
        return df
    price_cols = [c for c in _PRICE_COLUMNS if c in df.columns]
    if not price_cols:
        return df
    missing = df[price_cols].isna().any(axis=1)
    if not missing.any():
        return df
    days = sorted({pd.Timestamp(ts).strftime("%Y-%m-%d") for ts in df.index[missing]})
    logger.warning(
        f"四本値の欠けた足を落とす: {market}/{symbol} {int(missing.sum())}行 "
        f"（{', '.join(days)}。{retry_note}）"
    )
    return df[~missing]
