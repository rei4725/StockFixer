"""
ペーパートレードの評価額の計算が読む記録の読み出し（paper_equity.py から分けた）。

約定済み注文（DB の paper_orders）、日次終値（load_raw_ohlcv）、分割の記録（yfinance）を返す。
paper_equity は、これらを import し直して今の名前で呼ぶ。
"""

from __future__ import annotations

from typing import Callable, Optional

import pandas as pd
import yfinance as yf

from src.utils.data_path_utils import get_ticker
from src.utils.db import load_raw_ohlcv
from src.utils.db._connection import _db_connection
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _load_filled_orders() -> pd.DataFrame:
    """約定済み注文を時系列順に取得する。"""
    with _db_connection() as con:
        df = pd.read_sql(
            """
            SELECT market, symbol, side, qty, fill_price, filled_at
            FROM paper_orders
            WHERE status = 'filled' AND fill_price IS NOT NULL AND filled_at IS NOT NULL
              AND fill_price <> 'NaN'
            ORDER BY filled_at
            """,
            con,
        )
    return df


def _default_price_loader(market: str, symbol: str) -> Optional[pd.Series]:
    """銘柄の日次終値 Series を返す（index=DatetimeIndex）。"""
    df = load_raw_ohlcv(market, symbol)
    if df is None or df.empty or "Close" not in df.columns:
        return None
    series = df["Close"].copy()
    series.index = pd.to_datetime(series.index).tz_localize(None).normalize()
    return series


class SplitFetchError(Exception):
    """分割の記録が取れたと確かめられない（取得の例外か、値動きごと空）（#2702）。"""


def _default_split_loader(market: str, symbol: str) -> Optional[pd.Series]:
    """銘柄の分割の記録 Series を yfinance から返す（index=分割の日、値=分割の比）。

    値動きは取れて分割が0件なら None（直さずに評価する）。取得の例外のときと、分割も
    値動きも空で「分割なし」と見分けられないときは SplitFetchError を投げる（#2702）。
    """
    ticker = get_ticker(market, symbol)
    try:
        source = yf.Ticker(ticker)
        splits = source.splits
        if splits is None or splits.empty:
            history = source.history(period="max", actions=True)
            if history is None or history.empty:
                raise SplitFetchError(f"分割の記録も値動きも空: {market}/{symbol}")
            return None
    except SplitFetchError:
        raise
    except Exception as e:
        raise SplitFetchError(f"分割の記録の取得失敗: {market}/{symbol}") from e
    splits = splits.copy()
    idx = pd.to_datetime(splits.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    splits.index = idx.normalize()
    return splits


def recording_split_loader(
    loader: Optional[Callable[[str, str], Optional[pd.Series]]], failed: list[str]
) -> Optional[Callable[[str, str], Optional[pd.Series]]]:
    """SplitFetchError の銘柄を failed に足し、その銘柄は直さずに評価する読み手を返す（#2702）。"""
    if loader is None:
        return None
    inner = loader

    def load(market: str, symbol: str) -> Optional[pd.Series]:
        try:
            return inner(market, symbol)
        except SplitFetchError:
            logger.warning("分割の記録が取れない: %s/%s", market, symbol, exc_info=True)
            failed.append(symbol)
            return None

    return load
