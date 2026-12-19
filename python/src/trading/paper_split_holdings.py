"""
紙の売買の評価額の列で、期間に持つ銘柄と分割の比の段差を見る部品（#3684）。

paper_equity.py から移した。どれも引数だけで動き、週の成績とエクイティ系列の両方が使う。
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

from src.domain.split_steps import day_index, find_price_steps, is_pending_split
from src.trading.paper_equity_series import _QTY_SIGN, _capped_qty
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _held_in_week(
    orders: pd.DataFrame, symbols: Sequence[str], base_day: pd.Timestamp, week_end: pd.Timestamp
) -> list[str]:
    """symbols のうち、base_day の引けで持つか、週の中に約定のある銘柄を返す（#2702）。

    売り切った後の銘柄（上場廃止で取得が空のままの銘柄など）で、週を欠けにし続けない。
    持ち分を超える SELL は評価額の列と同じく持ち分までで切る（#3131）。symbols は分割の
    記録が取れない銘柄なので、分割の比は 1 とみなす。
    """
    held: list[str] = []
    for symbol in sorted(set(symbols)):
        rows = orders[orders["symbol"].astype(str) == symbol]
        before = rows[rows["filled_at"] <= base_day].sort_values("filled_at", kind="stable")
        long_qty: dict[tuple[str, str], float] = {}
        net = 0.0
        for market, side, qty in zip(before["market"], before["side"], before["qty"]):
            sign = _QTY_SIGN.get(int(side), 0)
            if sign:
                key = (str(market), symbol)
                net += sign * _capped_qty(int(side), int(qty), 1.0, key, long_qty)
        net = round(net, 6)
        if net != 0 or rows["filled_at"].between(base_day, week_end).any():
            held.append(symbol)
    return held


def _with_closes(
    orders: pd.DataFrame,
    loaded: dict[tuple[str, str], Optional[pd.Series]],
    symbols: Sequence[str],
) -> list[str]:
    """symbols のうち、終値を読めた銘柄を返す（#3587）。

    終値の無い銘柄は約定の値段で評価し、分割の比が要らないので外す。
    """
    out: list[str] = []
    for symbol in symbols:
        markets = orders.loc[orders["symbol"].astype(str) == symbol, "market"]
        if any(
            (prices := loaded.get((str(market), symbol))) is not None and not prices.empty
            for market in set(markets)
        ):
            out.append(symbol)
    return out


def _caching_price_loader(
    loader: Callable[[str, str], Optional[pd.Series]],
    loaded: dict[tuple[str, str], Optional[pd.Series]],
) -> Callable[[str, str], Optional[pd.Series]]:
    """読んだ終値を loaded に残し、同じ銘柄を2度読まない読み手を返す（#3302）。"""

    def load(market: str, symbol: str) -> Optional[pd.Series]:
        key = (market, symbol)
        if key not in loaded:
            loaded[key] = loader(market, symbol)
        return loaded[key]

    return load


def _pending_split_held(
    orders: pd.DataFrame,
    loaded: dict[tuple[str, str], Optional[pd.Series]],
    skip: Sequence[str],
    base_day: pd.Timestamp,
    week_end: pd.Timestamp,
) -> list[str]:
    """週に持つ銘柄のうち、生の終値に記録待ちの分割の比の段差がある銘柄を返す（#3302）。

    保有の初日の前の足から週の終わりまでの終値を find_price_steps で見て、最新の足を基準に
    is_pending_split に当たる段差を数える。skip（分割の記録が取れない銘柄）は見ない。
    """
    candidates = sorted(set(orders["symbol"].astype(str)) - set(skip))
    out: list[str] = []
    for symbol in _held_in_week(orders, candidates, base_day, week_end):
        rows = orders[orders["symbol"].astype(str) == symbol]
        market = str(rows["market"].iloc[0])
        prices = loaded.get((market, symbol))
        if prices is None or prices.empty:
            continue
        prices = prices.sort_index()
        days = day_index(prices.index)
        first_fill = pd.Timestamp(rows["filled_at"].min())
        before = days[days < first_fill]
        start = before.max() if not before.empty else days.min()
        window = prices[(days >= start) & (days <= week_end)]
        latest = days.max().to_datetime64().astype("datetime64[D]")
        steps = [
            (day, ratio)
            for day, ratio in find_price_steps(window.to_frame("Close"))
            if is_pending_split(np.datetime64(day, "D"), ratio, latest, market)  # #3523
        ]
        if steps:
            logger.warning(
                "記録待ちの分割の段差: %s (段差の日と比=%s)",
                symbol,
                [(day, round(ratio, 4)) for day, ratio in steps],
            )
            out.append(symbol)
    return out
