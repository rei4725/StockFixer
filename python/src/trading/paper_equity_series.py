"""
ペーパートレードの約定から日次の評価額の列を組む純な部品（paper_equity.py から分けた）。

DB も時計も読まない。paper_equity は、これらを import し直して今の名前で呼ぶ。
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import pandas as pd

from src.trading.brokers.base import OrderSide
from src.trading.paper_cash_events import (
    Deposit,
    SplitLoader,
    _split_factors,
    add_deposits_to_cash,
)
from src.trading.paper_equity_loaders import SplitFetchError
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 現金増減の符号: BUY/SHORT_COVER は支出、SELL は収入。
# SHORT は売建の受け取り。
_CASH_SIGN = {
    int(OrderSide.BUY): -1,
    int(OrderSide.SELL): +1,
    int(OrderSide.SHORT): +1,
    int(OrderSide.SHORT_COVER): -1,
}
# 保有数量の増減。空売りの建玉は負の株数として時価で評価する（#1163）
_QTY_SIGN = {
    int(OrderSide.BUY): +1,
    int(OrderSide.SELL): -1,
    int(OrderSide.SHORT): -1,
    int(OrderSide.SHORT_COVER): +1,
}


def _capped_qty(
    side: int,
    qty: int,
    factor: float,
    key: tuple[str, str],
    long_qty: dict[tuple[str, str], float],
) -> float:
    """約定の株数を、SELL なら持ち分までで切って返し、買いの持ち分を数え直す（#1899）。

    replay_paper_cash・brokers/paper/fill.py と同じ決まり。持ち分を超える分は現金にも
    保有にも入れない。SELL 以外は株数をそのまま返す。持ち分は、paper_broker が分割で
    持ち分を直すのに合わせ、分割の比で直した株数（factor 倍）で数える（#899）。
    """
    held = long_qty.get(key, 0.0)
    if side == int(OrderSide.BUY):
        long_qty[key] = held + qty * factor
        return float(qty)
    if side == int(OrderSide.SELL):
        sell = min(float(qty), round(held / factor, 6))
        if sell < qty:
            logger.warning(
                "持ち分を超える SELL を持ち分までで評価: %s/%s (%d 株のうち %s 株)",
                key[0],
                key[1],
                qty,
                sell,
            )
        long_qty[key] = round(held - sell * factor, 6)
        return sell
    return float(qty)


def build_equity_series(
    orders: pd.DataFrame,
    price_loader: Callable[[str, str], Optional[pd.Series]],
    initial_balance: float,
    index: pd.DatetimeIndex,
    split_loader: Optional[SplitLoader] = None,
    deposits: Sequence[Deposit] = (),
) -> pd.Series:
    """約定履歴と価格ローダーから日次エクイティ系列を構成する（純粋ロジック）。

    Args:
        orders: market/symbol/side/qty/fill_price/filled_at 列を持つ約定 DataFrame
        price_loader: (market, symbol) -> 日次終値 Series（取得不能時 None）
        initial_balance: 初期資金
        index: 評価日付の DatetimeIndex（昇順・正規化済み）
        split_loader: (market, symbol) -> 分割の比の Series（無ければ None）。None なら直さない
        deposits: 入金の (日, 額)。その日から現金に足す（#2036）

    Returns:
        index に沿った評価額 Series
    """
    equity, _, _ = _build_equity_with_fallbacks(
        orders, price_loader, initial_balance, index, split_loader, deposits
    )
    return equity


def _build_equity_with_fallbacks(
    orders: pd.DataFrame,
    price_loader: Callable[[str, str], Optional[pd.Series]],
    initial_balance: float,
    index: pd.DatetimeIndex,
    split_loader: Optional[SplitLoader] = None,
    deposits: Sequence[Deposit] = (),
) -> tuple[pd.Series, dict[tuple[str, str], pd.DatetimeIndex], list[tuple[str, str]]]:
    """評価額 Series と、約定の値段で評価した (market, symbol) ごとの日付と、
    最後の日に保有しているのにその日以降の終値が無い (market, symbol) を返す。"""
    equity, _, fallbacks, missing = _build_equity_parts(
        orders, price_loader, initial_balance, index, split_loader, deposits
    )
    return equity, fallbacks, missing


def _build_equity_parts(
    orders: pd.DataFrame,
    price_loader: Callable[[str, str], Optional[pd.Series]],
    initial_balance: float,
    index: pd.DatetimeIndex,
    split_loader: Optional[SplitLoader] = None,
    deposits: Sequence[Deposit] = (),
) -> tuple[pd.Series, pd.Series, dict[tuple[str, str], pd.DatetimeIndex], list[tuple[str, str]]]:
    """評価額 Series、保有の時価の絶対値の合計 Series（#1792）、約定の値段で評価した
    (market, symbol) ごとの日付、最後の日に終値が無い保有の (market, symbol) を返す。

    保有日の値段は、その日までの最後の終値（過去の方向にだけ埋めた値）で評価する。
    終値が1つも分からない保有日は、0円にせず、その日までの最後の約定の値段で評価する（#850）。
    分割より前の約定の株数と値段は、分割の比で終値と同じ水準に直して評価する（#899）。
    現金は株数×値段で変わらないため直さない。
    """
    if index.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float), {}, []

    work = orders.copy()
    work["filled_at"] = pd.to_datetime(work["filled_at"]).dt.tz_localize(None)
    # 持ち分で SELL を切るため、日に丸める前の時刻の順にたどる（#1899）
    work = work.sort_values("filled_at", kind="stable")
    work["filled_at"] = work["filled_at"].dt.normalize()

    # 日次の現金増減と銘柄別数量増減を dict に集計してから Series 化する
    cash_events: dict[pd.Timestamp, float] = {}
    qty_events: dict[tuple[str, str], dict[pd.Timestamp, float]] = {}
    fill_price_events: dict[tuple[str, str], dict[pd.Timestamp, float]] = {}
    split_factors: dict[tuple[str, str], Callable[[pd.Timestamp], float]] = {}
    long_qty: dict[tuple[str, str], float] = {}

    for _, row in work.iterrows():
        side = int(row["side"])
        day = pd.Timestamp(row["filled_at"])
        fill_day = day
        if day > index[-1]:
            continue
        # index 開始前の約定は初日に寄せて累積に反映する
        if day < index[0]:
            day = index[0]
        # 直近の評価日（営業日）に丸める
        pos = int(index.searchsorted(day))
        if pos >= len(index):
            continue
        day = index[pos]

        if side not in _QTY_SIGN:
            continue
        key = (str(row["market"]), str(row["symbol"]))
        if key not in split_factors:
            try:
                splits = split_loader(*key) if split_loader is not None else None
            except SplitFetchError:
                # 評価額の曲線は止めず直さずに評価する。週の成績は欠けにする（#2702）
                logger.warning("分割の記録が取れないため直さずに評価: %s/%s", *key, exc_info=True)
                splits = None
            split_factors[key] = _split_factors(splits)
        factor = split_factors[key](fill_day)
        qty = _capped_qty(side, int(row["qty"]), factor, key, long_qty)
        amount = float(row["fill_price"]) * qty
        cash_events[day] = cash_events.get(day, 0.0) + _CASH_SIGN[side] * amount

        bucket = qty_events.setdefault(key, {})
        bucket[day] = bucket.get(day, 0.0) + _QTY_SIGN[side] * qty * factor
        fill_price_events.setdefault(key, {})[day] = float(row["fill_price"]) / factor

    add_deposits_to_cash(cash_events, deposits, index)
    cash_delta = pd.Series(cash_events, dtype=float).reindex(index, fill_value=0.0)
    cash = initial_balance + cash_delta.cumsum()
    equity = cash.copy()
    gross = pd.Series(0.0, index=index)
    fallbacks: dict[tuple[str, str], pd.DatetimeIndex] = {}
    missing_last_close: list[tuple[str, str]] = []

    for (market, symbol), bucket in qty_events.items():
        # 分割の比で直した株数の小数の誤差で、売り切った保有が残らないよう丸める
        holdings = pd.Series(bucket, dtype=float).reindex(index, fill_value=0.0).cumsum().round(6)
        if (holdings == 0).all():
            continue
        prices = price_loader(market, symbol)
        if prices is None or prices.empty:
            aligned = pd.Series(float("nan"), index=index)
        else:
            prices = prices.sort_index()
            aligned = prices.reindex(prices.index.union(index)).ffill().reindex(index)
        # 最後の日（祝日なら次の営業日）の終値がまだ無い保有は、評価が古い終値のままになる
        if holdings.iloc[-1] != 0 and (
            prices is None or prices.empty or prices.index.max() < index[-1]
        ):
            missing_last_close.append((market, symbol))
        held = holdings != 0
        missing = held & aligned.isna()
        if missing.any():
            fill_prices = pd.Series(fill_price_events[(market, symbol)], dtype=float)
            aligned = aligned.fillna(fill_prices.reindex(index).ffill())
            fallbacks[(market, symbol)] = index[missing]
            logger.warning(
                "終値が分からない保有日を約定の値段で評価: %s/%s (%d 日)",
                market,
                symbol,
                int(missing.sum()),
            )
        value = (holdings * aligned).where(held, 0.0)
        equity += value
        gross += value.abs()

    return equity, gross, fallbacks, missing_last_close
