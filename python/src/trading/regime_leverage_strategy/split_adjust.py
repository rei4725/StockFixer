"""レジームレバレッジ戦略の建玉を株式分割で直すための部品（#3367）

regime_leverage_log の shares・entry_price_jpy・stop_price_jpy は建てた日の単位のままだが、
足は分割の後の値段で来る。entry_date より後に権利落ちした分割の比の読み方は、配分戦略の直し
（allocation_strategy/split_check の holding_split_factor、#3346）と同じにする。
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Optional

import pandas as pd

from src.domain.ports import MarketDataPort
from src.trading.allocation_strategy.split_check import holding_split_factor
from src.trading.regime_leverage_strategy.types import (
    RegimeLeverageDecision,
    RegimeLeverageSnapshot,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def split_adjusted_snapshot(
    market_data_port: MarketDataPort, symbol: str, snapshot: RegimeLeverageSnapshot
) -> RegimeLeverageSnapshot:
    """保有の snapshot を、entry_date より後の分割の比で今の値段の単位に直して返す。

    分割の記録が取れないときと記録待ちの分割の段差があるときは、判定も行の書き込みもしない
    よう RuntimeError を送出する（スケジューラーのリトライ・Discord 通知に乗せる）。
    """
    factor = holding_split_factor(market_data_port, symbol, snapshot.entry_date)
    if factor is None:
        raise RuntimeError(
            "レジームレバレッジ戦略: 分割の記録が取れないか記録待ちの分割の段差があるため"
            f"判定を中止しました(symbol={symbol}, entry_date={snapshot.entry_date},"
            f" shares={snapshot.shares})"
        )
    if factor == 1.0:
        return snapshot
    entry_price = snapshot.entry_price_jpy
    stop_price = snapshot.stop_price_jpy
    logger.warning(
        "レジームレバレッジ戦略: %s の株式分割（比 %g）で株数・建値・損切りの線を直して判定する",
        symbol,
        factor,
    )
    return replace(
        snapshot,
        shares=snapshot.shares * factor,
        entry_price_jpy=entry_price / factor if entry_price is not None else None,
        stop_price_jpy=stop_price / factor if stop_price is not None else None,
    )


class _OnceMarketData(MarketDataPort):
    """分割の記録と直近の足を1回だけ読み、後は同じ値を返す（流れの表の行ごとに読み直さない）"""

    def __init__(self, inner: MarketDataPort) -> None:
        self._inner = inner
        self._cache: dict[tuple[str, str, str], Any] = {}

    def _once(self, key: tuple[str, str, str], read: Callable[[], Any]) -> Any:
        if key not in self._cache:
            try:
                self._cache[key] = read()
            except Exception as exc:  # 取れなかったことも覚え、毎回同じに失敗させる
                self._cache[key] = exc
        value = self._cache[key]
        if isinstance(value, Exception):
            raise value
        return value

    def get_splits(self, symbol: str) -> pd.Series | None:
        return self._once(("splits", symbol, ""), lambda: self._inner.get_splits(symbol))

    def get_ohlcv(self, symbol: str, period: str, auto_adjust: bool = True) -> pd.DataFrame:
        if not auto_adjust:
            return self._once(
                ("ohlcv_raw", symbol, period),
                lambda: self._inner.get_ohlcv(symbol, period, auto_adjust=False),
            )
        return self._once(("ohlcv", symbol, period), lambda: self._inner.get_ohlcv(symbol, period))

    def get_stock_data(
        self, symbol: str, market: str, start_date: str, end_date: str
    ) -> pd.DataFrame:
        return self._inner.get_stock_data(symbol, market, start_date, end_date)

    def get_forex_data(self, pair: str, start_date: str, end_date: str) -> pd.DataFrame:
        return self._inner.get_forex_data(pair, start_date, end_date)

    def get_latest_price(self, symbol: str) -> float:
        return self._inner.get_latest_price(symbol)


def split_factor_reader(
    market_data_port: MarketDataPort, symbol: str
) -> Callable[[Any], Optional[float]]:
    """since の日より後の分割の比の積を返す関数（流れの表の stop_cushion の直し、#3378）。

    読み方は判定の側の split_adjusted_snapshot と同じ holding_split_factor で、記録が取れない・
    記録待ちの段差があれば None。分割の記録と足は1回だけ読む。
    """
    once = _OnceMarketData(market_data_port)

    def read(since: Any) -> Optional[float]:
        return holding_split_factor(once, symbol, since)

    return read


def keep_entry_units(
    decision: RegimeLeverageDecision, snapshot: RegimeLeverageSnapshot
) -> RegimeLeverageDecision:
    """保有を持ち越す行の建玉の欄を、entry_date と同じ建てた日の単位に戻す。

    直した単位で書くと、次の回が同じ分割の比をもう一度掛けるため。
    """
    if decision.action != "noop" or decision.shares <= 0:
        return decision
    return replace(
        decision,
        shares=snapshot.shares,
        entry_price_jpy=snapshot.entry_price_jpy,
        stop_price_jpy=snapshot.stop_price_jpy,
    )
