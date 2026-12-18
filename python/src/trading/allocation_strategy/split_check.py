"""配分戦略の株数を株式分割で直すための読み取り（#3346）

allocation_rebalance_log の株数は建てた日の単位のままだが、値段は分割の後の値段で来る。
分割の比の読み方は紙の保有の直し（trading/brokers/paper/split_adjust）と同じにし、
記録待ちの段差は domain/split_steps の pending_split_steps で見る。
"""

from datetime import date
from typing import Any, Optional

import pandas as pd

from src.domain.ports import MarketDataPort
from src.domain.split_steps import pending_split_steps
from src.trading.brokers.paper.split_adjust import (
    _PENDING_SPLIT_PERIOD,
    _to_jst_date,
    split_factor_since,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def fetch_us_splits(market_data: MarketDataPort, symbol: str) -> Any:
    """symbol の分割の記録。取れなければ None"""
    try:
        return market_data.get_splits(symbol)
    except Exception:
        logger.warning("配分戦略: %s の分割の記録の取得失敗", symbol, exc_info=True)
        return None


def unrecorded_steps(bars: Any, splits: Any, since: Any) -> list[tuple[str, float]]:
    """bars の終値の、since の日より後で splits に載っていない記録待ちの分割の段差"""
    if not isinstance(bars, pd.DataFrame) or bars.empty or "Close" not in bars.columns:
        return []
    since_date = _to_jst_date(since)
    recorded: set[date] = set()
    if isinstance(splits, pd.Series):
        recorded = {_to_jst_date(d) for d, r in splits.items() if float(r) > 0}
    return [
        (day, ratio)
        # 配分戦略の銘柄は米国の ETF なので、窓は米国の営業日で数える（#3523）
        for day, ratio in pending_split_steps(bars, pd.Timestamp(bars.index.max()), market="us")
        if date.fromisoformat(day) > since_date and date.fromisoformat(day) not in recorded
    ]


def holding_split_factor(market_data: MarketDataPort, symbol: str, since: Any) -> Optional[float]:
    """since より後に権利落ちした分割の比の積。

    記録が取れない・段差を見る足が読めない・記録待ちの段差があれば None。足を読めない回を
    段差なしと分け、紙の保有の pending_split_after と同じにする（#3577）。
    """
    splits = fetch_us_splits(market_data, symbol)
    factor = split_factor_since(splits, since)
    if factor is None:
        logger.warning("配分戦略: %s の分割の記録が取れないため建て直しをしない", symbol)
        return None
    try:
        bars = market_data.get_ohlcv(symbol, _PENDING_SPLIT_PERIOD)
    except Exception:
        logger.warning(
            "配分戦略: %s の分割の段差を見る足の取得失敗のため建て直しをしない",
            symbol,
            exc_info=True,
        )
        return None
    if not isinstance(bars, pd.DataFrame) or bars.empty or "Close" not in bars.columns:
        logger.warning("配分戦略: %s の分割の段差を見る足が読めないため建て直しをしない", symbol)
        return None
    steps = unrecorded_steps(bars, splits, since)
    if steps:
        logger.warning(
            "配分戦略: %s に分割の記録に無い記録待ちの分割の段差（日付と比=%s）があるため"
            "建て直しをしない",
            symbol,
            steps,
        )
        return None
    if factor != 1.0:
        logger.warning("配分戦略: %s の株式分割（比 %g）で株数を直して評価する", symbol, factor)
    return factor
