"""rule_engine BC のポート定義

prediction / market_data への依存をプロトコルで抽象化する。
"""

from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

import pandas as pd

# ルールの型の正本は domain にある（#3506）。同じ名前で import し直す。
from src.domain.generated_rules import TradingRule as TradingRule  # noqa: F401


@runtime_checkable
class OHLCVWithIndicatorsPort(Protocol):
    """OHLCV + テクニカル指標付きデータ取得プロトコル"""

    def get_ohlcv_with_indicators(self, ticker: str, lookback_days: int) -> Optional[pd.DataFrame]:
        """指定ティッカーの OHLCV + テクニカル指標付き DataFrame を返す。

        データなしまたはエラー時は None を返す。
        """
        ...
