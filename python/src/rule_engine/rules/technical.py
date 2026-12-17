"""テクニカル指標ベースの売買ルール

クラスの定義は src/domain/technical_rules.py の1か所にあり、ここは同じ名前で
import し直す殻である（#3474）。週次のルール評価（backtest）と同じクラスを使う。
"""

from __future__ import annotations

from typing import Any

from src.domain.technical_rules import (
    BollingerBandRule,
    EMAMomentumRule,
    MACDRSIRule,
    RSIContrarianRule,
    VolatilityBreakoutRule,
    VolumeBreakoutRule,
)

__all__ = [
    "ALL_RULES",
    "BollingerBandRule",
    "EMAMomentumRule",
    "MACDRSIRule",
    "RSIContrarianRule",
    "VolatilityBreakoutRule",
    "VolumeBreakoutRule",
]

ALL_RULES: list[Any] = [
    VolumeBreakoutRule(),
    EMAMomentumRule(),
    RSIContrarianRule(),
    BollingerBandRule(),
    MACDRSIRule(),
    VolatilityBreakoutRule(),
]
