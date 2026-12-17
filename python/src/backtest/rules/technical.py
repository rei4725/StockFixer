"""
テクニカル指標ベースの売買ルール

クラスの定義は src/domain/technical_rules.py の1か所にあり、ここは同じ名前で
import し直す殻である（#3474）。本番の日次シグナル（rule_engine）と同じクラスを使う。
"""

from __future__ import annotations

from src.domain.generated_rules import GENERATED_RULES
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

# 週次のルール評価の候補。VolumeBreakoutRule は実績の edge が買い売りともマイナスなので外した
# （#1614）。rule_best に行が残る銘柄と戦略ファクトリーのため、クラスは残す。
ALL_RULES: list = [
    EMAMomentumRule(),
    RSIContrarianRule(),
    BollingerBandRule(),
    MACDRSIRule(),
    VolatilityBreakoutRule(),
    *GENERATED_RULES.values(),
]
