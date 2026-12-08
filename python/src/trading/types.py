"""
trading BC の型定義。

発注・リスク管理で使用するドメイン型。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CorrelationGateResult:
    """相関ベースのポートフォリオリスクゲートの評価結果。"""

    is_allowed: bool
    # 測れなかった朝（DB を読めない・リターンが足りない・評価が落ちた）は None（#2820）
    enc: Optional[float]
    enc_threshold: float
    avg_correlation: Optional[float]
    # 評価しなかった・評価が落ちた朝の銘柄の数と一覧は None（#2835）
    n_symbols: Optional[int]
    symbols: Optional[list[str]] = field(default_factory=list)
    reason: Optional[str] = None


@dataclass
class TradingGateStatus:
    """発注前リスクゲートの評価結果。"""

    is_allowed: bool
    stop_active: bool
    reason_code: Optional[str] = None
    reason: Optional[str] = None
    # 数えなかった朝（数える元が無い・読めない・上限が無い・評価が落ちた）は None（#2825）
    daily_loss: Optional[float] = None
    daily_loss_limit: Optional[float] = None
    consecutive_losses: Optional[int] = None
    consecutive_loss_limit: Optional[int] = None
    position_count: int = 0
    max_positions: Optional[int] = None


@dataclass
class AllocationCandidate:
    """資本配分エンジンへの入力。1銘柄分の予測スナップショット。"""

    market: str
    symbol: str
    diff_ratio: float
    confidence_ratio: float
    sector: str = "UNKNOWN"


@dataclass
class AllocationResult:
    """資本配分エンジンの出力。1銘柄の推奨保有比率。"""

    market: str
    symbol: str
    weight: float
    raw_score: float
    confidence_ratio: float
    sector: str
    regime_scale: float
    reason: Optional[str] = None
