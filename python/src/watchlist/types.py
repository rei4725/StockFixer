"""
watchlist BC の型定義。

ウォッチリスト管理・バッチ実行で使用するドメイン型。
共有型は正本の src.domain.types から再公開する（写しを持たない）。
"""

from __future__ import annotations

from src.domain.types import BatchFailure, BatchResult, SymbolTask

__all__ = ["SymbolTask", "BatchFailure", "BatchResult"]
