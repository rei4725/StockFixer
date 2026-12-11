"""レジームレバレッジ戦略の判定結果の共通の形を作る純な関数。

service.py から中身を変えずに移した(1ファイルの行数を抑えるため。#3017)。
"""

from __future__ import annotations

from typing import Optional

from src.trading.regime_leverage_strategy.types import (
    RegimeLeverageDecision,
    RegimeLeverageSnapshot,
)


def _held_position_noop(
    snapshot: RegimeLeverageSnapshot,
    reason: str,
    spy_price_usd: float,
    usdjpy_rate: float,
    equity_now_jpy: float,
    maintenance_ratio: Optional[float],
) -> RegimeLeverageDecision:
    """保有を持ち越すnoop応答(建玉の欄はsnapshotから写す)。

    weekly_noop(週次・maintenance_ratioはNone)と daily_noop(日次・値あり)の2箇所で
    同一のフィールド構成が必要になるため共通化する(#3081)。
    """
    return RegimeLeverageDecision(
        action="noop",
        reason=reason,
        spy_price_usd=spy_price_usd,
        usdjpy_rate=usdjpy_rate,
        shares=snapshot.shares,
        entry_date=snapshot.entry_date,
        entry_price_jpy=snapshot.entry_price_jpy,
        entry_commission_jpy=snapshot.entry_commission_jpy,
        equity_at_entry_jpy=snapshot.equity_at_entry_jpy,
        stop_price_jpy=snapshot.stop_price_jpy,
        equity_now_jpy=equity_now_jpy,
        maintenance_ratio=maintenance_ratio,
    )


def _cash_preserved_noop(
    cash_jpy: float, week_close_usd: float, usdjpy_rate: float
) -> RegimeLeverageDecision:
    """未保有・非エントリー時のnoop応答(現金は変化せずそのままequity_now_jpyに反映)。"""
    return RegimeLeverageDecision(
        action="noop",
        reason="weekly_noop",
        spy_price_usd=week_close_usd,
        usdjpy_rate=usdjpy_rate,
        shares=0.0,
        entry_date=None,
        entry_price_jpy=None,
        entry_commission_jpy=None,
        equity_at_entry_jpy=None,
        stop_price_jpy=None,
        equity_now_jpy=cash_jpy,
        maintenance_ratio=None,
    )


def _closed_position_decision(
    reason: str,
    spy_price_usd: float,
    usdjpy_rate: float,
    equity_now_jpy: float,
    maintenance_ratio: Optional[float] = None,
) -> RegimeLeverageDecision:
    """ポジション解消(exit)時の共通レスポンス生成(建玉関連フィールドは全てNone/0にリセットする)。

    regime_flip(週次)・margin_call/initial_stop(日次)の3箇所で同一の
    フィールド構成が必要になるため共通化する。
    """
    return RegimeLeverageDecision(
        action="exit",
        reason=reason,
        spy_price_usd=spy_price_usd,
        usdjpy_rate=usdjpy_rate,
        shares=0.0,
        entry_date=None,
        entry_price_jpy=None,
        entry_commission_jpy=None,
        equity_at_entry_jpy=None,
        stop_price_jpy=None,
        equity_now_jpy=equity_now_jpy,
        maintenance_ratio=maintenance_ratio,
    )
