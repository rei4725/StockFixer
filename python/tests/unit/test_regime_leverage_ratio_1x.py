"""ユニットテスト: レジームレバレッジ戦略の倍率 1.0 と、流れが崩れたときの現金への移り（#3631）。

本番の紙の道（service の建てる株数）と週の段の測り（index_strategies の params）が、
config.settings の同じ REGIME_LEVERAGE_RATIO=1.0 を読むことを確かめる。
SPY の週の終値が200日線の下のとき、保有を決済して現金へ移り、未保有なら現金のままにする。
"""

from datetime import datetime

import pytest

import config.settings as settings
from src.orchestration.jobs.index_strategies_stage import _default_params
from src.trading.regime_leverage_strategy import service
from src.trading.regime_leverage_strategy.service import (
    decide_weekly_entry,
    decide_weekly_exit,
)
from src.trading.regime_leverage_strategy.types import RegimeLeverageSnapshot


def test_settings_ratio_is_one():
    assert settings.REGIME_LEVERAGE_RATIO == 1.0


def test_service_reads_ratio_one():
    assert service.REGIME_LEVERAGE_RATIO == 1.0


def test_index_strategies_params_regime_leverage_is_one():
    assert _default_params().regime_leverage == 1.0


def test_entry_shares_use_ratio_one():
    # notional = 1,000,000 / 145 * 1.0 = 6,896.55 ドル、建値 500.5 → floor(13.779) = 13
    decision = decide_weekly_entry(
        cash_jpy=1_000_000.0,
        week_close_usd=500.0,
        ma200_usd=480.0,
        atr14_usd=5.0,
        usdjpy_rate=145.0,
        now=datetime(2026, 1, 9),
    )
    assert decision.action == "entry"
    assert decision.shares == 13


def _held_snapshot() -> RegimeLeverageSnapshot:
    return RegimeLeverageSnapshot(
        id=1,
        executed_at=datetime(2026, 1, 2),
        action="entry",
        reason="regime_entry",
        spy_price_usd=500.0,
        usdjpy_rate=145.0,
        shares=13.0,
        entry_date=datetime(2026, 1, 2),
        entry_price_jpy=72572.5,
        entry_commission_jpy=2392.5,
        equity_at_entry_jpy=1_000_000.0,
        stop_price_jpy=70325.0,
        equity_now_jpy=997_607.5,
        maintenance_ratio=None,
    )


def test_regime_down_exits_held_position_to_cash():
    decision = decide_weekly_exit(
        _held_snapshot(),
        week_close_usd=470.0,
        ma200_usd=480.0,  # 終値が200日線の下 → 流れが崩れた
        usdjpy_rate=145.0,
        now=datetime(2026, 1, 9),
    )
    assert decision.action == "exit"
    assert decision.reason == "regime_flip"
    assert decision.shares == 0.0
    assert decision.entry_price_jpy is None
    # 決済の手数料: 469.53 ドル×13株×0.33% は上限の 16.5 ドル、×145 = 2,392.5 円(#3940)
    assert decision.equity_now_jpy == pytest.approx(
        service.compute_equity_now(
            _held_snapshot(),
            470.0 * 145.0 * (1 - settings.REGIME_LEVERAGE_SLIPPAGE_PCT),
            datetime(2026, 1, 9),
        )
        - 2392.5
    )


def test_regime_down_keeps_cash_when_not_held():
    decision = decide_weekly_entry(
        cash_jpy=1_000_000.0,
        week_close_usd=470.0,
        ma200_usd=480.0,
        atr14_usd=5.0,
        usdjpy_rate=145.0,
        now=datetime(2026, 1, 9),
    )
    assert decision.action == "noop"
    assert decision.shares == 0.0
    assert decision.equity_now_jpy == pytest.approx(1_000_000.0)
