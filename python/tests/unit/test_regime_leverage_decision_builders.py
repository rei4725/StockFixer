"""decision_builders._held_position_noop と _closed_position_decision の直のテスト(#3081・#3153)。

_held_position_noop は、置き換え前の service.py の組み立て(weekly_noop と daily_noop)と
同じ12の欄になることを確かめる。_closed_position_decision は、決済の行が建玉の欄を空にすることを確かめる。
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.trading.regime_leverage_strategy.decision_builders import (
    _closed_position_decision,
    _held_position_noop,
)
from src.trading.regime_leverage_strategy.types import (
    RegimeLeverageDecision,
    RegimeLeverageSnapshot,
)


def _held_snapshot() -> RegimeLeverageSnapshot:
    return RegimeLeverageSnapshot(
        id=7,
        executed_at=datetime(2026, 12, 4, 21, 0, tzinfo=timezone.utc),
        action="entry",
        reason="regime_entry",
        spy_price_usd=600.0,
        usdjpy_rate=150.0,
        shares=12.0,
        entry_date=datetime(2026, 12, 4, 21, 0, tzinfo=timezone.utc),
        entry_price_jpy=90090.0,
        entry_commission_jpy=2475.0,
        equity_at_entry_jpy=1_000_000.0,
        stop_price_jpy=81000.0,
        equity_now_jpy=997_525.0,
        maintenance_ratio=None,
    )


def _expected_before(
    snapshot: RegimeLeverageSnapshot,
    reason: str,
    spy_price_usd: float,
    usdjpy_rate: float,
    equity_now_jpy: float,
    maintenance_ratio: float | None,
) -> RegimeLeverageDecision:
    """置き換え前の service.py と同じ組み立て。"""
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


@pytest.mark.parametrize(
    "reason, spy_price_usd, usdjpy_rate, equity_now_jpy, maintenance_ratio",
    [
        ("weekly_noop", 610.5, 151.2, 1_012_345.6, None),
        ("daily_noop", 598.25, 149.8, 990_001.2, 0.5512),
    ],
)
def test_held_position_noop_matches_previous_build(
    reason: str,
    spy_price_usd: float,
    usdjpy_rate: float,
    equity_now_jpy: float,
    maintenance_ratio: float | None,
) -> None:
    snapshot = _held_snapshot()

    got = _held_position_noop(
        snapshot,
        reason=reason,
        spy_price_usd=spy_price_usd,
        usdjpy_rate=usdjpy_rate,
        equity_now_jpy=equity_now_jpy,
        maintenance_ratio=maintenance_ratio,
    )

    assert got == _expected_before(
        snapshot, reason, spy_price_usd, usdjpy_rate, equity_now_jpy, maintenance_ratio
    )
    assert got.action == "noop"
    assert got.reason == reason
    assert got.spy_price_usd == spy_price_usd
    assert got.usdjpy_rate == usdjpy_rate
    assert got.shares == 12.0
    assert got.entry_date == snapshot.entry_date
    assert got.entry_price_jpy == 90090.0
    assert got.entry_commission_jpy == 2475.0
    assert got.equity_at_entry_jpy == 1_000_000.0
    assert got.stop_price_jpy == 81000.0
    assert got.equity_now_jpy == equity_now_jpy
    assert got.maintenance_ratio == maintenance_ratio
    assert got.executed_at is None


@pytest.mark.parametrize("maintenance_ratio", [None, 0.2431])
@pytest.mark.parametrize(
    "reason, spy_price_usd, usdjpy_rate, equity_now_jpy",
    [
        ("regime_flip", 580.75, 150.4, 1_034_567.8),
        ("margin_call", 402.1, 148.9, 512_345.6),
        ("initial_stop", 540.3, 149.5, 905_432.1),
    ],
)
def test_closed_position_decision_clears_position_fields(
    reason: str,
    spy_price_usd: float,
    usdjpy_rate: float,
    equity_now_jpy: float,
    maintenance_ratio: float | None,
) -> None:
    """決済の行は建玉の欄を空にし、渡した値だけを写す(#3153)。

    maintenance_ratio が None の回は引数を渡さない(週次の regime_flip と同じ呼び方)。
    """
    if maintenance_ratio is None:
        got = _closed_position_decision(
            reason=reason,
            spy_price_usd=spy_price_usd,
            usdjpy_rate=usdjpy_rate,
            equity_now_jpy=equity_now_jpy,
        )
    else:
        got = _closed_position_decision(
            reason=reason,
            spy_price_usd=spy_price_usd,
            usdjpy_rate=usdjpy_rate,
            equity_now_jpy=equity_now_jpy,
            maintenance_ratio=maintenance_ratio,
        )

    assert got.action == "exit"
    assert got.reason == reason
    assert got.spy_price_usd == spy_price_usd
    assert got.usdjpy_rate == usdjpy_rate
    assert got.shares == 0.0
    assert got.entry_date is None
    assert got.entry_price_jpy is None
    assert got.entry_commission_jpy is None
    assert got.equity_at_entry_jpy is None
    assert got.stop_price_jpy is None
    assert got.equity_now_jpy == equity_now_jpy
    assert got.maintenance_ratio == maintenance_ratio
    assert got.executed_at is None
