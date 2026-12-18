"""配分戦略の記録と通知に渡る9つの値が、RebalanceOutcome の欄と一致することを確かめる（#3102）。"""

import inspect
from dataclasses import fields
from datetime import datetime
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.trading.allocation_strategy.types import AllocationSnapshot, RebalanceOutcome

_SETTINGS = {
    "config.settings.ALLOCATION_STRATEGY_TQQQ_SYMBOL": "TQQQ",
    "config.settings.ALLOCATION_STRATEGY_BOND_SYMBOL": "SHY",
    "config.settings.ALLOCATION_STRATEGY_TQQQ_RATIO": 0.8,
    "config.settings.ALLOCATION_STRATEGY_INITIAL_CAPITAL": 100_000.0,
    "config.settings.ALLOCATION_STRATEGY_REBALANCE_YEARS": 2,
}


@pytest.fixture
def settings():
    patchers = [patch(name, value) for name, value in _SETTINGS.items()]
    for p in patchers:
        p.start()
    yield
    for p in patchers:
        p.stop()


def _adapter(tqqq: float, shy: float) -> MagicMock:
    adapter = MagicMock()
    adapter.get_latest_price.side_effect = lambda symbol: {"TQQQ": tqqq, "SHY": shy}[symbol]
    # 分割の無い銘柄（#3346）
    adapter.get_splits.return_value = pd.Series(dtype=float)
    # 段差の無い足（読めない足は建て直しを止めるため、#3577）
    adapter.get_ohlcv.side_effect = lambda symbol, _period: pd.DataFrame(
        {"Close": [{"TQQQ": tqqq, "SHY": shy}[symbol]] * 10},
        index=pd.bdate_range(end="2026-08-31", periods=10),
    )
    return adapter


def _run(now: datetime, latest, adapter):
    from src.trading.allocation_strategy.service import run_allocation_rebalance

    with (
        patch("src.trading.allocation_strategy.service.insert_snapshot") as mock_insert,
        patch(
            "src.trading.allocation_strategy.service.get_latest_snapshot",
            return_value=latest,
        ),
        patch("src.trading.allocation_strategy.service.datetime") as mock_datetime,
    ):
        mock_datetime.now.return_value = now
        outcome = run_allocation_rebalance(adapter)
    return outcome, mock_insert


def test_initial_writes_the_same_nine_values(settings):
    outcome, mock_insert = _run(datetime(2026, 1, 1), None, _adapter(100.0, 50.0))

    mock_insert.assert_called_once_with(
        action="initial",
        tqqq_price=100.0,
        shy_price=50.0,
        tqqq_qty_before=0.0,
        shy_qty_before=0.0,
        cash_before=100_000.0,
        tqqq_qty_after=(100_000.0 * 0.8) / 100.0,
        shy_qty_after=(100_000.0 * (1 - 0.8)) / 50.0,
        cash_after=mock_insert.call_args.kwargs["cash_after"],
    )
    kwargs = mock_insert.call_args.kwargs
    assert kwargs["cash_after"] == 100_000.0 - (
        kwargs["tqqq_qty_after"] * 100.0 + kwargs["shy_qty_after"] * 50.0
    )
    assert outcome == RebalanceOutcome(**kwargs)


def test_rebalance_writes_the_same_nine_values(settings):
    latest = AllocationSnapshot(
        id=1,
        executed_at=datetime(2024, 1, 1),
        action="initial",
        tqqq_price=100.0,
        shy_price=50.0,
        tqqq_qty_before=0.0,
        shy_qty_before=0.0,
        cash_before=100_000.0,
        tqqq_qty_after=800.0,
        shy_qty_after=400.0,
        cash_after=0.0,
    )
    outcome, mock_insert = _run(datetime(2026, 9, 1), latest, _adapter(120.0, 50.0))

    mock_insert.assert_called_once()
    kwargs = mock_insert.call_args.kwargs
    assert mock_insert.call_args.args == ()
    assert list(kwargs) == [f.name for f in fields(RebalanceOutcome)]
    assert kwargs["action"] == "rebalance"
    assert kwargs["tqqq_price"] == 120.0
    assert kwargs["shy_price"] == 50.0
    assert kwargs["tqqq_qty_before"] == 800.0
    assert kwargs["shy_qty_before"] == 400.0
    assert kwargs["cash_before"] == 0.0
    total = 800.0 * 120.0 + 400.0 * 50.0
    assert kwargs["tqqq_qty_after"] == (total * 0.8) / 120.0
    assert kwargs["shy_qty_after"] == (total * (1 - 0.8)) / 50.0
    assert kwargs["cash_after"] == total - (
        kwargs["tqqq_qty_after"] * 120.0 + kwargs["shy_qty_after"] * 50.0
    )
    assert outcome == RebalanceOutcome(**kwargs)


def test_outcome_fields_match_insert_and_notification_parameters():
    from src.reporting.discord.notifications_allocation import send_allocation_rebalance_report
    from src.trading.allocation_strategy.repository import insert_snapshot

    names = [f.name for f in fields(RebalanceOutcome)]
    assert list(inspect.signature(insert_snapshot).parameters) == names
    assert list(inspect.signature(send_allocation_rebalance_report).parameters) == names
