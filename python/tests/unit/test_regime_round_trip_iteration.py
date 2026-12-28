"""紙の regime の往復の組み方 iter_regime_round_trips と建てたときの評価額（#3664）のテスト。"""

import logging
from datetime import datetime
from typing import Optional

import pytest

from src.reporting.regime_leverage_round_trips import (
    entry_equity_jpy,
    iter_regime_round_trips,
)
from src.trading.regime_leverage_strategy.types import RegimeLeverageSnapshot

_LOGGER_NAME = "test.regime_round_trip_iteration"


def _row(
    row_id: int,
    action: str,
    reason: str,
    equity_now: float = 1_000_000.0,
    equity_at_entry: Optional[float] = None,
) -> RegimeLeverageSnapshot:
    executed_at = datetime(2026, 11, row_id, 22, 30)
    return RegimeLeverageSnapshot(
        id=row_id,
        executed_at=executed_at,
        action=action,
        reason=reason,
        spy_price_usd=600.0,
        usdjpy_rate=150.0,
        shares=16.0 if action == "entry" else 0.0,
        entry_date=executed_at if action == "entry" else None,
        entry_price_jpy=None,
        entry_commission_jpy=None,
        equity_at_entry_jpy=equity_at_entry,
        stop_price_jpy=None,
        equity_now_jpy=equity_now,
        maintenance_ratio=None,
    )


def _ids(trips):
    return [
        (entry.id, [r.id for r in trip_rows], exit_row.id if exit_row else None)
        for entry, trip_rows, exit_row in trips
    ]


def _warnings(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.levelno == logging.WARNING]


def test_closed_trip_includes_rows_between_and_exit_row(caplog):
    rows = [
        _row(3, "exit", "initial_stop"),
        _row(1, "entry", "regime_entry"),
        _row(2, "noop", "daily_noop"),
        _row(4, "noop", "weekly_noop"),
    ]
    log = logging.getLogger(_LOGGER_NAME)
    with caplog.at_level(logging.WARNING):
        trips = list(iter_regime_round_trips(rows, log))

    assert _ids(trips) == [(1, [1, 2, 3], 3)]
    assert not _warnings(caplog)


def test_open_trip_at_end_has_no_exit_row(caplog):
    rows = [_row(1, "entry", "regime_entry"), _row(2, "noop", "daily_noop")]
    log = logging.getLogger(_LOGGER_NAME)
    with caplog.at_level(logging.WARNING):
        trips = list(iter_regime_round_trips(rows, log))

    assert _ids(trips) == [(1, [1, 2], None)]
    assert not _warnings(caplog)


def test_next_entry_without_exit_closes_previous_as_open_with_warning(caplog):
    rows = [
        _row(1, "entry", "regime_entry"),
        _row(2, "noop", "daily_noop"),
        _row(3, "entry", "regime_entry"),
        _row(4, "exit", "regime_flip"),
    ]
    log = logging.getLogger(_LOGGER_NAME)
    with caplog.at_level(logging.WARNING):
        trips = list(iter_regime_round_trips(rows, log))

    assert _ids(trips) == [(1, [1, 2], None), (3, [3, 4], 4)]
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert warnings[0].name == _LOGGER_NAME
    assert warnings[0].getMessage() == (
        "決済の行の無いまま次の regime_entry が来た: id=1 の建玉を未決済として扱う"
    )


def test_exit_without_entry_is_skipped_with_warning(caplog):
    rows = [
        _row(1, "exit", "margin_call"),
        _row(2, "noop", "weekly_noop"),
        _row(3, "entry", "regime_entry"),
        _row(4, "exit", "margin_call"),
    ]
    log = logging.getLogger(_LOGGER_NAME)
    with caplog.at_level(logging.WARNING):
        trips = list(iter_regime_round_trips(rows, log))

    assert _ids(trips) == [(3, [3, 4], 4)]
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert warnings[0].name == _LOGGER_NAME
    assert warnings[0].getMessage() == "建てる行の無い決済の行を飛ばす: id=1 reason=margin_call"


def test_no_rows_yields_nothing():
    assert not list(iter_regime_round_trips([], logging.getLogger(_LOGGER_NAME)))


def test_entry_equity_prefers_equity_at_entry():
    assert entry_equity_jpy(
        _row(1, "entry", "regime_entry", 999_000.0, 1_000_000.0)
    ) == pytest.approx(1_000_000.0)


def test_entry_equity_falls_back_to_equity_now():
    assert entry_equity_jpy(_row(1, "entry", "regime_entry", 999_000.0, None)) == pytest.approx(
        999_000.0
    )
