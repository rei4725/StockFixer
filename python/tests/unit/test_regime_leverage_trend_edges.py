"""regime_leverage_trend の往復の表と成績の表の端の枝（#3232）のテスト。DB には触らない。

本番のコードは変えず、今の動きのまま留める。
"""

import logging
from datetime import datetime
from typing import Optional

import pandas as pd
import pytest

from src.reporting.regime_leverage_round_trips import build_regime_leverage_round_trips
from src.reporting.regime_leverage_trend import build_regime_leverage_summary
from src.trading.regime_leverage_strategy.types import RegimeLeverageSnapshot


def _row(
    row_id: int,
    executed_at: datetime,
    action: str,
    reason: str,
    equity_now: float,
    equity_at_entry: Optional[float] = None,
) -> RegimeLeverageSnapshot:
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


def _empty_trips() -> pd.DataFrame:
    return build_regime_leverage_round_trips([])


def _series(values: list[float]) -> pd.Series:
    index = pd.DatetimeIndex(pd.date_range("2026-11-03", periods=len(values), freq="D"))
    return pd.Series(values, index=index, dtype=float)


def test_second_entry_without_exit_closes_first_as_open_with_warning(caplog):
    # executed_at は UTC。22:30 UTC は日本時間の翌日 07:30
    rows = [
        _row(11, datetime(2026, 11, 2, 22, 30), "entry", "regime_entry", 999_000.0, 1_000_000.0),
        _row(12, datetime(2026, 11, 9, 22, 30), "entry", "regime_entry", 949_000.0, 950_000.0),
        _row(13, datetime(2026, 11, 12, 22, 30), "exit", "regime_flip", 1_045_000.0),
    ]  # fmt: skip
    with caplog.at_level(logging.WARNING):
        df = build_regime_leverage_round_trips(list(reversed(rows)))

    assert len(df) == 2

    first = df.iloc[0]
    assert first["entry_date"] == "2026-11-03"
    assert first["equity_at_entry_jpy"] == pytest.approx(1_000_000.0)
    for column in ("exit_date", "exit_reason", "equity_after_exit_jpy", "return_rate"):
        assert pd.isna(first[column])
    assert first["holding_days"] is None

    second = df.iloc[1]
    assert second["entry_date"] == "2026-11-10"
    assert second["exit_date"] == "2026-11-13"
    assert second["exit_reason"] == "regime_flip"
    assert second["equity_at_entry_jpy"] == pytest.approx(950_000.0)
    assert second["equity_after_exit_jpy"] == pytest.approx(1_045_000.0)
    assert second["return_rate"] == pytest.approx(1_045_000.0 / 950_000.0 - 1.0)
    assert second["holding_days"] == 3

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "id=11" in warnings[0].getMessage()


def test_round_trip_with_zero_entry_equity_has_no_return_but_counts_days():
    rows = [
        _row(1, datetime(2026, 11, 2, 22, 30), "entry", "regime_entry", 0.0, 0.0),
        _row(2, datetime(2026, 11, 6, 22, 30), "exit", "regime_flip", 100_000.0),
    ]
    df = build_regime_leverage_round_trips(rows)

    assert len(df) == 1
    trip = df.iloc[0]
    assert trip["equity_at_entry_jpy"] == 0.0
    assert trip["equity_after_exit_jpy"] == pytest.approx(100_000.0)
    assert pd.isna(trip["return_rate"])
    assert trip["holding_days"] == 4


def test_summary_with_series_starting_at_zero_has_no_total_return():
    df = build_regime_leverage_summary(
        _series([0.0, 100.0, 80.0]), _empty_trips(), None, None, None
    )

    record = df.iloc[0]
    assert record["equity_first_jpy"] == 0.0
    assert record["total_return"] is None
    assert record["peak_date"] == "2026-11-04"
    assert record["current_drawdown"] == pytest.approx(1.0 - 80.0 / 100.0)


def test_summary_with_non_positive_series_has_no_total_return_nor_drawdown():
    df = build_regime_leverage_summary(
        _series([0.0, -50.0, -20.0]), _empty_trips(), None, None, None
    )

    record = df.iloc[0]
    assert record["equity_first_jpy"] == 0.0
    assert record["equity_last_jpy"] == -20.0
    assert record["total_return"] is None
    assert record["peak_date"] == "2026-11-03"
    assert record["current_drawdown"] is None
    assert record["round_trips"] == 0
    assert record["closed_trips"] == 0
    assert record["wins"] == 0
