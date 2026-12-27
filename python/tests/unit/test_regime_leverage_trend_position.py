"""流れの表の持ち高の時価・倍率・差し引きの現金の3列（#3892）のテスト。DB には触らない。"""

from dataclasses import replace
from datetime import datetime
from typing import Optional

import pandas as pd
import pytest
from tests.unit.test_regime_leverage_trend_split import (
    _factor_with_split_on_nov_20,
    _rows_across_split,
)

from src.reporting.regime_leverage_trend import (
    build_regime_leverage_equity_series,
    build_regime_leverage_shares_series,
    build_regime_leverage_trend,
)
from src.trading.regime_leverage_strategy.types import RegimeLeverageSnapshot

_POSITION_COLUMNS = ["position_value_jpy", "leverage", "net_cash_jpy"]


def _row(
    row_id: int,
    shares: float,
    equity_now: float,
    spy_price: Optional[float] = 600.0,
    usdjpy: Optional[float] = 150.0,
    stop_price: Optional[float] = None,
) -> RegimeLeverageSnapshot:
    return RegimeLeverageSnapshot(
        id=row_id,
        executed_at=datetime(2026, 11, 16 + row_id, 22, 30),
        action="noop",
        reason="daily_noop",
        spy_price_usd=spy_price,  # type: ignore[arg-type]
        usdjpy_rate=usdjpy,  # type: ignore[arg-type]
        shares=shares,
        entry_date=None,
        entry_price_jpy=None,
        entry_commission_jpy=None,
        equity_at_entry_jpy=None,
        stop_price_jpy=stop_price,
        equity_now_jpy=equity_now,
        maintenance_ratio=None,
    )


def test_three_columns_follow_stop_cushion():
    df = build_regime_leverage_trend([_row(1, 16.0, 1_000_000.0)])

    columns = list(df.columns)
    assert columns[-4:] == ["stop_cushion"] + _POSITION_COLUMNS


def test_held_row_position_leverage_and_cash():
    # 損切りの線の無い行でも出す
    day = build_regime_leverage_trend([_row(1, 16.0, 1_000_000.0)]).iloc[0]

    # 16 × 600 × 150 = 1,440,000、1,440,000 / 1,000,000 = 1.44、1,000,000 - 1,440,000
    assert day["position_value_jpy"] == pytest.approx(1_440_000.0)
    assert day["leverage"] == pytest.approx(1.44)
    assert day["net_cash_jpy"] == pytest.approx(-440_000.0)


def test_flat_row_is_zero_zero_equity_even_without_prices():
    df = build_regime_leverage_trend(
        [_row(1, 0.0, 1_000_000.0), _row(2, 0.0, 1_000_000.0, None, None)]
    )

    for _, day in df.iterrows():
        assert day["position_value_jpy"] == pytest.approx(0.0)
        assert day["leverage"] == pytest.approx(0.0)
        assert day["net_cash_jpy"] == pytest.approx(1_000_000.0)


def test_flat_row_with_no_equity_leaves_leverage_empty():
    day = build_regime_leverage_trend([_row(1, 0.0, 0.0)]).iloc[0]

    assert day["position_value_jpy"] == pytest.approx(0.0)
    assert pd.isna(day["leverage"])
    assert day["net_cash_jpy"] == pytest.approx(0.0)


def test_held_row_without_price_or_rate_is_empty():
    df = build_regime_leverage_trend(
        [_row(1, 16.0, 1_000_000.0, spy_price=None), _row(2, 16.0, 1_000_000.0, usdjpy=None)]
    )

    for _, day in df.iterrows():
        for column in _POSITION_COLUMNS:
            assert pd.isna(day[column])


def test_split_keeps_leverage_across_split():
    df = build_regime_leverage_trend(
        _rows_across_split(), split_factor=_factor_with_split_on_nov_20
    )

    before, after = df.iloc[1], df.iloc[2]
    # 分割の前: 16 × 600 × 150、後: 32 × 300 × 150。どちらも 1,440,000
    assert before["leverage"] == pytest.approx(1.44)
    assert after["leverage"] == pytest.approx(before["leverage"])
    assert after["position_value_jpy"] == pytest.approx(1_440_000.0)


def test_split_ratio_unknown_leaves_three_columns_empty():
    df = build_regime_leverage_trend(_rows_across_split(), split_factor=lambda since: None)

    for _, day in df.iterrows():
        for column in _POSITION_COLUMNS:
            assert pd.isna(day[column])


def test_split_ratio_applies_without_stop_line():
    rows = [replace(r, stop_price_jpy=None) for r in _rows_across_split()]
    df = build_regime_leverage_trend(rows, split_factor=_factor_with_split_on_nov_20)

    assert df.iloc[2]["position_value_jpy"] == pytest.approx(1_440_000.0)


def test_series_do_not_change():
    rows = _rows_across_split()
    equity = build_regime_leverage_equity_series(rows)
    shares = build_regime_leverage_shares_series(rows)

    assert equity.tolist() == pytest.approx([1_000_000.0] * 3)
    assert shares.tolist() == pytest.approx([16.0] * 3)
