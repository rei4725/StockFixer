"""指数の流れの戦略のバックテストの売買の費用（#3165）。

持つ量（持つかどうか×倍率）が前の日から変わった日に、変わった量の絶対値×片道の率を
その日の騰落から引く。率0では前と同じ曲線になる。
"""

import numpy as np
import pandas as pd
import pytest
from tests.unit.test_index_strategies_stage import _fake_fetch

from src.backtest.index_strategies import (
    regime_exposure,
    simulate_regime_leverage,
    vol_target_multiplier,
)
from src.backtest.index_strategies_report import (
    IndexStrategyParams,
    build_index_strategies_report,
    regime_variant_sweep,
)


def _old_curve(close, leverage, annual_interest, ma_window, daily, target_vol):
    """費用を足す前の simulate_regime_leverage と同じ式。"""
    returns = close.pct_change().fillna(0.0)
    exposure = regime_exposure(close, ma_window, daily)
    if target_vol is None:
        lev = pd.Series(leverage, index=close.index, dtype=float)
    else:
        lev = vol_target_multiplier(close, target_vol).shift(1).fillna(0.0)
    borrow = (lev - 1.0).clip(lower=0.0) * annual_interest / 252
    return (1 + exposure * (returns * lev - borrow)).cumprod()


def _wavy_close(days: int = 300) -> pd.Series:
    index = pd.bdate_range("2020-01-01", periods=days)
    rng = np.random.default_rng(3)
    trend = 0.3 * np.sin(np.linspace(0, 12, days))
    return pd.Series(100 * np.exp(trend + rng.normal(0, 0.01, days).cumsum()), index=index)


@pytest.mark.parametrize("daily", [False, True])
@pytest.mark.parametrize("target_vol", [None, 0.18])
def test_zero_cost_matches_the_old_curve(daily, target_vol):
    close = _wavy_close()
    new = simulate_regime_leverage(
        close, 2.0, 0.03, ma_window=20, daily=daily, target_vol=target_vol, one_way_cost=0.0
    )
    old = _old_curve(close, 2.0, 0.03, 20, daily, target_vol)
    pd.testing.assert_series_equal(new, old, check_names=False)


def test_one_round_trip_charges_amount_times_rate_on_entry_and_exit_days():
    # 3日線・日の判定。上: 3,4,5 日目の終値。持つのは 4,5,6 日目（入る日4・出る日7）
    index = pd.bdate_range("2024-01-01", periods=9)
    close = pd.Series([100, 100, 100, 103, 106, 109, 90, 85, 80], index=index, dtype=float)
    rate = 0.01

    eq = simulate_regime_leverage(close, 2.0, ma_window=3, daily=True, one_way_cost=rate)

    # 手で追った値: 入る日と出る日に、量2.0×率0.01=0.02 を引く
    day4 = 1 + 2.0 * (106 / 103 - 1) - 0.02
    day5 = day4 * (1 + 2.0 * (109 / 106 - 1))
    day6 = day5 * (1 + 2.0 * (90 / 109 - 1))
    day7 = day6 * (1 - 0.02)
    expected = [1.0, 1.0, 1.0, 1.0, day4, day5, day6, day7, day7]
    assert eq.tolist() == pytest.approx(expected)


def test_vol_target_charges_only_the_changed_amount():
    close = _wavy_close()
    rate = 0.002
    free = simulate_regime_leverage(close, 2.0, ma_window=20, daily=True, target_vol=0.18)
    paid = simulate_regime_leverage(
        close, 2.0, ma_window=20, daily=True, target_vol=0.18, one_way_cost=rate
    )
    position = regime_exposure(close, 20, daily=True) * (
        vol_target_multiplier(close, 0.18).shift(1).fillna(0.0)
    )
    change = (position - position.shift(1, fill_value=0.0)).abs()
    # 量が 0 と 1 のほかの値で変わる日がある（荒さの倍率の建て直し）
    held_both_days = (position > 0) & (position.shift(1, fill_value=0.0) > 0)
    assert (change[held_both_days] > 0).any()

    free_daily = free / free.shift(1, fill_value=1.0) - 1
    paid_daily = paid / paid.shift(1, fill_value=1.0) - 1
    pd.testing.assert_series_equal(
        paid_daily, free_daily - change * rate, check_names=False, atol=1e-12, rtol=0
    )


def test_variant_sweep_rows_have_trades_and_rate():
    close = _wavy_close()
    rows = regime_variant_sweep(close, 0.03, one_way_cost=0.0043)

    for row in rows:
        assert row["one_way_cost"] == 0.0043
        assert isinstance(row["trades"], int) and row["trades"] >= 0
    fixed = {(r["leverage"], r["speed"]): r["trades"] for r in rows if r["sizing"] == "fixed"}
    assert fixed[(1.0, "daily")] >= fixed[(1.0, "weekly")] > 0
    vt_daily = [r["trades"] for r in rows if r["sizing"] == "vol_target" and r["speed"] == "daily"]
    assert min(vt_daily) > fixed[(1.0, "daily")]


def test_report_uses_params_one_way_cost():
    params = IndexStrategyParams(one_way_cost=0.0043)
    report = build_index_strategies_report(_fake_fetch, "1999-03-10", "2026-12-06", params)

    assert report["params"]["one_way_cost"] == 0.0043
    assert all(r["one_way_cost"] == 0.0043 for r in report["regime_variant_sweep"])
    free = build_index_strategies_report(
        _fake_fetch, "1999-03-10", "2026-12-06", IndexStrategyParams(one_way_cost=0.0)
    )
    assert report["strategies"]["regime"]["cagr"] < free["strategies"]["regime"]["cagr"]
    for paid_row, free_row in zip(report["regime_leverage_sweep"], free["regime_leverage_sweep"]):
        assert paid_row["regime"]["cagr"] <= free_row["regime"]["cagr"]


def test_report_charges_atr_stop_with_same_one_way_cost():
    # 損切りつきの形も、regime と同じ params.one_way_cost で費用を引く（#3187）
    paid = build_index_strategies_report(
        _fake_fetch, "1999-03-10", "2026-12-06", IndexStrategyParams(one_way_cost=0.0043)
    )
    free = build_index_strategies_report(
        _fake_fetch, "1999-03-10", "2026-12-06", IndexStrategyParams(one_way_cost=0.0)
    )

    assert (
        paid["strategies"]["regime_atr_stop"]["cagr"]
        < free["strategies"]["regime_atr_stop"]["cagr"]
    )
    for paid_row, free_row in zip(paid["regime_leverage_sweep"], free["regime_leverage_sweep"]):
        assert paid_row["regime_atr_stop"]["cagr"] < free_row["regime_atr_stop"]["cagr"]
