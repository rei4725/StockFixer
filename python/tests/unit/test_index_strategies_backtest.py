"""指数の流れの2つの戦略のバックテストの計算を、小さな合成の値動きで確かめる（#2208）。"""

import pandas as pd
import pytest

from src.backtest.index_strategies import (
    buy_and_hold,
    drawdown_stats,
    regime_exposure,
    simulate_allocation,
    simulate_regime_leverage,
    synthetic_leveraged_returns,
)


def test_synthetic_leveraged_returns_triples_and_subtracts_cost():
    r = pd.Series([0.01, -0.02])
    out = synthetic_leveraged_returns(r, 3.0, annual_cost=0.252)
    assert out.tolist() == pytest.approx([0.03 - 0.001, -0.06 - 0.001])


def test_simulate_allocation_rebalances_back_to_ratio():
    idx = pd.bdate_range("2024-01-01", periods=3)
    lev = pd.Series([1.0, 0.0, 0.0], index=idx)  # 1日目に倍
    bond = pd.Series([0.0, 0.0, 0.0], index=idx)
    # 比率0.5・1日ごとに戻す: 1日目 0.5*2+0.5=1.5
    eq = simulate_allocation(lev, bond, 0.5, 1)
    assert eq.tolist() == pytest.approx([1.5, 1.5, 1.5])
    lev2 = pd.Series([1.0, 1.0, 0.0], index=idx)
    # 1日ごと: 1.5 → 0.75*2+0.75=2.25
    assert simulate_allocation(lev2, bond, 0.5, 1).iloc[1] == pytest.approx(2.25)
    # 戻さない（長い間隔）: 0.5*4+0.5=2.5
    assert simulate_allocation(lev2, bond, 0.5, 100).iloc[1] == pytest.approx(2.5)


def test_simulate_allocation_rejects_bad_ratio():
    idx = pd.bdate_range("2024-01-01", periods=2)
    s = pd.Series([0.0, 0.0], index=idx)
    with pytest.raises(ValueError):
        simulate_allocation(s, s, 1.5, 10)


def test_regime_exposure_switches_after_week_end_without_lookahead():
    # 月曜から2週。1週目は200日線の代わりの3日線より上、2週目の金曜に下へ割る
    idx = pd.bdate_range("2024-01-01", periods=10)
    close = pd.Series([10, 11, 12, 13, 14, 15, 16, 17, 18, 1], index=idx, dtype=float)
    exp = regime_exposure(close, ma_window=3)
    # 1週目の金曜（5日目）の判定で上 → 次の月曜から持つ。それまでは持たない
    assert exp.iloc[:5].tolist() == [0.0] * 5
    assert exp.iloc[5:].tolist() == [1.0] * 5
    # 2週目の金曜に割っても、その日の騰落には乗ったまま（判定はその日の引け）
    longer = pd.Series(list(close) + [1.0, 1.0], index=pd.bdate_range("2024-01-01", periods=12))
    exp2 = regime_exposure(longer, ma_window=3)
    assert exp2.iloc[10:].tolist() == [0.0, 0.0]


def test_simulate_regime_leverage_applies_leverage_only_when_held():
    idx = pd.bdate_range("2024-01-01", periods=7)
    close = pd.Series([10, 11, 12, 13, 14, 15.4, 15.4], index=idx, dtype=float)
    eq = simulate_regime_leverage(close, leverage=2.0, ma_window=3)
    # 持つのは6日目から。6日目の騰落 +10% を2倍にして +20%
    assert eq.iloc[4] == pytest.approx(1.0)
    assert eq.iloc[5] == pytest.approx(1.2)
    assert eq.iloc[6] == pytest.approx(1.2)


def test_simulate_regime_leverage_charges_borrow_interest():
    idx = pd.bdate_range("2024-01-01", periods=7)
    close = pd.Series([10, 11, 12, 13, 14, 14, 14], index=idx, dtype=float)
    eq = simulate_regime_leverage(close, leverage=2.0, annual_interest=0.252, ma_window=3)
    assert eq.iloc[6] == pytest.approx((1 - 0.001) ** 2)


def test_drawdown_stats_max_drawdown_and_recovery_days():
    idx = pd.to_datetime(["2020-01-01", "2020-01-11", "2020-01-21", "2021-01-01"])
    eq = pd.Series([1.0, 0.5, 1.0, 2.0], index=idx)
    stats = drawdown_stats(eq)
    assert stats.max_drawdown == pytest.approx(0.5)
    assert stats.max_recovery_days == 20
    years = 366 / 365.25
    assert stats.cagr == pytest.approx(2.0 ** (1 / years) - 1)
    assert stats.calmar == pytest.approx(stats.cagr / 0.5)


def test_drawdown_stats_counts_unrecovered_until_end():
    idx = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-03-01"])
    stats = drawdown_stats(pd.Series([1.0, 0.8, 0.9], index=idx))
    assert stats.max_drawdown == pytest.approx(0.2)
    assert stats.max_recovery_days == 60


def test_drawdown_stats_no_drawdown():
    idx = pd.bdate_range("2024-01-01", periods=3)
    stats = drawdown_stats(buy_and_hold(pd.Series([1.0, 2.0, 3.0], index=idx)))
    assert stats.max_drawdown == 0.0
    assert stats.max_recovery_days == 0
