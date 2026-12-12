"""index_strategies の simulate_allocation と drawdown_stats の枝を、手で計算した値で確かめる（#3109）。"""

import math

import pandas as pd
import pytest

from src.backtest.index_strategies import drawdown_stats, simulate_allocation


def _flat(n: int = 2) -> pd.Series:
    return pd.Series([0.0] * n, index=pd.bdate_range("2024-01-01", periods=n))


@pytest.mark.parametrize("rebalance_days", [0, -1])
def test_simulate_allocation_rejects_non_positive_rebalance_days(rebalance_days):
    s = _flat()
    with pytest.raises(ValueError, match="rebalance_days"):
        simulate_allocation(s, s, 0.5, rebalance_days)


def test_simulate_allocation_rejects_negative_ratio():
    s = _flat()
    with pytest.raises(ValueError, match="lev_ratio"):
        simulate_allocation(s, s, -0.1, 10)


def test_simulate_allocation_ratio_zero_follows_bond_only():
    idx = pd.bdate_range("2024-01-01", periods=2)
    lev = pd.Series([0.5, -0.5], index=idx)
    bond = pd.Series([0.01, 0.02], index=idx)
    eq = simulate_allocation(lev, bond, 0.0, 1)
    # レバレッジの分は0のまま: 1.01、1.01*1.02=1.0302
    assert eq.tolist() == pytest.approx([1.01, 1.0302])


def test_simulate_allocation_ratio_one_follows_leverage_only():
    idx = pd.bdate_range("2024-01-01", periods=2)
    lev = pd.Series([0.5, -0.5], index=idx)
    bond = pd.Series([0.01, 0.02], index=idx)
    eq = simulate_allocation(lev, bond, 1.0, 1)
    # 債券の分は0のまま: 1.5、1.5*0.5=0.75
    assert eq.tolist() == pytest.approx([1.5, 0.75])


def test_simulate_allocation_keeps_only_overlapping_days():
    d = pd.bdate_range("2024-01-01", periods=4)
    lev = pd.Series([0.1, 0.2, 0.3], index=d[:3])
    bond = pd.Series([0.0, 0.05, 0.0], index=d[1:])
    eq = simulate_allocation(lev, bond, 0.5, 100)
    # 重なるのは2日目と3日目だけ
    assert list(eq.index) == list(d[1:3])
    # 2日目: 0.5*1.2 + 0.5*1.0 = 1.1
    # 3日目: 0.6*1.3 + 0.5*1.05 = 0.78 + 0.525 = 1.305
    assert eq.tolist() == pytest.approx([1.1, 1.305])


def test_simulate_allocation_counts_nan_as_zero_return():
    idx = pd.bdate_range("2024-01-01", periods=3)
    lev = pd.Series([0.1, float("nan"), 0.1], index=idx)
    bond = pd.Series([0.0, 0.0, float("nan")], index=idx)
    eq = simulate_allocation(lev, bond, 0.5, 100)
    # 1日目: 0.55+0.5=1.05、2日目: レバの NaN を0として 1.05、3日目: 0.605+0.5=1.105
    assert len(eq) == 3
    assert eq.tolist() == pytest.approx([1.05, 1.05, 1.105])


def test_drawdown_stats_rejects_single_day_curve():
    eq = pd.Series([1.0], index=pd.to_datetime(["2024-01-01"]))
    with pytest.raises(ValueError):
        drawdown_stats(eq)


def test_drawdown_stats_same_calendar_day_has_zero_cagr():
    idx = pd.to_datetime(["2024-01-01", "2024-01-01"])
    stats = drawdown_stats(pd.Series([1.0, 1.5], index=idx))
    assert stats.cagr == 0.0
    assert stats.max_drawdown == 0.0
    assert stats.max_recovery_days == 0
    assert math.isinf(stats.calmar)


def test_drawdown_stats_recovery_closes_on_day_equal_to_peak():
    idx = pd.to_datetime(["2020-01-01", "2020-01-06", "2020-01-11", "2020-01-31"])
    stats = drawdown_stats(pd.Series([1.0, 0.9, 1.0, 1.2], index=idx))
    # 高値1.0と等しい 01-11 で閉じる: 10日（01-31 まで待てば30日になる）
    assert stats.max_recovery_days == 10
    assert stats.max_drawdown == pytest.approx(0.1)


def test_drawdown_stats_keeps_longer_of_short_then_long_drawdowns():
    idx = pd.to_datetime(["2020-01-01", "2020-01-03", "2020-01-06", "2020-01-10", "2020-03-01"])
    stats = drawdown_stats(pd.Series([1.0, 0.9, 1.1, 0.88, 1.2], index=idx))
    # 1回目: 01-01 → 01-06 の5日。2回目: 01-06 → 03-01 の 25+29+1=55日（2020年は閏年）
    assert stats.max_recovery_days == 55
    # 2回目の落ち込み 1-0.88/1.1=0.2 が大きい
    assert stats.max_drawdown == pytest.approx(0.2)


def test_drawdown_stats_keeps_longer_of_long_then_short_drawdowns():
    idx = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-03-01", "2020-03-02", "2020-03-05"])
    stats = drawdown_stats(pd.Series([1.0, 0.8, 1.0, 0.9, 1.1], index=idx))
    # 1回目: 01-01 → 03-01 の 31+29=60日。2回目: 03-01 → 03-05 の4日。長い方を残す
    assert stats.max_recovery_days == 60
    assert stats.max_drawdown == pytest.approx(0.2)
