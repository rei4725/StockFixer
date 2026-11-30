import numpy as np
import pandas as pd
from sfr.index_trend import metrics, position, sig_ma200, sig_mom12, strat_returns


def _c(n=600, seed=0):
    idx = pd.bdate_range("2000-01-03", periods=n)
    r = np.random.default_rng(seed).normal(0.0003, 0.01, n)
    return pd.Series(100 * np.exp(np.cumsum(r)), index=idx)


def test_always_in_equals_buy_and_hold():
    c = _c()
    cash = pd.Series(0.0, index=c.index)
    ret = strat_returns(c, pd.Series(1.0, index=c.index), cash, 10.0)
    assert np.allclose(ret.dropna(), c.pct_change().dropna())


def test_two_x_pays_borrowing():
    c = _c()
    cash = pd.Series(0.0002, index=c.index)
    ret = strat_returns(c, pd.Series(2.0, index=c.index), cash, 0.0)
    r = c.pct_change()
    exp = 2 * r - (0.0002 + 0.01 / 252)
    assert np.allclose(ret.dropna(), exp.dropna())


def test_signal_cannot_see_future():
    # 合図を未来の値で作り変えても、lag の後の持ち高は過去分が変わらない
    c = _c()
    c2 = c.copy()
    c2.iloc[400:] *= 3
    p1, p2 = position(sig_ma200(c), 1.0), position(sig_ma200(c2), 1.0)
    assert p1.iloc[:402].equals(p2.iloc[:402])


def test_monthly_signal_set_at_month_end_only():
    c = _c(800)
    s = sig_mom12(c).dropna()
    changes = s.index[s.diff().fillna(0) != 0]
    month_ends = set(c.groupby(c.index.to_period("M")).tail(1).index)
    assert all(d in month_ends for d in changes)


def test_cost_charged_on_switch():
    c = pd.Series(100.0, index=pd.bdate_range("2000-01-03", periods=5))
    pos = pd.Series([1.0, 1.0, 0.0, 0.0, 1.0], index=c.index)
    ret = strat_returns(c, pos, pd.Series(0.0, index=c.index), 10.0)
    assert np.isclose(ret.iloc[2], -0.001) and np.isclose(ret.iloc[4], -0.001)


def test_maxdd():
    c = pd.Series(
        [100, 120, 60, 90, 130] + [130] * 300,
        dtype=float,
        index=pd.bdate_range("2000-01-03", periods=305),
    )
    m = metrics(c.pct_change())
    assert np.isclose(m["maxdd"], -0.5)
