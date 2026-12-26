import numpy as np
import pandas as pd
import pytest
from sfr import index_trend as it
from sfr import vol_target as vt
from sfr.lab_sim import Combo, Costs, first_ready, simulate, targets

FREE = Costs.flat(0.0, 0.0)


def _c(n=900, seed=0, vol=0.01):
    idx = pd.bdate_range("2000-01-03", periods=n)
    r = np.random.default_rng(seed).normal(0.0003, vol, n)
    return pd.Series(100 * np.exp(np.cumsum(r)), index=idx)


@pytest.mark.parametrize("target", [0.08, 0.20])
def test_reproduces_vol_target(target):
    c = _c()
    cash = pd.Series(0.0001, index=c.index)
    combo = Combo("ma200", "vol", target, "day", 0.0)
    got = simulate(
        c, [combo], Costs.flat(0.0005, 0.01, borrow_over_cash=True), cash, hold_shares=False
    )[combo]
    exp = it.strat_returns(c, vt.sizing(c, target, True).shift(it.LAG), cash, 5.0)
    exp = exp.loc[first_ready(c, [combo]) :].iloc[1:]
    assert len(exp) > 600
    np.testing.assert_allclose(got.loc[exp.index], exp, atol=1e-12)


@pytest.mark.parametrize("trend", ["ma10m", "mom12"])
def test_monthly_trends_match_index_trend(trend):
    c = _c()
    combo = Combo(trend, "fixed", 1.0, "day", 0.0)
    got = simulate(c, [combo], FREE, hold_shares=False)[combo]
    exp = it.strat_returns(c, it.position(it.SIGNALS[trend](c), 1.0), 0.0 * c, 0.0)
    exp = exp.loc[first_ready(c, [combo]) :]
    np.testing.assert_allclose(got.loc[exp.index], exp, atol=1e-12)


def test_trend_avg3_holds_mean_of_three():
    c = _c()
    combo = Combo("trend_avg3", "fixed", 1.0, "day", 0.0)
    got = simulate(c, [combo], FREE, hold_shares=False)[combo]
    pos = sum(it.SIGNALS[t](c) for t in ("ma200", "ma10m", "mom12")) / 3
    exp = it.strat_returns(c, it.position(pos, 1.0), 0.0 * c, 0.0)
    exp = exp.loc[first_ready(c, [combo]) :]
    assert len(exp) > 300
    np.testing.assert_allclose(got.loc[exp.index], exp, atol=1e-12)


def test_future_prices_do_not_change_past():
    c = _c()
    c2 = c.copy()
    c2.iloc[600:] *= 3
    combos = [
        Combo(t, k, lv, i, b)
        for t in ("ma200", "ma10m", "mom12")
        for k, lv in (("fixed", 1.5), ("vol", 0.12))
        for i in ("day", "week", "month")
        for b in (0.0, 0.1)
    ]
    a = simulate(c, combos, Costs.paper(1_000_000))
    b = simulate(c2, combos, Costs.paper(1_000_000))
    pd.testing.assert_frame_equal(a.iloc[:600], b.iloc[:600])
    # 日 601 に効く売買は日 599 の判定。売買の量は約定の日の値で変わるが、するかどうかは変わらない
    ta, tb = a.attrs["turnover"], b.attrs["turnover"]
    pd.testing.assert_frame_equal(ta.iloc[:601], tb.iloc[:601])
    pd.testing.assert_frame_equal(ta.iloc[601:602] > 0, tb.iloc[601:602] > 0)


def _step(up=260, level=101.0, n=300):
    """ずっと 100、日 up から level。200日線の上に出るのは日 up の引け。"""
    v = np.full(n, 100.0)
    v[up:] = level
    return pd.Series(v, index=pd.bdate_range("2000-01-03", periods=n))


def test_commission_cap_and_lag_by_hand():
    c = _step()
    combo = Combo("ma200", "fixed", 1.0, "day", 0.0)
    small = simulate(c, [combo], Costs.paper(1_000_000))[combo]
    big = simulate(c, [combo], Costs.paper(10_000_000))[combo]
    tiny = simulate(c, [combo], Costs.paper(100_000))[combo]
    assert (small.iloc[:262] == 0).all()  # 日 260 で判定、261 で買い、262 の騰落から効く
    assert small.iloc[262] == pytest.approx(-(0.001 + 16.5 / 6250))
    assert big.iloc[262] == pytest.approx(-(0.001 + 16.5 / 62500))
    assert tiny.iloc[262] == pytest.approx(-0.0043)  # 625ドルなら上限に届かない
    assert (small.iloc[263:] == 0).all()


def test_lag_one_acts_a_day_earlier():
    c = _step()
    combo = Combo("ma200", "fixed", 1.0, "day", 0.0)
    r = simulate(c, [combo], Costs.flat(0.001, 0.0), lag=1)[combo]
    assert r.iloc[261] == pytest.approx(-0.001)


def test_shares_drift_then_band():
    # 0.5倍で買った後に値が2倍になると、比率は 2/3 にずれる
    c = _step()
    c.iloc[270:] = 202.0
    free = Combo("ma200", "fixed", 0.5, "day", 0.25)
    tight = Combo("ma200", "fixed", 0.5, "day", 0.10)
    to = simulate(c, [free, tight], FREE).attrs["turnover"]
    assert to[free].iloc[263:].sum() == 0  # ずれ 1/6 < 0.25
    assert to[tight].iloc[272] == pytest.approx(2 / 3 - 0.5)  # 1/6 >= 0.10
    assert to[tight].iloc[273:].sum() == 0


def test_trend_off_sells_even_inside_band():
    c = _step()
    c.iloc[280:] = 50.0
    combo = Combo("ma200", "fixed", 0.25, "day", 0.25)
    to = simulate(c, [combo], FREE).attrs["turnover"][combo]
    held = 0.25 * (50 / 101) / (1 - 0.25 * (1 - 50 / 101))
    assert held < 0.25
    assert to.iloc[282] == pytest.approx(held)


def test_borrow_is_charged_only_above_one():
    c = _step()
    combo = Combo("ma200", "fixed", 2.0, "day", 0.0)
    r = simulate(c, [combo], Costs.flat(0.0, 0.03))[combo]
    assert r.iloc[262] == pytest.approx(-0.03 / 252)


def test_week_and_month_decide_only_at_ends():
    c = _c()
    combos = [Combo("ma200", "vol", 0.12, i, 0.0) for i in ("week", "month")]
    _, decide = targets(c, combos)
    week, month = (c.index[decide[:, i]] for i in range(2))
    assert set(week[:-1].dayofweek) == {4}
    assert all(d.month != (d + pd.offsets.BDay(1)).month for d in month[:-1])


@pytest.mark.parametrize("hold_shares", [True, False])
def test_weekly_decision_holds_until_next_week(hold_shares):
    c = _c()
    combo = Combo("ma200", "fixed", 1.0, "week", 0.0)
    got = simulate(c, [combo], Costs.flat(0.001, 0.0), hold_shares=hold_shares)[combo]
    sig = it.sig_ma200(c)
    weekly = sig.where(pd.Series(c.index.dayofweek == 4, index=c.index)).ffill()
    exp = it.strat_returns(c, weekly.shift(2), 0.0 * c, 10.0).iloc[220:]
    np.testing.assert_allclose(got.loc[exp.index], exp, atol=1e-12)
