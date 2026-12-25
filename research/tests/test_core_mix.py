import numpy as np
import pandas as pd
import pytest
from sfr import core_mix as cm
from sfr import lab_sim
from sfr.lab_sim import Combo, Costs

FREE = cm.Terms(0.0, 0.0, 0.0)


def _px(n=1500, seed=0):
    idx = pd.bdate_range("2000-01-03", periods=n)
    r = np.random.default_rng(seed).normal(0.0003, [0.011, 0.006, 0.01], (n, 3))
    return pd.DataFrame(
        100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=[cm.STOCK, cm.BOND, cm.GOLD]
    )


def _cash(px, rate=0.0):
    return pd.Series(rate, index=px.index)


def _start(px, k=300):
    return f"{px.index[k]:%Y-%m-%d}"


@pytest.mark.parametrize("terms", [cm.Terms(1.0, 0.03, 0.0), cm.Terms(0.0, 0.03, 0.0)])
def test_core_part_matches_lab_sim(terms):
    px = _px()
    costs = Costs.paper(10_000_000) if terms.trade else Costs.flat(0.0, 0.03)
    combo = Combo("ma200", "vol", cm.TARGET_VOL, "month", 0.0)
    exp = lab_sim.simulate(px[cm.STOCK], [combo], costs)[combo]
    tgt = cm.part_targets(px)["守りの核"]
    got = cm.simulate(px, tgt, costs, _cash(px), terms, _start(px, 205))
    # 始めの持ち高が違うので、最初の売買がどちらも済んだ後を比べる
    np.testing.assert_allclose(got.iloc[260:], exp.iloc[260:], atol=1e-12)


def test_weights_add_up():
    px = _px()
    p = cm.part_targets(px)
    last = {k: v.iloc[-1] for k, v in p.items()}
    assert last["分散"].sum() == pytest.approx(1.0)
    vol = px.pct_change().tail(cm.VOL_WIN).std()
    assert (last["分散"] * vol).std() == pytest.approx(0.0, abs=1e-12)
    assert set(np.round(last["分散+流れ"] * 3, 9)) <= {0.0, 1.0}
    m = cm.mix(p, cm.PARTS).iloc[-1]
    assert m.sum() == pytest.approx(sum(v.sum() for v in last.values()) / 3)


def test_trend_uses_month_end_average_and_gold_is_cash_until_ready():
    px = _px()
    px.loc[px.index[:400], cm.GOLD] = np.nan
    t = cm.part_targets(px)["分散+流れ"]
    assert (t[cm.GOLD].iloc[:500] == 0).all()
    me = px[cm.BOND].groupby(px.index.to_period("M")).tail(1)
    d = me.index[20]
    assert t.loc[d, cm.BOND] * 3 == float(me[d] > me.iloc[11:21].mean())


def test_future_prices_do_not_change_past():
    px = _px()
    px2 = px.copy()
    px2.iloc[900:] *= [3.0, 0.5, 2.0]
    run = [
        cm.simulate(
            p,
            cm.mix(cm.part_targets(p), cm.PARTS),
            Costs.paper(1e7),
            _cash(p),
            cm.Terms(),
            _start(p),
        )
        for p in (px, px2)
    ]
    np.testing.assert_array_equal(run[0].iloc[:900], run[1].iloc[:900])


def test_trade_day_and_cash_and_borrow():
    idx = pd.bdate_range("2001-01-01", periods=60)
    close = pd.DataFrame({cm.STOCK: 100.0}, index=idx)
    jump = idx.get_loc(pd.Timestamp("2001-01-31"))
    close.iloc[jump + 1 :] = 110.0  # 判定の次の日の動きは取れない
    close.iloc[jump + 2 :] = 121.0  # その次の日から効く
    tgt = pd.DataFrame({cm.STOCK: 2.0}, index=idx)
    x = cm.simulate(
        close, tgt, Costs.flat(0.0, 0.0), _cash(close, 0.0002), cm.Terms(0, 0.0252, 0), "2001-01-15"
    )
    assert x.iloc[jump + 1] == pytest.approx(0.0002)
    assert x.iloc[jump + 2] == pytest.approx(0.2 - max(0.0001, 0.0002))


def test_missing_target_stops():
    px = _px()
    with pytest.raises(ValueError):
        cm.simulate(
            px,
            cm.mix(cm.part_targets(px), cm.PARTS),
            Costs.paper(1e7),
            _cash(px),
            FREE,
            _start(px, 30),
        )


def test_same_depth_finds_share():
    px = _px()
    r = px[cm.STOCK].pct_change().iloc[1:]
    cash = pd.Series(0.0001, index=r.index)
    depth = cm.cagr_dd(cm.diluted(r, cash, 0.6))[1]
    share, _, dd = cm.same_depth(r, cash, depth)
    assert share == pytest.approx(0.6, abs=1e-6) and dd == pytest.approx(depth)
    assert cm.same_depth(r, cash, -0.99)[0] == 1.0
