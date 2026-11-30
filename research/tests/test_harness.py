import numpy as np
import pandas as pd
from sfr.harness import _nw_t, daily_ic, forward_excess, long_short


def _close(n_days=300, n_sym=80, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n_days)
    r = rng.normal(0, 0.02, (n_days, n_sym))
    return pd.DataFrame(
        100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=[f"S{i}" for i in range(n_sym)]
    )


def test_perfect_signal_has_ic_one_and_random_near_zero():
    c = _close()
    tgt = forward_excess(c, 5)
    assert daily_ic(tgt, tgt).mean() > 0.999
    noise = pd.DataFrame(
        np.random.default_rng(1).normal(size=c.shape), index=c.index, columns=c.columns
    )
    assert abs(daily_ic(noise, tgt).mean()) < 0.03


def test_past_only_signal_cannot_see_future():
    c = _close()
    past = -(c / c.shift(1) - 1)  # 過去だけ。乱歩なので未来とは無関係のはず
    assert abs(daily_ic(past, forward_excess(c, 1)).mean()) < 0.03


def test_split_like_jump_removed_from_target():
    c = _close()
    c.iloc[150:, 0] /= 2  # 分割の調整漏れ
    tgt = forward_excess(c, 5)
    assert tgt.iloc[145:150, 0].isna().all()
    assert tgt.iloc[150:, 0].notna().any()


def test_excess_is_cross_sectionally_centered():
    tgt = forward_excess(_close(), 5)
    assert tgt.mean(axis=1).abs().max() < 1e-12


def test_long_short_costs_reduce_return():
    c = _close()
    tgt = forward_excess(c, 5)
    free = long_short(tgt, tgt, 5, 0.0).mean()
    paid = long_short(tgt, tgt, 5, 50.0).mean()
    assert free > paid > 0


def test_nw_t_matches_plain_t_without_autocorrelation():
    x = pd.Series(np.random.default_rng(2).normal(0.1, 1, 5000))
    plain = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))
    assert abs(_nw_t(x, 0) - plain) < 1e-9


def test_dev_target_never_uses_holdout_prices(monkeypatch):
    import sfr.harness as H

    c = _close(n_days=300)
    cut = c.index[200]
    monkeypatch.setattr(H, "HOLDOUT_START", cut)
    poisoned = c.copy()
    poisoned.loc[cut:] *= 1000  # holdout の値段を壊しても dev の結果は変わらないはず
    sig = {"jp": -(c / c.shift(1) - 1)}
    a = H.evaluate("x", sig, 5, close={"jp": c})
    b = H.evaluate("x", sig, 5, close={"jp": poisoned})
    assert a["ic"].iloc[0] == b["ic"].iloc[0]
