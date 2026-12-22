from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from sfr.index_trend import metrics
from sfr.lab_config import Lines
from sfr.lab_judge import groups, judge, judge_neighbors, neighbors, pick, split_win_share, stats
from sfr.lab_sim import Combo

DD = -0.35


def _combos(n):
    return [Combo("ma200", "fixed", float(i), "day", 0.0) for i in range(n)]


def _frame(a):
    cols = pd.Index(_combos(a.shape[1]), tupleize_cols=False)
    return pd.DataFrame(a, index=pd.bdate_range("1990-01-01", periods=len(a)), columns=cols)


def _noise(seed, centered, n=8000, m=405):
    """落ち込みの浅い買い持ちに、腕の無い乱数を足した組。"""
    g = np.random.default_rng(seed)
    bh = g.normal(0.0004, 0.006, n)
    e = g.normal(0, 0.003, (n, m))
    if centered:
        e -= e.mean(axis=0)
    return _frame(bh[:, None] + e), pd.Series(bh)


def test_stats_match_metrics():
    r = _frame(np.random.default_rng(1).normal(0.0002, 0.01, (3000, 3)))
    s = stats(r)
    for c in r:
        m = metrics(r[c])
        assert s.cagr[c] == pytest.approx(m["cagr"]) and s.maxdd[c] == pytest.approx(m["maxdd"])


def test_stats_counts_loss_from_the_start():
    r = _frame(np.array([[-0.5], [0.1]] + [[0.0]] * 300))
    assert stats(r).maxdd.iloc[0] == pytest.approx(-0.5)


def test_pick_and_none():
    a, b, c = _combos(3)
    s = pd.DataFrame({"cagr": [0.09, 0.12, 0.10], "maxdd": [-0.2, -0.5, -0.3]}, index=[a, b, c])
    assert pick(s, DD) == c
    assert pick(s, -0.1) is None


def test_groups_same_result_once():
    r = _frame(np.random.default_rng(2).normal(0, 0.01, (300, 3)))
    r.iloc[:, 2] = r.iloc[:, 0]
    a, b, c = r.columns
    assert groups(r) == {a: a, b: b, c: a}


GRID = [
    Combo(t, k, lv, i, b)
    for t in ("ma200", "mom12")
    for k, lvs in (("fixed", (0.5, 1.0, 1.5)), ("vol", (0.1, 0.12)))
    for lv in lvs
    for i in ("day", "week", "month")
    for b in (0.0, 0.1, 0.25)
]


def test_neighbors_one_step_same_trend_and_kind():
    got = neighbors(Combo("ma200", "fixed", 1.0, "week", 0.0), GRID)
    assert got == {
        Combo("ma200", "fixed", 0.5, "week", 0.0),
        Combo("ma200", "fixed", 1.5, "week", 0.0),
        Combo("ma200", "fixed", 1.0, "day", 0.0),
        Combo("ma200", "fixed", 1.0, "month", 0.0),
        Combo("ma200", "fixed", 1.0, "week", 0.1),
    }


def test_judge_neighbors_ignores_duplicates():
    chosen = Combo("ma200", "fixed", 1.0, "week", 0.0)
    twin = Combo("ma200", "fixed", 1.0, "week", 0.1)
    low = Combo("ma200", "fixed", 0.5, "week", 0.0)
    high = Combo("ma200", "fixed", 1.5, "week", 0.0)
    s = pd.DataFrame(
        {"cagr": [0.10, 0.10, 0.095, 0.12], "maxdd": [-0.3, -0.3, -0.2, -0.45]},
        index=[chosen, twin, low, high],
    )
    same = {chosen: chosen, twin: chosen, low: low, high: high}
    assert judge_neighbors(chosen, s, same, DD, 0.01) == (1, 2)
    alone = {c: chosen for c in s.index}
    assert judge_neighbors(chosen, s, alone, DD, 0.01) == (0, 0)


def test_split_matches_plain_count():
    g = np.random.default_rng(3)
    bh = g.normal(0.0004, 0.01, 803)
    r = _frame(bh[:, None] * g.uniform(0.3, 1.2, 6) + g.normal(0, 0.003, (803, 6)))
    dd = -0.12
    n = 803 // 4
    wins = []
    for inside in combinations(range(4), 2):
        days = [np.arange(k * n, 803 if k == 3 else (k + 1) * n) for k in range(4)]
        i = np.concatenate([days[k] for k in inside])
        o = np.concatenate([days[k] for k in range(4) if k not in inside])
        best = pick(stats(r.iloc[i]), dd)
        j = r.columns.get_loc(best) if best is not None else None
        wins.append(j is not None and np.log1p(r.iloc[o, j]).sum() > np.log1p(bh[o]).sum())
    assert 0 < sum(wins) < 6
    # 分け方の全部より多く引こうとしたら、全部を1回ずつ使う
    got = split_win_share(r, pd.Series(bh), dd, blocks=4, draws=1000, seed=0)
    assert got == pytest.approx(np.mean(wins))


def test_split_without_candidate_is_loss():
    r = _frame(np.tile([[-0.05], [0.02]], (400, 1)))
    assert split_win_share(r, pd.Series(np.zeros(800)), DD) == 0.0


def test_no_skill_fails_split():
    for seed in range(20):
        r, bh = _noise(seed, centered=True)
        assert pick(stats(r), DD) is not None
        assert split_win_share(r, bh, DD, draws=300) < 0.8


def test_strong_prior_does_not_carry_a_weak_grid():
    # 前に試した強い組が候補に入っても、今回の組だけの割合が線に届かなければ落ちる
    r, bh = _noise(0, centered=True, m=20)
    strong = pd.DataFrame(
        {Combo("mom12", "fixed", 1.0, "day", 0.0): bh.to_numpy() + 0.0003}, index=r.index
    )
    bh.index = r.index
    lines = Lines(DD, 0.5, 0.01, 0.01, 0.8, 16, 200, 0)
    v = judge(lines, (r, bh), {"x": (r, bh)}, strong)
    assert v.split_pool_share >= 0.8 > v.split_share
    assert not v.lines[5]
