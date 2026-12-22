"""試験場の合否。線の意味は docs/superpowers/specs/2026-12-22-index-lab-design.md の「選び方と合格の線」。

1. 落ち込みの線を守る組のうち、年率が一番高い組を選ぶ
2. その年率が買い持ちより上
3. 隣の組の決めた割合以上が、線を守り、年率が近い
4. 選びに使っていない市場の全部で、落ち込みが買い持ちより浅く、年率が買い持ち − check_gap 以上
5. 期間をかたまりに分け、半分で 1 の選びを行い、残りの半分で買い持ちを上回った割合が split_share 以上。
   前に試した組があれば、今回の組だけの割合と、前の組も候補に入れた割合の両方が届くこと

腕の無い組（落ち込みの浅い買い持ちに乱数を足したもの 405本、38年分）を200回流すと、線2は200回とも通り、
線5を通ったのは2回（2026-12-22）。よく見えるだけの組を落とすのは、ほぼ線5の役である。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
from sfr.lab_config import Lines
from sfr.lab_sim import INTERVALS, Combo


def stats(rets: pd.DataFrame) -> pd.DataFrame:
    """組ごとの年率と最大の落ち込み（始めの元手からの落ち込みも数える）。"""
    log = np.cumsum(np.log1p(rets.to_numpy()), axis=0)
    peak = np.maximum(np.maximum.accumulate(log, axis=0), 0.0)
    return pd.DataFrame(
        {
            "cagr": np.expm1(log[-1] * 252 / len(log)),
            "maxdd": np.expm1((log - peak).min(axis=0)),
        },
        index=rets.columns,
    )


def groups(rets: pd.DataFrame) -> dict[Combo, Combo]:
    """日々の騰落が同じ組をまとめ、組 → 代表（並びの初めの組）を返す。"""
    a = np.round(rets.to_numpy(), 10) + 0.0  # -0.0 を 0.0 にそろえる
    seen: dict[bytes, Combo] = {}
    return {c: seen.setdefault(a[:, i].tobytes(), c) for i, c in enumerate(rets.columns)}


def pick(st: pd.DataFrame, dd_line: float) -> Combo | None:
    ok = st[st.maxdd > dd_line]
    return None if ok.empty else ok.index[int(ok.cagr.to_numpy().argmax())]


def neighbors(combo: Combo, combos) -> set[Combo]:
    """倍率・間隔・間引きのどれか1つを1段ずらした組。流れの種類と、固定・目標はまたがない。"""
    pool = {c for c in combos if (c.trend, c.kind) == (combo.trend, combo.kind)}
    axes = {
        "level": sorted({c.level for c in pool}),
        "interval": [i for i in INTERVALS if i in {c.interval for c in pool}],
        "band": sorted({c.band for c in pool}),
    }

    def steps(c: Combo) -> list[int]:
        return [abs(v.index(getattr(c, a)) - v.index(getattr(combo, a))) for a, v in axes.items()]

    return {c for c in pool if sum(steps(c)) == 1}


def judge_neighbors(
    chosen: Combo, st: pd.DataFrame, same: Mapping[Combo, Combo], dd_line: float, gap: float
) -> tuple[int, int]:
    """（線を守り年率が近い隣の数, 隣の数）。同じ結果の組は1つに数え、選んだ組と同じものは数えない。"""
    me = same[chosen]
    twins = [c for c in same if same[c] == me]
    near = {same[n] for t in twins for n in neighbors(t, same)} - {me}
    ok = [
        n
        for n in near
        if st.maxdd[n] > dd_line and abs(st.cagr[n] - st.cagr[chosen]) <= gap + 1e-12
    ]
    return len(ok), len(near)


def _block_parts(log: np.ndarray, blocks: int) -> tuple[np.ndarray, ...]:
    """かたまりごとの（和・途中の最高・途中の最低・中の落ち込み）。形は かたまり×組。"""
    size = len(log) // blocks
    if size < 2:
        raise ValueError("値動きが短く、かたまりに分けられない")
    parts = []
    for k in range(blocks):
        cum = np.cumsum(log[k * size : None if k == blocks - 1 else (k + 1) * size], axis=0)
        peak = np.maximum(np.maximum.accumulate(cum, axis=0), 0.0)
        parts.append((cum[-1], cum.max(axis=0), cum.min(axis=0), (cum - peak).min(axis=0)))
    total, high, low, inner = (np.array(x) for x in zip(*parts))
    return total, high, low, inner


def split_win_share(
    rets: pd.DataFrame,
    bh: pd.Series,
    dd_line: float,
    blocks: int = 16,
    draws: int = 1000,
    seed: int = 0,
) -> float:
    """半分で選び、残りの半分で買い持ちを上回った割合。選べる組が無い分け方は負けに数える。"""
    log = np.log1p(np.column_stack([rets.to_numpy(), bh.to_numpy()]))
    total, high, low, inner = _block_parts(log, blocks)
    ways = np.array(list(combinations(range(blocks), blocks // 2)))
    if draws < len(ways):
        ways = ways[np.random.default_rng(seed).choice(len(ways), draws, replace=False)]
    limit = np.log1p(dd_line)
    wins = 0
    for way in ways:
        cur, peak, dd = (np.zeros(log.shape[1]) for _ in range(3))
        for k in way:  # かたまりを時の順につなぎ、落ち込みを出す
            dd = np.minimum(dd, np.minimum(inner[k], cur + low[k] - peak))
            peak = np.maximum(peak, cur + high[k])
            cur = cur + total[k]
        score = np.where(dd[:-1] > limit, cur[:-1], -np.inf)
        best = int(score.argmax())
        outside = total.sum(axis=0) - cur
        wins += bool(np.isfinite(score[best]) and outside[best] > outside[-1])
    return wins / len(ways)


@dataclass(frozen=True)
class Check:
    symbol: str
    cagr: float
    maxdd: float
    bh_cagr: float
    bh_maxdd: float
    passed: bool


@dataclass(frozen=True)
class Verdict:
    chosen: Combo | None
    cagr: float = float("nan")
    maxdd: float = float("nan")
    bh_cagr: float = float("nan")
    bh_maxdd: float = float("nan")
    near_ok: int = 0
    near_all: int = 0
    split_share: float = 0.0  # 今回の組だけ
    split_pool_share: float = 0.0  # 前に試した組も候補に入れたとき
    checks: tuple[Check, ...] = ()
    lines: dict[int, bool] = field(default_factory=lambda: {i: False for i in range(1, 6)})

    @property
    def passed(self) -> bool:
        return all(self.lines.values())


def judge(
    lines: Lines,
    main: tuple[pd.DataFrame, pd.Series],
    checks: Mapping[str, tuple[pd.DataFrame, pd.Series]],
    prior: pd.DataFrame | None = None,
) -> Verdict:
    """合否を出す。

    main と checks の値は（組の日々の騰落, 買い持ちの日々の騰落）。prior は前に試した組の main の騰落で、
    線5の候補にだけ入れる。
    """
    rets, bh = main
    st, b = stats(rets), stats(bh.to_frame("bh")).loc["bh"]
    chosen = pick(st, lines.max_drawdown)
    if chosen is None:
        return Verdict(None, bh_cagr=b.cagr, bh_maxdd=b.maxdd)
    me = st.loc[[chosen]].iloc[0]
    ok, near = judge_neighbors(chosen, st, groups(rets), lines.max_drawdown, lines.neighbor_gap)
    done = []
    for symbol, (cr, cb) in checks.items():
        s, h = stats(cr[[chosen]]).iloc[0], stats(cb.to_frame("bh")).iloc[0]
        good = bool(s.maxdd > h.maxdd and s.cagr >= h.cagr - lines.check_gap)
        done.append(Check(symbol, s.cagr, s.maxdd, h.cagr, h.maxdd, good))

    def share_of(pool: pd.DataFrame) -> float:
        return split_win_share(
            pool, bh, lines.max_drawdown, lines.split_blocks, lines.split_draws, lines.split_seed
        )

    share = share_of(rets)
    pooled = share
    if prior is not None and not prior.empty:
        pooled = share_of(pd.concat([rets, prior], axis=1))
    return Verdict(
        chosen,
        me.cagr,
        me.maxdd,
        b.cagr,
        b.maxdd,
        ok,
        near,
        share,
        pooled,
        tuple(done),
        {
            1: True,
            2: bool(me.cagr > b.cagr),
            3: near > 0 and ok >= near * lines.neighbor_share,
            4: bool(done) and all(c.passed for c in done),
            5: min(share, pooled) >= lines.split_share,
        },
    )
