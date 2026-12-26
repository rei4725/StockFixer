"""試験場の計算: 組（流れ・倍率・間隔・間引き）から日々の騰落を出す。

決まり（docs/superpowers/specs/2026-12-22-index-lab-design.md）:
- 引け t で判定 → 引け t+1 で売買 → t+2 の騰落から効く（lag=2。index_trend と同じ）
- 株数で持つ。比率は値動きでずれるのに任せ、判定の日に、目標との差が間引きの幅以上なら目標まで売買する。
  目標が 0（流れが下）なら、差が幅より小さくても売る。hold_shares=False は「いつも決めた倍率に保つ」数え方
- 費用は売買した量（元手に対する割合）に掛け、効き始める日の騰落から引く。元手は期間の途中で増やさない
- 借りた分（倍率−1）に年の利を払う。余った現金には cash（日割り）が付く
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sfr import index_trend as it
from sfr.vol_target import realized_vol

CAP = 2.0
EPS = 1e-12
INTERVALS = ("day", "week", "month")


@dataclass(frozen=True, order=True)
class Combo:
    trend: str
    kind: str  # "fixed"（決めた倍率）か "vol"（目標の荒さ / 荒さ、上限 CAP）
    level: float
    interval: str
    band: float

    def label(self) -> str:
        size = f"{self.level:.2f}倍" if self.kind == "fixed" else f"荒さ{self.level:.2f}"
        return f"{self.trend}/{size}/{self.interval}/間引き{self.band:.2f}"


@dataclass(frozen=True)
class Costs:
    slippage: float
    commission_rate: float
    commission_cap_usd: float
    capital_usd: float
    borrow_annual: float
    borrow_over_cash: bool = False  # True なら借りる利は 現金の利回り + borrow_annual

    @classmethod
    def paper(cls, capital_jpy: float, usd_jpy: float = 160.0) -> Costs:
        """紙の口座と同じ費用（スリッページ 0.10%、手数料 min(0.33%, 16.5ドル)、借り年3%）。"""
        return cls(0.001, 0.0033, 16.5, capital_jpy / usd_jpy, 0.03)

    @classmethod
    def flat(cls, rate: float, borrow_annual: float, borrow_over_cash: bool = False) -> Costs:
        return cls(rate, 0.0, 0.0, 1.0, borrow_annual, borrow_over_cash)

    def of(self, traded: np.ndarray) -> np.ndarray:
        """売買した量（元手に対する割合）から、元手に対する費用の割合を返す。"""
        cap = self.commission_cap_usd / self.capital_usd
        return traded * self.slippage + np.minimum(traded * self.commission_rate, cap)


def decision_days(index: pd.DatetimeIndex, interval: str) -> np.ndarray:
    if interval == "day":
        return np.ones(len(index), dtype=bool)
    if interval not in INTERVALS:
        raise ValueError(f"知らない間隔: {interval}")
    key = index.to_series().dt.to_period({"week": "W-FRI", "month": "M"}[interval])
    return (key != key.shift(-1)).to_numpy()


def targets(close: pd.Series, combos: list[Combo]) -> tuple[np.ndarray, np.ndarray]:
    """引け t までの値で決めた目標の倍率と、判定の日か（どちらも 日×組。まだ遅らせていない）。"""
    vol = realized_vol(close)
    trend = {t: it.LAB_SIGNALS[t](close) for t in {c.trend for c in combos}}
    days = {i: decision_days(close.index, i) for i in {c.interval for c in combos}}
    size = {
        (k, lv): (pd.Series(lv, index=close.index) if k == "fixed" else (lv / vol).clip(upper=CAP))
        for k, lv in {(c.kind, c.level) for c in combos}
    }
    tgt = np.column_stack([(trend[c.trend] * size[c.kind, c.level]).to_numpy() for c in combos])
    decide = np.column_stack([days[c.interval] for c in combos])
    return tgt, decide


def first_ready(close: pd.Series, combos: list[Combo], lag: int = it.LAG) -> pd.Timestamp:
    """全部の組の目標がそろい、持ち高に効き始める最初の日。"""
    tgt, _ = targets(close, combos)
    ok = np.isfinite(tgt).all(axis=1)
    if not ok.any():
        raise ValueError("値動きが短く、合図が全部はそろわない")
    return close.index[int(ok.argmax()) + lag]


def simulate(
    close: pd.Series,
    combos: list[Combo],
    costs: Costs,
    cash: pd.Series | None = None,
    lag: int = it.LAG,
    hold_shares: bool = True,
) -> pd.DataFrame:
    """日々の騰落（日×組）。attrs["turnover"] に、効き始めた日ごとの売買の量（日×組）。"""
    if lag not in (1, 2):
        raise ValueError(f"lag は 1 か 2（{lag}）")
    tgt, decide = targets(close, combos)
    if not hold_shares:  # 最後に判定した倍率に、毎日戻す
        tgt = pd.DataFrame(tgt).where(decide).ffill().to_numpy()
        decide = np.ones_like(decide)
    decide &= np.isfinite(tgt)
    band = np.array([c.band if hold_shares else 0.0 for c in combos])
    r = close.pct_change(fill_method=None).fillna(0.0).to_numpy()
    cash_d = np.zeros(len(r)) if cash is None else cash.reindex(close.index).fillna(0.0).to_numpy()
    borrow = costs.borrow_annual / 252 + (cash_d if costs.borrow_over_cash else 0.0)
    borrow = np.broadcast_to(borrow, r.shape)

    n, m = tgt.shape
    rets, turn = np.zeros((n, m)), np.zeros((n, m))
    w, traded = np.zeros(m), np.zeros(m)  # 日 d の騰落の間の比率と、その前の引けで売買した量
    order, order_to = np.zeros(m, dtype=bool), np.zeros(m)  # 前の日の判定（lag=2 のとき）

    for d in range(n):
        turn[d] = traded
        gross = w * r[d] + np.clip(1 - w, 0, None) * cash_d[d] - np.clip(w - 1, 0, None) * borrow[d]
        rets[d] = gross - costs.of(traded)
        if hold_shares:
            # 買う量は費用を先に引いて決めるとみなす（費用のせいで比率は目標からずれない）
            w = w * (1 + r[d]) / (1 + gross)
        traded = np.zeros(m)
        if lag == 2:
            traded = np.where(order, np.abs(order_to - w), 0.0)
            w = np.where(order, order_to, w)
        order_to = tgt[d]
        gap = np.abs(np.nan_to_num(order_to) - w)
        order = decide[d] & ((gap >= band - EPS) | (order_to == 0))
        if lag == 1:
            traded = np.where(order, gap, 0.0)
            w = np.where(order, order_to, w)

    out = pd.DataFrame(rets, index=close.index, columns=pd.Index(combos, tupleize_cols=False))
    out.attrs["turnover"] = pd.DataFrame(turn, index=out.index, columns=out.columns)
    return out
