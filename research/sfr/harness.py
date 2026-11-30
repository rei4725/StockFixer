"""合図（score）を、銘柄の並べ方の力として測る台。

決まり（先に決めておく。結果を見てから変えない）:
- 的: 日 t の引けで合図を出し、t の引け→t+h の引けの騰落から、同じ日・同じ市場の銘柄の平均を引いた超過分
- 1日の騰落の絶対値が MAX_ABS_DAILY を超える日を窓に含む的は捨てる（分割の調整漏れの守り）
- 物差し: 日ごとの順位相関（Spearman）の平均と、Newey-West（ラグ h-1）の t。
  上位20%−下位20% の超過の平均（h 日ごとに入れ替え、手数料を引いた後）
- 期間: dev は HOLDOUT_START より前。holdout は最後に1回だけ使い、使うたびに holdout_log.md に残す
- 合格の線: dev で t > 2、かつ 手数料の後の上位−下位が正、かつ 素朴な基準（同じ h の最良のもの）を上回る
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
HOLDOUT_START = pd.Timestamp("2026-06-01")
MAX_ABS_DAILY = 0.40
MIN_NAMES = 50
COST_BPS = {"jp": 10.0, "us": 5.0}  # 片道


def load_bars() -> pd.DataFrame:
    return pd.read_parquet(DATA / "bars.parquet")


def panels(bars: pd.DataFrame, field: str = "close") -> dict[str, pd.DataFrame]:
    """市場ごとの 日付×銘柄 の表。"""
    out = {}
    for m, g in bars.groupby("market"):
        out[m] = g.pivot(index="date", columns="symbol", values=field).sort_index()
    return out


def forward_excess(close: pd.DataFrame, h: int) -> pd.DataFrame:
    daily = close.pct_change(fill_method=None)
    bad = daily.abs() > MAX_ABS_DAILY
    # t+1..t+h のどこかに異常な日があれば捨てる
    bad_fwd = bad[::-1].rolling(h, min_periods=1).max()[::-1].shift(-1).astype(bool)
    fwd = close.shift(-h) / close - 1
    fwd = fwd.mask(bad_fwd)
    # 平均との差にする。中央値との差は右の裾のぶん平均で正に片寄り、向きのある合図を甘く見せる（ルール5年の道で見つけた）
    return fwd.sub(fwd.mean(axis=1), axis=0)


def _nw_t(x: pd.Series, lag: int) -> float:
    x = x.dropna().to_numpy()
    n = len(x)
    if n < 10:
        return float("nan")
    mu = x.mean()
    e = x - mu
    var = e @ e / n
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        var += 2 * w * (e[k:] @ e[:-k]) / n
    return float(mu / np.sqrt(var / n)) if var > 0 else float("nan")


def daily_ic(score: pd.DataFrame, target: pd.DataFrame) -> pd.Series:
    s, t = score.align(target, join="inner")
    both = s.notna() & t.notna()
    s, t = s.where(both), t.where(both)
    n = both.sum(axis=1)
    ic = s.rank(axis=1).corrwith(t.rank(axis=1), axis=1)
    return ic[n >= MIN_NAMES]


def long_short(
    score: pd.DataFrame, target: pd.DataFrame, h: int, cost_bps: float, q: float = 0.2
) -> pd.Series:
    """h 日ごとに入れ替える上位−下位の、1回あたりの超過（手数料の後）。"""
    s, t = score.align(target, join="inner")
    dates = s.index[::h]
    rets, prev_long, prev_short = [], set(), set()
    for d in dates:
        row, tr = s.loc[d], t.loc[d]
        ok = row.notna() & tr.notna()
        if ok.sum() < MIN_NAMES:
            continue
        r = row[ok].rank(pct=True)
        longs, shorts = set(r[r > 1 - q].index), set(r[r <= q].index)
        gross = tr[list(longs)].mean() - tr[list(shorts)].mean()
        turn_l = 1 - len(longs & prev_long) / max(len(longs), 1)
        turn_s = 1 - len(shorts & prev_short) / max(len(shorts), 1)
        # 入れ替えた分の売りと買いの両方（片道×2）を、両脚ぶん引く
        cost = (turn_l + turn_s) * 2 * cost_bps / 1e4
        rets.append((d, gross - cost))
        prev_long, prev_short = longs, shorts
    return pd.Series(dict(rets), dtype=float)


@dataclass
class Result:
    market: str
    h: int
    period: str
    days: int
    ic: float
    ic_t: float
    ls_mean: float
    ls_t: float

    def row(self) -> dict:
        return self.__dict__


def evaluate(
    name: str,
    scores: dict[str, pd.DataFrame],
    h: int,
    *,
    holdout: bool = False,
    close: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """scores は市場ごとの 日付×銘柄 の合図（その日の引けまでの情報だけで作ったもの）。"""
    if close is None:
        close = panels(load_bars())
    if holdout:
        with open(ROOT / "holdout_log.md", "a", encoding="utf-8") as f:
            f.write(f"- {_dt.datetime.now():%Y-%m-%d %H:%M} {name} h={h}\n")
    rows = []
    for m, sc in scores.items():
        # dev の的は holdout より前の値段だけで作る（境目の直前 h 日に holdout の値段が入らないように）
        cl = close[m] if holdout else close[m][close[m].index < HOLDOUT_START]
        tgt = forward_excess(cl, h)
        mask = (sc.index >= HOLDOUT_START) if holdout else (sc.index < HOLDOUT_START)
        sc_p = sc[mask]
        ic = daily_ic(sc_p, tgt)
        ls = long_short(sc_p, tgt, h, COST_BPS[m])
        rows.append(
            Result(
                m,
                h,
                "holdout" if holdout else "dev",
                len(ic),
                float(ic.mean()),
                _nw_t(ic, max(h - 1, 0)),
                float(ls.mean()) if len(ls) else float("nan"),
                _nw_t(ls, 0),
            ).row()
        )
    out = pd.DataFrame(rows)
    out.insert(0, "signal", name)
    return out
