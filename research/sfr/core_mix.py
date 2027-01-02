"""守りの3本を混ぜた核の1回だけの試し（dev のみ）。決まりと合格の線は lab/2026-12-25-core-mix.md（結果の前に commit）。

使い方（research/ から）:
  py -m sfr.core_mix --fetch   # 金の値動きを取り、欠けを確かめる（成績は計算しない）
  py -m sfr.core_mix           # 流す。決まりとこのファイルが commit 済みで、結果がまだ無いときだけ動く
出力: results/lab/2026-12-25-core-mix.md と .csv、台帳 lab/ledger.csv に1行
"""

from __future__ import annotations

import csv
import datetime as dt
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sfr import index_trend as it
from sfr.harness import DATA, HOLDOUT_START, ROOT
from sfr.lab import LEDGER, RESULTS, tried_so_far
from sfr.lab_config import committed_sha
from sfr.lab_judge import stats
from sfr.lab_sim import Costs, decision_days
from sfr.vol_target import realized_vol

NAME = "2026-12-25-core-mix"
RULES = ROOT / "lab" / f"{NAME}.md"
LONG = DATA / "ext" / "yf_long"
STOCK, BOND, GOLD, IRX = "VFINX", "VUSTX", "GC=F", "^IRX"
GOLD_FEE = 0.004
DD_LINE = -0.35
TARGET_VOL, CAP, VOL_WIN = 0.16, 2.0, 60
# 1992年末の分配金は 12-11 に落ちたのに、元の値では 12-31 に付く。間の値を分配込みの比で直す
BOND_FIX = ("1992-12-11", "1992-12-30", 1.06871)
PARTS = ("守りの核", "分散", "分散+流れ")
MAIN = ("2001-01-01", "2026-05-31")
UP_A = ("2009-04-01", "2026-05-31")
UP_B = ("1987-07-01", "2000-12-31")


@dataclass(frozen=True)
class Terms:
    """費用の条件。trade は売買の費用の倍率、借りる利は max(floor, 現金 + spread)。"""

    trade: float = 1.0
    floor: float = 0.03
    spread: float = 0.01


USUAL = Terms()
HARD = Terms(2.0, 0.06, 0.02)


# ---------- 目標（引け t までの値だけ。まだ遅らせていない） ----------
def part_targets(close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """3本それぞれの、資産ごとの目標の比率。そろっていない日は NaN。"""
    n = close.shape[1]
    core = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    s = close[STOCK]
    core[STOCK] = it.sig_ma200(s) * (TARGET_VOL / realized_vol(s)).clip(upper=CAP)

    vol = close.pct_change(fill_method=None).rolling(VOL_WIN, min_periods=VOL_WIN).std()
    inv = 1 / vol
    spread = inv.div(inv.sum(axis=1, skipna=False), axis=0)

    trend = close.apply(lambda c: it.sig_ma10m(c.dropna()).reindex(c.index))
    if GOLD in trend:
        trend[GOLD] = trend[GOLD].fillna(0.0)  # 10か月平均がまだ無い間は現金
    return dict(zip(PARTS, (core, spread, trend / n)))


def mix(parts: dict[str, pd.DataFrame], names) -> pd.DataFrame:
    return sum(parts[k] for k in names) / len(names)


# ---------- 1つの口座の計算 ----------
def simulate(
    close: pd.DataFrame, tgt: pd.DataFrame, costs: Costs, cash: pd.Series, terms: Terms, begin: str
) -> pd.Series:
    """begin 以後の月末の判定から始めた日々の騰落。lab_sim.simulate（月・間引き0）を複数の資産に広げた形。"""
    r = close.pct_change(fill_method=None).fillna(0.0).to_numpy()
    want = tgt.to_numpy()
    decide = decision_days(close.index, "month") & (close.index >= begin)
    if not np.isfinite(want[decide]).all():
        raise ValueError("判定の日に目標がそろっていない")
    c = cash.reindex(close.index).to_numpy()
    if not np.isfinite(c[close.index >= begin]).all():
        raise ValueError("現金の利回りが欠けている")
    c = np.nan_to_num(c)
    borrow = np.maximum(terms.floor / 252, c + terms.spread / 252)

    n, m = want.shape
    rets, w, traded = np.zeros(n), np.zeros(m), np.zeros(m)
    order: np.ndarray | None = None
    for d in range(n):
        gross_lev = w.sum()
        gross = w @ r[d] + max(1 - gross_lev, 0.0) * c[d] - max(gross_lev - 1, 0.0) * borrow[d]
        rets[d] = gross - terms.trade * costs.of(traded).sum()
        w = w * (1 + r[d]) / (1 + gross)
        traded = np.zeros(m)
        if order is not None:
            traded, w = np.abs(order - w), order.copy()
        order = want[d] if decide[d] else None
    return pd.Series(rets, index=close.index)


def diluted(stock: pd.Series, cash: pd.Series, share: float) -> pd.Series:
    """株と現金を、月の最後の引けごとに share へ戻す形（費用なし）。引数は日々の騰落。"""
    last = decision_days(stock.index, "month")
    out, w = np.empty(len(stock)), share
    for d, (x, y) in enumerate(zip(stock.to_numpy(), cash.to_numpy())):
        g = w * x + (1 - w) * y
        out[d] = g
        w = share if last[d] else w * (1 + x) / (1 + g)
    return pd.Series(out, index=stock.index)


def cagr_dd(x: pd.Series) -> tuple[float, float]:
    s = stats(x.to_frame("x")).loc["x"]
    return float(s.cagr), float(s.maxdd)


def same_depth(stock: pd.Series, cash: pd.Series, depth: float) -> tuple[float, float, float]:
    """最大の落ち込みが depth と同じになる比と、その年率・落ち込み。株だけでも浅ければ1倍。"""
    full = cagr_dd(stock)
    if full[1] >= depth:
        return 1.0, *full
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cagr_dd(diluted(stock, cash, mid))[1] > depth else (lo, mid)
    return lo, *cagr_dd(diluted(stock, cash, lo))


# ---------- 値動き ----------
def fetch() -> None:
    import yfinance as yf

    g = yf.download(GOLD, period="max", auto_adjust=True, progress=False)["Close"][GOLD].dropna()
    g.index = pd.to_datetime(g.index).tz_localize(None).normalize()
    g.rename_axis("date").rename("close").reset_index().to_parquet(LONG / "gold.parquet")
    g = g[g.index < HOLDOUT_START]
    days = load().index
    days = days[(days >= g.index[0])]
    miss = days.difference(g.index)
    print(
        f"金 {g.index[0]:%Y-%m-%d}〜{g.index[-1]:%Y-%m-%d} {len(g)}日、株の営業日で欠け {len(miss)}日"
    )
    gap = pd.Series(days.isin(g.index), index=days)
    print("続けて欠けた最長", int((~gap).groupby(gap.cumsum()).sum().max()), "日")
    print("1日の動きの大きい順\n", g.pct_change().sort_values(key=abs).tail(6))


def load() -> pd.DataFrame:
    """holdout より前の終値。営業日は株に合わせる。"""
    px = pd.read_parquet(LONG / "rotation.parquet").pivot(
        index="date", columns="symbol", values="close"
    )
    px = px[[STOCK, BOND, IRX]].copy()
    px.loc[BOND_FIX[0] : BOND_FIX[1], BOND] *= BOND_FIX[2]
    gold = LONG / "gold.parquet"
    if gold.exists():
        px = px.join(pd.read_parquet(gold).set_index("date").close.rename(GOLD), how="outer")
        px[GOLD] = px[GOLD].ffill()
    px[IRX] = px[IRX].ffill()
    px = px[px[STOCK].notna()]
    return px[px.index < HOLDOUT_START]


def after_fee(price: pd.Series, annual: float) -> pd.Series:
    return price * (1 - annual / 252) ** np.arange(len(price))


# ---------- 合否 ----------
def period_returns(px, assets, period, names, terms=USUAL, warm=2):
    """period の日々の騰落。warm か月前の月末の判定から持ち始めておく。"""
    close = px[list(assets)].copy()
    if GOLD in close:
        close[GOLD] = after_fee(close[GOLD], GOLD_FEE)
    cash = (px[IRX] / 100 / 252).clip(lower=0).shift(1)
    # 月末の判定が期間の頭までに効くよう、前の月の月末から始める
    begin = (pd.Timestamp(period[0]).to_period("M") - warm).end_time.normalize()
    begin = f"{begin - pd.Timedelta(days=6):%Y-%m-%d}"
    tgt = mix(part_targets(close), names)
    x = simulate(close, tgt, Costs.paper(10_000_000), cash, terms, begin)
    return x.loc[period[0] : period[1]]


def side(px: pd.DataFrame, period) -> tuple[pd.Series, pd.Series]:
    stock = px[STOCK].pct_change(fill_method=None)
    cash = (px[IRX] / 100 / 252).clip(lower=0).shift(1)
    return stock.loc[period[0] : period[1]], cash.loc[period[0] : period[1]]


def judge(px: pd.DataFrame) -> tuple[dict[int, bool], list[dict]]:
    three, two = (STOCK, BOND, GOLD), (STOCK, BOND)
    rows: list[dict] = []

    def add(what: str, x: pd.Series) -> tuple[float, float]:
        c, d = cagr_dd(x)
        rows.append(dict(what=what, start=x.index[0], end=x.index[-1], cagr=c, maxdd=d))
        return c, d

    base = period_returns(px, three, MAIN, PARTS)
    bh = add("主 指数の買い持ち", side(px, MAIN)[0])
    got = add("主 混ぜた形", base)
    hard = add("主 混ぜた形・費用2倍", period_returns(px, three, MAIN, PARTS, HARD))
    ok3, ok5 = [], []
    for name, x, period in (
        ("上げA", base.loc[UP_A[0] : UP_A[1]], UP_A),
        ("上げB", period_returns(px, two, UP_B, PARTS), UP_B),
    ):
        stock, cash = side(px, period)
        add(f"{name} 指数の買い持ち", stock)
        c, d = add(f"{name} 混ぜた形", x)
        share, dc, dd = same_depth(stock, cash, d)
        rows.append(
            dict(
                what=f"{name} 薄めた指数（株{share:.0%}）",
                start=stock.index[0],
                end=stock.index[-1],
                cagr=dc,
                maxdd=dd,
            )
        )
        ok3.append(c > dc)
    for drop in PARTS:
        rest = tuple(p for p in PARTS if p != drop)
        c, d = add(f"主 {drop}を抜く", period_returns(px, three, MAIN, rest))
        ok5.append(d > DD_LINE and c >= bh[0] - 0.02)
    for p in PARTS:
        add(f"参考 {p}だけ", period_returns(px, three, MAIN, (p,)))
    lines = {
        1: got[1] > DD_LINE,
        2: got[0] >= bh[0] - 0.01,
        3: all(ok3),
        4: hard[1] > DD_LINE and hard[0] >= bh[0] - 0.01,
        5: all(ok5),
    }
    return lines, rows


LINES = {
    1: "最大の落ち込みが −35% より浅い",
    2: "年率が指数 −1 ポイント以上",
    3: "上げ相場AとBで、同じ深さに薄めた指数に勝つ",
    4: "費用2倍でも線1と線2",
    5: "どの1本を抜いても線1と、指数 −2 ポイント以上",
}


def report(lines: dict[int, bool], rows: list[dict], sha: str, code: str) -> str:
    word = "合格" if all(lines.values()) else "不合格"
    return "\n".join(
        [
            f"# 試験場 {NAME}",
            "",
            f"- 答え: **{word}**",
            f"- 決まり: `lab/{NAME}.md`（commit {sha}）、計算: `sfr/core_mix.py`（commit {code}）",
            f"- {HOLDOUT_START:%Y-%m-%d} 以後は使っていない。税と為替は入れていない",
            "",
            "| 線 | 合否 |",
            "|---|---|",
            *(f"| {i} {LINES[i]} | {'○' if v else '×'} |" for i, v in lines.items()),
            "",
            "| 形 | 期間 | 年率 | 最大の落ち込み |",
            "|---|---|---:|---:|",
            *(
                f"| {r['what']} | {r['start']:%Y-%m-%d}〜{r['end']:%Y-%m-%d} "
                f"| {r['cagr'] * 100:.2f}% | {r['maxdd'] * 100:.2f}% |"
                for r in rows
            ),
            "",
        ]
    )


def main() -> None:
    if "--fetch" in sys.argv[1:]:
        return fetch()
    out = RESULTS / f"{NAME}.md"
    if out.exists():
        raise SystemExit(f"{out.name} がもうある。流すのは1回だけ")
    sha, code = committed_sha(RULES), committed_sha(Path(__file__))
    lines, rows = judge(load())
    text = report(lines, rows, sha, code)
    out.write_text(text, encoding="utf-8", newline="\n")
    pd.DataFrame(rows).to_csv(RESULTS / f"{NAME}.csv", index=False, lineterminator="\n")
    tried = 1 + len(PARTS) * 2  # 混ぜた形、1本抜き3つ、1本だけ3つ
    row = [f"{dt.date.today():%Y-%m-%d}", "core_mix", "", "", "", tried, tried, tried]
    row += [tried_so_far(LEDGER) + tried, "3本を等分", all(lines.values())]
    row += ["TOML を使わない1回だけの試し。合否は混ぜた形の1つだけ"]
    with LEDGER.open("a", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerow(row)
    print(text)


if __name__ == "__main__":
    main()
