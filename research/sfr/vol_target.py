"""荒さに合わせた倍率の道（dev のみ）。docs/CONCEPT.md の2つの物差しを同時に満たす形があるかを測る。

問い: 「指数の買い持ちより年率が上」と「最大の落ち込みが −35% 前後」を、同時に満たす倍率の作りはあるか。
index_trend（2026-11-30）では、決まった倍率の流れはどちらか片方しか満たさなかった。

決まり（結果を見る前に決めた。見てから変えない）:
- データ・執行・現金・借りる費用・手数料は index_trend と同じ（pos = 合図.shift(2)、借りた分に 現金 + 年1%、片道 5bp）
- 荒さ: 日々の騰落の直近20日の標準偏差 × √252（引け t までの値だけ）
- 倍率の作り（2つの族）:
  vt     = min(上限, 目標の荒さ / 荒さ)                     … 荒さだけ
  ma_vt  = ma200 の合図 × min(上限, 目標の荒さ / 荒さ)      … 流れで逃げ、残りを荒さで合わせる
  上限 = 2.0。目標の荒さ = 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20 の7つ（全部を表に出す）
- 目標の選び方（結果を見て選ぶので、選び方をここで固める）:
  US_TR（配当込み、1989-）で、各族について「最大の落ち込みが −35% より浅い中で、いちばん大きい目標」を選ぶ
- 合格の線（族ごと）:
  1. US_TR の選んだ目標で、年率 > 買い持ち 1倍 かつ 最大の落ち込み > −35%
  2. 同じ目標で、選びに使っていない US（^GSPC）の 1960-01〜1988-12 でも、年率 > 買い持ち かつ 最大の落ち込み > −35%
     （値段だけの指数なので、配当の分は買い持ちに不利。読むときに割り引く）
  3. US_TR の丸ごとある10年区切りの半分以上で、年率が買い持ちを上回る
  3つすべてで合格。NDX は参考（線にはかけない）
- 試した数: 2族 × 7目標 = 14 通り。選ぶのは族ごとに1つ。2 が選びの外での確かめ

偏り（読むときに割り引く）:
- 20日・上限2倍・目標の刻みは広く使われる値で、このデータを見て選んでいない。ただし目標は結果を見て選ぶ（上の決まりで）
- 毎日わずかに倍率が変わる。手数料は |Δ倍率| ごとに取るが、実際の売買では幅を持たせて間引く
- 2倍まで借りる費用は 現金 + 年1% で、本番の想定（年3%）より安い。本番の値でも確かめる（LEVER_SPREAD_ALT）
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sfr import index_trend as it
from sfr.harness import HOLDOUT_START, ROOT

CAP = 2.0
VOL_WIN = 20
TARGETS = [0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20]
DD_LINE = -0.35
LEVER_SPREAD_ALT = 0.03
CHECK_END = "1988-12-31"


def realized_vol(c: pd.Series) -> pd.Series:
    return c.pct_change(fill_method=None).rolling(VOL_WIN, min_periods=VOL_WIN).std() * np.sqrt(252)


def sizing(c: pd.Series, target: float, with_trend: bool) -> pd.Series:
    """引け t までの値で決めた倍率（まだ遅らせていない）。"""
    lev = (target / realized_vol(c)).clip(upper=CAP)
    if with_trend:
        lev = lev * it.sig_ma200(c)
    return lev


def _series(px: pd.DataFrame, name: str, end: str | None = None):
    sym, start, cost, _ = it.MARKETS[name]
    c = px[sym].dropna()
    c = c[c.index < HOLDOUT_START]
    if end:
        c = c[c.index <= end]
    cash = (px["^IRX"].reindex(c.index).ffill() / 100 / 252).clip(lower=0).fillna(0)
    return c, cash, cost, pd.Timestamp(start)


def run(
    px: pd.DataFrame, name: str, end: str | None = None, spread: float | None = None
) -> pd.DataFrame:
    c, cash, cost, start = _series(px, name, end)
    variants = {"bh1": pd.Series(1.0, index=c.index)}
    for t in TARGETS:
        variants[f"vt_{t:.2f}"] = sizing(c, t, False).shift(it.LAG)
        variants[f"ma_vt_{t:.2f}"] = sizing(c, t, True).shift(it.LAG)
    first = max(max(v.first_valid_index() for v in variants.values()), start)
    old = it.LEVER_SPREAD
    if spread is not None:
        it.LEVER_SPREAD = spread
    try:
        rows = []
        for vn, p in variants.items():
            p = p[p.index >= first]
            ret = it.strat_returns(c, p, cash, cost)
            m = it.metrics(ret, p)
            m["avg_lev"] = float(p.mean())
            dec = ret.dropna().groupby((ret.dropna().index.year // 10) * 10)
            m["_dec"] = {d: it.metrics(g)["cagr"] for d, g in dec if len(g) >= 252 * 9}
            rows.append(dict(market=name, variant=vn, **m))
    finally:
        it.LEVER_SPREAD = old
    return pd.DataFrame(rows)


def pick(df: pd.DataFrame, family: str) -> str | None:
    g = df[df.variant.str.match(rf"^{family}_\d")]
    ok = g[g.maxdd > DD_LINE]
    if ok.empty:
        return None
    return ok.loc[ok.variant.str[-4:].astype(float).idxmax(), "variant"]


def judge(tr: pd.DataFrame, us_pre: pd.DataFrame) -> list[dict]:
    out = []
    bh_tr = tr.set_index("variant").loc["bh1"]
    bh_pre = us_pre.set_index("variant").loc["bh1"]
    for fam in ("vt", "ma_vt"):
        v = pick(tr, fam)
        if v is None:
            out.append(dict(family=fam, chosen=None, passed=False))
            continue
        a = tr.set_index("variant").loc[v]
        b = us_pre.set_index("variant").loc[v]
        c1 = bool(a.cagr > bh_tr.cagr and a.maxdd > DD_LINE)
        c2 = bool(b.cagr > bh_pre.cagr and b.maxdd > DD_LINE)
        decs = [d for d in a._dec if d in bh_tr._dec]
        beat = sum(a._dec[d] > bh_tr._dec[d] for d in decs)
        c3 = bool(decs) and beat * 2 >= len(decs)
        out.append(
            dict(
                family=fam,
                chosen=v,
                c1_us_tr=c1,
                c2_us_1960_88=c2,
                c3_decades=f"{beat}/{len(decs)}",
                c3=c3,
                passed=c1 and c2 and c3,
            )
        )
    return out


def _show(df: pd.DataFrame) -> str:
    cols = ["variant", "cagr", "maxdd", "calmar", "vol", "avg_lev", "in_market", "trades_per_yr"]
    return df[cols].round(3).to_string(index=False)


def main():
    px = it.load()
    tr = run(px, "US_TR")
    us_pre = run(px, "US", end=CHECK_END)
    ndx = run(px, "NDX")
    tr_alt = run(px, "US_TR", spread=LEVER_SPREAD_ALT)
    res = ROOT / "results"
    allrows = pd.concat(
        [
            tr.assign(case="US_TR"),
            us_pre.assign(case="US_1960_88"),
            ndx.assign(case="NDX"),
            tr_alt.assign(case="US_TR_spread3"),
        ]
    )
    allrows.drop(columns="_dec").to_csv(res / "vol_target.csv", index=False)
    pd.set_option("display.width", 220)
    for name, df in [
        ("US_TR", tr),
        ("US 1960-88（確かめ）", us_pre),
        ("NDX（参考）", ndx),
        ("US_TR 借りる費用 年3%", tr_alt),
    ]:
        print(f"== {name}")
        print(_show(df))
        print()
    print("== 10年ごとの年率（US_TR）")
    print(pd.DataFrame(dict(zip(tr.variant, tr["_dec"]))).T.round(3).to_string())
    print()
    for j in judge(tr, us_pre):
        print(j)
    print("（年3%の費用で）", judge(tr_alt, us_pre))


if __name__ == "__main__":
    main()
