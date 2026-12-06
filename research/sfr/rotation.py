"""乗り換えの道（dev のみ）。上げ相場で何を持つかまで含めて、たくさんの形を、まぐれを除く測り方で比べる。

問い: docs/CONCEPT.md の2つの物差し（年率が指数の買い持ちより上・最大の落ち込みが −35% 前後）を、
持つものを乗り換える形で同時に満たせるか。vol_target（2026-12-07）では、逃げ方だけでは「指数並み」が上限だった。

決まり（結果を見る前に決めた。見てから変えない）:
- データ: data/ext/yf_long/rotation.parquet（py -m sfr.fetch_rotation）
  投信は分配込み、^NDX は値段だけ。dev = HOLDOUT_START より前
- 株の候補:
  CORE = VFINX（S&P500）, NAESX（米小型）, VWUSX（米成長）, ^NDX（ハイテク寄り、値段だけ）
  WIDE = CORE + PRNHX（小型成長）, FSPTX（テック）, FSPHX（医療）, FSENX（エネルギー）, FSUTX（公益）,
         FSRBX（銀行）, VGPMX（金鉱株）, FSELX（半導体・電子）
- 逃げ先: cash（^IRX）, VUSTX（米長期国債）, VBMFX（米債券総合）
- 執行: 月末の引けで判定 → 次の引けで売買 → その次の日の騰落から効く（重み.shift(2)）。月の中は重みを保つ
- 手数料: 重みの変化 |Δw| の合計ごとに片道 10bp（投信の乗り換え。実際は短期の売買に制限があるので甘め）
- 借りる費用: 借りた分に 現金 + 年1%（確かめ: 年3%）
- 形（全部で 234 通り。全部を表に出す）:
  A. 1つの候補の流れ（72）: WIDE の各 × 合図 {ma200, mom12} × 倍率 {1x, vt16, vt20}。合図が切れたら cash
  B. 強いものへの乗り換え（162）: 候補 {CORE, WIDE} × 振り返り {3, 6, 12} か月 × 上位 k {1, 2, 3} を等分 ×
     逃げ先 {cash, VUSTX, VBMFX} × 倍率 {1x, vt16, vt20}。
     上位の各々は、振り返りの騰落が cash を上回るときだけ持ち、下回る分の重みは逃げ先へ（絶対の勢いの絞り）
  倍率: 1x = そのまま。vtNN = 株と債券の部分（cash を除く）の騰落の直近20日の荒さで、目標 0.NN / 荒さ（上限 2.0）倍
- 物差しの基準: VFINX の買い持ち（分配込み）
- **本当の成績 = 歩み出しの選び**: 1998 年から毎年1月に、その前の日までの成績だけを見て 234 通りから1つを選び、
  その1年だけ使う。選び方 = 過去の最大の落ち込みが −35% より浅い形の中で、過去の年率がいちばん高いもの
  （無ければ VFINX の買い持ち）。この「選んで使う」をつないだ成績を、同じ期間の VFINX の買い持ちと比べる
- 合格の線（歩み出しの選びをつないだ 1998-01〜2026-05 で）:
  1. 年率 > VFINX の買い持ち
  2. 最大の落ち込み > −35%
  3. 重ならない5年の区切りの半分以上で、年率が VFINX の買い持ちを上回る
  3つすべてで合格。借りる費用 年3% でも同じ選びをやり直して並べる（参考）
- 全期間で一番良く見える形（後知恵の選び）も表に出すが、それは合否に使わない。234 通りから選んだので、まぐれを含む

偏り（読むときに割り引く）:
- 候補の投信は今も残っているもの（生き残りの偏り）。テック・半導体・医療は、後から見て強かった業種を含む。
  歩み出しの選びでも、候補の顔ぶれそのものは後知恵
- 投信の実際の乗り換えには、短期の売買の制限・手数料・約定の遅れがある。ここでは指数の ETF の代わりと見る
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sfr import index_trend as it
from sfr.harness import DATA, HOLDOUT_START, ROOT

SRC = DATA / "ext" / "yf_long" / "rotation.parquet"
CORE = ["VFINX", "NAESX", "VWUSX", "^NDX"]
WIDE = CORE + ["PRNHX", "FSPTX", "FSPHX", "FSENX", "FSUTX", "FSRBX", "VGPMX", "FSELX"]
DEFENSIVE = ["cash", "VUSTX", "VBMFX"]
BENCH = "VFINX"
COST_BPS = 10.0
SPREAD = 0.01
SPREAD_ALT = 0.03
CAP = 2.0
VOL_WIN = 20
DD_LINE = -0.35
WF_START = 1998
LAG = 2


def load() -> tuple[pd.DataFrame, pd.Series]:
    d = pd.read_parquet(SRC).pivot(index="date", columns="symbol", values="close").sort_index()
    d = d[d.index < HOLDOUT_START]
    cash = (d["^IRX"].ffill() / 100 / 252).clip(lower=0)
    px = d.drop(columns="^IRX")
    return px, cash


def month_ends(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(idx, index=idx)
    return pd.DatetimeIndex(s.groupby(idx.to_period("M")).max().values)


def to_daily(w_me: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.DataFrame:
    """月末に決めた重みを次の月末まで持ち、執行の遅れ LAG を足す。"""
    return w_me.reindex(idx).ffill().shift(LAG)


def w_single(px: pd.DataFrame, sym: str, sig: str, me: pd.DatetimeIndex) -> pd.DataFrame:
    c = px[sym].dropna()
    s = (it.sig_ma200(c) if sig == "ma200" else it.sig_mom12(c)).reindex(me)
    w = pd.DataFrame(0.0, index=me, columns=[sym, "cash"])
    w[sym] = s
    w["cash"] = 1 - s
    return w.where(s.notna())


def w_rotation(px, cash_me_ret, univ, look, k, dfn, me) -> pd.DataFrame:
    p = px[univ].reindex(me)
    mom = p / p.shift(look) - 1
    cols = list(dict.fromkeys(univ + [dfn]))
    w = pd.DataFrame(0.0, index=me, columns=cols)
    cash_look = cash_me_ret.rolling(look).sum()
    valid = mom.notna().all(axis=1) & cash_look.notna()
    for d in me[valid.values]:
        top = mom.loc[d].nlargest(k)
        for s, r in top.items():
            if r > cash_look.loc[d]:
                w.loc[d, s] += 1 / k
            else:
                w.loc[d, dfn] += 1 / k
    return w.where(valid, np.nan, axis=0)


def returns(px, cash, w: pd.DataFrame, target: float | None, spread: float) -> pd.Series:
    w = w.copy()
    if "cash" not in w.columns:
        w["cash"] = 0.0
    risky = [c for c in w.columns if c != "cash"]
    valid = w[risky].notna().all(axis=1)
    r = px[risky].pct_change(fill_method=None)
    if target is not None:
        base = (w[risky] * r.fillna(0)).sum(axis=1)
        vol = base.rolling(VOL_WIN, min_periods=VOL_WIN).std() * np.sqrt(252)
        scale = (target / vol).replace(np.inf, CAP).clip(upper=CAP).shift(LAG)
        w[risky] = w[risky].mul(scale, axis=0)
        w["cash"] = 1 - w[risky].sum(axis=1)
        valid &= scale.notna()
    lev = (-w["cash"]).clip(lower=0)
    out = (w[risky] * r.fillna(0)).sum(axis=1)
    out += w["cash"].clip(lower=0) * cash - lev * (cash + spread / 252)
    out -= w.diff().abs().sum(axis=1) * COST_BPS / 1e4
    held_missing = ((w[risky].fillna(0) != 0) & r.isna()).any(axis=1)
    return out.where(valid & ~held_missing)


def patterns() -> list[dict]:
    out = []
    for sym, sig, sz in itertools.product(WIDE, ["ma200", "mom12"], [None, 0.16, 0.20]):
        out.append(dict(kind="single", sym=sym, sig=sig, target=sz))
    for un, look, k, dfn, sz in itertools.product(
        ["CORE", "WIDE"], [3, 6, 12], [1, 2, 3], DEFENSIVE, [None, 0.16, 0.20]
    ):
        out.append(dict(kind="rot", univ=un, look=look, k=k, dfn=dfn, target=sz))
    return out


def name(p: dict) -> str:
    sz = "1x" if p["target"] is None else f"vt{int(p['target'] * 100)}"
    if p["kind"] == "single":
        return f"single:{p['sym']}:{p['sig']}:{sz}"
    return f"rot:{p['univ']}:L{p['look']}:k{p['k']}:{p['dfn']}:{sz}"


def all_returns(px, cash, spread) -> pd.DataFrame:
    me = month_ends(px.index)
    cash_me = (1 + cash).cumprod().reindex(me)
    cash_me_ret = cash_me.pct_change()
    cols = {}
    for p in patterns():
        if p["kind"] == "single":
            w = w_single(px, p["sym"], p["sig"], me)
        else:
            univ = CORE if p["univ"] == "CORE" else WIDE
            w = w_rotation(px, cash_me_ret, univ, p["look"], p["k"], p["dfn"], me)
        cols[name(p)] = returns(px, cash, to_daily(w, px.index), p["target"], spread)
    cols["bench"] = px[BENCH].pct_change(fill_method=None)
    df = pd.DataFrame(cols)
    first = max(df[c].first_valid_index() for c in df.columns)
    return df[df.index >= first]


def walk_forward(df: pd.DataFrame) -> tuple[pd.Series, list[dict]]:
    pats = [c for c in df.columns if c != "bench"]
    pieces, log = [], []
    for y in range(WF_START, df.index[-1].year + 1):
        past = df[df.index.year < y]
        best, best_cagr = "bench", -np.inf
        for c in pats:
            m = it.metrics(past[c])
            if m and m["maxdd"] > DD_LINE and m["cagr"] > best_cagr:
                best, best_cagr = c, m["cagr"]
        cur = df[df.index.year == y]
        pieces.append(cur[best])
        log.append(
            dict(
                year=y,
                chosen=best,
                past_cagr=best_cagr,
                year_ret=(1 + cur[best]).prod() - 1,
                bench_ret=(1 + cur["bench"]).prod() - 1,
            )
        )
    return pd.concat(pieces), log


def blocks5(ret: pd.Series, bench: pd.Series) -> tuple[int, int]:
    yrs = ret.index.year
    beat = n = 0
    for b0 in range(WF_START, yrs.max() + 1, 5):
        m = (yrs >= b0) & (yrs < b0 + 5)
        if m.sum() < 252 * 4.5:
            continue
        n += 1
        beat += it.metrics(ret[m])["cagr"] > it.metrics(bench[m])["cagr"]
    return beat, n


def evaluate(df: pd.DataFrame, label: str) -> dict:
    wf, log = walk_forward(df)
    bench = df["bench"].reindex(wf.index)
    a, b = it.metrics(wf), it.metrics(bench)
    beat, n = blocks5(wf, bench)
    res = dict(
        case=label,
        wf_cagr=a["cagr"],
        wf_maxdd=a["maxdd"],
        bench_cagr=b["cagr"],
        bench_maxdd=b["maxdd"],
        blocks=f"{beat}/{n}",
        c1=a["cagr"] > b["cagr"],
        c2=a["maxdd"] > DD_LINE,
        c3=beat * 2 >= n,
    )
    res["passed"] = bool(res["c1"] and res["c2"] and res["c3"])
    return res, pd.DataFrame(log)


def main():
    px, cash = load()
    jumps = px.pct_change(fill_method=None).abs().max()
    print("1日の騰落の最大（データの確かめ）:", jumps.round(2).to_dict())
    df = all_returns(px, cash, SPREAD)
    df_alt = all_returns(px, cash, SPREAD_ALT)
    print("期間:", df.index[0].date(), "〜", df.index[-1].date(), "形の数:", df.shape[1] - 1)
    res = ROOT / "results"
    full = pd.DataFrame({c: it.metrics(df[c]) for c in df.columns}).T
    full.index.name = "pattern"
    full.to_csv(res / "rotation_all.csv")
    r1, log1 = evaluate(df, "借りる費用 年1%")
    r3, log3 = evaluate(df_alt, "借りる費用 年3%")
    log1.to_csv(res / "rotation_walkforward.csv", index=False)
    pd.set_option("display.width", 220)
    f = full[["cagr", "maxdd", "calmar"]].astype(float)
    print("\n== 全期間（後知恵。合否に使わない）: 落ち込み −35% より浅い中で年率の上位10")
    print(f[f.maxdd > DD_LINE].sort_values("cagr", ascending=False).head(10).round(3).to_string())
    print("\n買い持ち:", f.loc["bench"].round(3).to_dict())
    print(
        "落ち込み −35% より浅く、年率が買い持ちより上の形の数:",
        int(((f.maxdd > DD_LINE) & (f.cagr > f.loc["bench", "cagr"])).sum()),
        "/",
        len(f) - 1,
    )
    print("\n== 歩み出しの選び（本当の成績）")
    print(log1.round(3).to_string(index=False))
    print()
    print(r1)
    print(r3)


if __name__ == "__main__":
    main()
