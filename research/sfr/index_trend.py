"""指数の流れ（トレンド）の道（dev のみ）。#2206 の核の候補を、長い期間で測る。

決まり（結果を見る前に決めた。見てから変えない）:
- データ: data/ext/yf_long/index.parquet（py -m sfr.fetch_long）。dev = HOLDOUT_START より前だけ
- 市場: JP = ^N225（1965-）、US = ^GSPC（1960-。現金の利回り ^IRX がある期間）、
  US_TR = ^SP500TR（1988-、配当込み）、NDX = ^NDX（1985-、TQQQ の元）
- 執行: 引け t で合図 → 引け t+1 で売買 → t+2 の騰落から効く（pos = sig.shift(2)。1日の遅れを足して甘くしない）
- 現金: US 系は ^IRX（年率%）/252、JP は 0（日本の短期金利は yfinance に無い。70〜80年代の現金を低く見るので、流れの方に不利）
- レバレッジ: 日次で組み直す。借りた分に 現金 + 年 1% を払う（レバ ETF の経費の代わり）
- 手数料: 持ち高の変化 |Δpos| ごとに 片道 JP 10bp、US 5bp
- 合図（3本 × 1倍・2倍 = 6本、加えて買い持ち 1倍・2倍）:
  ma200 = 終値 > 200日の単純平均
  ma10m = 月末の終値 > 直近10か月の月末終値の平均（月末に判定、翌月はそのまま）
  mom12 = 月末の終値 / 12か月前の月末終値 > 1（同上）
- 物差し: 年率（CAGR）、年率の振れ、最大の落ち込み（MaxDD）、Calmar = CAGR/|MaxDD|、
  落ち込みから戻るまでの最長の営業日数、市場にいた割合、年あたりの売買回数。10年ごとの Calmar も
- 合格の線（1倍の流れ）: 全期間で Calmar が買い持ち 1倍を上回り、MaxDD が浅く、
  かつ 丸ごとある10年区切りの 2/3 以上で Calmar が買い持ちを上回る
- #2206 の線（参考）: MaxDD が −25% より浅く、かつ年率が買い持ち 1倍以上の組み合わせがあるか

偏り（読むときに割り引く）:
- ^N225 と ^GSPC は配当の入らない値段の指数。買い持ちの方が市場にいる時間が長いので、配当を落とす分だけ買い持ちに不利。
  US_TR（配当込み）で同じ結論になるかで確かめる
- 合図の形と長さ（200日・10か月・12か月）は世に広く知られたもので、このデータを見て選んだものではない
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sfr.harness import DATA, HOLDOUT_START, ROOT

SRC = DATA / "ext" / "yf_long" / "index.parquet"
MARKETS = {
    "JP": ("^N225", "1965-01-01", 10.0, False),
    "US": ("^GSPC", "1960-01-01", 5.0, True),
    "US_TR": ("^SP500TR", "1988-01-01", 5.0, True),
    "NDX": ("^NDX", "1985-10-01", 5.0, True),
}
LEVER_SPREAD = 0.01
LAG = 2


# ---------- 合図（引け t までの値だけ） ----------
def sig_ma200(c: pd.Series) -> pd.Series:
    ma = c.rolling(200, min_periods=200).mean()
    return (c > ma).astype(float).where(ma.notna())


def _monthly(c: pd.Series, rule) -> pd.Series:
    me = c.groupby(c.index.to_period("M")).tail(1)  # 各月の最後の営業日
    s = rule(me)
    # 月末の値を次の月末まで持つ（その月末の引けで判定 → 以後の日に効く）
    return s.reindex(c.index).ffill()


def sig_ma10m(c: pd.Series) -> pd.Series:
    return _monthly(
        c,
        lambda me: (me > me.rolling(10, min_periods=10).mean())
        .astype(float)
        .where(me.rolling(10, min_periods=10).mean().notna()),
    )


def sig_mom12(c: pd.Series) -> pd.Series:
    return _monthly(c, lambda me: (me / me.shift(12) > 1).astype(float).where(me.shift(12).notna()))


SIGNALS = {"ma200": sig_ma200, "ma10m": sig_ma10m, "mom12": sig_mom12}


def sig_trend_avg3(c: pd.Series) -> pd.Series:
    """3つの合図の等分の平均（0・1/3・2/3・1）。どれかが欠ける日は欠け。重みは選ばない。

    #3881。3つはだましに遭う時期が違うので、1つの見方を選んだ運に左右されにくくする。
    試験場の 405通り（2026-12-22）の結果を見た後に立てた案である。
    """
    a, b, m = sig_ma200(c), sig_ma10m(c), sig_mom12(c)
    return ((a + b + m) / 3).where(a.notna() & b.notna() & m.notna())


# 試験場（sfr.lab）の TOML の trends に書ける合図。上の流れの比べ（SIGNALS）は変えない
LAB_SIGNALS = {**SIGNALS, "trend_avg3": sig_trend_avg3}


# ---------- 持ち高から日々の騰落 ----------
def strat_returns(c: pd.Series, pos: pd.Series, cash: pd.Series, cost_bps: float) -> pd.Series:
    """pos[t] = 日 t の騰落（c[t-1]→c[t]）の間の持ち高。cash は日割りの現金の利回り。"""
    r = c.pct_change(fill_method=None)
    pos = pos.reindex(c.index)
    lev = (pos - 1).clip(lower=0)
    out = pos * r + (1 - pos).clip(lower=0) * cash - lev * (cash + LEVER_SPREAD / 252)
    out -= pos.diff().abs().fillna(0) * cost_bps / 1e4
    return out.where(pos.notna() & r.notna())


def position(sig: pd.Series, lever: float) -> pd.Series:
    return sig.shift(LAG) * lever


# ---------- 物差し ----------
def metrics(ret: pd.Series, pos: pd.Series | None = None) -> dict:
    ret = ret.dropna()
    if len(ret) < 252:
        return {}
    eq = (1 + ret).cumprod()
    yrs = len(ret) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    peak = eq.cummax()
    dd = eq / peak - 1
    under = (dd < 0).astype(int)
    runs = under.groupby((under == 0).cumsum()).sum()
    out = dict(
        start=ret.index[0].date(),
        end=ret.index[-1].date(),
        years=round(yrs, 1),
        cagr=cagr,
        vol=ret.std() * np.sqrt(252),
        maxdd=dd.min(),
        calmar=cagr / abs(dd.min()) if dd.min() < 0 else np.nan,
        longest_under_days=int(runs.max()),
    )
    if pos is not None:
        p = pos.reindex(ret.index)
        out["in_market"] = float((p > 0).mean())
        out["trades_per_yr"] = float((p.diff().abs() > 0).sum() / yrs)
    return out


def load() -> pd.DataFrame:
    return pd.read_parquet(SRC).pivot(index="date", columns="symbol", values="close").sort_index()


def run_market(px: pd.DataFrame, name: str) -> tuple[list[dict], list[dict]]:
    sym, start, cost, has_cash = MARKETS[name]
    c = px[sym].dropna()
    c = c[c.index < HOLDOUT_START]
    if has_cash:
        cash = (px["^IRX"].reindex(c.index).ffill() / 100 / 252).clip(lower=0).fillna(0)
    else:
        cash = pd.Series(0.0, index=c.index)
    variants = {"bh1": pd.Series(1.0, index=c.index), "bh2": pd.Series(2.0, index=c.index)}
    for sn, f in SIGNALS.items():
        s = f(c)
        variants[f"{sn}_1x"] = position(s, 1.0)
        variants[f"{sn}_2x"] = position(s, 2.0)
    # 全ての組で同じ開始日（合図が全部そろう日、かつ start 以後）にそろえる
    first = max(v.first_valid_index() for v in variants.values())
    first = max(first, pd.Timestamp(start))
    rows, dec_rows = [], []
    for vn, p in variants.items():
        p = p[p.index >= first]
        ret = strat_returns(c, p, cash, cost)
        rows.append(dict(market=name, variant=vn, **metrics(ret, p)))
        for dec, g in ret.dropna().groupby((ret.dropna().index.year // 10) * 10):
            if len(g) >= 252 * 9:  # 丸ごとある10年だけ
                m = metrics(g)
                dec_rows.append(
                    dict(
                        market=name,
                        variant=vn,
                        decade=dec,
                        cagr=m["cagr"],
                        maxdd=m["maxdd"],
                        calmar=m["calmar"],
                    )
                )
    return rows, dec_rows


def judge(full: pd.DataFrame, dec: pd.DataFrame) -> pd.DataFrame:
    out = []
    for m, g in full.groupby("market"):
        bh = g.set_index("variant").loc["bh1"]
        d = dec[dec.market == m].pivot(index="decade", columns="variant", values="calmar")
        for _, r in g.iterrows():
            if r.variant.startswith("bh"):
                continue
            beat_dec = (d[r.variant] > d["bh1"]).mean() if len(d) else np.nan
            row = dict(
                market=m,
                variant=r.variant,
                calmar=r.calmar,
                bh_calmar=bh.calmar,
                maxdd=r.maxdd,
                bh_maxdd=bh.maxdd,
                cagr=r.cagr,
                bh_cagr=bh.cagr,
                decades=len(d),
                beat_decades=beat_dec,
            )
            if r.variant.endswith("_1x"):
                row["pass"] = bool(
                    r.calmar > bh.calmar and r.maxdd > bh.maxdd and beat_dec >= 2 / 3
                )
            row["dd25_and_beat_bh"] = bool(r.maxdd > -0.25 and r.cagr >= bh.cagr)
            out.append(row)
    return pd.DataFrame(out)


def main():
    px = load()
    rows, decs = [], []
    for name in MARKETS:
        a, b = run_market(px, name)
        rows += a
        decs += b
    full, dec = pd.DataFrame(rows), pd.DataFrame(decs)
    j = judge(full, dec)
    res = ROOT / "results"
    full.to_csv(res / "index_trend.csv", index=False)
    dec.to_csv(res / "index_trend_decades.csv", index=False)
    j.to_csv(res / "index_trend_judge.csv", index=False)
    pd.set_option("display.width", 220)
    print(full.round(3).to_string(index=False))
    print()
    print(
        dec.pivot_table(index=["market", "decade"], columns="variant", values="calmar")
        .round(2)
        .to_string()
    )
    print()
    print(j.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
