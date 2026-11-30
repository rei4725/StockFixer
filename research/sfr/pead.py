"""PEAD の試し（dev のみ）。決算日は yfinance（data/ext/yf_earnings）。
day0 = 決算を市場が初めて引けで織り込める営業日:
  JST 15:00 前（時刻が 09:00 ちょうど = 時刻不明 は除く）→ その日、それ以外 → 次の営業日。
合図は day0+1 の引けで確定し、その日から h 日持つ（t0 = day0+1）。
"""

import numpy as np
import pandas as pd
from sfr.harness import (
    DATA,
    HOLDOUT_START,
    MAX_ABS_DAILY,
    evaluate,
    forward_excess,
    load_bars,
    panels,
)


def events(close: pd.DataFrame) -> pd.DataFrame:
    e = pd.read_parquet(DATA / "ext" / "yf_earnings" / "earnings.parquet")
    e = e[e.symbol.isin(close.columns)].copy()
    jst = e.ts_utc.dt.tz_convert("Asia/Tokyo")
    e["d"] = jst.dt.tz_localize(None).dt.normalize()
    unknown = (jst.dt.hour == 9) & (jst.dt.minute == 0)
    intraday = (jst.dt.hour < 15) & ~unknown
    e["time_known"] = ~unknown
    idx = close.index
    pos = np.where(intraday, idx.searchsorted(e.d, "left"), idx.searchsorted(e.d, "right"))
    e["p0"] = pos
    e = e[(e.p0 >= 21) & (e.p0 + 1 < len(idx))].copy()
    e["day0"] = idx[e.p0]
    e["t0"] = idx[e.p0 + 1]
    e = e[e.eps_rep.notna()].drop_duplicates(["symbol", "day0"])
    return e


def add_feats(e, close, vol):
    r = close.pct_change(fill_method=None)
    ex = r.sub(r.median(axis=1), axis=0)
    lv = np.log(vol.replace(0, np.nan))
    abv = lv - lv.rolling(60, min_periods=20).median().shift(1)
    out = []
    for row in e.itertuples():
        s, p = row.symbol, row.p0
        car = ex[s].iloc[p : p + 2]
        bad = r[s].iloc[p : p + 2].abs().gt(MAX_ABS_DAILY).any()
        out.append(
            (
                car.sum() if car.notna().all() and not bad else np.nan,
                abv[s].iloc[p - 1 : p + 2].tolist(),
            )
        )
    e["car01"] = [o[0] for o in out]
    av = np.array([o[1] for o in out], dtype=float)
    e["abv_m1"], e["abv_0"], e["abv_1"] = av[:, 0], av[:, 1], av[:, 2]
    return e


def main():
    bars = load_bars()
    close = panels(bars)["jp"]
    vol = panels(bars, "volume")["jp"]
    e = add_feats(events(close), close, vol)
    dev = e[(e.t0 >= "2021-12-20") & (e.t0 < HOLDOUT_START)].copy()
    print(
        "dev events",
        len(dev),
        "symbols",
        dev.symbol.nunique(),
        "time_known",
        round(dev.time_known.mean(), 3),
    )
    # 日付の確かさ: 出来高の異常（log 比、過去60日中央値比）が day0 に集まるか
    print(
        "abnormal log-volume  day-1 %.2f  day0 %.2f  day+1 %.2f"
        % tuple(dev[["abv_m1", "abv_0", "abv_1"]].median())
    )
    print(
        "share day0 or +1 is max of the 3:",
        round((dev[["abv_0", "abv_1"]].max(axis=1) > dev.abv_m1).mean(), 3),
    )
    dev["sue"] = dev.surprise_pct.clip(-200, 200)
    res = []
    for h in (20, 60):
        fx = forward_excess(close, h)
        dev[f"fwd{h}"] = [
            fx.at[t, s] if t in fx.index else np.nan for t, s in zip(dev.t0, dev.symbol)
        ]
        for sig in ("car01", "sue"):
            d = dev.dropna(subset=[sig, f"fwd{h}"]).copy()
            d = d[d.t0 + pd.offsets.BDay(int(h * 1.5)) < HOLDOUT_START]  # 的も dev 内に収める
            d["q"] = d.groupby(d.t0.dt.to_period("Q"))[sig].transform(
                lambda x: pd.qcut(x.rank(method="first"), 3, labels=False)
            )
            # 四半期（決算シーズン）ごとに 上位1/3 − 下位1/3 の平均 → シーズン間の t
            g = d.groupby([d.t0.dt.to_period("Q"), "q"])[f"fwd{h}"].mean().unstack()
            spread = g[2] - g[0]
            # 決算発表日（t0）でまとめた順位相関 → 日付クラスタの平均と t
            ics = (
                d.groupby("t0")
                .filter(lambda x: len(x) >= 5)
                .groupby("t0")
                .apply(lambda x, sig=sig, h=h: x[sig].rank().corr(x[f"fwd{h}"].rank()))
            )
            res.append(
                dict(
                    sig=sig,
                    h=h,
                    n=len(d),
                    top=d[d.q == 2][f"fwd{h}"].mean(),
                    bot=d[d.q == 0][f"fwd{h}"].mean(),
                    spread_q_mean=spread.mean(),
                    spread_q_t=spread.mean() / (spread.std(ddof=1) / np.sqrt(len(spread))),
                    n_q=len(spread),
                    pos_q=(spread > 0).mean(),
                    ic_date=ics.mean(),
                    ic_date_t=ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics))),
                    n_dates=len(ics),
                )
            )
    r = pd.DataFrame(res)
    pd.set_option("display.width", 200)
    print(r.round(4).to_string())
    # 台（harness）: 合図を t0 から h 日だけ持つ表にして evaluate（dev）
    hr = []
    for h in (20, 60):
        for sig in ("car01", "sue"):
            sc = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
            ev = e.dropna(subset=[sig] if sig in e else ["car01"]).copy()
            if sig == "sue":
                ev["sue"] = ev.surprise_pct.clip(-200, 200)
            for row in ev.sort_values("t0").itertuples():
                p = close.index.get_loc(row.t0)
                sc.iloc[p : p + h, sc.columns.get_loc(row.symbol)] = getattr(row, sig)
            cut = close.index[close.index.searchsorted(HOLDOUT_START) - h - 1]
            sc = sc[sc.index <= cut]  # 的が holdout にかからないように
            hr.append(evaluate(f"pead_{sig}", {"jp": sc}, h, close={"jp": close}))
    print(pd.concat(hr).round(4).to_string())
    # 年ごと（発表日クラスタの順位相関、h=60）
    for sig in ("car01", "sue"):
        d = dev.dropna(subset=[sig, "fwd60"])
        d = d[d.t0 + pd.offsets.BDay(90) < HOLDOUT_START]
        by = d.groupby(d.t0.dt.year).apply(
            lambda x, sig=sig: pd.Series(dict(n=len(x), ic=x[sig].rank().corr(x.fwd60.rank())))
        )
        print(sig, "h=60 by year (pooled rank corr)", by.round(3).to_string())
        k = d[d.time_known]
        print(
            sig, "time_known only pooled ic", round(k[sig].rank().corr(k.fwd60.rank()), 4), len(k)
        )
    dev.to_parquet(DATA / "ext" / "yf_earnings" / "events_dev.parquet")


if __name__ == "__main__":
    main()
