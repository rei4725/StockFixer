"""機械学習の線: 的と時点を直し、特徴を定常にしたら、素朴な合図より上手く並べられるか。

決まり（先に決める）:
- 特徴: 日 t の引けまでの情報だけ（t の足を含む）。価格の水準そのものは使わない
- 的: harness.forward_excess（同じ日・同じ市場の中央値との差）を、日ごとに順位へ直して [-0.5, 0.5]
- 歩み出し: dev（HOLDOUT_START より前）だけ。2023-01 から四半期ごとに、それまでの全部で学び直し、
  次の四半期を予想する。学ぶ行は「的の窓の終わり（t+h の日）< 試す区間の始まり」だけ（purge）
- 比べる: 同じ予想期間に切った素朴な基準（rev1, rev5, mom120_skip5 など）
- stale: 特徴を全部1日ずらして同じ手順で学び直したもの（今の本番と同じ遅れ）
- holdout は使わない（evaluate は holdout=False だけ）

使い方: py -m sfr.ml_track [--quick]
"""

from __future__ import annotations

import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sfr import harness as H
from sfr.baselines import signals as naive_signals
from sklearn.linear_model import Ridge

OOS_START = pd.Timestamp("2023-01-01")
HS = (1, 5, 20)
LGB_PARAMS = dict(
    objective="regression",
    learning_rate=0.03,
    num_leaves=15,
    min_data_in_leaf=2000,
    feature_fraction=0.7,
    bagging_fraction=0.7,
    bagging_freq=1,
    lambda_l2=10.0,
    max_bin=63,
    verbose=-1,
    num_threads=16,
    seed=0,
)
LGB_ROUNDS = 300


# ---------- 特徴 ----------


def raw_features(
    o: pd.DataFrame,
    h_: pd.DataFrame,
    l: pd.DataFrame,
    c: pd.DataFrame,
    v: pd.DataFrame,
) -> dict[str, pd.DataFrame]:  # noqa: E741
    """どれも t の引けまでの値から作る（shift は過去向きだけ）。"""
    r = c.pct_change(fill_method=None)
    f: dict[str, pd.DataFrame] = {}
    for k in (1, 5, 20, 60, 120):
        f[f"ret{k}"] = c / c.shift(k) - 1
    f["ret120_skip5"] = c.shift(5) / c.shift(125) - 1
    f["vol20"] = r.rolling(20).std()
    f["vol60"] = r.rolling(60).std()
    f["ret1_z"] = r / f["vol20"]
    f["ret5_z"] = f["ret5"] / (f["vol20"] * np.sqrt(5))
    f["vratio20"] = np.log((v + 1) / (v.rolling(20).mean() + 1))
    f["vratio5_20"] = np.log((v.rolling(5).mean() + 1) / (v.rolling(20).mean() + 1))
    f["dist_hi60"] = c / h_.rolling(60).max() - 1
    f["dist_lo60"] = c / l.rolling(60).min() - 1
    up = r.clip(lower=0).rolling(14).mean()
    dn = (-r).clip(lower=0).rolling(14).mean()
    f["rsi14"] = up / (up + dn)
    f["gap"] = o / c.shift(1) - 1
    f["range"] = (h_ - l) / c
    f["range_rel20"] = f["range"] / f["range"].rolling(20).mean()
    f["clv"] = ((c - l) / (h_ - l)).where(h_ > l)
    f["ma20_gap"] = c / c.rolling(20).mean() - 1
    f["ma60_gap"] = c / c.rolling(60).mean() - 1
    f["log_dvol20"] = np.log((c * v).rolling(20).mean() + 1)  # 流動性（順位だけ使う）
    # 分割の調整漏れの守り: 直近120日に異常な日がある銘柄の特徴は捨てる
    bad = (r.abs() > H.MAX_ABS_DAILY).astype(float).rolling(125, min_periods=1).max().astype(bool)
    return {k: x.replace([np.inf, -np.inf], np.nan).mask(bad) for k, x in f.items()}


def build_long(
    bars: pd.DataFrame, stale: bool
) -> tuple[pd.DataFrame, list[str], dict[str, pd.DataFrame]]:
    """(market, symbol, date) の長い表。特徴 + 的（h ごと）+ 的の窓の終わりの日。"""
    P = {fld: H.panels(bars, fld) for fld in ("open", "high", "low", "close", "volume")}
    frames, close = [], P["close"]
    for m in close:
        f = raw_features(*(P[x][m] for x in ("open", "high", "low", "close", "volume")))
        if stale:
            f = {k: x.shift(1) for k, x in f.items()}
        cols = {}
        for k, x in f.items():
            if k != "log_dvol20":
                cols[k] = x
            cols[k + "_rk"] = x.rank(axis=1, pct=True) - 0.5
        cl = close[m][close[m].index < H.HOLDOUT_START]  # 的は holdout より前の値段だけで作る
        idx = cl.index
        for h in HS:
            tgt = H.forward_excess(cl, h)
            cols[f"y{h}"] = tgt.rank(axis=1, pct=True) - 0.5
            end = pd.Series(idx, index=idx).shift(-h)  # t+h の日（無ければ NaT）
            cols[f"end{h}"] = pd.DataFrame(
                np.repeat(end.to_numpy()[:, None], cl.shape[1], 1), index=idx, columns=cl.columns
            )
        long = pd.concat({k: x.stack(future_stack=True) for k, x in cols.items()}, axis=1)
        long.index.names = ["date", "symbol"]
        long = long.reset_index()
        long.insert(0, "market", m)
        frames.append(long)
    df = pd.concat(frames, ignore_index=True)
    df = df[df["date"] < H.HOLDOUT_START]  # holdout の行はそもそも持たない
    df = df[df["ret120_skip5"].notna() | df["ret60"].notna()].reset_index(drop=True)
    df["is_us"] = (df["market"] == "us").astype(float)
    feats = [
        c
        for c in df.columns
        if c not in ("market", "symbol", "date", "is_us") and not c.startswith(("y", "end"))
    ]
    df[feats] = df[feats].astype(
        np.float32
    )  # 飛び値は切らない（期間全体の分位を使うと先読みになるため。木は単調変換に強い）
    return df, feats, close


# ---------- 歩み出し ----------


def blocks() -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    starts = pd.date_range(OOS_START, H.HOLDOUT_START, freq="QS")
    return [
        (s, min(s + pd.offsets.QuarterBegin(1, startingMonth=1), H.HOLDOUT_START))
        for s in starts
        if s < H.HOLDOUT_START
    ]


def fit_predict(model: str, tr: pd.DataFrame, te: pd.DataFrame, feats: list[str], h: int):
    y = tr[f"y{h}"].to_numpy()
    if model == "ridge":
        rk = [c for c in feats if c.endswith("_rk")]
        Xtr = tr[rk].fillna(0.0).to_numpy()
        mdl = Ridge(alpha=1000.0).fit(Xtr, y)
        return mdl.predict(te[rk].fillna(0.0).to_numpy()), dict(zip(rk, mdl.coef_))
    X = feats + ["is_us"]
    ds = lgb.Dataset(tr[X], y, free_raw_data=True)
    bst = lgb.train(LGB_PARAMS, ds, num_boost_round=LGB_ROUNDS)
    return bst.predict(te[X]), dict(zip(X, bst.feature_importance("gain")))


def walk_forward(df: pd.DataFrame, feats: list[str], model: str, h: int, joint: bool):
    preds, imps = [], []
    groups = [("all", df)] if joint else list(df.groupby("market"))
    for _, g in groups:
        ok = g[f"y{h}"].notna()
        for s, e in blocks():
            tr = g[ok & (g[f"end{h}"] < s)]  # purge: 的の窓が試す区間の前で閉じる行だけ
            step = {1: 1, 5: 1, 20: 5}[h]  # 重なる的なので h=20 は5日おきに間引く（速さのため）
            if step > 1:
                tr = tr[tr["date"].isin(np.sort(tr["date"].unique())[::step])]
            te = g[(g["date"] >= s) & (g["date"] < e)]
            if len(te) == 0:
                continue
            assert tr["date"].max() < s and tr[f"end{h}"].max() < s
            p, imp = fit_predict(model, tr, te, feats, h)
            preds.append(te[["market", "symbol", "date"]].assign(score=p))
            imps.append(pd.Series(imp))
    pr = pd.concat(preds)
    scores = {
        m: g.pivot(index="date", columns="symbol", values="score") for m, g in pr.groupby("market")
    }
    return scores, pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False)


# ---------- 本体 ----------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="h=1 の joint だけ")
    args = ap.parse_args()
    t0 = time.time()
    bars = H.load_bars()
    close = H.panels(bars, "close")
    hs = (1,) if args.quick else HS

    out, imps = [], {}
    # 素朴な基準を同じ予想期間に切って測り直す
    vol = H.panels(bars, "volume")
    naive = {m: naive_signals(close[m], vol[m]) for m in close}
    for name in (
        "rev1",
        "rev5",
        "mom20_skip1",
        "mom120_skip5",
        "lowvol20",
        "vol_shock",
        "near_high60",
    ):
        for h in hs:
            sc = {m: naive[m][name][naive[m][name].index >= OOS_START] for m in close}
            out.append(H.evaluate(f"naive:{name}", sc, h, close=close).assign(kind="naive"))
    print(f"naive done {time.time()-t0:.0f}s", flush=True)

    for stale in (False, True):
        df, feats, _ = build_long(bars, stale)
        print(
            f"features stale={stale}: {df.shape} {len(feats)} feats {time.time()-t0:.0f}s",
            flush=True,
        )
        configs = [("lgb", True), ("ridge", True)]
        if not stale and not args.quick:
            configs += [("lgb", False), ("ridge", False)]
        for model, joint in configs:
            for h in hs:
                name = f"{model}_{'joint' if joint else 'sep'}{'_stale' if stale else ''}"
                scores, imp = walk_forward(df, feats, model, h, joint)
                res = H.evaluate(name, scores, h, close=close).assign(kind="ml")
                out.append(res)
                imps[(name, h)] = imp
                print(
                    res.round(4).to_string(index=False, header=False),
                    f"{time.time()-t0:.0f}s",
                    flush=True,
                )
        del df

    res = pd.concat(out, ignore_index=True)
    res.to_csv(H.ROOT / "results" / "ml_track.csv", index=False)
    imp_df = pd.DataFrame({f"{k[0]}|h{k[1]}": v for k, v in imps.items()})
    imp_df.to_csv(H.ROOT / "results" / "ml_track_importance.csv")
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    (H.ROOT / "results").mkdir(exist_ok=True)
    main()
