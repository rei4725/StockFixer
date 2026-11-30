"""1日の反転（score = -当日の騰落）を、売買の回転を減らして手数料に耐えられるかを試す。

dev の期間（HOLDOUT_START より前）だけを使う。読み込んだ直後に HOLDOUT_START 以降の行を捨てるので、
合図・σ・EWMA・翌日の騰落のどれも holdout の値に触れない（最後の dev の日は翌日の騰落が無いので落ちる）。

組み立て:
- 日 t の引けで合図を出し、t の引けで建て、t+1 の引けまでの騰落を受ける（harness と同じ約束。引けで合図と
  執行が同時なのは楽観。1日遅らせた感度も最良の型に付ける）
- 受ける騰落は、その日・その市場の等金額平均を引いた超過（|日次騰落|>MAX_ABS_DAILY は 0 = 平均と同じに置く）
- 上位−下位（LS）は両脚とも重み合計 1。結果は「片脚の資金あたり」の日次の超過（harness の long_short と同じ単位）
- 手数料: 毎日 sum|w_t - w_{t-1}| × 片道 bps（値動きによる重みのずれは無視）。harness の (入替率×2×bps) を両脚と同じ
- k 日持ち: 毎日 1/k の資金で新しい組を建て、k 日持つ（重なる帳簿）
- Sharpe は 日次の平均/標準偏差×√252、NW t はラグ 5、最大の落ち込みは日次の純益の累積和で測る

使い方: py -m sfr.reversal_track
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sfr.harness import COST_BPS, HOLDOUT_START, MAX_ABS_DAILY, MIN_NAMES, _nw_t, load_bars, panels

ROOT = Path(__file__).resolve().parent.parent
NW_LAG = 5


# ---------- 合図 ----------


def ewma_score(r: pd.DataFrame, halflife: float) -> pd.DataFrame:
    return (-r).ewm(halflife=halflife, min_periods=1).mean()


def sector_relative(r: pd.DataFrame) -> pd.DataFrame:
    """JP の証券コードの千の位を、業種の粗い代わりにする（13xx 水産・食品、4xxx 化学・薬、6xxx 機械・電機 …）。"""
    block = pd.Series({s: str(s)[0] for s in r.columns})
    rel = r.copy()
    for b, cols in block.groupby(block).groups.items():
        cols = list(cols)
        if len(cols) >= 5:
            rel[cols] = r[cols].sub(r[cols].mean(axis=1), axis=0)
        else:
            rel[cols] = r[cols].sub(r.mean(axis=1), axis=0)
    return -rel


# ---------- 選び方 ----------


def select(score: pd.DataFrame, q: float, legs: str) -> pd.DataFrame:
    """日ごとの上位 q を +1/n、下位 q を -1/n（legs='long' なら上位だけ）。"""
    ok = score.notna().sum(axis=1) >= MIN_NAMES
    pr = score.rank(axis=1, pct=True)
    lng = (pr > 1 - q).astype(float)
    w = lng.div(lng.sum(axis=1).replace(0, np.nan), axis=0)
    if legs == "ls":
        sht = (pr <= q).astype(float)
        w = w - sht.div(sht.sum(axis=1).replace(0, np.nan), axis=0)
    return w.where(ok, 0.0).fillna(0.0)


def stagger(w_sel: pd.DataFrame, k: int, open_days: pd.Series | None = None) -> pd.DataFrame:
    """毎日 1/k の資金で組を建て k 日持つ。open_days が False の日は組を建てない（その分は現金）。"""
    if open_days is not None:
        w_sel = w_sel.mul(open_days.reindex(w_sel.index).fillna(False).astype(float), axis=0)
    return w_sel.rolling(k, min_periods=1).sum() / k


def hysteresis(score: pd.DataFrame, enter: float, exit_: float, legs: str) -> pd.DataFrame:
    """上位 enter に入ったら建て、上位 exit_ から落ちるまで持つ（下位も対称）。等金額。"""
    pr = score.rank(axis=1, pct=True)
    ok = score.notna().sum(axis=1) >= MIN_NAMES
    out = np.zeros(score.shape)
    hold_l = np.zeros(score.shape[1], bool)
    hold_s = np.zeros(score.shape[1], bool)
    P = pr.to_numpy()
    for i in range(len(P)):
        if not ok.iloc[i]:
            hold_l[:] = hold_s[:] = False
            continue
        p = np.nan_to_num(P[i], nan=0.5)
        hold_l = (hold_l & (p > 1 - exit_)) | (p > 1 - enter)
        row = hold_l / max(hold_l.sum(), 1)
        if legs == "ls":
            hold_s = (hold_s & (p <= exit_)) | (p <= enter)
            row = row - hold_s / max(hold_s.sum(), 1)
        out[i] = row
    return pd.DataFrame(out, index=score.index, columns=score.columns)


# ---------- 損益 ----------


def next_excess(close: pd.DataFrame) -> pd.DataFrame:
    """行 t に、t の引け→t+1 の引けの、等金額平均を引いた超過。"""
    r = close.pct_change(fill_method=None).shift(-1)
    r = r.mask(r.abs() > MAX_ABS_DAILY)
    ex = r.sub(r.mean(axis=1), axis=0)
    ex = ex.fillna(0.0)
    ex.loc[~r.notna().any(axis=1)] = np.nan  # 翌日の値が無い日（dev の最後の日）は落とす
    return ex


def pnl(w: pd.DataFrame, ex: pd.DataFrame, cost_bps: float, lag: int = 0) -> pd.DataFrame:
    w = w.shift(lag).fillna(0.0) if lag else w
    w, ex = w.align(ex, join="inner")
    valid = ex.notna().all(axis=1)
    w, ex = w[valid], ex[valid]
    gross = (w * ex).sum(axis=1)
    turn = w.diff().abs().sum(axis=1)
    turn.iloc[0] = w.iloc[0].abs().sum()
    return pd.DataFrame({"gross": gross, "turn": turn, "net": gross - turn * cost_bps / 1e4})


def stats(p: pd.DataFrame, cost_bps: float) -> dict:
    p = p.iloc[20:]  # 立ち上がり（k 日の帳簿・EWMA が満ちるまで）を捨てる
    net10 = p["gross"] - p["turn"] * cost_bps / 1e4
    net20 = p["gross"] - p["turn"] * 2 * cost_bps / 1e4
    cum = net10.cumsum()
    sd = net10.std()
    return {
        "days": len(p),
        "gross_bp": p["gross"].mean() * 1e4,
        "turn": p["turn"].mean(),
        "net_bp": net10.mean() * 1e4,
        "net_t": _nw_t(net10, NW_LAG),
        "sharpe": net10.mean() / sd * np.sqrt(252) if sd > 0 else np.nan,
        "maxdd_pct": (cum - cum.cummax()).min() * 100,
        "net2x_bp": net20.mean() * 1e4,
        "net2x_t": _nw_t(net20, NW_LAG),
        "gross_t": _nw_t(p["gross"], NW_LAG),
    }


# ---------- 試す型 ----------


def variants(m: str, close: pd.DataFrame, volume: pd.DataFrame) -> dict[str, pd.DataFrame]:
    r = close.pct_change(fill_method=None)
    r = r.mask(r.abs() > MAX_ABS_DAILY)
    rev = -r
    out: dict[str, pd.DataFrame] = {}
    # A. 回転を減らす（LS）
    out["A01 q20 k1 (基準)"] = select(rev, 0.20, "ls")
    out["A02 q10 k1"] = select(rev, 0.10, "ls")
    out["A03 q05 k1"] = select(rev, 0.05, "ls")
    if m == "us":
        out["A07 q10 k5"] = stagger(select(rev, 0.10, "ls"), 5)
        out["A11 hyst 10/30"] = hysteresis(rev, 0.10, 0.30, "ls")
        return out
    out["A04 q20 k2"] = stagger(select(rev, 0.20, "ls"), 2)
    out["A05 q20 k3"] = stagger(select(rev, 0.20, "ls"), 3)
    out["A06 q20 k5"] = stagger(select(rev, 0.20, "ls"), 5)
    out["A07 q10 k5"] = stagger(select(rev, 0.10, "ls"), 5)
    out["A08 q05 k5"] = stagger(select(rev, 0.05, "ls"), 5)
    out["A09 EWMA hl3 q20 k1"] = select(ewma_score(r.fillna(0), 3), 0.20, "ls")
    out["A10 EWMA hl3 q10 k1"] = select(ewma_score(r.fillna(0), 3), 0.10, "ls")
    out["A11 hyst 10/30"] = hysteresis(rev, 0.10, 0.30, "ls")
    out["A12 hyst 5/20"] = hysteresis(rev, 0.05, 0.20, "ls")
    # B. 文脈で絞る（枠は q10 k5 に固定）
    sig20 = r.rolling(20, min_periods=15).std()
    out["B13 vol-scaled -r/σ20"] = stagger(select(rev / sig20, 0.10, "ls"), 5)
    vratio = volume / volume.rolling(20, min_periods=15).mean().shift(1)
    lowv = vratio.le(vratio.median(axis=1), axis=0)
    out["B14 出来高が平常以下だけ"] = stagger(
        select(rev.where(lowv), 0.20, "ls"), 5
    )  # 半分の母集団なので q20 で約同数
    mkt = r.mean(axis=1).abs()
    big = mkt > mkt.rolling(250, min_periods=60).median().shift(1)
    out["B15 市場が大きく動いた日だけ建てる"] = stagger(select(rev, 0.10, "ls"), 5, open_days=big)
    out["B16 業種の代わり(コード千の位)に対する反転"] = stagger(
        select(sector_relative(r), 0.10, "ls"), 5
    )
    # C. 買いだけ（等金額の市場に対する超過）
    out["C17 long q10 k5"] = stagger(select(rev, 0.10, "long"), 5)
    out["C18 long hyst 10/30"] = hysteresis(rev, 0.10, 0.30, "long")
    return out


def main() -> None:
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    bars = load_bars()
    bars = bars[bars["date"] < HOLDOUT_START]  # holdout には一切触れない
    close, volume = panels(bars, "close"), panels(bars, "volume")
    rows, keep = [], {}
    for m in ("jp", "us"):
        ex = next_excess(close[m])
        for name, w in variants(m, close[m], volume[m]).items():
            p = pnl(w, ex, COST_BPS[m])
            rows.append({"market": m, "variant": name, **stats(p, COST_BPS[m])})
            keep[(m, name)] = (w, ex)
    res = pd.DataFrame(rows)
    # 最良の型（JP、手数料後の NW t）に、1日遅らせた執行の感度を付ける
    jp = res[res.market == "jp"]
    best = jp.loc[jp["net_t"].idxmax(), "variant"]
    w, ex = keep[("jp", best)]
    lagged = {
        "market": "jp",
        "variant": f"{best} [1日遅れ執行]",
        **stats(pnl(w, ex, COST_BPS["jp"], lag=1), COST_BPS["jp"]),
    }
    res = pd.concat([res, pd.DataFrame([lagged])], ignore_index=True)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    res.to_csv(out / "reversal_track.csv", index=False)
    print("best(jp, net_t):", best)


if __name__ == "__main__":
    main()
