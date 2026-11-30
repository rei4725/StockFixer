"""StockFixer の6つのルールを、足（bars.parquet）から計算し直して、5年の dev で測る。

ルールの写し元: C:/src/StockFixer/python/src/rule_engine/rules/technical.py（引数は既定値のまま。
本番の _RULE_INSTANCES も既定値で作る）。指標は src/market_data/technical.py の
add_technical_indicators と同じ ta の呼び方（MACD 12/26/9, EMA 12/26, ATR 14, RSI 14, BB 20/2, fillna=True）。

本番は毎日 yfinance の period="90d"（およそ60本）を取り、その窓の中で指標を計算し、最後の足の合図を使う。
- mode="window": 本番と同じく、日 d ごとに (d-90日, d] の足だけで計算する（遅い。突き合わせ用）
- mode="full": 銘柄ごとに全期間で1回だけ計算する（速い。dev の計測用）。
  再帰の指標（EMA/RSI/ATR/MACD）の初期値の影響は60本でほぼ消えるので、差は小さい（突き合わせで確かめる）

銘柄ごとの「最優秀ルール」（rule_best_by_symbol）は、3年の後ろ向きの成績で選んだものなので、
全期間で選ぶと先を見る。ここでは選ばず、6つのルールを全銘柄にあてて測る（引数の選び直しも無い）。

使い方:
  py -m sfr.rules_backtest check   # 2026-05-18..11-25 を rule_outcomes と突き合わせる（holdout_log に残す）
  py -m sfr.rules_backtest eval    # dev（HOLDOUT_START より前）だけで測る
"""

from __future__ import annotations

import datetime as _dt
import sys

import pandas as pd
import ta
from sfr.harness import COST_BPS, HOLDOUT_START, ROOT, _nw_t, forward_excess, load_bars, panels

RULES = [
    "bollinger_band",
    "rsi_contrarian",
    "volume_breakout",
    "ema_momentum",
    "macd_rsi",
    "volatility_breakout",
]
HORIZONS = [1, 5, 20]
LOOKBACK_DAYS = 90
RESULTS = ROOT / "results"


# ---- 指標（market_data/technical.py の add_technical_indicators の、ルールが使う分だけ） ----
def indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    n = max(len(df), 1)
    macd_slow = max(2, min(26, n))
    macd_fast = max(1, min(12, macd_slow - 1))
    macd_sign = max(1, min(9, macd_slow))
    macd = ta.trend.MACD(
        close=df["Close"],
        window_slow=macd_slow,
        window_fast=macd_fast,
        window_sign=macd_sign,
        fillna=True,
    )
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["ema_fast"] = ta.trend.EMAIndicator(
        close=df["Close"], window=max(1, min(12, n)), fillna=True
    ).ema_indicator()
    df["ema_slow"] = ta.trend.EMAIndicator(
        close=df["Close"], window=max(1, min(26, n)), fillna=True
    ).ema_indicator()
    complete = df.dropna(subset=["High", "Low", "Close"])
    if complete.empty:
        df["atr"] = 0.0
    else:
        df["atr"] = (
            ta.volatility.AverageTrueRange(
                high=complete["High"],
                low=complete["Low"],
                close=complete["Close"],
                window=min(max(1, min(14, n)), len(complete)),
                fillna=True,
            )
            .average_true_range()
            .reindex(df.index)
            .ffill()
            .fillna(0.0)
        )
    df["rsi"] = ta.momentum.RSIIndicator(
        close=df["Close"], window=max(1, min(14, n)), fillna=True
    ).rsi()
    bb = ta.volatility.BollingerBands(
        close=df["Close"], window=max(1, min(20, n)), window_dev=2, fillna=True
    )
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_middle"] = bb.bollinger_mavg()
    df["bb_lower"] = bb.bollinger_lband()
    return df


# ---- ルール（rule_engine/rules/technical.py の generate_signal の写し。既定の引数） ----
def _sig(index, buy, sell) -> pd.Series:
    s = pd.Series(0, index=index)
    s[buy] = 1
    s[sell] = -1  # 本番と同じく、売りが後から上書きする
    return s


def rule_signals(df: pd.DataFrame) -> pd.DataFrame:
    close, vol = df["Close"], df["Volume"]
    out = {}
    # volume_breakout(volume_ratio=2.0, volume_ma_window=20, breakout_window=20, sell_window=10)
    vol_spike = vol > vol.rolling(20, min_periods=5).mean() * 2.0
    brk = close >= close.rolling(20, min_periods=5).max().shift(1)
    bdn = close < close.rolling(10, min_periods=3).min().shift(1)
    out["volume_breakout"] = _sig(df.index, vol_spike & brk, bdn)
    # ema_momentum: 指標の ema_fast/ema_slow を使う（列があるので）
    ef, es = df["ema_fast"], df["ema_slow"]
    out["ema_momentum"] = _sig(
        df.index, (ef > es) & (close > ef) & (close.pct_change() > 0), ef < es
    )
    # rsi_contrarian(30, 70)
    out["rsi_contrarian"] = _sig(df.index, df["rsi"] < 30.0, df["rsi"] > 70.0)
    # bollinger_band(sell_at_upper=False): 下限割れ買い / 中線越え売り
    out["bollinger_band"] = _sig(df.index, close < df["bb_lower"], close > df["bb_middle"])
    # macd_rsi(rsi_filter=60)
    m, ms = df["macd"], df["macd_signal"]
    mp, sp = m.shift(1), ms.shift(1)
    out["macd_rsi"] = _sig(
        df.index, (mp <= sp) & (m > ms) & (df["rsi"] < 60.0), (mp >= sp) & (m < ms)
    )
    # volatility_breakout(buy_k=1.0, sell_k=1.5)
    pc, pa = close.shift(1), df["atr"].shift(1)
    out["volatility_breakout"] = _sig(df.index, close > pc + 1.0 * pa, close < pc - 1.5 * pa)
    return pd.DataFrame(out)


def _frame(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("date").set_index("date")
    return g.rename(
        columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
    )[["Open", "High", "Low", "Close", "Volume"]].astype(float)


def signals_full(bars: pd.DataFrame) -> pd.DataFrame:
    """銘柄ごとに全期間で計算。返り値は long 形式（date, symbol, rule, signal）。0 も含む。"""
    parts = []
    for sym, g in bars.groupby("symbol"):
        df = _frame(g)
        if len(df) < 20:
            continue
        s = rule_signals(indicators(df))
        s = s.iloc[19:]  # 本番は足が20本未満なら出さない
        s = s.stack().rename("signal").reset_index()
        s.columns = ["date", "rule", "signal"]
        s["symbol"] = sym
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def signals_window(bars: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """本番の通り、日 d ごとに (d-90日, d] の足だけで計算した、d の合図。"""
    rows = []
    for sym, g in bars.groupby("symbol"):
        df = _frame(g)
        idx = df.index
        for d in dates:
            if d not in idx:
                continue
            w = df[(idx > d - pd.Timedelta(days=LOOKBACK_DAYS)) & (idx <= d)]
            if len(w) < 20:
                continue
            last = rule_signals(indicators(w)).iloc[-1]
            for r in RULES:
                rows.append((d, sym, r, int(last[r])))
    return pd.DataFrame(rows, columns=["date", "symbol", "rule", "signal"])


# ---- 2. 突き合わせ ----
def port_check() -> pd.DataFrame:
    with open(ROOT / "holdout_log.md", "a", encoding="utf-8") as f:
        f.write(
            f"- {_dt.datetime.now():%Y-%m-%d %H:%M} rules_backtest check（ルールの写しの突き合わせだけ。選び直しには使わない）\n"  # noqa: E501
        )
    bars = load_bars()
    bars = bars[bars["market"] == "jp"]
    ro = pd.read_parquet(ROOT / "data" / "rule_outcomes.parquet")
    ro = ro[(ro["market"] == "jp") & (ro["horizon"] == ro["horizon"].min())].copy()
    ro["date"] = pd.to_datetime(ro["signal_date"])
    ro = ro.rename(columns={"rule_name": "rule", "signal": "rec"})[
        ["date", "symbol", "rule", "rec"]
    ]
    dates = pd.DatetimeIndex(sorted(ro["date"].unique()))
    bars = bars[bars["symbol"].isin(ro["symbol"].unique())]
    # 窓の計算には d-90日 からの足が要る
    bars = bars[bars["date"] > dates.min() - pd.Timedelta(days=LOOKBACK_DAYS + 5)]
    win = signals_window(bars, dates).rename(columns={"signal": "win"})
    full = signals_full(load_bars().query("market == 'jp'")).rename(columns={"signal": "full"})
    m = ro.merge(win, on=["date", "symbol", "rule"], how="left").merge(
        full, on=["date", "symbol", "rule"], how="left"
    )
    m.to_parquet(RESULTS / "rules_port_check.parquet", index=False)
    rows = []
    for (r, rec), g in m.groupby(["rule", "rec"]):
        has = g["win"].notna()
        rows.append(
            {
                "rule": r,
                "side": "long" if rec > 0 else "short",
                "n_rec": len(g),
                "no_bar": int((~has).sum()),
                "match_window": (g.loc[has, "win"] == rec).mean(),
                "match_full": (g.loc[has, "full"] == rec).mean(),
                "window_is_0": (g.loc[has, "win"] == 0).mean(),
                "window_opposite": (g.loc[has, "win"] == -rec).mean(),
            }
        )
    for r, g in m.groupby("rule"):
        has = g["win"].notna()
        rows.append(
            {
                "rule": r,
                "side": "all",
                "n_rec": len(g),
                "no_bar": int((~has).sum()),
                "match_window": (g.loc[has, "win"] == g.loc[has, "rec"]).mean(),
                "match_full": (g.loc[has, "full"] == g.loc[has, "rec"]).mean(),
                "window_is_0": (g.loc[has, "win"] == 0).mean(),
                "window_opposite": (g.loc[has, "win"] == -g.loc[has, "rec"]).mean(),
            }
        )
    res = pd.DataFrame(rows)
    # 窓と全期間の合図そのものの一致（記録の有無を問わず、重なりの全日・全ルール）
    wf = win.merge(full, on=["date", "symbol", "rule"], how="inner")
    agree = (
        wf.groupby("rule")
        .apply(lambda g: (g["win"] == g["full"]).mean(), include_groups=False)
        .rename("window_vs_full")
    )
    res = res.merge(agree.reset_index(), on="rule", how="left")
    res.to_csv(RESULTS / "rules_port_check.csv", index=False)
    print(res.round(4).to_string(index=False))
    recall_check(win, ro)
    return res


def recall_check(win: pd.DataFrame, ro: pd.DataFrame) -> None:
    """rule_best_history がある 11-09 以後で、割り当てられたルールの合図が 0 でない日が記録にあるか。"""
    from sfr.extract import copy_csv

    hist = copy_csv(
        "SELECT evaluated_on, symbol, best_rule FROM rule_best_history WHERE market = 'jp'"
    )
    hist["evaluated_on"] = pd.to_datetime(hist["evaluated_on"])
    w = win[win["win"] != 0]
    w = w[w["date"] > hist["evaluated_on"].min()].sort_values("date")
    hist = hist.sort_values("evaluated_on")
    w = pd.merge_asof(
        w,
        hist.rename(columns={"evaluated_on": "date"}),
        on="date",
        by="symbol",
        allow_exact_matches=False,
    )
    w = w[w["best_rule"] == w["rule"]]
    w = w[w["date"] <= ro["date"].max()]
    got = w.merge(ro, on=["date", "symbol", "rule"], how="left")
    print(
        f"\nrecall（{w['date'].min():%m-%d}..{w['date'].max():%m-%d}、割り当てのルールで写しが 0 でない {len(got)} 件）: "  # noqa: E501
        f"記録にある {got['rec'].notna().mean():.3f}、うち向き一致 {(got['rec'] == got['win']).mean():.3f}"
    )
    print(
        got.groupby("rule")
        .apply(
            lambda g: pd.Series({"n": len(g), "in_record": g["rec"].notna().mean()}),
            include_groups=False,
        )
        .round(3)
        .to_string()
    )


# ---- 3. dev の計測 ----
def _targets(close: pd.DataFrame, h: int) -> pd.DataFrame:
    """ex: 台の的（同じ日の中央値との差）。ex_dm: 同じ日の全銘柄の平均との差。

    騰落は右に裾が長いので、中央値との差の平均は 0 より大きい（どの銘柄を買っても正に見え、
    どれを売っても負に見える）。向きの片寄りを除くため、平均との差も並べて測る。
    """
    ex = forward_excess(close, h)
    ex = ex[ex.index < HOLDOUT_START]
    dm = ex.sub(ex.mean(axis=1), axis=0)
    out = pd.concat({"ex": ex.stack(), "ex_dm": dm.stack()}, axis=1).reset_index()
    out.columns = ["date", "symbol", "ex", "ex_dm"]
    return out


def evaluate_dev() -> pd.DataFrame:
    bars = load_bars()
    jp = bars[bars["market"] == "jp"]
    close = panels(bars)["jp"]
    close = close[
        close.index < HOLDOUT_START
    ]  # 的も dev の値段だけで作る（holdout の値段を使わない）
    sig = signals_full(jp)
    sig = sig[(sig["signal"] != 0) & (sig["date"] < HOLDOUT_START)]
    cost_rt = 2 * COST_BPS["jp"] / 1e4
    rows, yr = [], []
    for h in HORIZONS:
        tg = _targets(close, h)
        lag = max(h - 1, 0)
        base = tg.groupby("date")["ex"].mean()  # 全銘柄を持ったときの、中央値との差
        sub = sig.merge(tg, on=["date", "symbol"], how="inner")
        sub["sx"] = sub["signal"] * sub["ex"]
        sub["sx_dm"] = sub["signal"] * sub["ex_dm"]
        for (r, s), g in sub.groupby(["rule", "signal"]):
            per_day = g.groupby("date")["sx"].mean()
            dm_day = g.groupby("date")["sx_dm"].mean()
            net_day = per_day - cost_rt
            dm_net = dm_day - cost_rt
            rows.append(
                {
                    "rule": r,
                    "side": "long" if s > 0 else "short",
                    "h": h,
                    "n": len(g),
                    "days": len(per_day),
                    "ex_hit": (g["sx"] > 0).mean(),
                    "ex_mean_bps": per_day.mean() * 1e4,
                    "nw_t": _nw_t(per_day, lag),
                    "net_mean_bps": net_day.mean() * 1e4,
                    "net_t": _nw_t(net_day, lag),
                    "all_mean_bps": s * base.reindex(per_day.index).mean() * 1e4,
                    "dm_hit": (g["sx_dm"] > 0).mean(),
                    "dm_mean_bps": dm_day.mean() * 1e4,
                    "dm_t": _nw_t(dm_day, lag),
                    "dm_net_bps": dm_net.mean() * 1e4,
                    "dm_net_t": _nw_t(dm_net, lag),
                }
            )
            for y, gy in dm_day.groupby(dm_day.index.year):
                yr.append(
                    {
                        "rule": r,
                        "side": "long" if s > 0 else "short",
                        "h": h,
                        "year": y,
                        "days": len(gy),
                        "dm_mean_bps": gy.mean() * 1e4,
                        "dm_t": _nw_t(gy, lag),
                    }
                )
    res = pd.DataFrame(rows).sort_values(["rule", "side", "h"])
    res.to_csv(RESULTS / "rules_backtest.csv", index=False)
    yr = pd.DataFrame(yr)
    yr.to_csv(RESULTS / "rules_backtest_by_year.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))
    for col in ["nw_t", "dm_t"]:
        t = res[col]
        print(
            f"{col}: {len(res)} 本のうち |t|>2 は {(t.abs() > 2).sum()} 本（t>2 {(t > 2).sum()}, t<-2 {(t < -2).sum()}）、"  # noqa: E501
            f"偶然なら約 {0.0455 * len(res):.1f} 本。|t|>3.19（Bonferroni 5%）は {(t.abs() > 3.19).sum()} 本"
        )
    keep = res[(res["dm_t"] > 2) | (res["nw_t"] > 2)][["rule", "side", "h"]]
    print(yr.merge(keep, on=["rule", "side", "h"]).round(2).to_string(index=False))
    return res


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "eval"
    if cmd == "check":
        port_check()
    else:
        evaluate_dev()


if __name__ == "__main__":
    main()
