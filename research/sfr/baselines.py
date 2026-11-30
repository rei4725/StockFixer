"""素朴な基準の合図。どれも日 t の引けまでの情報だけで作る。

使い方: py -m sfr.baselines
"""

from __future__ import annotations

import pandas as pd
from sfr.harness import evaluate, load_bars, panels


def signals(close: pd.DataFrame, volume: pd.DataFrame) -> dict[str, pd.DataFrame]:
    r = close.pct_change(fill_method=None)
    return {
        "rev1": -r,
        "rev5": -(close / close.shift(5) - 1),
        "mom20_skip1": close.shift(1) / close.shift(21) - 1,
        "mom120_skip5": close.shift(5) / close.shift(125) - 1,
        "lowvol20": -r.rolling(20).std(),
        "vol_shock": -(volume / volume.rolling(20).mean()),
        "near_high60": close / close.rolling(60).max(),
    }


def main() -> None:
    bars = load_bars()
    close, volume = panels(bars, "close"), panels(bars, "volume")
    per_market = {m: signals(close[m], volume[m]) for m in close}
    names = list(next(iter(per_market.values())))
    out = []
    for name in names:
        for h in (1, 5, 20):
            out.append(evaluate(name, {m: per_market[m][name] for m in close}, h, close=close))
            if name in ("rev1", "rev5"):
                stale = {m: per_market[m][name].shift(1) for m in close}  # 今の本番と同じ1日遅れ
                out.append(evaluate(name + "_stale", stale, h, close=close))
    res = pd.concat(out, ignore_index=True)
    pd.set_option("display.width", 200)
    print(res.round(4).to_string(index=False))
    res.to_csv("results_baselines.csv", index=False)


if __name__ == "__main__":
    main()
