"""ルールの合図の実績（rule_signal_outcomes）を、相場との差と日ごとに固めた t で測り直す。

rule_signal_outcomes の signed_return は signal × (合図の日の引け→h 日後の引け) である（足と 93% が完全一致）。
ここでは、同じ日の JP の銘柄の平均を引いた超過分に直す。同じ日の合図は値動きが似るので、
日ごとに平均してから、日の並びで Newey-West（ラグ h-1）の t を出す。

この記録は 2026-05-18 以後の実績で、台の holdout の窓（06-01 以後）とほぼ重なる。
合図の作り方を見て選び直すものではなく、出来上がったルールの記録を読むだけなので、holdout_log.md に残して使う。

使い方: py -m sfr.rules_check
"""

from __future__ import annotations

import datetime as _dt

import pandas as pd
from sfr.harness import ROOT, _nw_t, forward_excess, load_bars, panels


def main() -> None:
    with open(ROOT / "holdout_log.md", "a", encoding="utf-8") as f:
        f.write(
            f"- {_dt.datetime.now():%Y-%m-%d %H:%M} rules_check（出来上がったルールの実績を読むだけ）\n"
        )
    ro = pd.read_parquet(ROOT / "data" / "rule_outcomes.parquet")
    ro["signal_date"] = pd.to_datetime(ro["signal_date"])
    ro["symbol"] = ro["symbol"].astype(str)
    close = panels(load_bars())["jp"]
    rows = []
    for h in sorted(ro["horizon"].unique()):
        ex = forward_excess(close, int(h)).stack().rename("ex").reset_index()
        ex.columns = ["signal_date", "symbol", "ex"]
        sub = ro[ro["horizon"] == h].merge(ex, on=["signal_date", "symbol"], how="inner")
        sub["sx"] = sub["signal"] * sub["ex"]
        for keys, g in sub.groupby(["rule_name", "signal"]):
            per_day = g.groupby("signal_date")["sx"].mean()
            rows.append(
                {
                    "rule": keys[0],
                    "side": "long" if keys[1] > 0 else "short",
                    "h": int(h),
                    "n": len(g),
                    "days": len(per_day),
                    "raw_hit": (g["signed_return"] > 0).mean(),
                    "ex_hit": (g["sx"] > 0).mean(),
                    "ex_mean": per_day.mean(),
                    "ex_t_by_day": _nw_t(per_day, max(int(h) - 1, 0)),
                }
            )
    res = pd.DataFrame(rows).sort_values(["h", "ex_t_by_day"], ascending=[True, False])
    pd.set_option("display.width", 200)
    print(res.round(4).to_string(index=False))
    res.to_csv(ROOT / "results_rules.csv", index=False)


if __name__ == "__main__":
    main()
