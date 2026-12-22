"""本番の指数の測り（python/results/backtest/index_strategies/<日付>.json）と試験場の数字を突き合わせる。

使い方（research/ から）: py -m sfr.lab_reconcile <JSON の場所>
出力: results/lab/reconcile.md

「流れ1倍・週の判定・200日線」の本番の行から始め、条件を1つずつ試験場のものに替える。初めの再現が本番と
年率 0.3 ポイントより離れたら、説明できない差があるとみなして止まる。
初めの再現だけは本番と同じ終わりの日まで使うので holdout に入る（holdout_log.md に書く。選びには使わない）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sfr import index_trend as it
from sfr.harness import HOLDOUT_START
from sfr.lab import RESULTS, TODAY_CORE
from sfr.lab_judge import stats
from sfr.lab_sim import Costs, first_ready, simulate

LIMIT = 0.003


def measure(
    close: pd.Series, start: str, costs: Costs, lag: int, hold_shares: bool
) -> tuple[float, float]:
    r = simulate(close, [TODAY_CORE], costs, lag=lag, hold_shares=hold_shares)
    s = stats(r.loc[start:]).iloc[0]
    return float(s.cagr), float(s.maxdd)


def main() -> None:
    prod = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    row = next(
        r
        for r in prod["regime_variant_sweep"]
        if (r["leverage"], r["speed"], r["sizing"]) == (1.0, "weekly", "fixed")
    )
    start, end = prod["period"]["start"], prod["period"]["end"]
    px = it.load()
    spy, tr = px["SPY"].dropna(), px["^SP500TR"].dropna()
    dev = tr[tr.index < HOLDOUT_START]
    spy_dev = spy[spy.index < HOLDOUT_START]
    rate = Costs.flat(row["one_way_cost"], 0.03)
    paper = Costs.paper(10_000_000)
    first = f"{max(first_ready(dev, [TODAY_CORE]), pd.Timestamp('1989-01-01')):%Y-%m-%d}"
    steps = [
        ("本番の結果", (row["cagr"], -row["max_drawdown"])),
        (
            "試験場の計算で再現（SPY、同じ期間、遅れ1日、片道 0.43%）",
            measure(spy.loc[start:end], start, rate, 1, False),
        ),
        (
            f"終わりを {HOLDOUT_START:%Y-%m-%d} の前までにする",
            measure(spy_dev.loc[start:], start, rate, 1, False),
        ),
        ("200日線の助走に、始まりより前の値も使う", measure(spy_dev, start, rate, 1, False)),
        ("SPY を ^SP500TR に替える", measure(dev, start, rate, 1, False)),
        ("約定の遅れを2日にする", measure(dev, start, rate, 2, False)),
        ("手数料の上限 16.5ドルを入れる（元手 1,000万円）", measure(dev, start, paper, 2, True)),
        (f"始まりを {first} にする（試験場の数字）", measure(dev, first, paper, 2, True)),
    ]
    gap = steps[1][1][0] - steps[0][1][0]
    out = [
        "# 本番の測りと試験場の突き合わせ",
        "",
        f"本番: `{Path(sys.argv[1]).name}` の流れ1倍・週の判定（{start}〜{end}）。上から条件を1つずつ替えた。",
        "",
        "| 条件 | 年率 | 最大の落ち込み | 年率の動き |",
        "|---|---|---|---|",
    ]
    before = None
    for name, (cagr, dd) in steps:
        move = "" if before is None else f"{(cagr - before) * 100:+.2f}"
        out.append(f"| {name} | {cagr * 100:.2f}% | {dd * 100:.1f}% | {move} |")
        before = cagr
    ok = abs(gap) <= LIMIT
    out += [
        "",
        f"説明できない残り（再現 − 本番）は年率 {gap * 100:+.2f} ポイント。"
        f"線は {LIMIT * 100:.1f} ポイントなので、{'先へ進んでよい' if ok else '進まない'}。",
        "",
        "現金の利回りは、どの行も 0。1倍なので借りる費用は出ない。",
    ]
    RESULTS.mkdir(parents=True, exist_ok=True)
    text = "\n".join(out) + "\n"
    (RESULTS / "reconcile.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
