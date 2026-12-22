"""指数の核の試験場: 決めた組の一覧を長い値動きで一度に比べ、合否を出す（dev のみ）。

使い方（research/ から）:
  1. lab/<日付>-<名前>.toml を書き、結果を見る前に commit する（commit していなければ止まる）
  2. py -m sfr.lab lab/<日付>-<名前>.toml
出力: results/lab/<名前>.md と .csv（全部の組）、台帳 lab/ledger.csv に1行

選び方と合格の線は sfr/lab_judge.py、設計は docs/superpowers/specs/2026-12-22-index-lab-design.md。
落とすための場所であり、残った案だけを紙の口座へ送る。本番の値は変えない。
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from sfr import index_trend as it
from sfr.harness import HOLDOUT_START, ROOT
from sfr.lab_config import LabConfig, Market, committed_sha, load_config
from sfr.lab_judge import Verdict, groups, judge, stats
from sfr.lab_sim import Combo, Costs, first_ready, simulate

LEDGER = ROOT / "lab" / "ledger.csv"
RESULTS = ROOT / "results" / "lab"
IRX = "^IRX"
US = {"^SP500TR", "^GSPC", "SPY"}  # 現金の利回りの参考に ^IRX を使う市場
TODAY_CORE = Combo("ma200", "fixed", 1.0, "week", 0.0)  # 今の本番の核に近い組
LINE_NAMES = {
    1: "落ち込みの線を守る組から選ぶ",
    2: "年率が買い持ちより上",
    3: "隣の組も良い",
    4: "選びに使っていない市場",
    5: "分けて選び、残りで採点",
}


@dataclass(frozen=True)
class RunResult:
    table: pd.DataFrame  # 元手ごと・組ごとの数字
    verdicts: dict[int, Verdict]  # 元手 → 合否（現金の利回り 0）
    with_cash: dict[int, Verdict]  # 参考: 現金に ^IRX を付けたとき
    distinct: int  # 決める元手で、日々の騰落が違う組の数
    split_pool: int  # 線5の候補の数（前に試した組を含む）
    periods: dict[str, tuple[str, str]]


def market_close(px: pd.DataFrame, symbol: str, end: str | None = None) -> pd.Series:
    """holdout より前の終値。欠けた日は除く。"""
    if symbol not in px:
        raise SystemExit(f"値動きに {symbol} が無い。py -m sfr.fetch_long --index-only で取り直す")
    c = px[symbol].dropna()
    c = c[c.index < HOLDOUT_START]
    return c[c.index <= end] if end else c


def market_returns(
    px: pd.DataFrame, market: Market, combos: list[Combo], costs: Costs, with_cash: bool = False
) -> tuple[pd.DataFrame, pd.Series]:
    """市場の（組の日々の騰落, 買い持ちの日々の騰落）。全部の組で同じ日から始める。"""
    c = market_close(px, market.symbol, market.end)
    cash = None
    if with_cash and market.symbol in US:
        cash = (px[IRX].ffill().reindex(c.index) / 100 / 252).clip(lower=0)
    rets = simulate(c, combos, costs, cash)
    turn = rets.attrs.pop("turnover")
    first = max(first_ready(c, combos), pd.Timestamp(market.start))
    rets = rets.loc[first:]
    rets.attrs["per_year"] = (turn.loc[first:].sum() * 252 / len(rets)).to_dict()
    return rets, c.pct_change(fill_method=None).loc[first:]


def run(cfg: LabConfig, px: pd.DataFrame, prior: list[Combo]) -> RunResult:
    mine = list(cfg.combos)
    extra = [c for c in dict.fromkeys(prior) if c not in set(mine)]
    pool = mine + extra
    tables, verdicts, cashed, periods, distinct = [], {}, {}, {}, 0
    for capital in cfg.capitals_jpy:
        costs = Costs.paper(capital, cfg.usd_jpy)

        def side(with_cash: bool, costs: Costs = costs):
            full, bh = market_returns(px, cfg.main, pool, costs, with_cash)
            checks = {m.symbol: market_returns(px, m, mine, costs, with_cash) for m in cfg.checks}
            return full, bh, checks

        full, bh, checks = side(False)
        verdicts[capital] = judge(cfg.lines, (full[mine], bh), checks, full[extra])
        f2, b2, c2 = side(True)
        cashed[capital] = judge(cfg.lines, (f2[mine], b2), c2, f2[extra])

        same = groups(full[mine])
        if capital == cfg.decide_capital_jpy:
            distinct = len(set(same.values()))
        t = pd.DataFrame([asdict(c) for c in mine])
        t.insert(0, "capital_jpy", capital)
        t["same_as"] = ["" if same[c] == c else same[c].label() for c in mine]
        t["turnover_per_year"] = [full.attrs["per_year"][c] for c in mine]
        sides = {cfg.main.symbol: (full[mine], bh), **checks}
        for m in cfg.references:
            sides[m.symbol] = market_returns(px, m, mine, costs)
        for symbol, (r, b) in sides.items():
            s, h = stats(r), stats(b.to_frame("bh")).loc["bh"]
            t[f"cagr {symbol}"], t[f"maxdd {symbol}"] = s.cagr.to_numpy(), s.maxdd.to_numpy()
            t[f"bh_cagr {symbol}"], t[f"bh_maxdd {symbol}"] = h.cagr, h.maxdd
            periods[symbol] = (f"{r.index[0]:%Y-%m-%d}", f"{r.index[-1]:%Y-%m-%d}")
        tables.append(t)
    return RunResult(
        pd.concat(tables, ignore_index=True), verdicts, cashed, distinct, len(pool), periods
    )


# ---------- 台帳 ----------
def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def tried_so_far(path: Path) -> int:
    return sum(int(r["new"]) for r in _rows(path))


def prior_combos(path: Path, cfg: LabConfig) -> list[Combo]:
    """台帳にある TOML の組の全部（同じ主な市場で試したものだけ）。TOML が無い古い行は入らない。"""
    seen: dict[Combo, None] = {}
    for name in dict.fromkeys(r["toml"] for r in _rows(path) if r["toml"]):
        old = load_config(ROOT / "lab" / name)
        if old.main.symbol == cfg.main.symbol:
            seen.update(dict.fromkeys(old.combos))
    return list(seen)


def append_ledger(
    path: Path, cfg: LabConfig, sha: str, *, distinct: int, new: int, chosen: str, passed: bool
) -> None:
    row = dict(
        date=f"{dt.date.today():%Y-%m-%d}",
        name=cfg.name,
        toml=cfg.path.name,
        toml_sha=sha,
        written=len(cfg.combos),
        distinct=distinct,
        new=new,
        total=tried_so_far(path) + new,
        chosen=chosen,
        passed=passed,
        note="",
    )
    with path.open("a", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, list(row), lineterminator="\n").writerow(row)


# ---------- 表 ----------
def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _man(jpy: int) -> str:
    return f"{jpy // 10_000:,}万円"


def _verdict(v: Verdict) -> list[str]:
    if v.chosen is None:
        return [
            f"**不合格（選べる組なし）**。買い持ちは {_pct(v.bh_cagr)} / {_pct(v.bh_maxdd)}",
            "",
        ]
    detail = {
        1: f"{v.chosen.label()}: {_pct(v.cagr)} / {_pct(v.maxdd)}",
        2: f"買い持ち {_pct(v.bh_cagr)} / {_pct(v.bh_maxdd)}",
        3: f"隣 {v.near_all} のうち {v.near_ok}",
        4: "、".join(
            f"{c.symbol} {_pct(c.cagr)} / {_pct(c.maxdd)}"
            f"（買い持ち {_pct(c.bh_cagr)} / {_pct(c.bh_maxdd)}）{'○' if c.passed else '×'}"
            for c in v.checks
        ),
        5: f"残りの半分で買い持ちを上回った割合 {_pct(v.split_share)}",
    }
    first4 = all(v.lines[i] for i in range(1, 5))
    word = "合格" if v.passed else "不合格"
    if first4 and not v.passed:
        word = "不合格（指数並みの保険。勝てるとは言えない）"
    rows = [f"| {i} {LINE_NAMES[i]} | {'○' if v.lines[i] else '×'} | {detail[i]} |" for i in detail]
    return [
        f"**{word}**",
        "",
        "| 線 | 合否 | 数字（年率 / 最大の落ち込み） |",
        "|---|---|---|",
        *rows,
        "",
    ]


def _top(cfg: LabConfig, res: RunResult, capital: int, n: int = 10) -> list[str]:
    main = cfg.main.symbol
    t = res.table[(res.table.capital_jpy == capital) & (res.table.same_as == "")]
    top = t[t[f"maxdd {main}"] > cfg.lines.max_drawdown].nlargest(n, f"cagr {main}")
    core = res.table[
        (res.table.capital_jpy == capital)
        & (res.table[list(asdict(TODAY_CORE))] == pd.Series(asdict(TODAY_CORE))).all(axis=1)
    ]
    symbols = [main, *(m.symbol for m in (*cfg.checks, *cfg.references))]
    out = ["| 組 | " + " | ".join(symbols) + " | 年の売買量 |", "|---" * (len(symbols) + 2) + "|"]
    for mark, frame in (("", top), ("今の核に近い組: ", core)):
        for row in frame.to_dict("records"):
            name = Combo(*(row[k] for k in asdict(TODAY_CORE))).label()
            nums = [f"{_pct(row[f'cagr {s}'])} / {_pct(row[f'maxdd {s}'])}" for s in symbols]
            out.append(f"| {mark}{name} | {' | '.join(nums)} | {row['turnover_per_year']:.1f}倍 |")
    bh = t.iloc[0]
    nums = [f"{_pct(bh[f'bh_cagr {s}'])} / {_pct(bh[f'bh_maxdd {s}'])}" for s in symbols]
    return [*out, f"| 買い持ち | {' | '.join(nums)} | 0倍 |", ""]


def report(cfg: LabConfig, res: RunResult, sha: str, tried: int) -> str:
    decide = res.verdicts[cfg.decide_capital_jpy]
    out = [
        f"# 試験場 {cfg.name}",
        "",
        f"問い: {cfg.question}",
        "",
        f"- 答え（元手 {_man(cfg.decide_capital_jpy)} で決める）: **{'合格' if decide.passed else '不合格'}**",
        f"- 書いた組 {len(cfg.combos)}、違う結果になった組 {res.distinct}、これまでの累計 {tried}、"
        f"線5の候補 {res.split_pool}",
        f"- TOML の commit: {sha}",
        f"- 値動きの最後の日: {max(p[1] for p in res.periods.values())}"
        f"（{HOLDOUT_START:%Y-%m-%d} 以後は使っていない）",
        "- 期間: " + "、".join(f"{s} {a}〜{b}" for s, (a, b) in res.periods.items()),
        "- 税は入れていない。売買の多い組ほど、実際より良く見える",
        "- ^GSPC の 1960〜1988年は vol_target で一度見ているので、まっさらな確かめではない。^GSPC と"
        " ^FTSE は配当を含まない",
        "",
    ]
    for capital, v in res.verdicts.items():
        out += [f"## 元手 {_man(capital)}", "", *_verdict(v)]
        out += ["線を守る組の上から10（同じ結果は1つに数える）:", "", *_top(cfg, res, capital)]
        c = res.with_cash[capital]
        out += [f"### 参考: 余った現金に {IRX} の利回りを付けると", "", *_verdict(c)]
    return "\n".join(out).rstrip() + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("toml", type=Path)
    cfg = load_config(ap.parse_args().toml)
    if cfg.path.resolve().parent != LEDGER.parent.resolve():
        raise SystemExit("TOML は research/lab/ に置く（後の回が、前に試した組を読み直すため）")
    sha = committed_sha(cfg.path)
    prior = prior_combos(LEDGER, cfg)
    new = len(set(cfg.combos) - set(prior))
    res = run(cfg, it.load(), prior)
    RESULTS.mkdir(parents=True, exist_ok=True)
    text = report(cfg, res, sha, tried_so_far(LEDGER) + new)
    (RESULTS / f"{cfg.name}.md").write_text(text, encoding="utf-8", newline="\n")
    res.table.round(6).to_csv(RESULTS / f"{cfg.name}.csv", index=False, lineterminator="\n")
    v = res.verdicts[cfg.decide_capital_jpy]
    append_ledger(
        LEDGER,
        cfg,
        sha,
        distinct=res.distinct,
        new=new,
        chosen=v.chosen.label() if v.chosen else "",
        passed=v.passed,
    )
    print(text)


if __name__ == "__main__":
    main()
