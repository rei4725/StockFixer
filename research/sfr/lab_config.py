"""試験場の入力（research/lab/*.toml）の読みと検査。書けるのは決めた軸の値だけで、コードは書けない。

知らない欄・範囲の外の値は、既定の値に置き換えずに止める。
"""

from __future__ import annotations

import subprocess
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

from sfr.index_trend import LAB_SIGNALS
from sfr.lab_sim import CAP, INTERVALS, Combo


@dataclass(frozen=True)
class Lines:
    max_drawdown: float
    neighbor_share: float
    neighbor_gap: float
    check_gap: float
    split_share: float
    split_blocks: int
    split_draws: int
    split_seed: int


@dataclass(frozen=True)
class Market:
    symbol: str
    start: str
    end: str | None = None


@dataclass(frozen=True)
class LabConfig:
    name: str
    path: Path
    question: str
    combos: tuple[Combo, ...]
    capitals_jpy: tuple[int, ...]
    decide_capital_jpy: int
    usd_jpy: float
    lines: Lines
    main: Market
    checks: tuple[Market, ...]
    references: tuple[Market, ...]


# 設計の合格の線。TOML で変えられるが、変えた回は結果の頭に「標準の線と違う」と出す
STANDARD = Lines(-0.35, 0.5, 0.01, 0.01, 0.8, 16, 1000, 20261222)
# 中身がほぼ同じ値動きの市場。期間が重なれば「選びに使っていない市場」にならない
SAME_INDEX = {"^SP500TR": "S&P500", "^GSPC": "S&P500", "SPY": "S&P500"}

GRID_KEYS = {"trends", "fixed", "vol_targets", "intervals", "bands"}
TOP_KEYS = {
    "question",
    "capitals_jpy",
    "decide_capital_jpy",
    "usd_jpy",
    "grid",
    "lines",
    "main",
    "checks",
    "references",
}


def _need(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _keys(
    where: str, got: dict[str, Any], need: set[str], optional: frozenset[str] = frozenset()
) -> None:
    missing, unknown = need - got.keys(), got.keys() - need - optional
    _need(not missing and not unknown, f"{where}: 足りない欄 {missing} 知らない欄 {unknown}")


def _axis(name: str, values: list, ok: Callable[[Any], bool]) -> list:
    _need(len(set(values)) == len(values), f"{name}: 同じ値が2度ある {values}")
    bad = [v for v in values if not ok(v)]
    _need(not bad, f"{name}: 使えない値 {bad}")
    return values


def _grid(g: dict[str, Any]) -> tuple[Combo, ...]:
    _keys("grid", g, GRID_KEYS)
    trends = _axis("trends", g["trends"], lambda v: v in LAB_SIGNALS)
    fixed = _axis("fixed", g["fixed"], lambda v: 0 < v <= CAP)
    vols = _axis("vol_targets", g["vol_targets"], lambda v: 0 < v <= 1)
    intervals = _axis("intervals", g["intervals"], lambda v: v in INTERVALS)
    bands = _axis("bands", g["bands"], lambda v: 0 <= v < 1)
    sizes = [("fixed", float(v)) for v in fixed] + [("vol", float(v)) for v in vols]
    combos = tuple(
        Combo(t, k, lv, i, float(b))
        for t, (k, lv), i, b in product(trends, sizes, intervals, bands)
    )
    _need(bool(combos), "grid: 組が1つも無い")
    return combos


def _market(m: dict[str, Any]) -> Market:
    _keys("市場", m, {"symbol", "start"}, frozenset({"end"}))
    return Market(**m)


def _check_markets(main: Market, checks: tuple[Market, ...], refs: tuple[Market, ...]) -> None:
    symbols = [m.symbol for m in (main, *checks, *refs)]
    _need(len(set(symbols)) == len(symbols), f"同じ銘柄が2度ある {symbols}")
    for m in checks:
        same = SAME_INDEX.get(m.symbol, m.symbol) == SAME_INDEX.get(main.symbol, main.symbol)
        apart = (m.end or "9999") < main.start or (main.end or "9999") < m.start
        _need(not same or apart, f"{m.symbol} は選びに使う {main.symbol} と期間が重なる")


def load_config(path: str | Path) -> LabConfig:
    path = Path(path)
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    _keys("先頭", raw, TOP_KEYS)
    _keys("lines", raw["lines"], set(Lines.__dataclass_fields__))
    lines = Lines(**raw["lines"])
    _need(-1 < lines.max_drawdown < 0, "max_drawdown は負の割合（-0.35 など）にする")
    _need(
        lines.split_blocks >= 4 and lines.split_blocks % 2 == 0, "split_blocks は4以上の偶数にする"
    )
    _need(lines.split_draws > 0, "split_draws は正にする")
    for f in ("neighbor_share", "split_share"):
        _need(0 < getattr(lines, f) <= 1, f"{f} は 0 より大きく 1 以下にする")
    for f in ("neighbor_gap", "check_gap"):
        _need(0 <= getattr(lines, f) < 1, f"{f} は 0 以上 1 未満にする")
    capitals = tuple(raw["capitals_jpy"])
    _need(all(c > 0 for c in capitals) and raw["usd_jpy"] > 0, "元手と為替は正にする")
    _need(raw["decide_capital_jpy"] in capitals, "decide_capital_jpy が capitals_jpy に無い")
    _need(bool(raw["checks"]), "checks: 確かめの市場が無い")
    main = _market(raw["main"])
    checks = tuple(_market(m) for m in raw["checks"])
    references = tuple(_market(m) for m in raw["references"])
    _check_markets(main, checks, references)
    return LabConfig(
        name=path.stem,
        path=path,
        question=raw["question"],
        combos=_grid(raw["grid"]),
        capitals_jpy=capitals,
        decide_capital_jpy=raw["decide_capital_jpy"],
        usd_jpy=float(raw["usd_jpy"]),
        lines=lines,
        main=main,
        checks=checks,
        references=references,
    )


def committed_sha(path: str | Path) -> str:
    """path が今の中身のまま commit 済みなら、最後にそれを変えた commit を返す。違えば止まる。"""
    path = Path(path).resolve()

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args, "--", path.name],
            cwd=path.parent,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    sha = git("log", "-1", "--format=%H").stdout.strip()
    status = git("status", "--porcelain", "--ignored")
    if not sha or status.returncode != 0 or status.stdout.strip():
        raise SystemExit(f"{path.name} が commit されていない。結果を見る前に commit する")
    return sha
