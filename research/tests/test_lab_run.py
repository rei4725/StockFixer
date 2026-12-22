import csv
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sfr import lab
from sfr.lab_config import load_config
from sfr.lab_sim import Combo
from tests.test_lab_config import FIRST

SYMBOLS = ["^SP500TR", "^GSPC", "^GDAXI", "^FTSE", "^IRX"]


def _px(symbols=SYMBOLS, seed=0):
    idx = pd.bdate_range("1957-01-01", "2026-09-30")
    g = np.random.default_rng(seed)
    px = {s: 100 * np.exp(np.cumsum(g.normal(0.0004, 0.01, len(idx)))) for s in symbols}
    df = pd.DataFrame(px, index=idx)
    if "^IRX" in df:
        df["^IRX"] = 4.0
    return df


def _small():
    cfg = load_config(FIRST)
    keep = [c for c in cfg.combos if c.trend == "ma200" and c.interval != "day"]
    lines = replace(cfg.lines, split_draws=50)
    return replace(cfg, combos=tuple(keep), lines=lines)


def test_market_close_drops_gaps_and_holdout():
    px = _px()
    px.iloc[100:110, 0] = np.nan
    c = lab.market_close(px, "^SP500TR")
    assert c.notna().all() and len(c) == (px.index < "2026-06-01").sum() - 10
    assert c.index.max() < pd.Timestamp("2026-06-01")


def test_missing_symbol_names_it():
    with pytest.raises(SystemExit, match="GDAXI.*fetch_long"):
        lab.run(_small(), _px([s for s in SYMBOLS if s != "^GDAXI"]), [])


def test_gap_does_not_spread():
    px = _px()
    px.loc["1995-03-01":"1995-03-05"] = np.nan
    res = lab.run(_small(), px, [])
    assert res.table.filter(regex="cagr|maxdd").notna().all().all()


def test_report_header_and_table():
    cfg = _small()
    res = lab.run(cfg, _px(), [])
    assert len(res.table) == 2 * len(cfg.combos)
    assert 0 < res.distinct <= len(cfg.combos)
    text = lab.report(cfg, res, "abc123", tried=res.distinct + 20)
    for need in ("abc123", "2026-05-29", f"書いた組 {len(cfg.combos)}", "累計", "税は入れていない"):
        assert need in text
    assert "1,000万円" in text and "100万円" in text


def test_report_without_candidate_says_fail():
    cfg = _small()
    cfg = replace(cfg, lines=replace(cfg.lines, max_drawdown=-0.001))
    res = lab.run(cfg, _px(), [])
    assert "選べる組なし" in lab.report(cfg, res, "x", tried=1)


def test_prior_combos_join_the_split():
    cfg = _small()
    extra = Combo("mom12", "fixed", 1.0, "month", 0.0)
    res = lab.run(cfg, _px(), [extra])
    assert res.split_pool == len(cfg.combos) + 1
    assert not (res.table.trend == "mom12").any()


def test_ledger_counts_same_toml_once(tmp_path):
    p = tmp_path / "ledger.csv"
    p.write_text(
        "date,name,toml,toml_sha,written,distinct,new,total,chosen,passed,note\n"
        "2026-11-30,index_trend,,,6,6,6,6,,False,\n",
        encoding="utf-8",
    )
    cfg = load_config(FIRST)
    assert lab.prior_combos(p, cfg) == []
    assert lab.tried_so_far(p) == 6
    lab.append_ledger(p, cfg, "s", distinct=300, new=405, chosen="a", passed=False)
    lab.append_ledger(p, cfg, "s", distinct=300, new=0, chosen="a", passed=False)
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    assert [r["total"] for r in rows] == ["6", "411", "411"]
    assert len(lab.prior_combos(p, cfg)) == 405
