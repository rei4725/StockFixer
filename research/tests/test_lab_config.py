import subprocess
from pathlib import Path

import pytest
from sfr.lab_config import committed_sha, load_config

FIRST = Path(__file__).parent.parent / "lab" / "2026-12-22-core-grid.toml"


def _write(tmp_path, old, new):
    text = FIRST.read_text(encoding="utf-8")
    assert old in text
    p = tmp_path / "a.toml"
    p.write_text(text.replace(old, new, 1), encoding="utf-8")
    return p


def test_first_grid():
    cfg = load_config(FIRST)
    assert len(cfg.combos) == len(set(cfg.combos)) == 405
    assert cfg.name == "2026-12-22-core-grid"
    assert cfg.capitals_jpy == (1_000_000, 10_000_000)
    assert cfg.decide_capital_jpy == 10_000_000
    assert cfg.lines.max_drawdown == -0.35 and cfg.lines.split_share == 0.8
    assert cfg.main.symbol == "^SP500TR" and [m.symbol for m in cfg.checks] == ["^GSPC", "^GDAXI"]
    assert cfg.checks[0].end == "1988-12-31" and cfg.checks[1].end is None


@pytest.mark.parametrize(
    "old,new",
    [
        ("neighbor_gap", "neighbour_gap"),
        ("usd_jpy", "usdjpy"),
        ('"mom12"', '"mom6"'),
        ("1.75, 2.0", "1.75, 2.5"),
        ("0.18, 0.20", "0.18, 20"),
        ('"month"', '"year"'),
        ("bands = [0.0", "bands = [-0.1"),
        ("bands = [0.0, 0.10", "bands = [0.10, 0.10"),
        ("max_drawdown = -0.35", "max_drawdown = 0.35"),
        ("decide_capital_jpy = 10_000_000", "decide_capital_jpy = 5_000_000"),
        ("split_blocks = 16", "split_blocks = 15"),
        # 同じ銘柄を2度書くと片方が消える。主と同じ指数で期間が重なれば、確かめにならない
        ('symbol = "^GDAXI"', 'symbol = "^GSPC"'),
        ('symbol = "^FTSE"', 'symbol = "^SP500TR"'),
        ('end = "1988-12-31"', 'end = "1990-12-31"'),
        ('symbol = "^GDAXI"', 'symbol = "SPY"'),
    ],
)
def test_bad_values_stop(tmp_path, old, new):
    with pytest.raises(ValueError):
        load_config(_write(tmp_path, old, new))


def test_trend_avg3_can_be_written_in_trends(tmp_path):
    p = _write(tmp_path, 'trends = ["ma200", "ma10m", "mom12"]', 'trends = ["trend_avg3"]')
    cfg = load_config(p)
    assert {c.trend for c in cfg.combos} == {"trend_avg3"}
    assert len(cfg.combos) == 135


def test_trend_avg3_weights_cannot_be_chosen(tmp_path):
    # 重みは等分だけ。grid に重みの欄を書くと止まる
    p = _write(tmp_path, "[grid]\n", "[grid]\nweights = [0.5, 0.25, 0.25]\n")
    with pytest.raises(ValueError):
        load_config(p)


def test_must_be_committed(tmp_path):
    def git(*a):
        cfg = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "core.hooksPath=none"]
        return subprocess.run(
            ["git", *cfg, *a], cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q")
    p = tmp_path / "a.toml"
    p.write_text("a = 1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="commit"):
        committed_sha(p)
    git("add", "a.toml")
    with pytest.raises(SystemExit, match="commit"):
        committed_sha(p)
    git("commit", "-q", "-m", "a")
    assert committed_sha(p) == git("rev-parse", "HEAD")
    p.write_text("a = 2\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="commit"):
        committed_sha(p)
