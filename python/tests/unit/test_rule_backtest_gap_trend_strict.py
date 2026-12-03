"""backtest_gap_strict・backtest_gap_combined_strict を読む表と --table のテスト（#2374）。"""

import json
import math
import sys

import pytest
import run_rule_backtest_gap_trend

from src.reporting.rule_backtest_gap_trend import (
    STRICT_METRICS,
    filter_gap_trend,
    format_gap_trend_markdown,
    load_rule_backtest_gap_trend,
)

_KEYS = ["date", "market", "rule", "direction"]


def _gap(win, hit, n):
    return {"backtest_win_rate": win, "live_hit_rate_h5": hit, "n_h5": n, "approx": False}


def _strict(n_approx, n_no_eval, n, hit, win, **extra):
    out = {
        "n_approx": n_approx,
        "n_no_eval": n_no_eval,
        "n_h5_strict": n,
        "live_hit_rate_h5_strict": hit,
        "backtest_win_rate_strict": win,
    }
    out.update(extra)
    return out


def _write(dir_path, day, body, market="jp"):
    report = {"date": day, "market": market, "windows": {}}
    report.update(body)
    (dir_path / f"{day}.json").write_text(json.dumps(report), encoding="utf-8")


def _by_side(rule_entries):
    return {rule: {"buy": _gap(0.7, 0.6, 10), "sell": _gap(None, 0.5, 4)} for rule in rule_entries}


@pytest.fixture
def strict_dir(tmp_path):
    # strict の欄が無い日（#2304 より前）
    _write(
        tmp_path,
        "2026-11-29",
        {
            "backtest_gap": _by_side(["R-001"]),
            "backtest_gap_combined": {"R-001": _gap(0.7, 0.58, 14)},
        },
    )
    # strict の欄を持つ日
    _write(
        tmp_path,
        "2026-11-30",
        {
            "backtest_gap": _by_side(["R-001", "R-002"]),
            "backtest_gap_combined": {
                "R-001": _gap(0.7, 0.58, 14),
                "R-002": _gap(0.6, 0.5, 8),
            },
            "backtest_gap_strict": {
                "R-001": {
                    "buy": _strict(3, 1, 7, 0.57, 0.72, baseline_rate_strict=0.5, edge_strict=0.07),
                    "sell": _strict(
                        1, 0, 3, 0.33, None, baseline_rate_strict=None, edge_strict=None
                    ),
                },
                "R-002": {
                    "buy": _strict(
                        0, 0, 0, None, None, baseline_rate_strict=None, edge_strict=None
                    ),
                    "sell": _strict(2, 2, 2, 0.5, None, baseline_rate_strict=0.4, edge_strict=0.1),
                },
            },
            "backtest_gap_combined_strict": {
                "R-001": _strict(4, 1, 10, 0.5, 0.72),
                "R-002": _strict(2, 2, 2, 0.5, None),
            },
        },
    )
    # 他の市場の日
    _write(
        tmp_path,
        "2026-12-01",
        {
            "backtest_gap": _by_side(["R-001"]),
            "backtest_gap_strict": {
                "R-001": {"buy": _strict(0, 0, 5, 0.6, 0.7), "sell": _strict(0, 0, 1, 1.0, None)}
            },
        },
        market="us",
    )
    return tmp_path


def test_strict_table_reads_strict_sections_and_leaves_old_days_blank(strict_dir):
    df = load_rule_backtest_gap_trend(str(strict_dir), market="jp", table="strict")
    assert list(df.columns) == _KEYS + list(STRICT_METRICS)
    assert list(zip(df["date"], df["rule"], df["direction"])) == [
        ("2026-11-29", "R-001", "buy"),
        ("2026-11-29", "R-001", "combined"),
        ("2026-11-29", "R-001", "sell"),
        ("2026-11-30", "R-001", "buy"),
        ("2026-11-30", "R-001", "combined"),
        ("2026-11-30", "R-001", "sell"),
        ("2026-11-30", "R-002", "buy"),
        ("2026-11-30", "R-002", "combined"),
        ("2026-11-30", "R-002", "sell"),
    ]
    # strict の欄の無い日は空
    for _, row in df[df["date"] == "2026-11-29"].iterrows():
        assert all(math.isnan(row[m]) for m in STRICT_METRICS)

    buy = df.iloc[3]
    assert buy["n_approx"] == 3
    assert buy["n_no_eval"] == 1
    assert buy["n_h5_strict"] == 7
    assert buy["live_hit_rate_h5_strict"] == pytest.approx(0.57)
    assert buy["backtest_win_rate_strict"] == pytest.approx(0.72)
    assert buy["baseline_rate_strict"] == pytest.approx(0.5)
    assert buy["edge_strict"] == pytest.approx(0.07)

    combined = df.iloc[4]
    assert combined["n_approx"] == 4
    assert combined["live_hit_rate_h5_strict"] == pytest.approx(0.5)
    # combined には baseline_rate_strict・edge_strict が無いので空
    assert math.isnan(combined["baseline_rate_strict"])
    assert math.isnan(combined["edge_strict"])

    # null は空で、0 とは分ける
    r2_buy = df.iloc[6]
    assert r2_buy["n_h5_strict"] == 0
    assert math.isnan(r2_buy["live_hit_rate_h5_strict"])

    md = format_gap_trend_markdown(filter_gap_trend(df, rule="R-001", direction="sell"))
    lines = md.splitlines()
    assert lines[2] == "| 2026-11-29 | jp | R-001 | sell |  |  |  |  |  |  |  |"
    assert lines[3] == (
        "| 2026-11-30 | jp | R-001 | sell | 1.0000 | 0.0000 | 3.0000 | 0.3300 |  |  |  |"
    )


def test_default_table_is_unchanged_gap_table(strict_dir):
    gap = load_rule_backtest_gap_trend(str(strict_dir), market="jp")
    assert "n_approx" not in gap.columns
    assert "backtest_win_rate" in gap.columns


def test_unknown_table_is_rejected(strict_dir):
    with pytest.raises(ValueError):
        load_rule_backtest_gap_trend(str(strict_dir), table="loose")


def _run_cli(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["run_rule_backtest_gap_trend.py", *args])
    run_rule_backtest_gap_trend.main()
    return capsys.readouterr().out


def test_cli_strict_table_honours_rule_direction_market(strict_dir, monkeypatch, capsys):
    out = _run_cli(
        monkeypatch,
        capsys,
        "--dir",
        str(strict_dir),
        "--table",
        "strict",
        "--market",
        "jp",
        "--rule",
        "R-002",
        "--direction",
        "sell",
        "--format",
        "csv",
    )
    lines = out.strip().splitlines()
    assert lines[0] == ",".join(_KEYS + list(STRICT_METRICS))
    assert lines[1:] == ["2026-11-30,jp,R-002,sell,2.0,2.0,2.0,0.5,,0.4,0.1"]

    out = _run_cli(
        monkeypatch,
        capsys,
        "--dir",
        str(strict_dir),
        "--table",
        "strict",
        "--market",
        "us",
        "--direction",
        "buy",
        "--format",
        "csv",
    )
    assert out.strip().splitlines()[1:] == ["2026-12-01,us,R-001,buy,0.0,0.0,5.0,0.6,0.7,,"]


def test_cli_without_table_prints_gap_table(strict_dir, monkeypatch, capsys):
    out = _run_cli(monkeypatch, capsys, "--dir", str(strict_dir), "--market", "jp")
    expected = format_gap_trend_markdown(load_rule_backtest_gap_trend(str(strict_dir), "jp"))
    assert out == expected + "\n"
    assert "n_approx" not in out


def test_cli_output_writes_file_and_keeps_stdout_empty(strict_dir, tmp_path, monkeypatch, capsys):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    dest = out_dir / "gap.md"
    args = ["--dir", str(strict_dir), "--market", "jp", "--output", str(dest)]
    assert _run_cli(monkeypatch, capsys, *args) == ""
    expected = format_gap_trend_markdown(load_rule_backtest_gap_trend(str(strict_dir), "jp"))
    with open(dest, encoding="utf-8", newline="") as f:
        assert f.read() == expected + "\n"

    dest_csv = out_dir / "strict.csv"
    args = ["--dir", str(strict_dir), "--table", "strict", "--market", "us", "--format", "csv"]
    assert _run_cli(monkeypatch, capsys, *args, "--output", str(dest_csv)) == ""
    strict = load_rule_backtest_gap_trend(str(strict_dir), market="us", table="strict")
    with open(dest_csv, encoding="utf-8", newline="") as f:
        assert f.read() == strict.to_csv(index=False)
