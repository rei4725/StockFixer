"""run_rule_weekly_trend.py（週ごとのルールの採点の表の CLI）の枝のテスト（#2417）。"""

import io
import json
import sys

import pandas as pd
import pytest

_OUTCOME_HEADER = (
    "| week | market | rule | direction | horizon | n | hit_rate | baseline_rate | edge"
    " | mean_signed_return |"
)
_DIFF_HEADER = (
    "| week | market | n_outcomes | added | removed | changed | evaluated_on"
    " | previous_evaluated_on |"
)


def _stats(n, hit, base, ret):
    return {
        "n": n,
        "hit_rate": hit,
        "baseline_rate": base,
        "edge": hit - base,
        "mean_signed_return": ret,
    }


def _write(dir_path, week, outcomes, diff, n_outcomes, market):
    report = {
        "iso_week": week,
        "market": market,
        "anchor_horizon": 5,
        "n_outcomes": n_outcomes,
        "outcomes": outcomes,
        "rule_best_diff": diff,
    }
    (dir_path / f"{week}.json").write_text(json.dumps(report), encoding="utf-8")


def _diff(added, removed, changed):
    return {
        "evaluated_on": "2026-11-08",
        "previous_evaluated_on": None,
        "added": [{"symbol": str(i), "rule": "R-001"} for i in range(added)],
        "removed": [{"symbol": str(i), "rule": "R-002"} for i in range(removed)],
        "changed": [{"symbol": str(i), "from": "R-001", "to": "R-002"} for i in range(changed)],
    }


@pytest.fixture
def weekly_dir(tmp_path):
    """3週（jp 2週・us 1週）、2ルール、2向き、2ホライズンの週の JSON を書く。"""
    _write(
        tmp_path,
        "2026-W45",
        {
            "R-001": {"buy": {"1": _stats(10, 0.6, 0.5, 0.01), "5": _stats(6, 0.5, 0.5, 0.0)}},
            "R-002": {"sell": {"1": _stats(4, 0.75, 0.5, 0.03)}},
        },
        _diff(2, 0, 0),
        10,
        "jp",
    )
    _write(
        tmp_path,
        "2026-W46",
        {
            "R-001": {"buy": {"1": _stats(8, 0.25, 0.5, -0.02)}},
            "R-002": {"sell": {"5": _stats(5, 0.4, 0.5, -0.01)}},
        },
        _diff(1, 1, 1),
        12,
        "jp",
    )
    _write(
        tmp_path,
        "2026-W47",
        {
            "R-001": {"sell": {"5": _stats(7, 0.7, 0.5, 0.02)}},
            "R-002": {"buy": {"1": _stats(3, 1.0, 0.5, 0.04)}},
        },
        _diff(0, 2, 0),
        9,
        "us",
    )
    return tmp_path


def _run(monkeypatch, *args):
    import run_rule_weekly_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_rule_weekly_trend.py", *args])
    cli.main()


def _markdown_tables(text):
    """空行で区切られた Markdown の表を、見出しの行と行の dict の list の組の list にする。"""
    assert text.endswith("\n")
    tables = []
    for block in text.rstrip("\n").split("\n\n"):
        lines = block.splitlines()
        header = [c.strip() for c in lines[0].strip("|").split("|")]
        rows = [
            dict(zip(header, (c.strip() for c in ln.strip("|").split("|")))) for ln in lines[2:]
        ]
        tables.append((lines[0], rows))
    return tables


def _keys(rows):
    return [(r["week"], r["market"], r["rule"], r["direction"], r["horizon"]) for r in rows]


def test_default_prints_both_markdown_tables(weekly_dir, monkeypatch, capsys):
    _run(monkeypatch, "--dir", str(weekly_dir))
    tables = _markdown_tables(capsys.readouterr().out)

    assert [header for header, _ in tables] == [_OUTCOME_HEADER, _DIFF_HEADER]
    outcomes, diff = tables[0][1], tables[1][1]
    assert _keys(outcomes) == [
        ("2026-W45", "jp", "R-001", "buy", "1"),
        ("2026-W45", "jp", "R-001", "buy", "5"),
        ("2026-W45", "jp", "R-002", "sell", "1"),
        ("2026-W46", "jp", "R-001", "buy", "1"),
        ("2026-W46", "jp", "R-002", "sell", "5"),
        ("2026-W47", "us", "R-001", "sell", "5"),
        ("2026-W47", "us", "R-002", "buy", "1"),
    ]
    assert outcomes[0]["hit_rate"] == "0.6000"
    assert [(r["week"], r["market"], r["added"], r["removed"], r["changed"]) for r in diff] == [
        ("2026-W45", "jp", "2", "0", "0"),
        ("2026-W46", "jp", "1", "1", "1"),
        ("2026-W47", "us", "0", "2", "0"),
    ]


def test_table_outcomes_prints_only_outcomes(weekly_dir, monkeypatch, capsys):
    _run(monkeypatch, "--dir", str(weekly_dir), "--table", "outcomes")
    tables = _markdown_tables(capsys.readouterr().out)

    assert len(tables) == 1
    assert tables[0][0] == _OUTCOME_HEADER
    assert len(tables[0][1]) == 7


def test_table_diff_prints_only_diff(weekly_dir, monkeypatch, capsys):
    _run(monkeypatch, "--dir", str(weekly_dir), "--table", "diff")
    tables = _markdown_tables(capsys.readouterr().out)

    assert len(tables) == 1
    assert tables[0][0] == _DIFF_HEADER
    assert [r["week"] for r in tables[0][1]] == ["2026-W45", "2026-W46", "2026-W47"]


def test_market_filters_both_tables(weekly_dir, monkeypatch, capsys):
    _run(monkeypatch, "--dir", str(weekly_dir), "--market", "us")
    (_, outcomes), (_, diff) = _markdown_tables(capsys.readouterr().out)

    assert _keys(outcomes) == [
        ("2026-W47", "us", "R-001", "sell", "5"),
        ("2026-W47", "us", "R-002", "buy", "1"),
    ]
    assert [(r["week"], r["market"], r["n_outcomes"]) for r in diff] == [("2026-W47", "us", "9")]


def test_rule_filters_outcomes_but_not_diff(weekly_dir, monkeypatch, capsys):
    _run(monkeypatch, "--dir", str(weekly_dir), "--rule", "R-002")
    (_, outcomes), (_, diff) = _markdown_tables(capsys.readouterr().out)

    assert _keys(outcomes) == [
        ("2026-W45", "jp", "R-002", "sell", "1"),
        ("2026-W46", "jp", "R-002", "sell", "5"),
        ("2026-W47", "us", "R-002", "buy", "1"),
    ]
    # 出入りの表は週・市場ごとの行で、ルールでは絞らない
    assert len(diff) == 3


def test_horizon_filter(weekly_dir, monkeypatch, capsys):
    _run(monkeypatch, "--dir", str(weekly_dir), "--horizon", "5", "--table", "outcomes")
    ((_, outcomes),) = _markdown_tables(capsys.readouterr().out)

    assert _keys(outcomes) == [
        ("2026-W45", "jp", "R-001", "buy", "5"),
        ("2026-W46", "jp", "R-002", "sell", "5"),
        ("2026-W47", "us", "R-001", "sell", "5"),
    ]


def test_direction_filter(weekly_dir, monkeypatch, capsys):
    _run(monkeypatch, "--dir", str(weekly_dir), "--direction", "sell", "--table", "outcomes")
    ((_, outcomes),) = _markdown_tables(capsys.readouterr().out)

    assert _keys(outcomes) == [
        ("2026-W45", "jp", "R-002", "sell", "1"),
        ("2026-W46", "jp", "R-002", "sell", "5"),
        ("2026-W47", "us", "R-001", "sell", "5"),
    ]


def test_format_csv_joins_tables_with_newline(weekly_dir, monkeypatch, capsys):
    _run(monkeypatch, "--dir", str(weekly_dir), "--format", "csv", "--market", "jp")
    text = capsys.readouterr().out

    # 各表の CSV は改行で終わり、表どうしは改行1つでつなぐので空行1つで分かれる
    blocks = text.rstrip("\n").split("\n\n")
    assert len(blocks) == 2
    outcomes = pd.read_csv(io.StringIO(blocks[0]), dtype={"horizon": str})
    diff = pd.read_csv(io.StringIO(blocks[1]))
    assert list(outcomes.columns)[:5] == ["week", "market", "rule", "direction", "horizon"]
    assert len(outcomes) == 5
    assert set(outcomes["market"]) == {"jp"}
    assert outcomes.iloc[0]["hit_rate"] == pytest.approx(0.6)
    assert list(diff.columns)[:3] == ["week", "market", "n_outcomes"]
    assert list(diff["n_outcomes"]) == [10.0, 12.0]


def test_output_writes_file_and_not_stdout(weekly_dir, monkeypatch, capsys):
    out = weekly_dir / "out" / "table.csv"
    out.parent.mkdir()
    _run(
        monkeypatch,
        *["--dir", str(weekly_dir), "--table", "diff", "--format", "csv", "--output", str(out)],
    )

    assert capsys.readouterr().out == ""
    df = pd.read_csv(out)
    assert list(df["week"]) == ["2026-W45", "2026-W46", "2026-W47"]
    assert list(df["removed"]) == [0.0, 1.0, 2.0]
