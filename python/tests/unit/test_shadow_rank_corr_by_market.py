"""週の影の比べの記録の市場ごとの順位相関の表と、その CLI の引数のテスト（#3326）。"""

import json
import sys

import pandas as pd
import pytest

from src.reporting.shadow_trend import (
    RANK_CORR_BY_MARKET_COLUMNS,
    build_shadow_rank_corr_by_market,
    load_shadow_rank_corr_by_market,
    load_shadow_trend,
)


def _market(corr, t, n_days, n_trading=None):
    values = {"daily_rank_corr": corr, "daily_rank_corr_t": t, "daily_rank_corr_n_days": n_days}
    if n_trading is not None:
        values["daily_rank_corr_n_trading_days"] = n_trading
    return values


def _with_markets(week):
    return {
        "week": week,
        "challenger_wins": True,
        "production_daily_rank_corr_by_market": {
            "us": _market(0.02, 0.13, 10, 10),
            "jp": _market(0.01, 0.07, 9, 9),
        },
        "challenger_daily_rank_corr_by_market": {
            "us": _market(0.08, 0.84, 10, 10),
            "jp": _market(0.03, 0.15, 9, 9),
        },
    }


def test_rows_per_week_role_and_market_in_order():
    df = build_shadow_rank_corr_by_market([_with_markets("2026-W50")])

    assert list(df.columns) == RANK_CORR_BY_MARKET_COLUMNS
    keys = list(zip(df["week"], df["role"], df["market"]))
    assert keys == [
        ("2026-W50", "production", "jp"),
        ("2026-W50", "production", "us"),
        ("2026-W50", "challenger", "jp"),
        ("2026-W50", "challenger", "us"),
    ]
    challenger_us = df.iloc[3]
    assert challenger_us["daily_rank_corr"] == pytest.approx(0.08)
    assert challenger_us["daily_rank_corr_t"] == pytest.approx(0.84)
    assert challenger_us["daily_rank_corr_n_days"] == pytest.approx(10)
    assert challenger_us["daily_rank_corr_n_trading_days"] == pytest.approx(10)


def test_old_week_without_keys_makes_no_rows():
    old = {"week": "2026-W46", "challenger_wins": False}
    df = build_shadow_rank_corr_by_market([old, _with_markets("2026-W50")])

    assert set(df["week"]) == {"2026-W50"}
    assert len(df) == 4


def test_no_records_gives_empty_table_with_columns():
    df = build_shadow_rank_corr_by_market([])

    assert df.empty
    assert list(df.columns) == RANK_CORR_BY_MARKET_COLUMNS


def test_wrong_shapes_make_no_rows_and_missing_values_are_empty():
    record = {
        "week": "2026-W48",
        "production_daily_rank_corr_by_market": ["us", "jp"],
        "challenger_daily_rank_corr_by_market": {
            "us": "not a dict",
            "jp": {"daily_rank_corr": "x", "daily_rank_corr_t": None, "daily_rank_corr_n_days": 3},
        },
    }
    df = build_shadow_rank_corr_by_market([record])

    assert list(zip(df["role"], df["market"])) == [("challenger", "jp")]
    row = df.iloc[0]
    assert pd.isna(row["daily_rank_corr"])
    assert pd.isna(row["daily_rank_corr_t"])
    assert row["daily_rank_corr_n_days"] == pytest.approx(3)
    # 取引日の数の鍵の無い古い週は空にする
    assert pd.isna(row["daily_rank_corr_n_trading_days"])


def test_weeks_sorted_and_main_table_unchanged(tmp_path):
    for week in ("2026-W50", "2026-W49"):
        (tmp_path / f"{week}.json").write_text(json.dumps(_with_markets(week)), encoding="utf-8")

    df = load_shadow_rank_corr_by_market(str(tmp_path))
    assert list(df["week"]) == ["2026-W49"] * 4 + ["2026-W50"] * 4
    # 週の表には市場ごとの列を足さない
    trend = load_shadow_trend(str(tmp_path))
    assert not any("by_market" in c for c in trend.columns)


def test_cli_by_market_prints_market_table(tmp_path, monkeypatch, capsys):
    import run_shadow_trend as cli

    (tmp_path / "2026-W50.json").write_text(json.dumps(_with_markets("2026-W50")), encoding="utf-8")
    (tmp_path / "2026-W46.json").write_text(json.dumps({"week": "2026-W46"}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_shadow_trend.py", "--dir", str(tmp_path), "--by-market"])
    cli.main()
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("| week | role | market | daily_rank_corr |")
    assert len(lines) == 2 + 4
    assert "| 2026-W50 | challenger | us | 0.08 | 0.84 | 10 | 10 |" in lines


def test_cli_by_market_csv_with_tail(tmp_path, monkeypatch, capsys):
    import run_shadow_trend as cli

    for week in ("2026-W49", "2026-W50"):
        (tmp_path / f"{week}.json").write_text(json.dumps(_with_markets(week)), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *["run_shadow_trend.py", "--dir", str(tmp_path), "--by-market"],
            *["--format", "csv", "--tail", "1"],
        ],
    )
    cli.main()
    out = capsys.readouterr().out

    assert out.startswith("week,role,market,daily_rank_corr,")
    # --tail は週の数で絞り、直近1週の4行が残る
    lines = out.splitlines()
    assert len(lines) == 1 + 4
    assert all(line.startswith("2026-W50,") for line in lines[1:])
