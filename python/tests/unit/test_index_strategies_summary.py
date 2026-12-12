"""指数の流れの戦略の結果の JSON を表にする関数と CLI のテスト（#3094）。"""

import json
import math
import sys

import pandas as pd
import pytest

from src.reporting.index_strategies_summary import (
    LEVERAGE_COLUMNS,
    STRATEGY_COLUMNS,
    YEARLY_COLUMNS,
    build_index_strategies_table,
    build_leverage_table,
    build_strategies_table,
    build_variants_table,
    build_yearly_table,
    format_index_strategies_markdown,
    load_index_strategies_report,
)


def _stats(cagr, mdd, days, calmar):
    return {"cagr": cagr, "max_drawdown": mdd, "max_recovery_days": days, "calmar": calmar}


def _report():
    return {
        "as_of": "2026-12-05",
        "strategies": {
            "allocation": _stats(0.10, 0.90, 3000, 0.111),
            "regime": _stats(0.12, 0.50, 1200, 0.24),
            "buy_and_hold_spy": _stats(0.0, 0.0, 0, None),
        },
        "regime_leverage_sweep": [
            {
                "leverage": 1.0,
                "max_drawdown": 0.30,
                "atr_stop_max_drawdown": 0.25,
                "regime": _stats(0.08, 0.30, 800, 0.2667),
                "regime_atr_stop": _stats(0.07, 0.25, 700, 0.28),
            },
            {
                "leverage": 2.0,
                "max_drawdown": 0.55,
                "atr_stop_max_drawdown": 0.45,
                "regime": _stats(0.14, 0.55, 1500, 0.2545),
                "regime_atr_stop": _stats(0.12, 0.45, 1400, None),
            },
        ],
        "regime_variant_sweep": [
            {
                "leverage": 0.5,
                "speed": "weekly",
                "sizing": "fixed",
                "target_vol": None,
                "max_drawdown": 0.15,
                "cagr": 0.05,
                "calmar": 0.333,
            },
            {
                "leverage": 1.5,
                "speed": "daily",
                "sizing": "vol_target",
                "target_vol": 0.18,
                "max_drawdown": 0.20,
                "cagr": 0.07,
                "calmar": 0.35,
            },
        ],
        "max_drawdown_period": {
            "allocation": {"peak": "2000-03-10", "trough": "2002-10-09", "recovered": None},
            "regime": {"peak": "2007-10-09", "trough": "2009-03-09", "recovered": "2012-01-03"},
            "buy_and_hold_spy": {"peak": None, "trough": None, "recovered": None},
        },
    }


def test_strategies_table_columns_and_values():
    df = build_strategies_table(_report())
    assert list(df.columns) == list(STRATEGY_COLUMNS)
    assert list(df["strategy"]) == ["allocation", "regime", "buy_and_hold_spy"]
    alloc = df.iloc[0]
    assert alloc["cagr"] == pytest.approx(0.10)
    assert alloc["max_drawdown"] == pytest.approx(0.90)
    assert alloc["max_recovery_days"] == 3000
    assert alloc["calmar"] == pytest.approx(0.111)
    assert alloc["peak"] == "2000-03-10"
    assert alloc["trough"] == "2002-10-09"
    # 戻っていない日は欠け（pandas 3 の str の列では NaN になる）
    assert pd.isna(alloc["recovered"])
    assert df.iloc[1]["recovered"] == "2012-01-03"
    # calmar が null の戦略も行に残り、値は欠けになる
    spy = df.iloc[2]
    assert pd.isna(spy["calmar"])
    assert pd.isna(spy["peak"])


def test_strategies_table_without_period_leaves_dates_blank():
    report = _report()
    del report["max_drawdown_period"]
    df = build_strategies_table(report)
    assert len(df) == 3
    assert df["peak"].isna().all()


def test_leverage_table_columns_and_values():
    df = build_leverage_table(_report())
    assert list(df.columns) == list(LEVERAGE_COLUMNS)
    assert list(df["leverage"]) == [1.0, 2.0]
    row = df.iloc[1]
    assert row["regime_cagr"] == pytest.approx(0.14)
    assert row["regime_max_drawdown"] == pytest.approx(0.55)
    assert row["regime_calmar"] == pytest.approx(0.2545)
    assert row["regime_atr_stop_cagr"] == pytest.approx(0.12)
    assert row["regime_atr_stop_max_drawdown"] == pytest.approx(0.45)
    assert math.isnan(row["regime_atr_stop_calmar"])
    assert df.iloc[0]["regime_atr_stop_calmar"] == pytest.approx(0.28)


def test_variants_table_keeps_json_fields():
    df = build_variants_table(_report())
    assert list(df.columns) == [
        "leverage",
        "speed",
        "sizing",
        "target_vol",
        "max_drawdown",
        "cagr",
        "calmar",
    ]
    assert list(df["speed"]) == ["weekly", "daily"]
    assert list(df["sizing"]) == ["fixed", "vol_target"]
    assert math.isnan(df.iloc[0]["target_vol"])
    assert df.iloc[1]["target_vol"] == pytest.approx(0.18)


def test_empty_report_gives_empty_tables_with_columns():
    assert list(build_strategies_table({}).columns) == list(STRATEGY_COLUMNS)
    assert list(build_leverage_table({}).columns) == list(LEVERAGE_COLUMNS)
    assert build_variants_table({}).empty
    assert format_index_strategies_markdown(build_variants_table({})) == "データなし"


def test_dispatch_and_unknown_table():
    assert list(build_index_strategies_table(_report(), "leverage").columns) == list(
        LEVERAGE_COLUMNS
    )
    with pytest.raises(ValueError):
        build_index_strategies_table(_report(), "nope")


def test_markdown_writes_null_for_missing_calmar():
    text = format_index_strategies_markdown(build_strategies_table(_report()))
    lines = text.splitlines()
    assert lines[0].startswith("| strategy | cagr |")
    spy_line = [line for line in lines if "buy_and_hold_spy" in line][0]
    assert "null" in spy_line


def _yearly_report():
    return {
        "yearly_returns": {
            "regime": {"2008": -0.10, "2009": 0.25},
            "buy_and_hold_spy": {"2009": 0.26, "2008": -0.37},
        }
    }


def test_yearly_table_columns_and_values():
    df = build_yearly_table(_yearly_report())
    assert list(df.columns) == list(YEARLY_COLUMNS)
    assert list(YEARLY_COLUMNS) == [
        "year",
        "allocation",
        "regime",
        "regime_atr_stop",
        "buy_and_hold_qqq",
        "buy_and_hold_spy",
    ]
    assert list(df["year"]) == ["2008", "2009"]
    assert df.iloc[0]["regime"] == pytest.approx(-0.10)
    assert df.iloc[0]["buy_and_hold_spy"] == pytest.approx(-0.37)
    assert df.iloc[1]["regime"] == pytest.approx(0.25)
    assert df.iloc[1]["buy_and_hold_spy"] == pytest.approx(0.26)
    # JSON に無い戦略の列は欠け
    assert df["allocation"].isna().all()


def test_yearly_table_without_yearly_returns_is_empty():
    df = build_yearly_table(_report())
    assert df.empty
    assert list(df.columns) == list(YEARLY_COLUMNS)
    assert format_index_strategies_markdown(df) == "データなし"
    assert list(build_index_strategies_table({}, "yearly").columns) == list(YEARLY_COLUMNS)


def test_leverage_table_max_recovery_days():
    df = build_leverage_table(_report())
    assert "regime_max_recovery_days" in df.columns
    assert "regime_atr_stop_max_recovery_days" in df.columns
    assert list(df["regime_max_recovery_days"]) == [800, 1500]
    assert list(df["regime_atr_stop_max_recovery_days"]) == [700, 1400]


def test_cli_yearly_csv_header(tmp_path, monkeypatch, capsys):
    report = _report()
    report.update(_yearly_report())
    path = tmp_path / "2026-12-05.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    _run_cli(monkeypatch, ["--file", str(path), "--table", "yearly", "--format", "csv"])

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == ",".join(YEARLY_COLUMNS)
    assert len(lines) == 3
    assert lines[1].startswith("2008,")


def test_load_report_missing_file_returns_none(tmp_path):
    assert load_index_strategies_report(str(tmp_path / "none.json")) is None


def _run_cli(monkeypatch, args):
    import run_index_strategies_summary as cli

    monkeypatch.setattr(sys, "argv", ["run_index_strategies_summary.py", *args])
    cli.main()


def test_cli_reads_file_and_prints_csv_header_without_writing(tmp_path, monkeypatch, capsys):
    path = tmp_path / "2026-12-05.json"
    path.write_text(json.dumps(_report()), encoding="utf-8")
    before = sorted(p.name for p in tmp_path.iterdir())

    _run_cli(monkeypatch, ["--file", str(path), "--table", "strategies", "--format", "csv"])

    out = capsys.readouterr().out
    assert out.splitlines()[0] == ",".join(STRATEGY_COLUMNS)
    assert "buy_and_hold_spy" in out
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_cli_picks_latest_file_in_dir(tmp_path, monkeypatch, capsys):
    old = _report()
    old["regime_leverage_sweep"] = old["regime_leverage_sweep"][:1]
    (tmp_path / "2026-11-28.json").write_text(json.dumps(old), encoding="utf-8")
    (tmp_path / "2026-12-05.json").write_text(json.dumps(_report()), encoding="utf-8")

    _run_cli(monkeypatch, ["--dir", str(tmp_path), "--table", "leverage", "--format", "csv"])

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == ",".join(LEVERAGE_COLUMNS)
    assert len(lines) == 3


def test_cli_writes_output_only_when_asked(tmp_path, monkeypatch, capsys):
    path = tmp_path / "2026-12-05.json"
    path.write_text(json.dumps(_report()), encoding="utf-8")
    out_path = tmp_path / "out.md"

    _run_cli(monkeypatch, ["--file", str(path), "--table", "variants", "--output", str(out_path)])

    assert capsys.readouterr().out == ""
    assert out_path.read_text(encoding="utf-8").startswith("| leverage | speed |")


@pytest.mark.parametrize("make_dir", [True, False])
def test_cli_empty_or_missing_dir_prints_no_data(tmp_path, monkeypatch, capsys, make_dir):
    target = tmp_path / "index_strategies"
    if make_dir:
        target.mkdir()

    _run_cli(monkeypatch, ["--dir", str(target)])

    assert capsys.readouterr().out.strip() == "データなし"
    assert target.exists() == make_dir


def test_cli_missing_file_prints_no_data(tmp_path, monkeypatch, capsys):
    _run_cli(monkeypatch, ["--file", str(tmp_path / "missing.json")])
    assert capsys.readouterr().out.strip() == "データなし"


def test_cli_without_dir_reads_weekly_stage_folder(tmp_path, monkeypatch, capsys):
    """--dir を省くと、週の段が書くフォルダ results/backtest/index_strategies を読む（#3125）。"""
    import run_index_strategies_summary as cli

    folder = tmp_path / "backtest" / "index_strategies"
    folder.mkdir(parents=True)
    (folder / "2026-12-05.json").write_text(json.dumps(_report()), encoding="utf-8")
    monkeypatch.setattr(cli, "get_results_dir", lambda: str(tmp_path))

    _run_cli(monkeypatch, ["--table", "strategies", "--format", "csv"])

    out = capsys.readouterr().out
    assert out.splitlines()[0] == ",".join(STRATEGY_COLUMNS)
    assert "buy_and_hold_spy" in out


def test_results_subdir_is_shared_by_stage_and_report():
    """週の段と結果のモジュールのフォルダの相対パスは同じ値（#3125）。"""
    import os

    from src.backtest import index_strategies_report
    from src.orchestration.jobs import index_strategies_stage

    assert index_strategies_stage.RESULTS_SUBDIR == index_strategies_report.RESULTS_SUBDIR
    assert index_strategies_report.RESULTS_SUBDIR == os.path.join("backtest", "index_strategies")
