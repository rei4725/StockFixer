"""指数の流れの戦略の結果 JSON を日付ごとに並べる表と CLI の --runs のテスト（#3657）。"""

import json
import sys

from src.reporting.index_strategies_summary import (
    RUNS_BASE_COLUMNS,
    TABLE_BUILDERS,
    build_index_strategies_runs_table,
)


def _stats(cagr, mdd, days, calmar):
    return {"cagr": cagr, "max_drawdown": mdd, "max_recovery_days": days, "calmar": calmar}


def _report(end, regime_cagr, params):
    return {
        "period": {"start": "1999-03-10", "end": end, "trading_days": 6990},
        "params": params,
        "strategies": {
            "allocation": _stats(0.07, 0.3, 900, 0.23),
            "regime": _stats(regime_cagr, 0.5, 2667, 0.16),
        },
    }


OLD = _report("2026-12-04", 0.0832, {"atr_mult": 3.0, "leverage": 1.0})
NEW = _report("2026-12-18", 0.0512, {"atr_mult": 3.0, "leverage": 1.0, "one_way_cost": 0.0043})


def test_runs_table_orders_by_date_then_strategy_and_blanks_missing_params():
    df = build_index_strategies_runs_table([("2026-12-19", NEW), ("2026-12-05", OLD)])

    assert list(df.columns) == list(RUNS_BASE_COLUMNS) + [
        "params_atr_mult",
        "params_leverage",
        "params_one_way_cost",
    ]
    assert list(df["as_of"]) == ["2026-12-05", "2026-12-05", "2026-12-19", "2026-12-19"]
    assert list(df["strategy"]) == ["allocation", "regime", "allocation", "regime"]
    assert list(df["period_end"]) == ["2026-12-04", "2026-12-04", "2026-12-18", "2026-12-18"]
    assert df.loc[1, "cagr"] == 0.0832
    assert df.loc[3, "cagr"] == 0.0512
    assert df.loc[1, "params_one_way_cost"] is None
    assert df.loc[3, "params_one_way_cost"] == 0.0043
    assert df.loc[0, "trading_days"] == 6990
    assert df.loc[0, "max_recovery_days"] == 900


def test_runs_table_empty_gives_columns_only():
    df = build_index_strategies_runs_table([])
    assert df.empty
    assert list(df.columns) == list(RUNS_BASE_COLUMNS)


def test_runs_table_is_not_in_table_builders():
    assert "runs" not in TABLE_BUILDERS
    assert list(TABLE_BUILDERS)[0] == "strategies"
    assert list(TABLE_BUILDERS)[-1] == "stop_exits"


def _run_cli(monkeypatch, args):
    import run_index_strategies_summary as cli

    monkeypatch.setattr(sys, "argv", ["run_index_strategies_summary.py", *args])
    cli.main()


def _write_dir(tmp_path):
    (tmp_path / "2026-12-19.json").write_text(json.dumps(NEW), encoding="utf-8")
    (tmp_path / "2026-12-05.json").write_text(json.dumps(OLD), encoding="utf-8")
    (tmp_path / "2026-12-12.json").write_text("{broken", encoding="utf-8")
    (tmp_path / "notes.json").write_text("{}", encoding="utf-8")


def test_cli_runs_reads_all_dates_as_csv_without_writing(tmp_path, monkeypatch, capsys):
    _write_dir(tmp_path)
    before = sorted(p.name for p in tmp_path.iterdir())

    _run_cli(monkeypatch, ["--runs", "--dir", str(tmp_path), "--format", "csv"])

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(",".join(RUNS_BASE_COLUMNS))
    assert lines[0].endswith("params_one_way_cost")
    assert len(lines) == 5
    assert lines[1].startswith("2026-12-05,")
    assert lines[4].startswith("2026-12-19,")
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_cli_runs_markdown_and_output(tmp_path, monkeypatch, capsys):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_dir(data_dir)
    out_path = tmp_path / "out.md"

    _run_cli(monkeypatch, ["--runs", "--dir", str(data_dir)])
    shown = capsys.readouterr().out
    assert shown.startswith("| as_of | period_start |")

    _run_cli(monkeypatch, ["--runs", "--dir", str(data_dir), "--output", str(out_path)])
    assert capsys.readouterr().out == ""
    assert out_path.read_text(encoding="utf-8") == shown


def test_cli_runs_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    _run_cli(monkeypatch, ["--runs", "--dir", str(tmp_path)])
    assert capsys.readouterr().out.strip() == "データなし"


def test_cli_runs_without_dir_reads_weekly_stage_folder(tmp_path, monkeypatch, capsys):
    import run_index_strategies_summary as cli

    folder = tmp_path / "backtest" / "index_strategies"
    folder.mkdir(parents=True)
    _write_dir(folder)
    monkeypatch.setattr(cli, "get_results_dir", lambda: str(tmp_path))

    _run_cli(monkeypatch, ["--runs", "--format", "csv"])

    assert len(capsys.readouterr().out.splitlines()) == 5
