"""指数の流れの戦略の週の段の記録の流れの表（#3608）のテスト。"""

import json
import logging
import sys
from datetime import date

import pandas as pd

from src.orchestration.jobs.index_strategies_stage import _write_stage_record
from src.reporting.index_strategies_stage_trend import (
    BASE_COLUMNS,
    format_index_strategies_stage_csv,
    format_index_strategies_stage_markdown,
    load_index_strategies_stage_trend,
    read_index_strategies_stage_files,
)

_PARAMS = {
    "lev_ratio": 0.5,
    "rebalance_days": 504,
    "regime_symbol": "TQQQ",
    "regime_leverage": 1.0,
    "atr_mult": 3.0,
    "annual_interest": 0.0,
    "one_way_cost": 0.0015,
}
_PARAM_COLUMNS = [f"params_{k}" for k in _PARAMS]


def _write_runs(tmp_path) -> None:
    # 書く側の関数でそのままの形を作る（12-19 は params の前で落ちた回）
    _write_stage_record(
        str(tmp_path),
        date(2026, 12, 19),
        {"outcome": "failed", "path": None, "error": "ImportError: x", "params": None},
    )
    _write_stage_record(
        str(tmp_path),
        date(2026, 12, 5),
        {"outcome": "written", "path": "/r/2026-12-05.json", "error": None, "params": _PARAMS},
    )
    _write_stage_record(
        str(tmp_path),
        date(2026, 12, 12),
        {"outcome": "fresh", "path": None, "error": None, "params": _PARAMS},
    )


def test_runs_in_date_order_with_param_columns(tmp_path):
    _write_runs(tmp_path)
    df = load_index_strategies_stage_trend(str(tmp_path))

    # params の列は記録に出た順
    assert list(df.columns) == BASE_COLUMNS + _PARAM_COLUMNS
    assert list(df["date"]) == ["2026-12-05", "2026-12-12", "2026-12-19"]
    assert list(df["outcome"]) == ["written", "fresh", "failed"]
    written, fresh, failed = df.iloc[0], df.iloc[1], df.iloc[2]

    assert written["path"] == "/r/2026-12-05.json"
    assert pd.isna(written["error"])
    assert written["params_rebalance_days"] == 504
    assert written["params_regime_symbol"] == "TQQQ"
    assert written["params_one_way_cost"] == 0.0015
    assert isinstance(written["recorded_at"], str) and written["recorded_at"]

    assert pd.isna(fresh["path"]) and pd.isna(fresh["error"])
    assert fresh["params_lev_ratio"] == 0.5

    # params が null の回は params の列がすべて欠けで、0 にならない
    assert failed["error"] == "ImportError: x"
    assert pd.isna(failed["path"])
    for column in _PARAM_COLUMNS:
        assert pd.isna(failed[column]), column


def test_missing_keys_are_null_not_zero(tmp_path):
    (tmp_path / "2026-11-28.json").write_text(json.dumps({}), encoding="utf-8")
    partial = {"date": "2026-11-29", "outcome": "fresh", "params": {"atr_mult": 0}}
    (tmp_path / "2026-11-29.json").write_text(json.dumps(partial), encoding="utf-8")

    df = load_index_strategies_stage_trend(str(tmp_path))

    assert list(df.columns) == BASE_COLUMNS + ["params_atr_mult"]
    empty, part = df.iloc[0], df.iloc[1]
    # date の鍵が無ければ名前の日付
    assert empty["date"] == "2026-11-28"
    for column in BASE_COLUMNS[1:] + ["params_atr_mult"]:
        assert pd.isna(empty[column]), column
    assert part["params_atr_mult"] == 0

    csv_rows = format_index_strategies_stage_csv(df).splitlines()
    assert csv_rows[0] == ",".join(BASE_COLUMNS + ["params_atr_mult"])
    assert csv_rows[1] == "2026-11-28," + ",".join(["null"] * len(BASE_COLUMNS))
    assert csv_rows[2] == "2026-11-29,fresh,null,null,null,0"
    assert "| 2026-11-29 | fresh | null | null | null | 0 |" in (
        format_index_strategies_stage_markdown(df)
    )


def test_skips_bad_names_and_broken_json(tmp_path):
    _write_runs(tmp_path)
    (tmp_path / "2026-11-03.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-11-04.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "20261105T120000Z.json").write_text(json.dumps({"x": 1}), encoding="utf-8")
    (tmp_path / "latest.json").write_text(json.dumps({"outcome": "written"}), encoding="utf-8")
    (tmp_path / "2026-11-07.txt").write_text("{}", encoding="utf-8")

    df = load_index_strategies_stage_trend(str(tmp_path))

    assert list(df["date"]) == ["2026-12-05", "2026-12-12", "2026-12-19"]


def test_read_files_in_date_order_with_module_warnings(tmp_path, caplog):
    # 名前の形の写しを json_reports に寄せても、値と警告の文が変わらない（#3737）
    for name in ("2026-12-12.json", "2026-12-05.json"):
        (tmp_path / name).write_text(json.dumps({"n": name}), encoding="utf-8")
    (tmp_path / "2026-11-28.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "2026-11-21.json").write_text("[1]", encoding="utf-8")
    (tmp_path / "latest.json").write_text("{}", encoding="utf-8")

    module = "src.reporting.index_strategies_stage_trend"
    with caplog.at_level(logging.WARNING, logger=module):
        records = read_index_strategies_stage_files(str(tmp_path))

    assert [d for d, _ in records] == ["2026-12-05", "2026-12-12"]
    assert records[0][1] == {"n": "2026-12-05.json"}
    warned = [
        r.getMessage() for r in caplog.records if r.name == module and r.levelno == logging.WARNING
    ]
    assert len(warned) == 3
    assert any(m.startswith("指数の流れの戦略の段の記録を読めず飛ばす: ") for m in warned)
    assert any(m.startswith("指数の流れの戦略の段の記録の形が違うため飛ばす: ") for m in warned)
    assert any(
        m.startswith("指数の流れの戦略の段の記録の名前の形が違うため飛ばす: ") for m in warned
    )


def test_non_scalar_values_are_null(tmp_path):
    odd = {"outcome": 1, "path": ["a"], "params": {"lev_ratio": [1], "regime_symbol": True}}
    (tmp_path / "2026-11-21.json").write_text(json.dumps(odd), encoding="utf-8")

    row = load_index_strategies_stage_trend(str(tmp_path)).iloc[0]

    assert pd.isna(row["outcome"]) and pd.isna(row["path"])
    assert pd.isna(row["params_lev_ratio"])
    assert bool(row["params_regime_symbol"]) is True


def test_cli_tail_and_csv(tmp_path, monkeypatch, capsys):
    import run_index_strategies_stage_trend as cli

    _write_runs(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["run_index_strategies_stage_trend.py", "--dir", str(tmp_path)]
    )
    cli.main()
    text = capsys.readouterr().out
    assert "| 2026-12-05 | written |" in text and "| 2026-12-19 | failed |" in text

    out = tmp_path / "out" / "trend.csv"
    out.parent.mkdir()
    argv = ["run_index_strategies_stage_trend.py", "--dir", str(tmp_path), "--tail", "1"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(BASE_COLUMNS + _PARAM_COLUMNS)
    assert len(lines) == 2 and lines[1].startswith("2026-12-19,failed,null,ImportError: x,")
    assert lines[1].endswith(",".join(["null"] * len(_PARAM_COLUMNS)))


def test_cli_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    import run_index_strategies_stage_trend as cli

    monkeypatch.setattr(
        sys, "argv", ["run_index_strategies_stage_trend.py", "--dir", str(tmp_path)]
    )
    cli.main()
    assert capsys.readouterr().out == "データなし\n"


def test_missing_dir_is_empty(tmp_path):
    df = load_index_strategies_stage_trend(str(tmp_path / "nothing"))
    assert df.empty and list(df.columns) == BASE_COLUMNS
    assert format_index_strategies_stage_markdown(df) == "データなし"
