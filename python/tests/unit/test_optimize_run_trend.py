"""週の最適化の回の記録の流れの表（#2516）のテスト。"""

import json
import sys
from datetime import date, datetime, timezone
from unittest.mock import patch

import pandas as pd

from src.orchestration.jobs.optimize_run_record import (
    finish_optimize_run_record,
    start_optimize_run_record,
)
from src.reporting.optimize_run_trend import (
    BASE_COLUMNS,
    format_optimize_run_csv,
    format_optimize_run_markdown,
    load_optimize_run_trend,
)

_BACKLOG = "src.backtest.optimizer.batch.count_optimization_backlog"
_TASKS = [
    {"market": "jp", "symbol": "7203"},
    {"market": "jp", "symbol": "6758"},
    {"market": "us", "symbol": "AAPL"},
]


def _backlog(tasks: list, skip_days: int):
    if tasks[0]["market"] == "jp":
        return len(tasks), date(2026, 11, 20)
    return len(tasks), None


def _fail_jp(tasks: list, skip_days: int):
    if tasks[0]["market"] == "jp":
        raise RuntimeError("数えられない")
    return 1, None


def _write_runs(tmp_path) -> None:
    # 書く側の関数でそのままの形を作る。12-02 は途中で消えた回、11-25 は終わった回
    with patch(_BACKLOG, side_effect=_fail_jp):
        start_optimize_run_record(
            _TASKS, 6, out_dir=str(tmp_path), now=datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
        )
    with patch(_BACKLOG, side_effect=_backlog):
        record = start_optimize_run_record(
            _TASKS,
            6,
            out_dir=str(tmp_path),
            now=datetime(2026, 11, 25, 12, 0, tzinfo=timezone.utc),
        )
    results = [
        {"market": "jp", "symbol": "7203", "status": "success"},
        {"market": "jp", "symbol": "6758", "status": "error"},
        {"market": "us", "symbol": "AAPL", "status": "skipped", "reason": "recent"},
    ]
    finish_optimize_run_record(
        record, results, now=datetime(2026, 11, 25, 13, 30, tzinfo=timezone.utc)
    )


def test_runs_in_start_order_with_finished_flag(tmp_path):
    _write_runs(tmp_path)
    df = load_optimize_run_trend(str(tmp_path))

    assert list(df.columns) == BASE_COLUMNS + [
        "remaining_jp",
        "oldest_optimized_jp",
        "remaining_us",
        "oldest_optimized_us",
    ]
    assert list(df["started_at"]) == ["2026-11-25T12:00:00+00:00", "2026-12-02T12:00:00+00:00"]
    done, cut = df.iloc[0], df.iloc[1]
    assert bool(done["finished"]) is True and bool(cut["finished"]) is False
    assert done["finished_at"] == "2026-11-25T13:30:00+00:00"
    assert done["duration_min"] == 90.0
    assert (done["success"], done["skipped"], done["failed"]) == (1, 1, 1)
    assert done["n_error_symbols"] == 1
    assert done["remaining_jp"] == 2 and done["oldest_optimized_jp"] == "2026-11-20"
    assert done["remaining_us"] == 1 and pd.isna(done["oldest_optimized_us"])
    # 途中で消えた回は終わりの欄が空で、0 にならない
    for column in ("finished_at", "duration_min", "success", "skipped", "failed"):
        assert pd.isna(cut[column]), column
    assert pd.isna(cut["n_error_symbols"])
    assert cut["n_targets"] == 3


def test_unreadable_market_backlog_is_null_not_zero(tmp_path):
    _write_runs(tmp_path)
    df = load_optimize_run_trend(str(tmp_path))
    cut = df.iloc[1]
    assert pd.isna(cut["remaining_jp"]) and pd.isna(cut["oldest_optimized_jp"])
    assert cut["remaining_us"] == 1

    csv_row = format_optimize_run_csv(df).splitlines()[2]
    assert csv_row.startswith("2026-12-02T12:00:00+00:00,null,False,null,3,null,null,null,null,")
    assert csv_row.endswith(",null,null,1,null")
    markdown = format_optimize_run_markdown(df)
    assert "| 2026-12-02T12:00:00+00:00 | null | False | null | 3 |" in markdown


def test_skips_bad_names_and_broken_json(tmp_path):
    _write_runs(tmp_path)
    (tmp_path / "20261120T120000Z.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "20261121T120000Z.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "2026-11-22.json").write_text(json.dumps({"n_targets": 9}), encoding="utf-8")
    (tmp_path / "latest.json").write_text(json.dumps({"n_targets": 9}), encoding="utf-8")
    extra = {"started_at": "2026-11-18T12:00:00+00:00", "backlog": {"hk": {"remaining": 0}}}
    (tmp_path / "20261118T120000Z.json").write_text(json.dumps(extra), encoding="utf-8")

    df = load_optimize_run_trend(str(tmp_path))

    assert len(df) == 3
    assert list(df["started_at"])[0] == "2026-11-18T12:00:00+00:00"
    assert list(df.columns)[-2:] == ["remaining_hk", "oldest_optimized_hk"]
    first = df.iloc[0]
    assert first["remaining_hk"] == 0
    assert pd.isna(first["n_targets"]) and pd.isna(first["remaining_jp"])


_MIB = 1024 * 1024
_MEMORY_COLUMNS = [
    "rss_peak_mib",
    "cgroup_peak_mib",
    "cgroup_max_mib",
    "cgroup_peak_ratio",
    "memory_samples",
    "last_sampled_at",
]


def _write_record(tmp_path, name: str, memory_peak) -> None:
    data = {"started_at": f"{name}-start", "finished_at": None, "memory_peak": memory_peak}
    (tmp_path / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")


def test_memory_peak_columns_after_base_before_markets(tmp_path):
    _write_runs(tmp_path)
    df = load_optimize_run_trend(str(tmp_path))
    columns = list(df.columns)
    start = columns.index("n_error_symbols") + 1
    assert columns[start : start + len(_MEMORY_COLUMNS)] == _MEMORY_COLUMNS
    assert columns[start + len(_MEMORY_COLUMNS)] == "remaining_jp"
    # 書く側が memory_peak を None で置いた回は、どの列も欠けで 0 にならない
    for _, row in df.iterrows():
        for column in _MEMORY_COLUMNS:
            assert pd.isna(row[column]), column


def test_memory_peak_values_in_mib_and_ratio(tmp_path):
    peak = {
        "rss_bytes": 776523776,
        "rss_at": "2026-12-09T21:00:00Z",
        "cgroup_current_bytes": 675868672,
        "cgroup_current_at": "2026-12-09T21:01:00Z",
        "cgroup_max_bytes": 8589934592,
        "samples": 42,
        "last_sampled_at": "2026-12-09T21:03:29Z",
    }
    _write_record(tmp_path, "20261209T205019Z", peak)
    row = load_optimize_run_trend(str(tmp_path)).iloc[0]
    assert row["rss_peak_mib"] == 776523776 / _MIB
    assert row["cgroup_peak_mib"] == 675868672 / _MIB
    assert row["cgroup_max_mib"] == 8192.0
    assert row["cgroup_peak_ratio"] == 675868672 / 8589934592
    assert row["memory_samples"] == 42
    assert row["last_sampled_at"] == "2026-12-09T21:03:29Z"


def test_memory_peak_missing_null_or_not_number_is_null_not_zero(tmp_path):
    _write_record(tmp_path, "20261201T000000Z", None)
    (tmp_path / "20261202T000000Z.json").write_text(
        json.dumps({"started_at": "x"}), encoding="utf-8"
    )
    _write_record(
        tmp_path,
        "20261203T000000Z",
        {
            "rss_bytes": None,
            "cgroup_current_bytes": "675868672",
            "cgroup_max_bytes": True,
            "samples": None,
            "last_sampled_at": 5,
        },
    )
    # 上限が 0 なら比は欠け、使用量だけ入っていれば MiB は出る
    _write_record(
        tmp_path,
        "20261204T000000Z",
        {"cgroup_current_bytes": 2 * _MIB, "cgroup_max_bytes": 0, "samples": 0},
    )
    # 上限が欠けなら比は欠け
    _write_record(tmp_path, "20261205T000000Z", {"cgroup_current_bytes": 3 * _MIB})
    _write_record(tmp_path, "20261206T000000Z", "not a dict")
    df = load_optimize_run_trend(str(tmp_path))
    assert len(df) == 6
    for index in (0, 1, 2, 5):
        for column in _MEMORY_COLUMNS:
            assert pd.isna(df.iloc[index][column]), (index, column)
    zero_max = df.iloc[3]
    assert zero_max["cgroup_peak_mib"] == 2.0
    assert zero_max["cgroup_max_mib"] == 0.0
    assert pd.isna(zero_max["cgroup_peak_ratio"])
    assert zero_max["memory_samples"] == 0
    no_max = df.iloc[4]
    assert no_max["cgroup_peak_mib"] == 3.0
    assert pd.isna(no_max["cgroup_max_mib"]) and pd.isna(no_max["cgroup_peak_ratio"])

    csv_row = format_optimize_run_csv(df).splitlines()[1]
    assert ",null,null,null,null,null,null," in csv_row


def test_cli_tail_and_csv(tmp_path, monkeypatch, capsys):
    import run_optimize_run_trend as cli

    _write_runs(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_optimize_run_trend.py", "--dir", str(tmp_path)])
    cli.main()
    text = capsys.readouterr().out
    assert "| 2026-11-25T12:00:00+00:00 |" in text and "| 2026-12-02T12:00:00+00:00 |" in text

    out = tmp_path / "out" / "trend.csv"
    out.parent.mkdir()
    argv = ["run_optimize_run_trend.py", "--dir", str(tmp_path), "--tail", "1"]
    argv += ["--format", "csv", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",")[: len(BASE_COLUMNS)] == BASE_COLUMNS
    assert len(lines) == 2 and lines[1].startswith("2026-12-02T12:00:00+00:00,null,False,")


def test_cli_empty_dir_prints_no_data(tmp_path, monkeypatch, capsys):
    import run_optimize_run_trend as cli

    monkeypatch.setattr(sys, "argv", ["run_optimize_run_trend.py", "--dir", str(tmp_path)])
    cli.main()
    assert capsys.readouterr().out == "データなし\n"
