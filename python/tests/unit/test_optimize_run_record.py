"""週の最適化の回ごとの記録（results/optimize_runs）のテスト（#2479）"""

import json
import os
from datetime import date, datetime, timezone
from unittest.mock import patch

import pytest

from src.orchestration.jobs.optimize_run_record import (
    finish_optimize_run_record,
    get_optimize_run_dir,
    start_optimize_run_record,
    summarize_results,
)

_BACKLOG = "src.backtest.optimizer.batch.count_optimization_backlog"
_VERSIONS = "src.backtest.optimizer.batch.count_code_versions"
_CURRENT = "src.backtest.optimizer.code_version.optimize_code_version"
_START = datetime(2026, 12, 2, 12, 51, 0, tzinfo=timezone.utc)
_END = datetime(2026, 12, 3, 3, 0, 0, tzinfo=timezone.utc)
_TASKS = [
    {"market": "jp", "symbol": "7203"},
    {"market": "jp", "symbol": "6758"},
    {"market": "us", "symbol": "AAPL"},
]


def _read(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _backlog_by_market(tasks: list, skip_days: int):
    market = tasks[0]["market"]
    if market == "jp":
        return len(tasks), date(2026, 11, 20)
    return len(tasks), None


def test_start_writes_targets_and_backlog_by_market(tmp_path):
    """始まりの記録に開始の時刻・対象の数・市場ごとの残りが入り、終わりの欄は空であること"""
    with patch(_BACKLOG, side_effect=_backlog_by_market) as backlog:
        record = start_optimize_run_record(_TASKS, 6, out_dir=str(tmp_path), now=_START)

    assert record is not None
    assert os.path.basename(record.path) == "20261202T125100Z.json"
    data = _read(record.path)
    assert data["started_at"] == "2026-12-02T12:51:00+00:00"
    assert data["n_targets"] == 3
    assert data["skip_days"] == 6
    assert data["backlog"] == {
        "jp": {"remaining": 2, "oldest_optimized": "2026-11-20"},
        "us": {"remaining": 1, "oldest_optimized": None},
    }
    assert data["finished_at"] is None
    assert data["totals"] is None
    assert data["by_market"] is None
    # 市場で分けて呼ぶ
    assert backlog.call_count == 2


def test_unfinished_run_keeps_finish_fields_empty(tmp_path):
    """終わりを書き足さなかった回は、終わりの欄が空のまま残ること"""
    with patch(_BACKLOG, return_value=(0, None)):
        start_optimize_run_record(_TASKS, 6, out_dir=str(tmp_path), now=_START)

    files = os.listdir(tmp_path)
    assert files == ["20261202T125100Z.json"]
    data = _read(str(tmp_path / files[0]))
    assert data["finished_at"] is None
    assert data["by_market"] is None


def test_backlog_unreadable_market_is_missing(tmp_path):
    """残りの数が読めない市場は欠け（None）にし、他の市場と記録は書くこと"""

    def _fail_jp(tasks: list, skip_days: int):
        if tasks[0]["market"] == "jp":
            raise RuntimeError("optimal_params.json が読めない")
        return 1, None

    with patch(_BACKLOG, side_effect=_fail_jp):
        record = start_optimize_run_record(_TASKS, 6, out_dir=str(tmp_path), now=_START)

    assert record is not None
    data = _read(record.path)
    assert data["backlog"] == {"jp": None, "us": {"remaining": 1, "oldest_optimized": None}}


def test_finish_appends_counts_to_same_file(tmp_path):
    """終わりの時刻と市場ごとの成功・スキップ・エラーの数とエラーの銘柄を同じファイルに書き足すこと"""
    with patch(_BACKLOG, return_value=(3, None)):
        record = start_optimize_run_record(_TASKS, 6, out_dir=str(tmp_path), now=_START)
    results = [
        {"market": "jp", "symbol": "7203", "status": "success"},
        {"market": "jp", "symbol": "6758", "status": "skipped", "reason": "recent"},
        {"market": "jp", "symbol": "9984", "status": "error", "error": "x"},
        {"market": "us", "symbol": "AAPL", "status": "skipped", "reason": "no_features"},
        {"market": "us", "symbol": "VYLR", "status": "error", "error": "y"},
    ]

    path = finish_optimize_run_record(record, results, now=_END)

    assert path == record.path
    assert os.listdir(tmp_path) == ["20261202T125100Z.json"]
    data = _read(path)
    assert data["started_at"] == "2026-12-02T12:51:00+00:00"
    assert data["backlog"]["jp"] == {"remaining": 3, "oldest_optimized": None}
    assert data["finished_at"] == "2026-12-03T03:00:00+00:00"
    assert data["totals"] == {"success": 1, "skipped": 2, "failed": 2}
    assert data["by_market"] == {
        "jp": {
            "success": 1,
            "skipped_recent": 1,
            "skipped_no_features": 0,
            "error": 1,
            "error_symbols": ["9984"],
        },
        "us": {
            "success": 0,
            "skipped_recent": 0,
            "skipped_no_features": 1,
            "error": 1,
            "error_symbols": ["VYLR"],
        },
    }


def test_records_code_version_counts_at_start_and_finish(tmp_path):
    """今の版と、始まりと終わりの対象の行の版ごとの数を残すこと（#3941）"""
    counts = iter([{"unrecorded": 3}, {"aaaaaaaaaaaa": 2, "unrecorded": 1}])
    with (
        patch(_BACKLOG, return_value=(3, None)),
        patch(_VERSIONS, side_effect=lambda tasks: next(counts)),
        patch(_CURRENT, return_value="aaaaaaaaaaaa"),
    ):
        record = start_optimize_run_record(_TASKS, 6, out_dir=str(tmp_path), now=_START)
        assert _read(record.path)["code_versions_at_finish"] is None
        path = finish_optimize_run_record(record, [], now=_END, tasks=_TASKS)

    data = _read(path)
    assert data["code_version"] == "aaaaaaaaaaaa"
    assert data["code_versions_at_start"] == {"unrecorded": 3}
    assert data["code_versions_at_finish"] == {"aaaaaaaaaaaa": 2, "unrecorded": 1}


def test_unreadable_code_version_counts_are_missing(tmp_path):
    """版ごとの数を数えられない回も記録は書き、その欄を欠け（None）にすること（#3941）"""
    with (
        patch(_BACKLOG, return_value=(3, None)),
        patch(_VERSIONS, side_effect=RuntimeError("optimal_params.json が読めない")),
    ):
        record = start_optimize_run_record(_TASKS, 6, out_dir=str(tmp_path), now=_START)
        path = finish_optimize_run_record(record, [], now=_END, tasks=_TASKS)

    data = _read(path)
    assert data["code_versions_at_start"] is None
    assert data["code_versions_at_finish"] is None
    assert data["finished_at"] == "2026-12-03T03:00:00+00:00"


def test_summarize_results_edges_keep_current_counts():
    """市場の無い行は unknown、success と skipped の他は失敗、reason の無い skipped は
    最適化済みに数え、totals の和が行数に等しいこと（#2853。今の数え方を固定する）"""
    results = [
        {"symbol": "1001", "status": "success"},
        {"market": "", "symbol": "1002", "status": "skipped"},
        {"market": "jp", "symbol": "7203"},
        {"market": "jp", "symbol": "6758", "status": "failed"},
        {"market": "us", "symbol": "AAPL", "status": "skipped", "reason": "no_features"},
    ]

    summary = summarize_results(results)

    assert summary["totals"] == {"success": 1, "skipped": 2, "failed": 2}
    assert sum(summary["totals"].values()) == len(results)
    assert summary["by_market"] == {
        "unknown": {
            "success": 1,
            "skipped_recent": 1,
            "skipped_no_features": 0,
            "error": 0,
            "error_symbols": [],
        },
        "jp": {
            "success": 0,
            "skipped_recent": 0,
            "skipped_no_features": 0,
            "error": 2,
            "error_symbols": ["7203", "6758"],
        },
        "us": {
            "success": 0,
            "skipped_recent": 0,
            "skipped_no_features": 1,
            "error": 0,
            "error_symbols": [],
        },
    }


def test_summarize_results_empty():
    """空の結果は totals が全部 0、by_market が空であること（#2853）"""
    assert summarize_results([]) == {
        "totals": {"success": 0, "skipped": 0, "failed": 0},
        "by_market": {},
    }


def test_finish_with_none_record_does_nothing(tmp_path):
    """始まりを組めなかった回は、終わりで何もしないこと"""
    assert finish_optimize_run_record(None, [{"status": "success"}]) is None


def test_write_failure_does_not_raise(tmp_path):
    """書き込みが落ちても例外を出さず、終わりは None を返すこと"""
    with (
        patch(_BACKLOG, return_value=(0, None)),
        patch(
            "src.orchestration.jobs.optimize_run_record.write_json_atomic",
            side_effect=OSError("disk full"),
        ),
    ):
        record = start_optimize_run_record(_TASKS, 6, out_dir=str(tmp_path), now=_START)
        assert record is not None
        assert finish_optimize_run_record(record, [], now=_END) is None
    assert os.listdir(tmp_path) == []


def test_start_returns_none_when_record_cannot_be_built():
    """対象の数を数えられない回も例外を出さず None を返すこと"""
    assert start_optimize_run_record(None, 6) is None  # type: ignore[arg-type]


def test_weekly_optimization_writes_one_record(monkeypatch):
    """run_weekly_optimization を差し替えで流すと記録が1件書かれ、数が results と合うこと"""
    from src.orchestration.jobs.weekly import run_weekly_optimization

    monkeypatch.delenv("USE_OPTUNA", raising=False)
    tasks = [{"market": "jp", "symbol": "7203"}, {"market": "us", "symbol": "AAPL"}]
    results = [
        {"market": "jp", "symbol": "7203", "status": "success"},
        {"market": "jp", "symbol": "6758", "status": "skipped", "reason": "recent"},
        {"market": "us", "symbol": "AAPL", "status": "success"},
    ]
    with (
        patch("src.watchlist.batch_runner.load_target_symbols", return_value=tasks),
        patch("src.backtest.optimizer.run_optimize_batch", return_value=results),
        patch("src.reporting.discord.discord_utils.send_optimization_completion") as completion,
        patch(_BACKLOG, return_value=(1, None)),
    ):
        run_weekly_optimization()

    completion.assert_called_once_with(success=2, failed=0, skipped=1)
    out_dir = get_optimize_run_dir()
    files = [f for f in os.listdir(out_dir) if f.endswith(".json")]
    assert len(files) == 1
    data = _read(os.path.join(out_dir, files[0]))
    assert data["n_targets"] == 2
    assert data["backlog"] == {
        "jp": {"remaining": 1, "oldest_optimized": None},
        "us": {"remaining": 1, "oldest_optimized": None},
    }
    assert data["finished_at"] is not None
    assert data["totals"] == {"success": 2, "skipped": 1, "failed": 0}
    assert data["by_market"]["jp"]["success"] == 1
    assert data["by_market"]["jp"]["skipped_recent"] == 1
    assert data["by_market"]["us"]["success"] == 1


@pytest.mark.parametrize("use_optuna", ["1"])
def test_optuna_path_writes_no_record(monkeypatch, use_optuna):
    """Optuna の道では記録を書かないこと（範囲はグリッドサーチの道だけ）"""
    from src.orchestration.jobs.weekly import run_weekly_optimization

    monkeypatch.setenv("USE_OPTUNA", use_optuna)
    with (
        patch("src.watchlist.batch_runner.load_target_symbols", return_value=[]),
        patch(
            "src.backtest.optimizer.run_optuna_batch",
            return_value=[{"market": "jp", "symbol": "7203", "status": "success"}],
        ),
        patch("src.reporting.discord.discord_utils.send_optimization_completion"),
    ):
        run_weekly_optimization()

    assert not os.path.exists(get_optimize_run_dir())
