"""週の最適化が走る間のメモリの量を測り、回の記録に残すテスト（#2893）"""

import json
import os
from datetime import datetime, timezone
from unittest.mock import patch

from src.orchestration.jobs.optimize_memory_trace import (
    MemorySample,
    OptimizeMemoryTracer,
    read_cgroup_bytes,
    read_memory_sample,
    read_rss_bytes,
)
from src.orchestration.jobs.optimize_run_record import (
    finish_optimize_run_record,
    get_optimize_run_dir,
    start_optimize_run_record,
)

_BACKLOG = "src.backtest.optimizer.batch.count_optimization_backlog"
_START = datetime(2026, 12, 9, 3, 0, 0, tzinfo=timezone.utc)
_T1 = datetime(2026, 12, 9, 3, 1, 0, tzinfo=timezone.utc)
_T2 = datetime(2026, 12, 9, 3, 2, 0, tzinfo=timezone.utc)
_T3 = datetime(2026, 12, 9, 3, 3, 0, tzinfo=timezone.utc)
_TASKS = [{"market": "jp", "symbol": "7203"}]


def _read(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_files(tmp_path, rss_kb: str, current: str, limit: str) -> tuple[str, str, str]:
    status = tmp_path / "status"
    status.write_text(f"Name:\tpython\nVmPeak:\t 999 kB\nVmRSS:\t {rss_kb} kB\n", encoding="utf-8")
    cur = tmp_path / "memory.current"
    cur.write_text(current, encoding="utf-8")
    mx = tmp_path / "memory.max"
    mx.write_text(limit, encoding="utf-8")
    return str(status), str(cur), str(mx)


def test_read_memory_sample_reads_rss_and_cgroup(tmp_path):
    """RSS（kB→バイト）と cgroup の使用量と上限が読めること"""
    status, cur, mx = _write_files(tmp_path, "2048", "6000000000\n", "8589934592\n")
    sample = read_memory_sample(status, cur, mx, now=_T1)
    assert sample == MemorySample(
        sampled_at=_T1,
        rss_bytes=2048 * 1024,
        cgroup_current_bytes=6000000000,
        cgroup_max_bytes=8589934592,
    )


def test_read_memory_sample_unreadable_values_are_none(tmp_path):
    """ファイルが無い値は 0 で補わず None になること"""
    missing = str(tmp_path / "missing")
    sample = read_memory_sample(missing, missing, missing, now=_T1)
    assert sample is not None
    assert sample.rss_bytes is None
    assert sample.cgroup_current_bytes is None
    assert sample.cgroup_max_bytes is None


def test_cgroup_max_without_limit_is_none(tmp_path):
    """上限なし（max）と数でない中身は None になること"""
    path = tmp_path / "memory.max"
    path.write_text("max\n", encoding="utf-8")
    assert read_cgroup_bytes(str(path)) is None
    status = tmp_path / "status"
    status.write_text("Name:\tpython\n", encoding="utf-8")
    assert read_rss_bytes(str(status)) is None
    status.write_text("VmRSS:\t abc kB\n", encoding="utf-8")
    assert read_rss_bytes(str(status)) is None


def test_read_memory_sample_does_not_raise():
    """測る途中で例外が出ても外に出さず None を返すこと"""
    with patch(
        "src.orchestration.jobs.optimize_memory_trace.read_rss_bytes",
        side_effect=RuntimeError("boom"),
    ):
        assert read_memory_sample(now=_T1) is None


def test_tracer_sampler_exception_does_not_raise():
    """sampler が例外を出しても start と stop は外に出さないこと"""

    def broken() -> MemorySample:
        raise RuntimeError("boom")

    tracer = OptimizeMemoryTracer(None, interval_sec=3600, sampler=broken)
    tracer.start()
    peak = tracer.stop()
    assert peak["samples"] == 0
    assert peak["rss_bytes"] is None


def test_tracer_writes_peak_and_time_to_record(tmp_path):
    """回の記録の memory_peak に、最大の量とその時刻、上限、測った数が入ること"""
    samples = iter(
        [
            MemorySample(_T1, 1000, 5000, 8000),
            MemorySample(_T2, 3000, 4000, 8000),
            MemorySample(_T3, 2000, None, None),
        ]
    )
    with patch(_BACKLOG, return_value=(1, None)):
        record = start_optimize_run_record(_TASKS, 6, out_dir=str(tmp_path), now=_START)
    assert record is not None
    assert _read(record.path)["memory_peak"] is None

    tracer = OptimizeMemoryTracer(record, interval_sec=3600, sampler=lambda: next(samples))
    tracer.start()
    tracer.sample_once()
    # 終わりの前（途中で消えた回）でも、それまでの最大がファイルに残ること
    mid = _read(record.path)["memory_peak"]
    assert mid["rss_bytes"] == 3000
    assert mid["samples"] == 2
    assert mid["last_sampled_at"] == "2026-12-09T03:02:00+00:00"

    tracer.stop()
    finish_optimize_run_record(record, [], now=_T3)
    peak = _read(record.path)["memory_peak"]
    assert peak == {
        "rss_bytes": 3000,
        "rss_at": "2026-12-09T03:02:00+00:00",
        "cgroup_current_bytes": 5000,
        "cgroup_current_at": "2026-12-09T03:01:00+00:00",
        "cgroup_max_bytes": 8000,
        "samples": 3,
        "last_sampled_at": "2026-12-09T03:03:00+00:00",
    }


def test_tracer_all_unreadable_keeps_nulls(tmp_path):
    """全部読めない回は最大も null のまま残ること"""
    with patch(_BACKLOG, return_value=(1, None)):
        record = start_optimize_run_record(_TASKS, 6, out_dir=str(tmp_path), now=_START)
    tracer = OptimizeMemoryTracer(
        record, interval_sec=3600, sampler=lambda: MemorySample(_T1, None, None, None)
    )
    tracer.start()
    tracer.stop()
    assert record is not None
    peak = _read(record.path)["memory_peak"]
    assert peak["rss_bytes"] is None
    assert peak["rss_at"] is None
    assert peak["cgroup_current_bytes"] is None
    assert peak["cgroup_max_bytes"] is None
    assert peak["samples"] == 2


def test_weekly_optimization_record_has_memory_peak(monkeypatch):
    """run_weekly_optimization の回の記録に memory_peak が入り、バッチの引数は変わらないこと"""
    from src.orchestration.jobs.weekly import run_weekly_optimization

    monkeypatch.delenv("USE_OPTUNA", raising=False)
    sample = MemorySample(_T1, 4096, 7000, 8000)
    with (
        patch("src.watchlist.batch_runner.load_target_symbols", return_value=_TASKS),
        patch(
            "src.backtest.optimizer.run_optimize_batch",
            return_value=[{"market": "jp", "symbol": "7203", "status": "success"}],
        ) as batch,
        patch("src.reporting.discord.discord_utils.send_optimization_completion"),
        patch(_BACKLOG, return_value=(1, None)),
        patch(
            "src.orchestration.jobs.optimize_memory_trace.read_memory_sample",
            return_value=sample,
        ),
        patch("src.orchestration.jobs.optimize_memory_trace.MEMORY_TRACE_INTERVAL_SEC", 3600),
    ):
        run_weekly_optimization()

    assert batch.call_args.kwargs["max_workers"] == 3
    out_dir = get_optimize_run_dir()
    files = [f for f in os.listdir(out_dir) if f.endswith(".json")]
    assert len(files) == 1
    data = _read(os.path.join(out_dir, files[0]))
    assert data["finished_at"] is not None
    assert data["memory_peak"]["rss_bytes"] == 4096
    assert data["memory_peak"]["rss_at"] == "2026-12-09T03:01:00+00:00"
    assert data["memory_peak"]["cgroup_max_bytes"] == 8000
