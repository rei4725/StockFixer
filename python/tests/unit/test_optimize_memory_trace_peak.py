"""週の最適化のメモリの最大を作る部品を直に呼ぶテスト（#3560）

update_peak・_empty_peak・_mib と、sampler が None を返した回の sample_once の枝を確かめる。
"""

import copy
from datetime import datetime, timezone
from typing import Any

from src.orchestration.jobs import optimize_memory_trace
from src.orchestration.jobs.optimize_memory_trace import (
    MemorySample,
    OptimizeMemoryTracer,
    _empty_peak,
    _mib,
    update_peak,
)

_T1 = datetime(2026, 12, 9, 3, 1, 0, tzinfo=timezone.utc)
_T2 = datetime(2026, 12, 9, 3, 2, 0, tzinfo=timezone.utc)
_T3 = datetime(2026, 12, 9, 3, 3, 0, tzinfo=timezone.utc)
_AT1 = "2026-12-09T03:01:00+00:00"
_AT2 = "2026-12-09T03:02:00+00:00"
_AT3 = "2026-12-09T03:03:00+00:00"


def test_empty_peak_has_all_keys_none_and_zero_samples():
    """_empty_peak は最大も時刻も None、測った数は 0 であること"""
    assert _empty_peak() == {
        "rss_bytes": None,
        "rss_at": None,
        "cgroup_current_bytes": None,
        "cgroup_current_at": None,
        "cgroup_max_bytes": None,
        "samples": 0,
        "last_sampled_at": None,
    }


def test_empty_peak_returns_new_dict_each_call():
    """_empty_peak は呼ぶたびに別の dict を返すこと"""
    first = _empty_peak()
    first["samples"] = 5
    assert _empty_peak()["samples"] == 0


def test_update_peak_first_sample_sets_values_and_times():
    """空の最大に最初の sample を入れると、値と時刻が入ること"""
    peak = update_peak(_empty_peak(), MemorySample(_T1, 1000, 5000, 8000))
    assert peak == {
        "rss_bytes": 1000,
        "rss_at": _AT1,
        "cgroup_current_bytes": 5000,
        "cgroup_current_at": _AT1,
        "cgroup_max_bytes": 8000,
        "samples": 1,
        "last_sampled_at": _AT1,
    }


def test_update_peak_same_values_keep_first_time():
    """同じ RSS と使用量では rss_at と cgroup_current_at が最初の時刻のままなこと"""
    peak = update_peak(_empty_peak(), MemorySample(_T1, 1000, 5000, 8000))
    peak = update_peak(peak, MemorySample(_T2, 1000, 5000, 8000))
    assert peak["rss_bytes"] == 1000
    assert peak["rss_at"] == _AT1
    assert peak["cgroup_current_bytes"] == 5000
    assert peak["cgroup_current_at"] == _AT1
    assert peak["samples"] == 2
    assert peak["last_sampled_at"] == _AT2


def test_update_peak_larger_values_replace_time():
    """大きい値が来たときだけ値と時刻が替わること"""
    peak = update_peak(_empty_peak(), MemorySample(_T1, 1000, 5000, 8000))
    peak = update_peak(peak, MemorySample(_T2, 1001, 5001, 8000))
    assert peak["rss_bytes"] == 1001
    assert peak["rss_at"] == _AT2
    assert peak["cgroup_current_bytes"] == 5001
    assert peak["cgroup_current_at"] == _AT2


def test_update_peak_cgroup_max_later_value_wins():
    """上限は大小によらず後の値で上書きされること（8000 の後に 6000 で 6000）"""
    peak = update_peak(_empty_peak(), MemorySample(_T1, 1000, 5000, 8000))
    peak = update_peak(peak, MemorySample(_T2, 900, 4000, 6000))
    assert peak["cgroup_max_bytes"] == 6000
    # 小さい RSS と使用量は最大を替えない
    assert peak["rss_bytes"] == 1000
    assert peak["rss_at"] == _AT1
    assert peak["cgroup_current_bytes"] == 5000
    assert peak["cgroup_current_at"] == _AT1


def test_update_peak_none_sample_keeps_previous_max():
    """None の sample は前の最大を消さず、samples と last_sampled_at だけ進むこと"""
    before = update_peak(_empty_peak(), MemorySample(_T1, 1000, 5000, 8000))
    after = update_peak(before, MemorySample(_T3, None, None, None))
    assert after == {
        "rss_bytes": 1000,
        "rss_at": _AT1,
        "cgroup_current_bytes": 5000,
        "cgroup_current_at": _AT1,
        "cgroup_max_bytes": 8000,
        "samples": 2,
        "last_sampled_at": _AT3,
    }


def test_update_peak_does_not_mutate_input():
    """渡した dict を変えず、新しい dict を返すこと"""
    peak = update_peak(_empty_peak(), MemorySample(_T1, 1000, 5000, 8000))
    snapshot = copy.deepcopy(peak)
    updated = update_peak(peak, MemorySample(_T2, 3000, 7000, 6000))
    assert peak == snapshot
    assert updated is not peak
    assert updated["rss_bytes"] == 3000


def test_mib_none_is_null():
    """_mib(None) は null の文字になること"""
    assert _mib(None) == "null"


def test_mib_one_mebibyte():
    """_mib(1048576) は 1.0 の文字になること"""
    assert _mib(1048576) == "1.0"


def test_sample_once_none_sampler_does_not_write(monkeypatch):
    """sampler が None を返す回は None を返し、peak を変えず、write_memory_peak を呼ばないこと"""
    calls: list[tuple[Any, dict[str, Any]]] = []
    monkeypatch.setattr(
        optimize_memory_trace,
        "write_memory_peak",
        lambda record, peak: calls.append((record, peak)),
    )
    tracer = OptimizeMemoryTracer(None, interval_sec=3600, sampler=lambda: None)
    assert tracer.sample_once() is None
    assert tracer.peak == _empty_peak()
    assert calls == []


def test_sample_once_with_sample_writes_once(monkeypatch):
    """対照: sampler が値を返す回は write_memory_peak を1回呼ぶこと"""
    calls: list[tuple[Any, dict[str, Any]]] = []
    monkeypatch.setattr(
        optimize_memory_trace,
        "write_memory_peak",
        lambda record, peak: calls.append((record, peak)),
    )
    sample = MemorySample(_T1, 1000, 5000, 8000)
    tracer = OptimizeMemoryTracer(None, interval_sec=3600, sampler=lambda: sample)
    assert tracer.sample_once() is sample
    assert len(calls) == 1
    assert calls[0][1]["samples"] == 1
