"""週の最適化が走る間のメモリの量を測り、ログと回の記録に残す（#2893）。

2026-12-08 の週の最適化は、ERROR も終わりの行も無くプロセスが消えた（#2881）。OOM かを確かめるため、
一定の間隔でプロセスの RSS とコンテナの cgroup（v2）のメモリの使用量と上限を INFO のログに1行出し、
回ごとの最大と時刻を results/optimize_runs の回の記録の memory_peak に書き足す。消えた回にも
最後に測った時点までの最大が残るよう、測るたびに記録を書き直す。

読めない値は 0 で補わず None（JSON では null）にする。測る処理の失敗は例外を外に出さず、
最適化の並列の数・学習・選ぶパラメータには効かない。
"""

import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable

from src.orchestration.jobs.optimize_run_record import (
    OptimizeRunRecord,
    write_memory_peak,
)
from src.utils.japan_time import isoformat_utc, now_utc
from src.utils.logger import get_logger

logger = get_logger(__name__)

PROC_STATUS_PATH = "/proc/self/status"
CGROUP_MEMORY_CURRENT_PATH = "/sys/fs/cgroup/memory.current"
CGROUP_MEMORY_MAX_PATH = "/sys/fs/cgroup/memory.max"
MEMORY_TRACE_INTERVAL_SEC = 60.0
_MIB = 1024 * 1024


@dataclass(frozen=True)
class MemorySample:
    """1回分の測った値。読めなかった値は None。"""

    sampled_at: datetime
    rss_bytes: int | None
    cgroup_current_bytes: int | None
    cgroup_max_bytes: int | None


def _read_text(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


def read_rss_bytes(proc_status_path: str = PROC_STATUS_PATH) -> int | None:
    """/proc/self/status の VmRSS（kB）をバイトで返す。読めなければ None。"""
    text = _read_text(proc_status_path)
    if text is None:
        return None
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) * 1024
            return None
    return None


def read_cgroup_bytes(path: str) -> int | None:
    """cgroup v2 のメモリの値をバイトで返す。無い・数でない（上限なしの max）なら None。"""
    text = _read_text(path)
    if text is None:
        return None
    value = text.strip()
    return int(value) if value.isdigit() else None


def read_memory_sample(
    proc_status_path: str = PROC_STATUS_PATH,
    cgroup_current_path: str = CGROUP_MEMORY_CURRENT_PATH,
    cgroup_max_path: str = CGROUP_MEMORY_MAX_PATH,
    now: datetime | None = None,
) -> MemorySample | None:
    """RSS と cgroup の使用量と上限を測る。例外は出さず、組めなければ None を返す。"""
    try:
        return MemorySample(
            sampled_at=now if now is not None else now_utc(),
            rss_bytes=read_rss_bytes(proc_status_path),
            cgroup_current_bytes=read_cgroup_bytes(cgroup_current_path),
            cgroup_max_bytes=read_cgroup_bytes(cgroup_max_path),
        )
    except Exception as e:
        logger.error("週の最適化のメモリを測れず: %s", e, exc_info=True)
        return None


def _mib(value: int | None) -> str:
    return "null" if value is None else f"{value / _MIB:.1f}"


def _empty_peak() -> dict[str, Any]:
    return {
        "rss_bytes": None,
        "rss_at": None,
        "cgroup_current_bytes": None,
        "cgroup_current_at": None,
        "cgroup_max_bytes": None,
        "samples": 0,
        "last_sampled_at": None,
    }


def update_peak(peak: dict[str, Any], sample: MemorySample) -> dict[str, Any]:
    """測った値で回ごとの最大と時刻を更新した新しい dict を返す（None は最大に数えない）。"""
    updated = dict(peak)
    at = isoformat_utc(sample.sampled_at)
    if sample.rss_bytes is not None and (
        updated["rss_bytes"] is None or sample.rss_bytes > updated["rss_bytes"]
    ):
        updated["rss_bytes"] = sample.rss_bytes
        updated["rss_at"] = at
    current = sample.cgroup_current_bytes
    if current is not None and (
        updated["cgroup_current_bytes"] is None or current > updated["cgroup_current_bytes"]
    ):
        updated["cgroup_current_bytes"] = current
        updated["cgroup_current_at"] = at
    if sample.cgroup_max_bytes is not None:
        updated["cgroup_max_bytes"] = sample.cgroup_max_bytes
    updated["samples"] = int(updated["samples"]) + 1
    updated["last_sampled_at"] = at
    return updated


class OptimizeMemoryTracer:
    """週の最適化の間、別のスレッドで一定の間隔にメモリを測る。

    start() で測り始め、stop() で最後に1回測って止める。どちらも例外を外に出さない。
    """

    def __init__(
        self,
        record: OptimizeRunRecord | None,
        interval_sec: float | None = None,
        sampler: Callable[[], MemorySample | None] | None = None,
    ) -> None:
        self._record = record
        self._interval_sec = interval_sec if interval_sec is not None else MEMORY_TRACE_INTERVAL_SEC
        self._sampler = sampler if sampler is not None else read_memory_sample
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.peak: dict[str, Any] = _empty_peak()

    def sample_once(self) -> MemorySample | None:
        """1回測り、ログに1行出して最大を更新し、記録を書き直す。例外は出さない。"""
        try:
            sample = self._sampler()
            if sample is None:
                return None
            logger.info(
                "週の最適化のメモリ: rss_mib=%s cgroup_current_mib=%s cgroup_max_mib=%s",
                _mib(sample.rss_bytes),
                _mib(sample.cgroup_current_bytes),
                _mib(sample.cgroup_max_bytes),
            )
            with self._lock:
                self.peak = update_peak(self.peak, sample)
                write_memory_peak(self._record, self.peak)
            return sample
        except Exception as e:
            logger.error("週の最適化のメモリの記録に失敗: %s", e, exc_info=True)
            return None

    def _loop(self) -> None:
        while not self._stop_event.wait(self._interval_sec):
            self.sample_once()

    def start(self) -> None:
        """最初に1回測り、続きを別のスレッドで測る。"""
        try:
            self.sample_once()
            self._thread = threading.Thread(
                target=self._loop, name="optimize-memory-trace", daemon=True
            )
            self._thread.start()
        except Exception as e:
            logger.error("週の最適化のメモリを測るスレッドを始められず: %s", e, exc_info=True)

    def stop(self) -> dict[str, Any]:
        """スレッドを止め、最後に1回測って、回ごとの最大を返す。"""
        try:
            self._stop_event.set()
            if self._thread is not None:
                self._thread.join(timeout=self._interval_sec + 5.0)
            self.sample_once()
        except Exception as e:
            logger.error("週の最適化のメモリを測るスレッドを止められず: %s", e, exc_info=True)
        return self.peak
