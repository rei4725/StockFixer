"""統合の学習の段ごとに、メモリの量をログに1行出す（#3808）。

2026-12-22 の週の学習は、2回とも「特徴量準備中」に入った直後に ERROR も終わりの行も無く
プロセスが消えた。OOM かを確かめるため、段の境でプロセスの RSS とコンテナの cgroup（v2）の
メモリの使用量と上限を INFO に出す。読めない値は null と出す。測る処理の失敗は例外を外に
出さず、学習の列・値・モデルには効かない。
"""

from src.utils.logger import get_logger

logger = get_logger(__name__)

PROC_STATUS_PATH = "/proc/self/status"
CGROUP_MEMORY_CURRENT_PATH = "/sys/fs/cgroup/memory.current"
CGROUP_MEMORY_MAX_PATH = "/sys/fs/cgroup/memory.max"
_MIB = 1024 * 1024


def _read_text(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


def _read_rss_bytes(path: str) -> int | None:
    text = _read_text(path)
    if text is None:
        return None
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) * 1024
            return None
    return None


def _read_cgroup_bytes(path: str) -> int | None:
    text = _read_text(path)
    if text is None:
        return None
    value = text.strip()
    return int(value) if value.isdigit() else None


def _mib(value: int | None) -> str:
    return "null" if value is None else f"{value / _MIB:.1f}"


def log_training_memory(
    stage: str,
    proc_status_path: str = PROC_STATUS_PATH,
    cgroup_current_path: str = CGROUP_MEMORY_CURRENT_PATH,
    cgroup_max_path: str = CGROUP_MEMORY_MAX_PATH,
) -> None:
    """段の名前とメモリの量を INFO に1行出す。例外は出さない。"""
    try:
        logger.info(
            "統合の学習のメモリ: stage=%s rss_mib=%s cgroup_current_mib=%s cgroup_max_mib=%s",
            stage,
            _mib(_read_rss_bytes(proc_status_path)),
            _mib(_read_cgroup_bytes(cgroup_current_path)),
            _mib(_read_cgroup_bytes(cgroup_max_path)),
        )
    except Exception as e:
        logger.error("統合の学習のメモリを測れず: %s", e, exc_info=True)
