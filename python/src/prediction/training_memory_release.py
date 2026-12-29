"""統合の学習の段の境で、解放済みのメモリを OS へ返す（#3918）。

日次の道の [1/6] は全銘柄の特徴量を溜めてから保存する。捨てた後も glibc の malloc が
手元に残し、次の大きな表は別に取られるため、学習の前から約3 GiB を持っていた。
返せるのは解放済みの分だけで、まだ参照の残る表は減らない。glibc の Linux でなければ
gc だけを行う。失敗しても学習は止めない。
"""

import ctypes
import gc
import sys

from src.prediction.training_memory_log import log_training_memory
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _malloc_trim() -> None:
    """glibc の malloc_trim(0) を呼ぶ。Linux でなければ何もしない。"""
    if not sys.platform.startswith("linux"):
        return
    trim = ctypes.CDLL("libc.so.6").malloc_trim
    trim.argtypes = [ctypes.c_size_t]
    trim.restype = ctypes.c_int
    trim(0)


def release_training_memory(stage: str) -> None:
    """解放済みのメモリを OS へ返し、前と後の量をログに出す。例外は出さない。"""
    log_training_memory(f"{stage}_before_release")
    try:
        gc.collect()
        _malloc_trim()
    except Exception as e:
        logger.warning("統合の学習のメモリを OS へ返せず、そのまま続ける: %s", e, exc_info=True)
    log_training_memory(f"{stage}_after_release")
