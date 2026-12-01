"""run_batch_pipeline のフェーズ1（データ取得＋特徴量生成・並列）の結果の集め。

pipeline.py からの責務分離（ファイル行数ガード対策、#2384）。
1銘柄の取得の関数は pipeline.py から渡す（テストの patch の先 src.market_data.pipeline.<名前> を保つため）。
"""

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from concurrent.futures import as_completed
from typing import Any, Callable

from src.domain.types import BatchFailure, BatchResult
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _task_field(task: Any, name: str) -> str:
    return getattr(task, name, None) or (task.get(name, "?") if hasattr(task, "get") else "?")


def collect_fetch_results(
    tasks: list,
    fetch_task: Callable[[Any], Any],
    max_workers: int,
    timeout: int,
) -> BatchResult:
    """tasks を並列で fetch_task に流し、結果を succeeded・failed・skipped に分ける。

    fetch_task の戻り値の status が "skip" なら skipped、"error" なら failed、
    それ以外（status が無い・dict でない場合を含む）は succeeded に入れる。
    タイムアウトと未処理の例外は BatchFailure として failed に入れる。
    """
    succeeded: list = []
    failed: list = []
    skipped: list = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_task, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            _m = _task_field(task, "market")
            _s = _task_field(task, "symbol")
            try:
                result = future.result(timeout=timeout)
                status = result.get("status", "success") if isinstance(result, dict) else "success"
                if status == "skip":
                    skipped.append(result)
                elif status == "error":
                    _e = result.get("error", "unknown")
                    logger.error(f"[エラー結果] {_m}/{_s}: {_e}")
                    failed.append(BatchFailure(market=_m, symbol=_s, error=str(_e)))
                else:
                    succeeded.append(result)
            except FuturesTimeoutError:
                logger.error(f"[タイムアウト] {_m}/{_s}: {timeout}秒超過")
                failed.append(
                    BatchFailure(market=_m, symbol=_s, error=f"タイムアウト（{timeout}秒）")
                )
            except Exception as e:
                logger.error(f"[未処理エラー] {_m}/{_s}: {e}", exc_info=True)
                failed.append(BatchFailure(market=_m, symbol=_s, error=str(e)))

    return BatchResult(succeeded=succeeded, failed=failed, skipped=skipped)
