"""週の最適化の回の記録で market を読めない銘柄の行のテスト（#2873）"""

from datetime import datetime, timezone
from unittest.mock import patch

from src.orchestration.jobs.optimize_run_record import start_optimize_run_record

_BACKLOG = "src.backtest.optimizer.batch.count_optimization_backlog"
_LOGGER = "src.orchestration.jobs.optimize_run_record.logger"
_START = datetime(2026, 12, 2, 12, 51, 0, tzinfo=timezone.utc)


def test_task_without_market_goes_to_unknown_with_warning(tmp_path):
    """market の属性も鍵も無い行は unknown に入り、warning が1件（exc_info 付き）出ること"""
    tasks = [
        {"market": "jp", "symbol": "7203"},
        {"symbol": "9999"},
    ]
    with patch(_BACKLOG, return_value=(1, None)), patch(_LOGGER) as logger:
        record = start_optimize_run_record(tasks, 6, out_dir=str(tmp_path), now=_START)

    assert record is not None
    assert record.payload["backlog"] == {
        "jp": {"remaining": 1, "oldest_optimized": None},
        "unknown": {"remaining": 1, "oldest_optimized": None},
    }
    assert logger.warning.call_count == 1
    args, kwargs = logger.warning.call_args
    assert kwargs.get("exc_info") is True
    assert "9999" in " ".join(str(a) for a in args)
    logger.error.assert_not_called()
