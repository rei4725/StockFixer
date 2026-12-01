"""collect_fetch_results の振り分けのテスト（#2384）。"""

from concurrent.futures import TimeoutError as FuturesTimeoutError
from unittest.mock import patch

from src.domain.types import BatchFailure
from src.market_data.batch_fetch import collect_fetch_results


def _fetch(task):
    status = task["symbol"]
    if status == "boom":
        raise RuntimeError("壊れた")
    if status == "error":
        return {"market": task["market"], "symbol": "error", "status": "error", "error": "取得失敗"}
    return {"market": task["market"], "symbol": status, "status": status}


def test_success_goes_to_succeeded():
    result = collect_fetch_results([{"market": "us", "symbol": "success"}], _fetch, 2, 300)
    assert [r["symbol"] for r in result.succeeded] == ["success"]
    assert result.failed == [] and result.skipped == []


def test_skip_goes_to_skipped():
    result = collect_fetch_results([{"market": "jp", "symbol": "skip"}], _fetch, 2, 300)
    assert [r["symbol"] for r in result.skipped] == ["skip"]
    assert result.succeeded == [] and result.failed == []


def test_error_result_becomes_batch_failure(caplog):
    with caplog.at_level("ERROR"):
        result = collect_fetch_results([{"market": "us", "symbol": "error"}], _fetch, 2, 300)
    assert result.failed == [BatchFailure(market="us", symbol="error", error="取得失敗")]
    assert result.succeeded == [] and result.skipped == []
    assert any("[エラー結果] us/error: 取得失敗" in r.getMessage() for r in caplog.records)


def test_timeout_becomes_batch_failure(caplog):
    def _raise_timeout(self, timeout=None):
        assert timeout == 300
        raise FuturesTimeoutError()

    with (
        patch("concurrent.futures.Future.result", _raise_timeout),
        caplog.at_level("ERROR"),
    ):
        result = collect_fetch_results([{"market": "us", "symbol": "success"}], _fetch, 2, 300)
    assert result.failed == [
        BatchFailure(market="us", symbol="success", error="タイムアウト（300秒）")
    ]
    assert result.succeeded == [] and result.skipped == []
    assert any("[タイムアウト] us/success: 300秒超過" in r.getMessage() for r in caplog.records)


def test_unhandled_exception_becomes_batch_failure(caplog):
    with caplog.at_level("ERROR"):
        result = collect_fetch_results([{"market": "jp", "symbol": "boom"}], _fetch, 2, 300)
    assert result.failed == [BatchFailure(market="jp", symbol="boom", error="壊れた")]
    assert result.succeeded == [] and result.skipped == []
    assert any("[未処理エラー] jp/boom: 壊れた" in r.getMessage() for r in caplog.records)


def test_mixed_tasks_are_split_by_status():
    tasks = [{"market": "us", "symbol": s} for s in ("success", "skip", "error", "boom")]
    result = collect_fetch_results(tasks, _fetch, 2, 300)
    assert len(result.succeeded) == 1
    assert len(result.skipped) == 1
    assert sorted(f.symbol for f in result.failed) == ["boom", "error"]
