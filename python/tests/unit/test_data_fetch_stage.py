"""日次の [1/6] データ取得の段を直に呼ぶテスト（#3362）。"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.orchestration.jobs.data_fetch_stage import data_fetch_stage

_STAGE = "src.orchestration.jobs.data_fetch_stage"


def _tasks():
    return [
        SimpleNamespace(market="jp", symbol="7203"),
        SimpleNamespace(market="jp", symbol="6758"),
        SimpleNamespace(market="us", symbol="AAPL"),
    ]


def _patches(stack_tasks, batch_side_effect=None):
    return [
        patch("src.watchlist.batch_runner.load_target_symbols", return_value=stack_tasks),
        patch(
            "src.market_data.pipeline.run_batch_pipeline",
            return_value=MagicMock(),
            side_effect=batch_side_effect,
        ),
        patch("src.infrastructure.discord_notification_adapter.DiscordNotificationAdapter"),
        patch(f"{_STAGE}._raise_if_fetch_mostly_unavailable"),
        patch(f"{_STAGE}.current_code_version", return_value="v1"),
    ]


def test_returns_tasks_and_market_totals_on_success():
    """取得が通った日は、読んだ銘柄と市場ごとの数を返し、同じ数を版の記録に渡すこと"""
    tasks = _tasks()
    on_error = MagicMock()
    ps = _patches(tasks)
    for p in ps:
        p.start()
    try:
        with patch(f"{_STAGE}.record_features_version_if_covered") as record:
            got_tasks, totals = data_fetch_stage(on_error)
    finally:
        for p in ps:
            p.stop()

    assert got_tasks == tasks
    assert dict(totals) == {"jp": 2, "us": 1}
    record.assert_called_once()
    args = record.call_args.args
    assert args[0] == "v1"
    assert args[1] == 3
    assert dict(args[3]) == {"jp": 2, "us": 1}
    on_error.assert_not_called()


def test_raises_and_notifies_when_batch_fails():
    """取得が投げた日は、on_error で知らせて投げ直すこと（CRITICAL）"""
    on_error = MagicMock()
    ps = _patches(_tasks(), batch_side_effect=RuntimeError("boom"))
    for p in ps:
        p.start()
    try:
        with patch(f"{_STAGE}.record_features_version_if_covered") as record:
            with pytest.raises(RuntimeError, match="boom"):
                data_fetch_stage(on_error)
    finally:
        for p in ps:
            p.stop()

    on_error.assert_called_once()
    assert on_error.call_args.args[0].startswith("[1/6] データ取得 失敗")
    record.assert_not_called()


def test_returns_loaded_tasks_and_empty_totals_when_not_raising():
    """段の判定が投げないとした日は、読めた銘柄と空の市場の数を返すこと"""
    tasks = _tasks()
    on_error = MagicMock()
    ps = _patches(tasks, batch_side_effect=RuntimeError("boom"))
    for p in ps:
        p.start()
    try:
        with patch(f"{_STAGE}._handle_stage_error", return_value=False) as handle:
            got_tasks, totals = data_fetch_stage(on_error)
    finally:
        for p in ps:
            p.stop()

    assert got_tasks == tasks
    assert not totals
    assert handle.call_args.args[1] == "[1/6] データ取得"
    assert handle.call_args.args[3] is on_error
