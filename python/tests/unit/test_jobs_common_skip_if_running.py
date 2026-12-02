"""skip_if_running（多重起動防止デコレータ）の単体テスト（#2472）。

日次ドリフトチェックが例外で落ちた後に錠が残ると、常駐のスケジューラでは次の日から
黙って飛ばされる。錠はテストの中で新しく作り、本番の _drift_check_lock には触れない。
"""

import threading

import pytest

from src.orchestration.jobs import common
from src.orchestration.jobs.common import skip_if_running


def test_returns_value_and_releases_lock_when_free() -> None:
    lock = threading.Lock()

    @skip_if_running(lock, "テストのジョブ")
    def job(x: int, y: int = 0) -> int:
        assert lock.locked()
        return x + y

    assert job(2, y=3) == 5
    assert lock.locked() is False


def test_exception_propagates_and_lock_is_released() -> None:
    lock = threading.Lock()
    calls: list[int] = []

    @skip_if_running(lock, "テストのジョブ")
    def job() -> str:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return "ok"

    with pytest.raises(RuntimeError, match="boom"):
        job()
    assert lock.locked() is False

    assert job() == "ok"
    assert len(calls) == 2
    assert lock.locked() is False


def test_skips_and_warns_when_lock_is_held(caplog: pytest.LogCaptureFixture) -> None:
    lock = threading.Lock()
    calls: list[int] = []

    @skip_if_running(lock, "テストの重いジョブ")
    def job() -> str:
        calls.append(1)
        return "ran"

    assert lock.acquire(blocking=False)
    try:
        with caplog.at_level("WARNING", logger=common.__name__):
            result = job()
    finally:
        lock.release()

    assert result is None
    assert calls == []
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert any("テストの重いジョブ" in r.getMessage() for r in warnings)


def test_preserves_wrapped_function_name() -> None:
    lock = threading.Lock()

    @skip_if_running(lock, "テストのジョブ")
    def my_named_job() -> None:
        return None

    assert my_named_job.__name__ == "my_named_job"
