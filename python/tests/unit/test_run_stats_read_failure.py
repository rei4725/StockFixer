"""前回ラン統計を DB から読めない日に、急変の見張りを飛ばしたことを違反として残すテスト（#2391）。

読み込みの例外を飲んで None を返すと、行が無い日（初回など）と区別がつかず、
B-1〜B-3 を見ないまま違反なしで運用アラートが静かに終わっていた。
"""

from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest

from src.orchestration.jobs import alerting
from src.orchestration.jobs.alerting import (
    evaluate_output_invariants_stage,
    fetch_previous_run_stats,
)
from src.prediction.db.prediction_results import (
    load_latest_prediction_timestamp,
    load_run_stats_at,
)

_DB = "src.prediction.db.prediction_results._db_connection"


@pytest.fixture(autouse=True)
def _clear_skip_state():
    names = ("_previous_day_stats", "_compare_skipped_days", "_stats_read_failed_days")

    def clear():
        for name in names:
            state = getattr(alerting, name, None)
            if state is not None:
                state.clear()

    clear()
    yield
    clear()


def _connection(execute):
    """execute を差し替えた _db_connection の代わり。"""
    con = MagicMock()
    con.execute.side_effect = execute
    ctx = MagicMock()
    ctx.__enter__.return_value = con
    ctx.__exit__.return_value = False
    return patch(_DB, return_value=ctx)


def _rows_cursor(rows):
    cursor = MagicMock()
    cursor.fetchall.return_value = rows
    cursor.fetchone.return_value = rows[0] if rows else None
    return cursor


def _yesterday() -> str:
    return (datetime.now() - timedelta(days=1)).strftime("%Y%m%d_%H%M%S")


def _evaluate():
    return evaluate_output_invariants_stage([], [], [], fetch_previous_run_stats())


def _b0_descriptions(details: dict) -> list[str]:
    return [v["description"] for v in details["violations"] if v["id"] == "B-0"]


def test_latest_timestamp_read_error_leaves_b0():
    """最新の回の時刻を読めない日は、B-0 と「読めなかった」説明を残す。"""
    with _connection(RuntimeError("relation lock timeout")):
        violation_ids, details = _evaluate()

    assert "B-0" in violation_ids
    descriptions = _b0_descriptions(details)
    assert len(descriptions) == 1
    assert "読めなかった" in descriptions[0]


def test_run_stats_read_error_leaves_b0():
    """前の日の回の統計を読めない日は、B-0 と「読めなかった」説明を残す。"""

    def execute(query, params):
        if "DISTINCT predicted_at" in query:
            return _rows_cursor([(_yesterday(),)])
        raise RuntimeError("statement timeout")

    with _connection(execute):
        violation_ids, details = _evaluate()

    assert "B-0" in violation_ids
    descriptions = _b0_descriptions(details)
    assert len(descriptions) == 1
    assert "読めなかった" in descriptions[0]


def test_unexpected_error_in_fetch_leaves_b0():
    """DB の外の例外（統計の組み立てなど）で比べを飛ばした日も B-0 を残す。"""

    def execute(query, params):
        if "DISTINCT predicted_at" in query:
            return _rows_cursor([(_yesterday(),)])
        return _rows_cursor([(2, 0.01)])

    with (
        _connection(execute),
        patch("src.prediction.output_invariants.build_run_stats", side_effect=ValueError("x")),
    ):
        previous_stats = fetch_previous_run_stats()
    violation_ids, details = evaluate_output_invariants_stage([], [], [], previous_stats)

    assert "B-0" in violation_ids
    assert "読めなかった" in _b0_descriptions(details)[0]


def test_no_previous_run_does_not_leave_b0():
    """行が無い日（初回など）は今までどおり B-0 を出さない。"""
    with _connection(lambda query, params: _rows_cursor([])):
        violation_ids, details = _evaluate()

    assert "B-0" not in violation_ids
    assert details["compared_with_previous"] is False


def test_previous_run_without_stats_rows_does_not_leave_b0():
    """最新の回はあるがその回の行が無い日も、今までどおり B-0 を出さない。"""

    def execute(query, params):
        if "DISTINCT predicted_at" in query:
            return _rows_cursor([(_yesterday(),)])
        return _rows_cursor([])

    with _connection(execute):
        violation_ids, _ = _evaluate()

    assert "B-0" not in violation_ids


def test_rerun_day_b0_description_unchanged():
    """やり直しの日の B-0 は今までどおりの説明で1つだけ出る。"""
    today = datetime.now().strftime("%Y%m%d_%H%M%S")
    with (
        patch("src.prediction.db.load_latest_prediction_timestamp", return_value=today),
        patch("src.orchestration.jobs.common.is_today_jst", return_value=True),
    ):
        violation_ids, details = _evaluate()

    assert violation_ids.count("B-0") == 1
    descriptions = _b0_descriptions(details)
    assert "やり直し" in descriptions[0]
    assert "読めなかった" not in descriptions[0]


def test_read_failure_mark_cleared_on_next_good_day():
    """読めなかった次の回で読めれば、印は残らない。"""
    with _connection(RuntimeError("down")):
        fetch_previous_run_stats()
    with _connection(lambda query, params: _rows_cursor([])):
        violation_ids, _ = _evaluate()

    assert "B-0" not in violation_ids


def test_default_callers_still_get_none_on_read_error():
    """raise_on_error を渡さない呼び手には、今までどおり None を返す。"""
    with _connection(RuntimeError("down")):
        assert load_latest_prediction_timestamp() is None
        assert load_latest_prediction_timestamp(model_version="production") is None
        assert load_run_stats_at("20261130_073000") is None


def test_raise_on_error_raises_only_on_exception():
    """raise_on_error=True は例外を投げ、行が無いときは None を返す。"""
    with _connection(RuntimeError("down")):
        with pytest.raises(RuntimeError):
            load_latest_prediction_timestamp(model_version="production", raise_on_error=True)
        with pytest.raises(RuntimeError):
            load_run_stats_at("20261130_073000", raise_on_error=True)
    with _connection(lambda query, params: _rows_cursor([])):
        assert load_latest_prediction_timestamp(raise_on_error=True) is None
        assert load_run_stats_at("20261130_073000", raise_on_error=True) is None
