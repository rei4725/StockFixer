"""運用アラート（NF-303）の日ごとの評価と送りを results/ops_alerts に残すテスト（#2830）。"""

import json
import os
from datetime import datetime
from unittest.mock import patch

import pytest

from src.orchestration.jobs.alert_record import write_ops_alerts_record
from src.orchestration.jobs.alerting import evaluate_and_notify_alerts
from src.utils.alert_types import AlertDispatch, AlertResult
from src.utils.data_path_utils import get_results_dir

_EVAL = "src.utils.alert_service.evaluate_alert_conditions"
_NOTIFY = "src.utils.alert_service.run_conditional_notification"
_WRITE = "src.orchestration.jobs.alert_record.write_json_atomic"


def _results() -> list[AlertResult]:
    return [
        AlertResult("NF-303-1", "日次パイプライン連続失敗", False, 0, 3, {"job_id": "daily"}),
        AlertResult("NF-303-2", "日次損失上限（R-003）連続発動", True, 3, 3, {"config_key": "k"}),
        AlertResult("NF-303-3", "ドリフト検知（R-104）連続 Warn", False, 2, 5, {"notes": ["x"]}),
        AlertResult("NF-303-4", "/health degraded 継続", False, 1, 3),
        AlertResult("NF-303-5", "予測出力の健全性", False, 0, 1, {"obj": object()}),
    ]


def _expected_rules() -> list[dict]:
    return [
        {
            "rule_id": r.rule_id,
            "name": r.name,
            "triggered": r.triggered,
            "consecutive_count": r.consecutive_count,
            "threshold": r.threshold,
        }
        for r in _results()
    ]


def _record_files() -> list[str]:
    record_dir = os.path.join(get_results_dir(), "ops_alerts")
    if not os.path.isdir(record_dir):
        return []
    return sorted(os.path.join(record_dir, f) for f in os.listdir(record_dir))


def _load_only_record() -> tuple[str, dict]:
    files = _record_files()
    assert len(files) == 1
    with open(files[0], encoding="utf-8") as f:
        return files[0], json.load(f)


def test_sent_day_writes_rules_and_dispatch():
    with patch(_EVAL, return_value=_results()), patch(_NOTIFY, return_value=AlertDispatch.SENT):
        assert evaluate_and_notify_alerts(None, None) is None

    path, record = _load_only_record()
    assert os.path.basename(path) == f"{record['date']}.json"
    assert record["dispatch"] == "sent"
    assert record["triggered_rule_ids"] == ["NF-303-2"]
    assert record["rules"] == _expected_rules()
    assert "recorded_at" in record


def test_not_sent_day_writes_counts_of_untriggered_rules():
    results = [r for r in _results() if not r.triggered]
    with patch(_EVAL, return_value=results), patch(_NOTIFY, return_value=AlertDispatch.NOT_SENT):
        evaluate_and_notify_alerts(None, None)

    _, record = _load_only_record()
    assert record["dispatch"] == "not_sent"
    assert record["triggered_rule_ids"] == []
    assert [r["consecutive_count"] for r in record["rules"]] == [0, 2, 1, 0]


def test_failed_day_writes_record_then_raises():
    with patch(_EVAL, return_value=_results()), patch(_NOTIFY, return_value=AlertDispatch.FAILED):
        with pytest.raises(RuntimeError, match="NF-303-2"):
            evaluate_and_notify_alerts(None, None)

    _, record = _load_only_record()
    assert record["dispatch"] == "failed"
    assert record["triggered_rule_ids"] == ["NF-303-2"]


def test_write_failure_keeps_return_and_exception():
    with (
        patch(_EVAL, return_value=_results()),
        patch(_NOTIFY, return_value=AlertDispatch.SENT),
        patch(_WRITE, side_effect=OSError("disk full")),
    ):
        assert evaluate_and_notify_alerts(None, None) is None
    assert _record_files() == []

    with (
        patch(_EVAL, return_value=_results()),
        patch(_NOTIFY, return_value=AlertDispatch.FAILED),
        patch(_WRITE, side_effect=OSError("disk full")),
    ):
        with pytest.raises(RuntimeError, match="運用アラートを送れなかった: NF-303-2"):
            evaluate_and_notify_alerts(None, None)


def test_same_day_rerun_overwrites(tmp_path):
    now = datetime(2026, 12, 8, 7, 50)
    first = write_ops_alerts_record(_results(), AlertDispatch.FAILED, str(tmp_path), now)
    second = write_ops_alerts_record(_results(), AlertDispatch.SENT, str(tmp_path), now)

    assert first == second == os.path.join(str(tmp_path), "2026-12-08.json")
    assert os.listdir(tmp_path) == ["2026-12-08.json"]
    with open(second, encoding="utf-8") as f:
        assert json.load(f)["dispatch"] == "sent"
