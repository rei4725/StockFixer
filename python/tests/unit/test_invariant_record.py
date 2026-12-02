"""日次の出力 invariant の評価を results/prediction_invariants に残すテスト（#2421）。"""

import json
import os
from unittest.mock import patch

from src.orchestration.jobs.alerting import evaluate_output_invariants_stage
from src.prediction.types import PredictionResult
from src.utils.data_path_utils import get_results_dir


def _row(market: str, i: int, diff_ratio: float) -> PredictionResult:
    return PredictionResult(
        market=market,
        symbol=f"{market}{i}",
        current_price=1000.0,
        avg_pred_price=1000.0 * (1 + diff_ratio),
        diff_ratio=diff_ratio,
        model_count=3,
    )


def _all_up_rows() -> list[PredictionResult]:
    jp = [_row("jp", i, 0.001 * (i + 1)) for i in range(30)]
    # us は上げ 20・下げ 3・0 が 2 で、A-4 の線（95%）に届かない
    us = [_row("us", i, 0.002 * (i + 1)) for i in range(20)]
    us += [_row("us", 20 + i, -0.001 * (i + 1)) for i in range(3)]
    us += [_row("us", 23 + i, 0.0) for i in range(2)]
    return jp + us


def _models() -> list[str]:
    return ["xgb", "lgbm", "ridge"]


def _record_files() -> list[str]:
    record_dir = os.path.join(get_results_dir(), "prediction_invariants")
    if not os.path.isdir(record_dir):
        return []
    return sorted(os.path.join(record_dir, f) for f in os.listdir(record_dir))


def test_all_up_day_writes_a4_and_direction_counts_per_market():
    violation_ids, details = evaluate_output_invariants_stage(
        _models(), _models(), _all_up_rows(), None
    )

    files = _record_files()
    assert len(files) == 1
    with open(files[0], encoding="utf-8") as f:
        record = json.load(f)

    assert os.path.basename(files[0]) == f"{record['date']}.json"
    assert record["violation_ids"] == violation_ids
    assert "A-4" in record["violation_ids"]
    assert record["details"] == details
    a4 = [v for v in record["details"]["violations"] if v["id"] == "A-4"]
    assert len(a4) == 1
    assert "jp" in a4[0]["description"]
    assert record["details"]["symbol_count"] == 55
    assert record["direction_counts"] == {
        "jp": {"total": 30, "up": 30, "down": 0, "zero": 0},
        "us": {"total": 25, "up": 20, "down": 3, "zero": 2},
    }


def test_rerun_on_same_day_overwrites_record():
    evaluate_output_invariants_stage(_models(), _models(), _all_up_rows(), None)
    evaluate_output_invariants_stage(_models(), _models(), [], None)

    files = _record_files()
    assert len(files) == 1
    with open(files[0], encoding="utf-8") as f:
        record = json.load(f)
    assert record["violation_ids"] == ["A-3"]
    assert record["direction_counts"] == {}


def test_write_failure_keeps_return_value():
    expected = evaluate_output_invariants_stage(_models(), _models(), _all_up_rows(), None)

    with patch(
        "src.orchestration.jobs.invariant_record.write_json_atomic",
        side_effect=OSError("disk full"),
    ):
        got = evaluate_output_invariants_stage(_models(), _models(), _all_up_rows(), None)

    assert got == expected


def test_count_failure_keeps_return_value():
    expected = evaluate_output_invariants_stage(_models(), _models(), _all_up_rows(), None)

    with patch(
        "src.orchestration.jobs.invariant_record.count_directions",
        side_effect=RuntimeError("boom"),
    ):
        got = evaluate_output_invariants_stage(_models(), _models(), _all_up_rows(), None)

    assert got == expected
