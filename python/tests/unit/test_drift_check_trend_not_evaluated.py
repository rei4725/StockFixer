"""日次ドリフトチェックの流れの表の、判定0銘柄の日の理由の列のテスト（#3325）。"""

import json

import pytest

from src.reporting.drift_check_trend import (
    TREND_COLUMNS,
    format_drift_check_csv,
    load_drift_check_trend,
)

_NOT_EVALUATED_COLUMNS = [
    "not_evaluated_reason",
    "n_below_min_samples",
    "min_samples",
    "production_changed_at",
]


def _payload(date: str, n_evaluated: int) -> dict:
    return {
        "date": date,
        "recorded_at": f"{date}T00:00:00Z",
        "n_evaluated": n_evaluated,
        "n_triggered": 0,
        "triggered_share": 0.0,
        "warn_share": 0.15,
        "warn": False,
        "mae_threshold": 0.03,
        "hit_rate_threshold": 0.35,
        "fresh_skipped": 0,
        "retrain_targets": 0,
        "retrain_success": 0,
        "triggered_symbols": [],
        "retrain_seconds": None,
    }


def _write(tmp_path, payload: dict) -> None:
    (tmp_path / f"{payload['date']}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_not_evaluated_columns_are_appended_to_the_right():
    """4列は retrain_seconds の後ろの右端に足される。"""
    assert TREND_COLUMNS[-5:] == ["retrain_seconds"] + _NOT_EVALUATED_COLUMNS


def test_not_evaluated_day_fills_columns_and_other_days_are_null(tmp_path):
    """not_evaluated のある日は4列に値が出て、無い日は4列が空になる。"""
    evaluated = _payload("2026-12-08", 781)
    skipped = _payload("2026-12-09", 0)
    skipped["not_evaluated"] = {
        "reason": "below_min_samples_after_boundary",
        "n_below_min_samples": 779,
        "min_samples": 10,
        "production_changed_at": "2026-12-07T16:00:03+00:00",
    }
    _write(tmp_path, evaluated)
    _write(tmp_path, skipped)

    df = load_drift_check_trend(str(tmp_path))

    assert df["n_evaluated"].tolist() == [781, 0]
    assert df.loc[0, _NOT_EVALUATED_COLUMNS].isna().all()
    assert df.loc[1, _NOT_EVALUATED_COLUMNS].tolist() == [
        "below_min_samples_after_boundary",
        779,
        10,
        "2026-12-07T16:00:03+00:00",
    ]
    assert str(df["n_below_min_samples"].dtype) == "Int64"
    assert str(df["min_samples"].dtype) == "Int64"
    csv_rows = [line.split(",")[-4:] for line in format_drift_check_csv(df).splitlines()]
    assert csv_rows == [
        _NOT_EVALUATED_COLUMNS,
        ["null"] * 4,
        ["below_min_samples_after_boundary", "779", "10", "2026-12-07T16:00:03+00:00"],
    ]


def test_boundary_unknown_day_leaves_changed_at_null(tmp_path):
    """版の境が分からない日（production_changed_at が null）は、その列だけ空になる。"""
    payload = _payload("2026-12-09", 0)
    payload["not_evaluated"] = {
        "reason": "below_min_samples",
        "n_below_min_samples": 5,
        "min_samples": 10,
        "production_changed_at": None,
    }
    _write(tmp_path, payload)

    df = load_drift_check_trend(str(tmp_path))

    assert format_drift_check_csv(df).splitlines()[1].endswith(",below_min_samples,5,10,null")


def test_non_int_counts_are_null(tmp_path):
    """数の鍵に整数でない値があれば、その列だけ空にする。"""
    payload = _payload("2026-12-09", 0)
    payload["not_evaluated"] = {
        "reason": "below_min_samples",
        "n_below_min_samples": "779",
        "min_samples": True,
    }
    _write(tmp_path, payload)

    df = load_drift_check_trend(str(tmp_path))

    assert df.loc[0, "not_evaluated_reason"] == "below_min_samples"
    assert df.loc[0, ["n_below_min_samples", "min_samples", "production_changed_at"]].isna().all()


@pytest.mark.parametrize("broken", [None, "x", 3, ["below_min_samples"]])
def test_non_dict_not_evaluated_is_null(tmp_path, broken):
    """not_evaluated が dict でない記録は、4列を空にし、ほかの列は読む。"""
    payload = _payload("2026-12-09", 0)
    payload["not_evaluated"] = broken
    _write(tmp_path, payload)

    df = load_drift_check_trend(str(tmp_path))

    assert len(df) == 1
    assert df.loc[0, "n_evaluated"] == 0
    assert df.loc[0, _NOT_EVALUATED_COLUMNS].isna().all()
