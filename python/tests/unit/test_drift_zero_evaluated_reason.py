"""判定した銘柄が0の日に、判定できなかった理由を記録とログに残すことのテスト（#2784）。"""

import json
import os
from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd

from src.orchestration.jobs.drift_check import run_daily_drift_check
from src.orchestration.jobs.drift_record import get_drift_record_dir

_BOUNDARY = datetime(2026, 11, 23, 13, 35, 13, tzinfo=timezone.utc)


def _row(symbol: str, n_samples: int, mae: float = 0.01) -> dict:
    return {
        "market": "jp",
        "symbol": symbol,
        "mean_abs_error": mae,
        "direction_accuracy": 0.55,
        "n_samples": n_samples,
    }


def _read_only_record() -> dict:
    record_dir = get_drift_record_dir()
    names = sorted(os.listdir(record_dir))
    assert len(names) == 1
    with open(os.path.join(record_dir, names[0]), encoding="utf-8") as f:
        return json.load(f)


def _run(rows: list[dict], boundary: datetime | None, tmp_path) -> None:
    with patch(
        "src.prediction.challenger_window.current_production_changed_at",
        return_value=boundary,
    ), patch("src.utils.db.system_config.get_config_value", side_effect=lambda _k, d: d), patch(
        "src.prediction.db.load_drift_summary", return_value=pd.DataFrame(rows)
    ), patch(
        "src.utils.data_path_utils.get_models_dir", return_value=str(tmp_path)
    ):
        run_daily_drift_check()


@patch("src.orchestration.jobs.drift_check.record_drift_warn_streak")
def test_zero_evaluated_records_reason_boundary_and_count(_streak, tmp_path, caplog):
    """境の後の採点が全銘柄で最小サンプル数に届かないとき、理由と境と数を残す。"""
    rows = [_row(f"S{i}", 9) for i in range(5)] + [_row("T0", 3)]
    caplog.set_level("INFO")
    _run(rows, _BOUNDARY, tmp_path)

    record = _read_only_record()
    assert record["n_evaluated"] == 0
    assert record["warn"] is False
    assert record["not_evaluated"] == {
        "reason": "below_min_samples_after_boundary",
        "n_below_min_samples": 6,
        "min_samples": 10,
        "production_changed_at": "2026-11-23T13:35:13+00:00",
    }
    messages = [r.getMessage() for r in caplog.records]
    assert any("判定0銘柄（境の後の採点が足りない）" in m and "6 銘柄" in m for m in messages)
    assert not any(m.startswith("ドリフトチェック: 閾値超過 0 / 判定 0 銘柄") for m in messages)


@patch("src.orchestration.jobs.drift_check.record_drift_warn_streak")
def test_zero_evaluated_without_boundary_records_reason(_streak, tmp_path):
    """境が分からない日も、判定0銘柄なら理由と数を残す（境は None）。"""
    _run([_row("S0", 2)], None, tmp_path)

    record = _read_only_record()
    assert record["not_evaluated"] == {
        "reason": "below_min_samples",
        "n_below_min_samples": 1,
        "min_samples": 10,
        "production_changed_at": None,
    }


@patch("src.orchestration.jobs.drift_check.record_drift_warn_streak")
def test_evaluated_day_has_no_reason_key(_streak, tmp_path, caplog):
    """判定した銘柄が1以上の日の記録には鍵を足さず、ログの1行も今のまま。"""
    rows = [_row(f"S{i}", 20) for i in range(10)] + [_row("FEW", 3)]
    caplog.set_level("INFO")
    _run(rows, _BOUNDARY, tmp_path)

    record = _read_only_record()
    assert record["n_evaluated"] == 10
    assert "not_evaluated" not in record
    assert set(record) == {
        "date",
        "recorded_at",
        "n_evaluated",
        "n_triggered",
        "triggered_share",
        "warn_share",
        "warn",
        "mae_threshold",
        "hit_rate_threshold",
        "fresh_skipped",
        "retrain_targets",
        "retrain_success",
        "triggered_symbols",
        "retrain_seconds",
    }
    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("ドリフトチェック: 閾値超過 0 / 判定 10 銘柄") for m in messages)
    assert not any("判定0銘柄" in m for m in messages)
