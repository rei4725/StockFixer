"""境の後の行が0の日と古い銘柄を外して空になった日にも、日の記録と飛ばしの印を残すテスト（#2882）。"""

import json
import os
from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd

from src.orchestration.jobs.drift_check import run_daily_drift_check
from src.orchestration.jobs.drift_record import get_drift_record_dir
from src.reporting.drift_check_trend import load_drift_check_trend

_BOUNDARY = datetime(2026, 12, 7, 16, 0, 3, tzinfo=timezone.utc)
_KEY_DRIFT = "alert.drift_warn_streak"
_KEY_STATS = "alert.drift_warn_streak.stats"


def _stale_summary() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "market": "jp",
                "symbol": f"S{i}",
                "mean_abs_error": 0.01,
                "direction_accuracy": 0.55,
                "n_samples": 20,
                "last_predicted_at": "20260101_000000",
            }
            for i in range(3)
        ]
    )


def _run(summary: pd.DataFrame, boundary: datetime | None, store: dict[str, str]) -> None:
    with patch(
        "src.prediction.challenger_window.current_production_changed_at",
        return_value=boundary,
    ), patch(
        "src.utils.db.system_config.get_config_value",
        side_effect=lambda key, default=None: store.get(key, default),
    ), patch(
        "src.utils.db.system_config.set_config_value",
        side_effect=lambda key, value: store.__setitem__(key, value),
    ), patch(
        "src.orchestration.jobs.alert_streaks.today_jst_key", return_value="20261208"
    ), patch(
        "src.prediction.db.load_drift_summary", return_value=summary
    ):
        run_daily_drift_check()


def _read_only_record() -> dict:
    record_dir = get_drift_record_dir()
    names = sorted(os.listdir(record_dir))
    assert len(names) == 1
    with open(os.path.join(record_dir, names[0]), encoding="utf-8") as f:
        return json.load(f)


def test_no_rows_after_boundary_writes_record_and_holds_streak():
    """境の後の採点の行が0の日に、n_evaluated 0 と理由・境で記録し、連続回数を据え置く。"""
    store = {_KEY_DRIFT: "3"}
    _run(pd.DataFrame(), _BOUNDARY, store)

    record = _read_only_record()
    assert record["n_evaluated"] == 0
    assert record["warn"] is False
    assert record["triggered_symbols"] == []
    assert record["not_evaluated"] == {
        "reason": "no_rows_after_boundary",
        "n_below_min_samples": 0,
        "min_samples": 10,
        "production_changed_at": "2026-12-07T16:00:03+00:00",
    }
    assert store[_KEY_DRIFT] == "3"
    assert store[_KEY_STATS].split("|")[3] == "1"


def test_no_rows_without_boundary_uses_no_rows_reason():
    """境が分からず行も無い日は、境の無い理由で書く。"""
    _run(pd.DataFrame(), None, {})

    record = _read_only_record()
    assert record["not_evaluated"]["reason"] == "no_rows"
    assert record["not_evaluated"]["production_changed_at"] is None


def test_no_current_symbols_writes_record_and_holds_streak():
    """古い銘柄を外して空になった日に、別の理由で記録し、連続回数を据え置く。"""
    store = {_KEY_DRIFT: "2"}
    _run(_stale_summary(), _BOUNDARY, store)

    record = _read_only_record()
    assert record["n_evaluated"] == 0
    assert record["not_evaluated"]["reason"] == "no_current_symbols"
    assert record["not_evaluated"]["production_changed_at"] == "2026-12-07T16:00:03+00:00"
    assert store[_KEY_DRIFT] == "2"
    assert store[_KEY_STATS].split("|")[3] == "1"


def test_trend_reads_new_reason_days():
    """読み返しの表は新しい理由の日を読んで落ちない。"""
    _run(pd.DataFrame(), _BOUNDARY, {})

    df = load_drift_check_trend(get_drift_record_dir())
    assert len(df) == 1
    assert df.loc[0, "n_evaluated"] == 0
