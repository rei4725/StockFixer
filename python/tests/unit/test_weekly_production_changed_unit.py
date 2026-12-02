"""challenger の学習より後に production が変わって窓が空になった週のテスト（#2229）。

その週は「比べられなかった」と知らせず、challenger を学び直さない。飛ばすのは続けて1週まで。
"""

import json
import os
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

_CHALLENGERS = ["UnifiedStockXGBoost_challenger", "UnifiedStockLightGBM_challenger"]
_PRODUCTIONS = ["UnifiedStockXGBoost", "UnifiedStockLightGBM"]


def _production_changed_window() -> dict:
    """W48 の形: challenger は先週学習、production はその後の仮の入れ替えで変わり、窓が0日。"""
    now = datetime.now(timezone.utc)
    return {
        "production_hit_rate": None,
        "production_sharpe": None,
        "challenger_hit_rate": None,
        "challenger_sharpe": None,
        "challenger_wins": False,
        "n_production": 0,
        "n_challenger": 0,
        "challenger_trained_at": (now - timedelta(days=7)).isoformat(),
        "production_changed_at": (now - timedelta(hours=3)).isoformat(),
        "window_days": 0,
    }


@pytest.fixture
def models_dir(tmp_path):
    d = tmp_path / "models"
    unified = d / "unified"
    unified.mkdir(parents=True)
    last_week = (datetime.now(timezone.utc) - timedelta(days=8)).timestamp()
    for name in _CHALLENGERS:
        path = unified / f"{name}.joblib"
        path.write_bytes(b"model")
        os.utime(path, (last_week, last_week))
    return d


def _run(models_dir: Path, shadow: dict):
    """週の学習を1回流し、学習のモックと知らせのモックを返す。"""
    from src.orchestration.jobs.weekly import run_weekly_training

    mock_train = MagicMock()
    with ExitStack() as stack:
        stack.enter_context(patch("config.settings.AUTO_PROMOTE_MODEL", True))
        stack.enter_context(patch("src.prediction.promotion_gate.evaluate_promotion"))
        stack.enter_context(patch("src.prediction.promotion_gate.save_promotion_result"))
        stack.enter_context(
            patch("src.prediction.shadow_evaluation.evaluate_shadow_models", return_value=shadow)
        )
        stack.enter_context(patch("src.prediction.shadow_evaluation.promote_unified_challenger"))
        stack.enter_context(
            patch("src.prediction.shadow_evaluation._UNIFIED_PRODUCTION_NAMES", _PRODUCTIONS)
        )
        stack.enter_context(
            patch("src.prediction.shadow_evaluation._UNIFIED_CHALLENGER_NAMES", _CHALLENGERS)
        )
        stack.enter_context(
            patch("src.prediction.unified_model_pipeline.train_unified_model", mock_train)
        )
        stack.enter_context(
            patch("src.utils.data_path_utils.get_models_dir", return_value=str(models_dir))
        )
        stack.enter_context(patch("src.prediction.prediction_pipeline.run_accuracy_check"))
        stack.enter_context(patch("src.reporting.discord.discord_utils.send_drift_alert"))
        stack.enter_context(
            patch("src.reporting.discord.discord_utils.send_weekly_training_completion")
        )
        stack.enter_context(patch("src.reporting.discord.discord_utils.send_promotion_result"))
        stack.enter_context(patch("src.reporting.discord.discord_utils.send_webhook_text"))
        mock_notify = stack.enter_context(
            patch("src.orchestration.jobs.weekly_training._notify_stage_failure")
        )
        run_weekly_training()
    return mock_train, mock_notify


def _record_path(now: datetime) -> Path:
    from src.utils.data_path_utils import get_results_dir

    year, week, _ = now.isocalendar()
    return Path(get_results_dir()) / "accuracy" / "shadow" / f"{year}-W{week:02d}.json"


def _read_record() -> dict:
    return json.loads(_record_path(datetime.now(timezone.utc)).read_text(encoding="utf-8"))


def _write_last_week(record: dict) -> None:
    path = _record_path(datetime.now(timezone.utc) - timedelta(days=7))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")


def _no_comparison_notices(mock_notify) -> list:
    return [c for c in mock_notify.call_args_list if "比べられなかった" in c.args[0]]


def test_production_changed_after_training_skips_retrain_without_notice(models_dir):
    """入れ替えで窓が空の週は、新しい理由で記録し、知らせず、学び直さない。"""
    mock_train, mock_notify = _run(models_dir, _production_changed_window())

    record = _read_record()
    assert record["gate_skipped_reason"] == "production_changed"
    assert record["retrain_skipped"] is True
    assert record["promoted"] is False
    assert _no_comparison_notices(mock_notify) == []
    mock_train.assert_not_called()


def test_production_changed_two_weeks_in_a_row_retrains(models_dir):
    """先週も入れ替えで学び直しを飛ばしていれば、今週は学び直す（続けて1週まで）。"""
    _write_last_week({"gate_skipped_reason": "production_changed", "retrain_skipped": True})
    mock_train, mock_notify = _run(models_dir, _production_changed_window())

    record = _read_record()
    assert record["gate_skipped_reason"] == "production_changed"
    assert record["retrain_skipped"] is False
    assert _no_comparison_notices(mock_notify) == []
    assert mock_train.call_count == 2


def test_production_changed_after_last_week_retrained_skips_again(models_dir):
    """先週が入れ替えでも学び直していれば、今週は飛ばしてよい。"""
    _write_last_week({"gate_skipped_reason": "production_changed", "retrain_skipped": False})
    mock_train, _ = _run(models_dir, _production_changed_window())

    assert _read_record()["retrain_skipped"] is True
    mock_train.assert_not_called()


def test_production_changed_with_unreadable_last_week_retrains(models_dir):
    """先週の記録が在るのに読めない週は、先週も飛ばしたと同じに扱い学び直す（#2449）。"""
    path = _record_path(datetime.now(timezone.utc) - timedelta(days=7))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"gate_skipped_reason": "production_cha', encoding="utf-8")
    mock_train, _ = _run(models_dir, _production_changed_window())

    record = _read_record()
    assert record["gate_skipped_reason"] == "production_changed"
    assert record["retrain_skipped"] is False
    assert mock_train.call_count == 2


def test_unreadable_same_week_record_is_not_overwritten(models_dir):
    """同じ週の記録が在るのに読めないやり直しは、no_shadow_data で上書きせず知らせる（#2449）。"""
    shadow = _production_changed_window()
    shadow["challenger_trained_at"] = shadow["production_changed_at"]
    broken = '{"promoted": true, "gate_evaluated": tr'
    path = _record_path(datetime.now(timezone.utc))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(broken, encoding="utf-8")
    mock_train, mock_notify = _run(models_dir, shadow)

    assert path.read_text(encoding="utf-8") == broken
    assert any("読めない" in c.args[0] for c in mock_notify.call_args_list)
    assert mock_train.call_count == 2


def test_production_changed_before_training_is_still_no_shadow_data(models_dir):
    """production が challenger の学習より前に変わった空の窓は、今までどおり知らせて学び直す。"""
    shadow = _production_changed_window()
    shadow["production_changed_at"], shadow["challenger_trained_at"] = (
        shadow["challenger_trained_at"],
        shadow["production_changed_at"],
    )
    mock_train, mock_notify = _run(models_dir, shadow)

    assert _read_record()["gate_skipped_reason"] == "no_shadow_data"
    assert len(_no_comparison_notices(mock_notify)) == 1
    assert mock_train.call_count == 2
