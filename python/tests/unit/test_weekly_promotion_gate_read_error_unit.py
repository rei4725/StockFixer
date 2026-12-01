"""週次学習の [2/4] 昇格ゲートが採点の DB を読めない週を gate_failed として知らせることのテスト（#2375）。"""

import json
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

_CHALLENGERS = ["UnifiedStockXGBoost_challenger", "UnifiedStockLightGBM_challenger"]
_PRODUCTIONS = ["UnifiedStockXGBoost", "UnifiedStockLightGBM"]
_WINS = {
    "challenger_wins": True,
    "production_hit_rate": 0.5,
    "production_sharpe": 0.5,
    "challenger_hit_rate": 0.6,
    "challenger_sharpe": 0.8,
}


def _failing_db(stack: ExitStack) -> None:
    """prediction_accuracy の読み込みだけを落とす（読み込み関数そのものは本物）。"""
    stack.enter_context(patch("src.prediction.db.accuracy._db_connection"))
    stack.enter_context(
        patch("src.prediction.db.accuracy.pd.read_sql", side_effect=RuntimeError("DB down"))
    )


def _gate_side_patches(stack: ExitStack) -> None:
    stack.enter_context(
        patch(
            "src.prediction.promotion_gate._load_latest_wf_summary",
            return_value=(None, None),
        )
    )
    stack.enter_context(patch("src.prediction.promotion_gate._collect_run_ids", return_value=[]))


def _read_record() -> dict:
    from src.utils.data_path_utils import get_results_dir

    year, week, _ = datetime.now(timezone.utc).isocalendar()
    path = Path(get_results_dir()) / "accuracy" / "shadow" / f"{year}-W{week:02d}.json"
    assert path.exists(), f"{path} が無い"
    return json.loads(path.read_text(encoding="utf-8"))


def test_weekly_gate_read_error_is_gate_failed_and_notified_once(tmp_path):
    """読み込みが落ちた週は基準未達でなく gate_failed になり、[2/4] の知らせが1回出る。"""
    from src.orchestration.jobs.weekly import run_weekly_training

    (tmp_path / "unified").mkdir()
    mock_send = MagicMock()
    mock_save = MagicMock()
    mock_train = MagicMock()
    with ExitStack() as stack:
        _failing_db(stack)
        _gate_side_patches(stack)
        stack.enter_context(patch("config.settings.AUTO_PROMOTE_MODEL", False))
        stack.enter_context(patch("src.prediction.promotion_gate.save_promotion_result", mock_save))
        stack.enter_context(
            patch(
                "src.prediction.shadow_evaluation.evaluate_shadow_models",
                MagicMock(return_value=_WINS),
            )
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
            patch("src.utils.data_path_utils.get_models_dir", return_value=str(tmp_path))
        )
        stack.enter_context(patch("src.prediction.prediction_pipeline.run_accuracy_check"))
        stack.enter_context(patch("src.reporting.discord.discord_utils.send_drift_alert"))
        stack.enter_context(
            patch("src.reporting.discord.discord_utils.send_weekly_training_completion")
        )
        stack.enter_context(patch("src.reporting.discord.discord_utils.send_promotion_result"))
        stack.enter_context(
            patch("src.reporting.discord.discord_utils.send_webhook_text", mock_send)
        )
        run_weekly_training()

    record = _read_record()
    assert record["gate_evaluated"] is True
    assert record["gate_failed"] is True
    assert record["eligible"] is None
    assert record["reason"] is None
    mock_save.assert_not_called()
    assert mock_send.call_count == 1
    text = mock_send.call_args[0][0]
    assert "[2/4]" in text and "DB down" in text
    assert mock_train.call_count == 2


def test_evaluate_promotion_raises_on_read_error_when_asked():
    """raise_on_error=True なら、採点の読み込みの例外を投げる。"""
    from src.prediction.promotion_gate import evaluate_promotion

    with ExitStack() as stack:
        _failing_db(stack)
        _gate_side_patches(stack)
        with pytest.raises(RuntimeError, match="DB down"):
            evaluate_promotion("challenger", "production", raise_on_error=True)


def test_evaluate_promotion_default_keeps_empty_on_read_error():
    """raise_on_error を渡さない呼び出し元（run_promotion_gate.py など）は今までどおり。"""
    from src.prediction.promotion_gate import evaluate_promotion

    with ExitStack() as stack:
        _failing_db(stack)
        _gate_side_patches(stack)
        result = evaluate_promotion("challenger", "production")

    assert result.eligible is False
    assert result.criteria["hit_rate"]["passed"] is False
    assert result.criteria["slippage"]["passed"] is False
