"""昇格ゲートの判定の後の記録だけが落ちても、判定と昇格へ進むことのテスト（#2628）。"""

import json
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

_CHALLENGERS = ["UnifiedStockXGBoost_challenger", "UnifiedStockLightGBM_challenger"]
_PRODUCTIONS = ["UnifiedStockXGBoost", "UnifiedStockLightGBM"]
_WINS = {
    "challenger_wins": True,
    "production_hit_rate": 0.5,
    "production_sharpe": 0.5,
    "challenger_hit_rate": 0.6,
    "challenger_sharpe": 0.8,
}


def _read_record() -> dict:
    from src.utils.data_path_utils import get_results_dir

    year, week, _ = datetime.now(timezone.utc).isocalendar()
    path = Path(get_results_dir()) / "accuracy" / "shadow" / f"{year}-W{week:02d}.json"
    assert path.exists(), f"{path} が無い"
    return json.loads(path.read_text(encoding="utf-8"))


def test_weekly_save_promotion_result_failure_still_promotes(tmp_path):
    """判定の記録の書き込みだけが落ちても、eligible なら昇格し gate_failed にしない。"""
    from src.orchestration.jobs.weekly import run_weekly_training

    (tmp_path / "unified").mkdir()
    gate_result = MagicMock(eligible=True, reason="全基準クリア")
    mock_promote = MagicMock(return_value={"promoted": ["challenger"], "skipped": []})
    mock_save = MagicMock(side_effect=OSError("disk full"))
    with ExitStack() as stack:
        stack.enter_context(patch("config.settings.AUTO_PROMOTE_MODEL", True))
        stack.enter_context(
            patch(
                "src.prediction.promotion_gate.evaluate_promotion",
                MagicMock(return_value=gate_result),
            )
        )
        stack.enter_context(patch("src.prediction.promotion_gate.save_promotion_result", mock_save))
        stack.enter_context(
            patch(
                "src.prediction.shadow_evaluation.evaluate_shadow_models",
                MagicMock(return_value=_WINS),
            )
        )
        stack.enter_context(
            patch("src.prediction.shadow_evaluation.promote_unified_challenger", mock_promote)
        )
        stack.enter_context(patch("src.prediction.backtest_promotion.state.clear_watch"))
        stack.enter_context(
            patch("src.prediction.shadow_evaluation._UNIFIED_PRODUCTION_NAMES", _PRODUCTIONS)
        )
        stack.enter_context(
            patch("src.prediction.shadow_evaluation._UNIFIED_CHALLENGER_NAMES", _CHALLENGERS)
        )
        stack.enter_context(patch("src.prediction.unified_model_pipeline.train_unified_model"))
        stack.enter_context(
            patch("src.utils.data_path_utils.get_models_dir", return_value=str(tmp_path))
        )
        stack.enter_context(patch("src.prediction.prediction_pipeline.run_accuracy_check"))
        stack.enter_context(patch("src.reporting.discord.discord_utils.send_drift_alert"))
        stack.enter_context(
            patch("src.reporting.discord.discord_utils.send_weekly_training_completion")
        )
        stack.enter_context(patch("src.reporting.discord.discord_utils.send_promotion_result"))
        stack.enter_context(patch("src.reporting.discord.discord_utils.send_webhook_text"))
        run_weekly_training()

    mock_save.assert_called_once()
    mock_promote.assert_called_once()
    record = _read_record()
    assert record["gate_evaluated"] is True
    assert not record.get("gate_failed")
    assert record["eligible"] is True
    assert record["reason"] == "全基準クリア"
    assert record["promoted"] is True


def test_evaluate_promotion_collect_run_ids_failure_returns_empty_run_ids():
    """判定の後の run_id 集めの DB 接続が落ちても、例外を投げず run_ids を空で返す。"""
    from src.prediction.promotion_gate import evaluate_promotion

    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "src.prediction.promotion_gate._load_latest_wf_summary",
                return_value=(None, None),
            )
        )
        stack.enter_context(
            patch(
                "src.prediction.promotion_gate.load_prediction_accuracy",
                return_value=pd.DataFrame(),
            )
        )
        stack.enter_context(
            patch(
                "src.utils.db.experiment._db_connection",
                side_effect=RuntimeError("DB connect failed"),
            )
        )
        result = evaluate_promotion("challenger", "production", raise_on_error=True)

    assert result.run_ids == []
    assert result.eligible is False
