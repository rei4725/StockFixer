"""challenger の学び直しを飛ばした週の完了の知らせのテスト（#2477）。

飛ばした週は学習モデル数を 0 件にし、飛ばしたことが分かる欄を出し、先週の学習の確かめの行を
今週の学習として並べない。学び直した週の知らせの欄は変えない。
"""

import json
import os
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.prediction import training_record

_CHALLENGERS = ["UnifiedStockXGBoost_challenger", "UnifiedStockLightGBM_challenger"]
_PRODUCTIONS = ["UnifiedStockXGBoost", "UnifiedStockLightGBM"]
_SKIP_FIELD = "⏭ 学び直し"


def _production_changed_window() -> dict:
    """challenger は先週学習、production はその後の入れ替えで変わり、窓が0日（#2229）。"""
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


@pytest.fixture
def record_dir(tmp_path, monkeypatch):
    """先週の学習の確かめの行を1本ぶん置く。"""
    d = tmp_path / "unified_training"
    d.mkdir()
    payload = {
        "model_name": "UnifiedStockLightGBM_challenger",
        "best_iteration": 10,
        "trees": 500,
        "val_pred_std": 0.0123,
        "is_constant": False,
        "val_predicted_up_rate": 0.55,
        "val_actual_up_rate": 0.5,
    }
    (d / "2026-11-24_UnifiedStockLightGBM_challenger.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    monkeypatch.setattr(training_record, "get_training_record_dir", lambda: str(d))
    return d


def _run(models_dir: Path, shadow: dict) -> list[dict]:
    """週の学習を1回流し、完了の知らせの embed の欄を返す。"""
    from src.orchestration.jobs.weekly import run_weekly_training

    mock_post = MagicMock(return_value=MagicMock(raise_for_status=MagicMock(return_value=None)))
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
        stack.enter_context(patch("src.prediction.unified_model_pipeline.train_unified_model"))
        stack.enter_context(
            patch("src.utils.data_path_utils.get_models_dir", return_value=str(models_dir))
        )
        stack.enter_context(patch("src.prediction.prediction_pipeline.run_accuracy_check"))
        stack.enter_context(patch("src.reporting.discord.discord_utils.send_drift_alert"))
        stack.enter_context(patch("src.reporting.discord.discord_utils.send_promotion_result"))
        stack.enter_context(patch("src.reporting.discord.discord_utils.send_webhook_text"))
        stack.enter_context(patch("src.orchestration.jobs.weekly_training._notify_stage_failure"))
        stack.enter_context(
            patch(
                "src.reporting.discord.webhook_sender._rate_limiter.check_and_record",
                return_value=(True, None),
            )
        )
        stack.enter_context(patch("src.reporting.discord.webhook_sender._post_webhook", mock_post))
        run_weekly_training()
    for call in mock_post.call_args_list:
        payload = call.kwargs.get("json_payload") or {}
        for embed in payload.get("embeds", []):
            fields = embed.get("fields", [])
            if any(f["name"] == "📦 学習モデル数" for f in fields):
                return fields
    raise AssertionError("週次学習の完了の知らせが送られていない")


def _field(fields: list[dict], name: str) -> dict:
    return next(f for f in fields if f["name"] == name)


def test_skipped_week_notice_says_zero_models_and_skip(models_dir, record_dir):
    """飛ばした週は 0 件・学習済みはなし・飛ばした欄あり・先週の確かめの行を並べない。"""
    fields = _run(models_dir, _production_changed_window())

    assert _field(fields, "📦 学習モデル数")["value"] == "0 件"
    assert _field(fields, "🏷 学習済みモデル")["value"] == "なし"
    skip = _field(fields, _SKIP_FIELD)
    assert "飛ばした" in skip["value"]
    assert "続けて1週まで" in skip["value"]
    assert all(f["name"] != "📐 学習の確かめ" for f in fields)


def test_retrained_week_notice_fields_unchanged(models_dir, record_dir):
    """学び直した週は今までどおり2件と2本の名前を書き、飛ばした欄を出さない。"""
    shadow = _production_changed_window()
    shadow["production_changed_at"], shadow["challenger_trained_at"] = (
        shadow["challenger_trained_at"],
        shadow["production_changed_at"],
    )
    fields = _run(models_dir, shadow)

    assert [f["name"] for f in fields] == [
        "🕐 時刻",
        "📦 学習モデル数",
        "🏷 学習済みモデル",
        "📐 学習の確かめ",
    ]
    assert _field(fields, "📦 学習モデル数")["value"] == "2 件"
    assert _field(fields, "🏷 学習済みモデル")["value"] == "\n".join(
        f"• {name}" for name in _CHALLENGERS
    )
