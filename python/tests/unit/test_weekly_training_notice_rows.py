"""週次の学習の完了の知らせに、学習の確かめの数の欄を足す（#2435）。"""

import json
from unittest.mock import MagicMock, patch

from src.orchestration.jobs import weekly_training
from src.prediction import training_record
from src.reporting.discord.discord_utils import send_weekly_training_completion
from src.reporting.unified_training_trend import load_unified_training_trend

_FIELD = "📐 学習の確かめ"


def _write(path, name: str, payload: dict) -> None:
    (path / name).write_text(json.dumps(payload), encoding="utf-8")


def _lgbm_payload() -> dict:
    return {
        "model_name": "UnifiedStockLightGBM_challenger",
        "best_iteration": 0,
        "trees": 500,
        "val_rows": 1000,
        "val_pred_std": 0.0123,
        "is_constant": False,
        "val_predicted_up_rate": 0.755,
        "val_actual_up_rate": 0.507,
    }


def _fields(mock_post) -> list[dict]:
    return mock_post.call_args.kwargs["json_payload"]["embeds"][0]["fields"]


@patch(
    "src.reporting.discord.webhook_sender._rate_limiter.check_and_record",
    return_value=(True, None),
)
@patch("src.reporting.discord.webhook_sender._post_webhook")
def test_rows_add_field_with_json_values(mock_post, _mock_rl, tmp_path):
    mock_post.return_value = MagicMock(raise_for_status=MagicMock(return_value=None))
    _write(tmp_path, "2026-12-01_UnifiedStockLightGBM_challenger.json", _lgbm_payload())
    _write(
        tmp_path,
        "2026-11-24_UnifiedStockXGBoost_challenger.json",
        {
            "model_name": "UnifiedStockXGBoost_challenger",
            "best_iteration": None,
            "trees": 300,
            "val_pred_std": 0.0,
            "is_constant": True,
            "val_predicted_up_rate": 1.0,
            "val_actual_up_rate": None,
        },
    )
    rows = [
        load_unified_training_trend(str(tmp_path), name).iloc[-1].to_dict()
        for name in ("UnifiedStockXGBoost_challenger", "UnifiedStockLightGBM_challenger")
    ]

    result = send_weekly_training_completion(
        ["UnifiedStockXGBoost_challenger", "UnifiedStockLightGBM_challenger"],
        training_rows=rows,
    )

    assert result is True
    fields = _fields(mock_post)
    assert [f["name"] for f in fields] == [
        "🕐 時刻",
        "📦 学習モデル数",
        "🏷 学習済みモデル",
        _FIELD,
    ]
    lines = fields[-1]["value"].split("\n")
    assert lines == [
        "• UnifiedStockXGBoost_challenger 2026-11-24: val_pred_std=0, is_constant=True,"
        " 上げ率 予想=1/実際=null (ずれ=null), best_iteration=null/trees=300",
        "• UnifiedStockLightGBM_challenger 2026-12-01: val_pred_std=0.0123, is_constant=False,"
        " 上げ率 予想=0.755/実際=0.507 (ずれ=+0.248), best_iteration=0/trees=500",
    ]


@patch(
    "src.reporting.discord.webhook_sender._rate_limiter.check_and_record",
    return_value=(True, None),
)
@patch("src.reporting.discord.webhook_sender._post_webhook")
def test_empty_rows_keep_fields(mock_post, _mock_rl):
    mock_post.return_value = MagicMock(raise_for_status=MagicMock(return_value=None))

    for kwargs in ({}, {"training_rows": None}, {"training_rows": []}):
        mock_post.reset_mock()
        assert send_weekly_training_completion(["model_a"], **kwargs) is True
        assert [f["name"] for f in _fields(mock_post)] == [
            "🕐 時刻",
            "📦 学習モデル数",
            "🏷 学習済みモデル",
        ]


def test_latest_training_rows_reads_last_row_per_model(tmp_path, monkeypatch):
    monkeypatch.setattr(training_record, "get_training_record_dir", lambda: str(tmp_path))
    old = {**_lgbm_payload(), "val_predicted_up_rate": 0.6}
    _write(tmp_path, "2026-11-24_UnifiedStockLightGBM_challenger.json", old)
    _write(tmp_path, "2026-12-01_UnifiedStockLightGBM_challenger.json", _lgbm_payload())

    rows = weekly_training._latest_training_rows(
        ["UnifiedStockXGBoost_challenger", "UnifiedStockLightGBM_challenger"]
    )

    assert rows is not None
    assert len(rows) == 1
    assert rows[0]["date"] == "2026-12-01"
    assert rows[0]["model_name"] == "UnifiedStockLightGBM_challenger"
    assert rows[0]["val_predicted_up_rate"] == 0.755


def test_latest_training_rows_none_when_no_records(tmp_path, monkeypatch):
    monkeypatch.setattr(training_record, "get_training_record_dir", lambda: str(tmp_path))

    assert weekly_training._latest_training_rows(["UnifiedStockLightGBM_challenger"]) is None


def test_latest_training_rows_none_when_read_fails(monkeypatch):
    def _boom() -> str:
        raise OSError("disk")

    monkeypatch.setattr(training_record, "get_training_record_dir", _boom)

    assert weekly_training._latest_training_rows(["UnifiedStockLightGBM_challenger"]) is None
