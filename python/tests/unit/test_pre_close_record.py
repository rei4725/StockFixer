"""引け前の評価を results/pre_close_alerts に残すことを確かめる（#2896）。

書き先は conftest の _isolate_results_dir が一時フォルダへ逃がす。
"""

import json
import os
from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from src.trading import pre_close_alert_service
from src.trading.pre_close_alert_service import (
    AlertType,
    PositionAlert,
    PreCloseEvaluation,
    SkipReason,
)
from src.trading.pre_close_record import write_pre_close_record
from src.utils.data_path_utils import get_results_dir

FIXED_NOW = datetime(2026, 12, 9, 15, 0, tzinfo=ZoneInfo("Asia/Tokyo"))
NOW_PATH = "src.trading.pre_close_record.now_jst"


def _read_record() -> dict:
    path = os.path.join(get_results_dir(), "pre_close_alerts", "2026-12-09.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _alert(symbol: str, alert_type: AlertType) -> PositionAlert:
    return PositionAlert(
        symbol=symbol,
        qty=100,
        avg_price=1000.0,
        current_price=1010.0,
        avg_pred_price=990.0,
        diff_ratio=-0.02,
        unrealized_pnl=1000.0,
        hold_pnl_ratio=0.01,
        alert_type=alert_type,
    )


def test_results_dir_is_isolated_from_real_results() -> None:
    real = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "results"))
    assert os.path.abspath(get_results_dir()) != real


def test_counts_and_positions_are_recorded() -> None:
    evaluation = PreCloseEvaluation(
        alerts=[
            _alert("7203", AlertType.STOP_LOSS),
            _alert("6758", AlertType.HOLD),
            _alert("9984", AlertType.NO_PREDICTION),
        ],
        predicted_at="20261209_073000",
    )
    with patch(NOW_PATH, return_value=FIXED_NOW):
        write_pre_close_record(evaluation)
    record = _read_record()
    assert record["date"] == "2026-12-09"
    assert record["predicted_at"] == "20261209_073000"
    assert record["skip_reason"] is None
    assert record["n_positions"] == 3
    assert record["counts"] == {
        "take_profit": 0,
        "stop_loss": 1,
        "hold": 1,
        "no_prediction": 1,
    }
    assert [(p["symbol"], p["alert_type"]) for p in record["positions"]] == [
        ("7203", "stop_loss"),
        ("6758", "hold"),
        ("9984", "no_prediction"),
    ]
    first = record["positions"][0]
    assert first["qty"] == 100
    assert first["diff_ratio"] == -0.02
    assert first["hold_pnl_ratio"] == 0.01
    assert "recorded_at" in record


def test_skip_day_records_reason_and_empty_positions() -> None:
    with patch(NOW_PATH, return_value=FIXED_NOW):
        write_pre_close_record(PreCloseEvaluation(alerts=[], skip_reason=SkipReason.NO_POSITIONS))
    record = _read_record()
    assert record["skip_reason"] == "no_positions"
    assert record["positions"] == []
    assert record["n_positions"] == 0
    assert record["predicted_at"] is None


@pytest.mark.parametrize(
    "reason,predicted_at",
    [
        (SkipReason.MODE_UNSUPPORTED, None),
        (SkipReason.NO_PREDICTION_RUN, None),
        (SkipReason.STALE_PREDICTION_RUN, "20261201_073000"),
    ],
)
def test_unevaluated_day_records_null_counts(reason: SkipReason, predicted_at: str | None) -> None:
    """評価しなかった日は n_positions・counts・positions を null にし、保有0件の日と分ける。"""
    evaluation = PreCloseEvaluation(alerts=[], skip_reason=reason, predicted_at=predicted_at)
    with patch(NOW_PATH, return_value=FIXED_NOW):
        write_pre_close_record(evaluation)
    record = _read_record()
    assert record["skip_reason"] == reason.name.lower()
    assert record["predicted_at"] == predicted_at
    assert record["n_positions"] is None
    assert record["counts"] is None
    assert record["positions"] is None


def test_no_positions_day_keeps_zero_counts() -> None:
    with patch(NOW_PATH, return_value=FIXED_NOW):
        write_pre_close_record(PreCloseEvaluation(alerts=[], skip_reason=SkipReason.NO_POSITIONS))
    record = _read_record()
    assert record["n_positions"] == 0
    assert record["counts"] == {
        "take_profit": 0,
        "stop_loss": 0,
        "hold": 0,
        "no_prediction": 0,
    }


def test_same_day_rerun_overwrites() -> None:
    with patch(NOW_PATH, return_value=FIXED_NOW):
        write_pre_close_record(PreCloseEvaluation(alerts=[_alert("7203", AlertType.HOLD)]))
        write_pre_close_record(PreCloseEvaluation(alerts=[], skip_reason=SkipReason.NO_POSITIONS))
    record = _read_record()
    assert record["positions"] == []
    assert record["skip_reason"] == "no_positions"


def test_write_failure_does_not_raise() -> None:
    with (
        patch(NOW_PATH, return_value=FIXED_NOW),
        patch(
            "src.trading.pre_close_record.write_json_atomic",
            side_effect=OSError("disk full"),
        ),
        patch("src.trading.pre_close_record.logger") as mock_logger,
    ):
        write_pre_close_record(PreCloseEvaluation(alerts=[]))
    mock_logger.error.assert_called_once()


def test_get_pre_close_alerts_writes_record_once() -> None:
    evaluation = PreCloseEvaluation(alerts=[], skip_reason=SkipReason.NO_PREDICTION_RUN)
    with (
        patch.object(pre_close_alert_service, "evaluate_pre_close", return_value=evaluation),
        patch("src.trading.pre_close_record.write_pre_close_record") as mock_write,
    ):
        lines = pre_close_alert_service.get_pre_close_alerts(
            trade_diff_sink=MagicMock(), prediction_repo=MagicMock()
        )
    mock_write.assert_called_once_with(evaluation)
    assert "production の予想の回が無い" in lines[1]
