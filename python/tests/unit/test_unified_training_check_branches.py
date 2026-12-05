"""統合モデルの学習の確かめの、予想が投げる枝・知らせが投げる枝・知らせ先が無い枝のテスト（#2597）。

本番のコードの動きを錨にするだけで、動きは変えない。results の置き場は tests/unit の
conftest が一時フォルダへ向け、知らせ先は patch で差し替える。
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.prediction.constant_prediction import check_unified_training
from src.utils.data_path_utils import get_results_dir

_NOW = datetime(2026, 11, 24, 0, 30, tzinfo=ZoneInfo("Asia/Tokyo"))
_RECORD_NAME = "2026-11-24_unified_x.json"


class _FakeModel:
    model_name = "unified_x"

    def __init__(self, predictions: list[float]) -> None:
        self._predictions = predictions
        self.predict_calls = 0
        self.model = SimpleNamespace(
            best_iteration=7,
            get_booster=lambda: SimpleNamespace(num_boosted_rounds=lambda: 20),
        )

    def predict(self, X: pd.DataFrame) -> pd.Series:
        self.predict_calls += 1
        return pd.Series(self._predictions, index=X.index)


class _RaisingModel(_FakeModel):
    def predict(self, X: pd.DataFrame) -> pd.Series:
        self.predict_calls += 1
        raise RuntimeError("予想に失敗")


def _eval_set(y: list[float]) -> list:
    return [(pd.DataFrame({"a": range(len(y))}), pd.Series(y))]


def _record_dir() -> str:
    return os.path.join(get_results_dir(), "unified_training")


def _record_path() -> str:
    return os.path.join(_record_dir(), _RECORD_NAME)


def _read_record() -> dict:
    with open(_record_path(), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(autouse=True)
def _fixed_now():
    with patch("src.utils.japan_time.datetime") as mock_datetime:
        mock_datetime.now.side_effect = _NOW.astimezone
        yield


def _messages(caplog, level: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelname == level]


def test_predict_raising_logs_error_and_writes_nothing(caplog):
    """予想が投げても外に出さず、ERROR を1行出し、記録も知らせも出さない。"""
    port = MagicMock()
    model = _RaisingModel([0.01, 0.02])

    with patch("src.prediction.ports._notification_port", port):
        with caplog.at_level(logging.INFO):
            check_unified_training(model, _eval_set([0.01, -0.01]))

    assert model.predict_calls == 1
    errors = _messages(caplog, "ERROR")
    assert errors == ["統合モデルの学習の確かめに失敗: model=unified_x"]
    assert not os.path.exists(_record_path())
    port.send_alert.assert_not_called()


def test_send_alert_raising_keeps_record(caplog):
    """定数のモデルで知らせが投げても外に出さず、ERROR を出し、記録は定数の印つきで書く。"""
    port = MagicMock()
    port.send_alert.side_effect = RuntimeError("知らせに失敗")

    with patch("src.prediction.ports._notification_port", port):
        with caplog.at_level(logging.INFO):
            check_unified_training(_FakeModel([0.02, 0.02]), _eval_set([0.01, -0.01]))

    port.send_alert.assert_called_once()
    errors = _messages(caplog, "ERROR")
    assert errors == ["定数のモデルの知らせに失敗: model=unified_x"]
    record = _read_record()
    assert record["is_constant"] is True
    assert record["val_rows"] == 2


def test_missing_notifier_warns_and_keeps_record(caplog):
    """定数のモデルで知らせ先が無くても外に出さず、WARNING を出し、記録は書く。"""
    with patch("src.prediction.ports._notification_port", None):
        with caplog.at_level(logging.INFO):
            check_unified_training(_FakeModel([0.02, 0.02]), _eval_set([0.01, -0.01]))

    warnings = _messages(caplog, "WARNING")
    assert len(warnings) == 1
    assert warnings[0].startswith("統合モデルの予想が全行でほぼ同じ値: model=unified_x ")
    assert _messages(caplog, "ERROR") == []
    record = _read_record()
    assert record["is_constant"] is True
