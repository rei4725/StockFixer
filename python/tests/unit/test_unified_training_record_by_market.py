"""統合モデルの学習の記録に市場ごとの検証の数字を足すことのテスト（#2664）。"""

from __future__ import annotations

import json
import os
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.prediction.constant_prediction import check_unified_training
from src.prediction.training_record import UnifiedTrainingRecord, write_training_record
from src.utils.data_path_utils import get_results_dir

_NOW = datetime(2026, 11, 24, 0, 30, tzinfo=ZoneInfo("Asia/Tokyo"))


class _FakeModel:
    model_name = "unified_x"

    def __init__(self, predictions: list[float]) -> None:
        self._predictions = predictions
        self.model = SimpleNamespace(
            best_iteration=7,
            get_booster=lambda: SimpleNamespace(num_boosted_rounds=lambda: 20),
        )

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(self._predictions, index=X.index)


def _read_record() -> dict:
    path = os.path.join(get_results_dir(), "unified_training", "2026-11-24_unified_x.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _record() -> UnifiedTrainingRecord:
    return UnifiedTrainingRecord(
        model_name="unified_x",
        best_iteration=7,
        trees=20,
        val_rows=2,
        val_pred_std=0.1,
        is_constant=False,
    )


@pytest.fixture(autouse=True)
def _fixed_now():
    with patch("src.utils.japan_time.datetime") as mock_datetime:
        mock_datetime.now.side_effect = _NOW.astimezone
        yield


@pytest.fixture(autouse=True)
def _notifier():
    with patch("src.prediction.ports._notification_port", MagicMock()):
        yield


# us（0）: 予想 0.01, 0.02, -0.01 と実際 0.02, -0.01, -0.03
# jp（1）: 予想 0.03, 0.04, 0.05 と実際 0.01, 0.02, -0.02
_PRED = [0.01, 0.03, 0.02, 0.04, -0.01, 0.05]
_ACTUAL = [0.02, 0.01, -0.01, 0.02, -0.03, -0.02]
_MARKET = [0, 1, 0, 1, 0, 1]


def test_val_by_market_matches_hand_computed_values():
    """market_encoded に 0 と 1 がまざると、市場ごとの行だけで数えた値を書く。"""
    X_val = pd.DataFrame({"a": range(6), "market_encoded": _MARKET})

    check_unified_training(_FakeModel(_PRED), [(X_val, pd.Series(_ACTUAL))])

    record = _read_record()
    by_market = record["val_by_market"]
    assert set(by_market) == {"us", "jp"}
    us = by_market["us"]
    assert us["val_rows"] == 3
    assert us["val_predicted_up_rate"] == pytest.approx(2 / 3)
    assert us["val_actual_up_rate"] == pytest.approx(1 / 3)
    # 予想の向き 上上下 と実際の向き 上下下 が合うのは 1 行目と 3 行目
    assert us["val_direction_accuracy"] == pytest.approx(2 / 3)
    # 予想の順位 2,3,1 と実際の順位 3,2,1。差の二乗の和 2 から 1 - 6*2/(3*8)
    assert us["val_rank_corr"] == pytest.approx(0.5)
    jp = by_market["jp"]
    assert jp["val_rows"] == 3
    assert jp["val_predicted_up_rate"] == pytest.approx(1.0)
    assert jp["val_actual_up_rate"] == pytest.approx(2 / 3)
    # 予想は全部上げ、実際は 上上下
    assert jp["val_direction_accuracy"] == pytest.approx(2 / 3)
    # 予想の順位 1,2,3 と実際の順位 2,3,1。差の二乗の和 6 から 1 - 6*6/(3*8)
    assert jp["val_rank_corr"] == pytest.approx(-0.5)
    # まぜた全体の値は今までどおり全部の行から出す
    assert record["val_rows"] == 6
    assert record["val_predicted_up_rate"] == pytest.approx(5 / 6)


def test_no_market_column_has_no_val_by_market():
    """X_val に market_encoded の列が無ければ val_by_market の鍵を足さない。"""
    X_val = pd.DataFrame({"a": range(6)})

    check_unified_training(_FakeModel(_PRED), [(X_val, pd.Series(_ACTUAL))])

    assert "val_by_market" not in _read_record()


def test_other_market_code_is_named_with_prefix():
    """0 と 1 のほかの市場の値は code_<値> の名前で書く。"""
    write_training_record(_record(), [0.01, -0.01], [0.02, 0.01], val_market=[2, 2])

    by_market = _read_record()["val_by_market"]
    assert set(by_market) == {"code_2"}
    assert by_market["code_2"]["val_rows"] == 2


def test_length_mismatch_has_no_val_by_market():
    """市場の列の長さが予想と合わなければ鍵を足さず、ほかの鍵は書く。"""
    write_training_record(_record(), [0.01, -0.01], [0.02, 0.01], val_market=[0])

    record = _read_record()
    assert "val_by_market" not in record
    assert record["val_predicted_up_rate"] == pytest.approx(0.5)
